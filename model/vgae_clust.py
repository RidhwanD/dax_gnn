import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, VGAE
from typing import Optional, List


# ── 1) Encoder ────────────────────────────────────────────────────────────
class VGAEEncoder(nn.Module):
    def __init__(self, in_c, h1_c, h2_c, emb_c, dropout=0.2):
        super().__init__()
        self.conv1       = GCNConv(in_c,  h1_c)
        self.conv2       = GCNConv(h1_c,  h2_c)
        self.conv_mu     = GCNConv(h2_c,  emb_c)
        self.conv_logstd = GCNConv(h2_c,  emb_c)
        self.dropout     = dropout

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)
        mu      = self.conv_mu(x, edge_index)
        logstd  = self.conv_logstd(x, edge_index)
        logstd  = logstd.clamp(max=10.0)
        return mu, logstd


# ── 2) K-meaNet no-gate head ──────────────────────────────────────────────
class KmeaNetHeadNoGate(nn.Module):
    def __init__(
        self,
        n_clusters: int,
        embed_dim: int,
        sigma: float = 1.0,
        tau: float = 1.0,
    ):
        super().__init__()
        self.centroids = nn.Parameter(torch.randn(n_clusters, embed_dim))
        self.sigma2 = float(sigma) ** 2
        self.tau = float(tau)

    def forward(self, z: torch.Tensor):
        diff = z.unsqueeze(1) - self.centroids.unsqueeze(0)  # (N,K,D)
        dist_sq = (diff * diff).sum(dim=2)                   # (N,K)

        sigma2 = max(float(self.sigma2), 1e-12)
        tau = max(float(self.tau), 1e-12)

        r = dist_sq / sigma2
        q = F.softmax(-r / tau, dim=1)
        return q, r

    @staticmethod
    def target_distribution(q: torch.Tensor):
        weight = (q ** 2) / q.sum(dim=0, keepdim=True).clamp_min(1e-12)
        p = weight / weight.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return p

    @torch.no_grad()
    def refit_centroids_from_labels(self, z: torch.Tensor, labels: torch.Tensor):
        K = self.centroids.shape[0]
        D = self.centroids.shape[1]
        device = z.device

        newC = torch.zeros(K, D, device=device)
        for k in range(K):
            idx = (labels == k).nonzero(as_tuple=True)[0]           # find data point in cluster k
            if idx.numel() > 0:                                     # if any, use mean of embedding for centroid
                newC[k] = z[idx].mean(dim=0)
            else:                                                   # otherwise, keep old centroid
                newC[k] = self.centroids[k]

        self.centroids.copy_(newC)

    @torch.no_grad()
    def resize_centroids(self, new_centroids: torch.Tensor):        # use to replace the old centroids with new ones, for split-merge
        device = self.centroids.device  
        dtype = self.centroids.dtype
        self.centroids = nn.Parameter(
            new_centroids.to(device=device, dtype=dtype)
        )


# ── 3) VGAE + K-meaNet wrapper ────────────────────────────────────────────
class VGAE_KMN_NoGate(nn.Module):
    def __init__(
        self,
        in_c,
        h1_c,
        h2_c,
        emb_c,
        n_clusters,
        dropout=0.2,
        sigma=1.0,
        tau=1.0,
        normalize_for_head=True,
        use_mu_for_z=True,
    ):
        super().__init__()

        self.encoder  = VGAEEncoder(in_c, h1_c, h2_c, emb_c, dropout)
        self.vgae     = VGAE(self.encoder)
        self.head     = KmeaNetHeadNoGate(n_clusters, emb_c, sigma=sigma, tau=tau)

        self.normalize_for_head = normalize_for_head
        self.use_mu_for_z       = use_mu_for_z

        self._last_mu = None
        self._last_logstd = None

        # ── split–merge config ────────────────────────────────────────────
        self.sm_radius_percentile = 90              # Calculates a percentile across eligible clusters' mean squared radii.
        self.sm_min_size_split    = 100             # Minimum number of assigned nodes required to consider splitting.
        self.sm_tiny_size_merge   = 10              # Cluster-size threshold for identifying tiny clusters as merge candidates.
        self.sm_merge_dist_thresh = 0.5             # Distance threshold to determine whether two centroids are close to be considered for merging.
        self.sm_max_splits        = 1               # Maximum number of split operations permitted in one split–merge round.
        self.sm_max_merges        = 2               # Maximum number of merge operations permitted in one split–merge round.
        self.sm_Kmin              = 2               # Minimum number of clusters allowed after split–merge operations.
        self.sm_Kmax              = 64              # Maximum number of clusters allowed after split–merge operations.
        self.sm_two_means_iters   = 100             # Number of iterations used by the local 2-means procedure when evaluating a candidate split.

        # self.sm_tau_mass          = 0.05
        self.sm_tau_mass_factor   = 0.75            # Multiplier for the adaptive active-cluster mass threshold.
        self.sm_tau_mass_split_factor = 1.0         # Multiplier for the adaptive split mass threshold.
        self.sm_active_headroom   = 1               # Number of additional centroid slots permitted beyond the active cluster count.

        # Hard-usage safeguards.
        self.sm_min_size_active   = 30              # Minimum hard-assigned node count for treating a cluster as active.
        self.sm_min_child_size    = 30              # Minimum number of nodes required in each child cluster produced by a proposed split.

        # Confidence and gain safeguards.
        self.sm_min_conf_factor   = 2.0             # Assigned nodes in cluster k should have mean q_ik >= sm_min_conf_factor/K.
        self.sm_min_split_gain    = 0.05            # Candidate 2-means split must reduce weighted within-cluster radius by this fraction.

        self.sm_min_radius        = 0.05            # Minimum cluster radius required for a split candidate.

    def _normalize_z_for_head(self, z: torch.Tensor):
        if self.normalize_for_head:
            return z / (z.norm(dim=1, keepdim=True) + 1e-12)
        return z

    @torch.no_grad()
    def _assign_to_centroids(self, z: torch.Tensor, C: torch.Tensor):
        """
        Soft/hard assignment to an arbitrary proposed centroid matrix C.
        """
        sigma2 = max(float(self.head.sigma2), 1e-12)
        tau = max(float(self.head.tau), 1e-12)

        diff = z.unsqueeze(1) - C.unsqueeze(0)
        dist_sq = (diff * diff).sum(dim=2)
        r = dist_sq / sigma2
        q = F.softmax(-r / tau, dim=1)

        labels = q.argmax(dim=1)
        counts = torch.bincount(labels, minlength=C.shape[0])
        soft_mass = q.sum(dim=0) / q.size(0)
        hard_mass = counts.float() / q.size(0)

        return q, labels, counts, soft_mass, hard_mass

    def encode(self, x, edge_index):
        mu, logstd = self.encoder(x, edge_index)
        self._last_mu = mu
        self._last_logstd = logstd
        return self.vgae.reparametrize(mu, logstd)

    def recon_loss(self, z, pos_edge_index):
        return self.vgae.recon_loss(z, pos_edge_index)

    def kl_loss(self):
        if self._last_mu is not None and self._last_logstd is not None:
            return self.vgae.kl_loss(self._last_mu, self._last_logstd)
        return self.vgae.kl_loss()

    def forward(self, x, edge_index):
        mu, logstd = self.encoder(x, edge_index)

        self._last_mu = mu
        self._last_logstd = logstd

        z = self.vgae.reparametrize(mu, logstd)

        if self.use_mu_for_z:
            z = mu

        z = self._normalize_z_for_head(z)

        q, r = self.head(z)
        return z, q

    # ── 3.a Split–merge round ─────────────────────────────────────────────
    @torch.no_grad()
    def split_merge_round(self, z: torch.Tensor):
        device = z.device

        z = self._normalize_z_for_head(z)

        q, _ = self.head(z)
        labels = q.argmax(dim=1)

        K = self.head.centroids.shape[0]
        D = self.head.centroids.shape[1]
        N = z.size(0)

        counts = torch.bincount(labels, minlength=K)        # Hard-assigned node counts
        means  = torch.zeros(K, D, device=device)           # Mean embedding for each cluster
        sqrad  = torch.zeros(K, device=device)              # Mean squared radius for each cluster

        for k in range(K):
            idx = (labels == k).nonzero(as_tuple=True)[0]
            if idx.numel() > 0:
                pts = z[idx]
                mu_k = pts.mean(dim=0)
                means[k] = mu_k
                sqrad[k] = ((pts - mu_k).pow(2).sum(dim=1)).mean()
            else:
                means[k] = self.head.centroids[k]
                sqrad[k] = 0.0

        soft_mass = q.sum(dim=0) / N 
        hard_mass = counts.float() / N

        # Adaptive mass thresholds. A fixed tau_mass changes meaning as K changes.
        tau_mass_factor = getattr(self, "sm_tau_mass_factor", None)
        tau_mass_active = max(1e-3, float(tau_mass_factor) / max(K, 1))

        tau_mass_split_factor = getattr(self, "sm_tau_mass_split_factor", None)
        if tau_mass_split_factor is None:
            tau_mass_split = tau_mass_active
        else:
            tau_mass_split = max(1e-3, float(tau_mass_split_factor) / max(K, 1))    # Minimum mass for split eligibility

        tau_mass_lo = max(1e-3, tau_mass_active * 0.5)                              # Lower threshold actually used for active-cluster counting

        min_size_active = int(getattr(self, "sm_min_size_active", 20))
        min_child_size = int(getattr(self, "sm_min_child_size", min_size_active))

        K_floor = int(getattr(self, "sm_Kfloor", self.sm_Kmin))
        K_floor = max(self.sm_Kmin, K_floor)

        headroom = int(getattr(self, "sm_active_headroom", 4))

        # Mean confidence of hard-assigned nodes: mean q_ik for nodes with argmax k.
        # This prevents clusters with uncertain assignments from being split-eligible.
        cluster_conf = torch.zeros(K, device=device)
        for k in range(K):
            idx = (labels == k).nonzero(as_tuple=True)[0]
            if idx.numel() > 0:
                cluster_conf[k] = q[idx, k].mean()

        conf_thresh = float(getattr(self, "sm_min_conf_factor", 2.0)) / max(K, 1)

        # Hard-aware active count.
        active_mask = (counts >= min_size_active) & (soft_mass > tau_mass_lo)
        active_count = int(active_mask.sum().item())

        # calculates the maximum number of clusters that are allowed for splitting.
        maxK_allowed = int(max(
            K_floor,
            min(self.sm_Kmax, active_count + headroom)
        ))

        # Split eligibility: hard size + adaptive mass + hard-assignment confidence.
        eligible_split = (
            (counts >= self.sm_min_size_split)
            & (soft_mass > tau_mass_split)
            & (cluster_conf >= conf_thresh)
        )

        # Compute split threshold only from eligible clusters.
        rad_pool = sqrad[(sqrad > 0) & eligible_split]
        if rad_pool.numel() > 0:
            radius_thresh = torch.quantile(
                rad_pool,
                self.sm_radius_percentile / 100.0,
            )
        else:
            radius_thresh = torch.tensor(float("inf"), device=device)

        min_rad = float(getattr(self, "sm_min_radius", 0.0))
        if min_rad > 0:
            radius_thresh = torch.maximum(
                radius_thresh,
                torch.tensor(min_rad, device=device),
            )

        # ---- SPLIT
        split_taken = 0
        new_centroids = [m.clone() for m in means]
        parent_map = list(range(K))                                 # tracks the original cluster from which each proposed centroid originated.

        def can_split_more(curK: int):                              # permitted only while the current number of proposed centroids remains below both limits.
            return curK < maxK_allowed and curK < self.sm_Kmax

        for k in torch.argsort(sqrad, descending=True).tolist():    # desceding on sqrad of cluster k
            if split_taken >= self.sm_max_splits:                   # stop splitting if already more than allowed number of splitting.
                break

            if not bool(eligible_split[k]):                         # skip k if not eligible.
                continue

            if counts[k] < self.sm_min_size_split:                  # skip k if number of nodes is less than minimum required for split.
                continue

            if sqrad[k] < radius_thresh:                            # stop splitting if radius of k is already not in threshold
                break

            if not can_split_more(len(new_centroids)):              # after a split, check if we can split more or not.
                break

            idx = (labels == k).nonzero(as_tuple=True)[0]
            pts = z[idx]

            c1, c2 = _two_means(pts, iters=self.sm_two_means_iters) # if k is eligible for splitting, do 2-means on k.

            # Reject splits whose child is too small.
            d1 = ((pts - c1).pow(2)).sum(dim=1)
            d2 = ((pts - c2).pow(2)).sum(dim=1)
            child1 = d1 <= d2
            n1 = int(child1.sum().item())
            n2 = int((~child1).sum().item())

            if min(n1, n2) < min_child_size:
                continue

            # Reject splits that do not reduce the within-cluster radius.
            old_rad = sqrad[k].clamp_min(1e-12)
            new_rad = (
                d1[child1].mean() * n1 + d2[~child1].mean() * n2
            ) / max(n1 + n2, 1)

            split_gain = 1.0 - float((new_rad / old_rad).item())
            min_split_gain = float(getattr(self, "sm_min_split_gain", 0.05))

            if split_gain < min_split_gain:
                continue

            new_centroids[k] = c1           # Otherwise, accept split by setting k's new centroid to c1 add c2. Set k as a parent.
            new_centroids.append(c2)

            parent_map[k] = k
            parent_map.append(k)

            split_taken += 1

        # Recalculate cluster assignments after splitting
        means_tensor = torch.stack(new_centroids, dim=0)
        parent_map = list(parent_map)

        _, prop_labels, prop_counts, prop_soft_mass, prop_hard_mass = (
            self._assign_to_centroids(z, means_tensor)
        )
        sizes = prop_counts.float()

        # ---- MERGE: tiny-first
        merge_taken = 0
        to_remove = set()

        for i in range(means_tensor.shape[0]):
            if merge_taken >= self.sm_max_merges:                           # stop merging if already more than allowed number of merging.
                break

            if i in to_remove:                                              # if i is already set to be removed, skip
                continue

            if means_tensor.shape[0] - len(to_remove) <= K_floor:           # stop merging if removing i would reduce k to below minimum.
                break

            if sizes[i] < self.sm_tiny_size_merge:                          # if size of i is tiny enough
                j = _nearest_other_excluding(means_tensor, i, to_remove)    # find the nearest j that is not already subject for removal

                if j is None or j == i:                                     # skip if none found.
                    continue

                wi = max(float(sizes[i].item()), 1.0)
                wj = max(float(sizes[j].item()), 1.0)

                merged = (wi * means_tensor[i] + wj * means_tensor[j]) / (wi + wj)  # merged both i and j with weighted average

                means_tensor[j] = merged
                sizes[j] = sizes[j] + sizes[i]
                sizes[i] = 0.0

                # The merged centroid is no longer a clean child of one parent.
                parent_map[j] = -1

                to_remove.add(i)                                            # remove i
                merge_taken += 1

        if len(to_remove) > 0:      # remove all unused centroid from means_tensor.
            keep_idx = [i for i in range(means_tensor.shape[0]) if i not in to_remove]
            means_tensor = means_tensor[keep_idx]
            sizes = sizes[keep_idx]
            parent_map = [parent_map[i] for i in keep_idx]

        # ---- MERGE: close pairs, skipping sibling children
        if means_tensor.shape[0] >= 2:  
            while (
                merge_taken < self.sm_max_merges
                and means_tensor.shape[0] > K_floor
            ):                                                                              # while merging is still allowed 
                M = means_tensor.shape[0]
        
                dist = torch.cdist(means_tensor, means_tensor)                              # calculate pairwise euclidean distance matrix of current centroids, except to their own.
                invalid = torch.eye(M, dtype=torch.bool, device=device)
        
                if len(parent_map) == M:                                                    # Also invalidate sibling-child pairs from the same split parent.
                    pm = torch.tensor(parent_map, device=device, dtype=torch.long)
                    same_parent = (
                        (pm[:, None] >= 0)
                        & (pm[None, :] >= 0)
                        & (pm[:, None] == pm[None, :])
                    )
                    invalid = invalid | same_parent
                dist = dist.masked_fill(invalid, float("inf"))
                
                min_val = dist.min()
                if not torch.isfinite(min_val):                         # stop merging if no valid pair remains.
                    break
        
                if float(min_val.item()) > self.sm_merge_dist_thresh:   # stop merging if closest valid pair is still too far.
                    break
            
                flat_idx = torch.argmin(dist)                           # Keep the lower index for deterministic behavior.
                a = int(flat_idx // M)
                b = int(flat_idx % M)
        
                if a == b:
                    break
        
                if b < a:                                               
                    a, b = b, a
        
                wa = max(float(sizes[a].item()), 1.0)
                wb = max(float(sizes[b].item()), 1.0)
        
                merged = (wa * means_tensor[a] + wb * means_tensor[b]) / (wa + wb)  # If valid, perform weighted merging.
        
                keep_mask = torch.ones(M, dtype=torch.bool, device=device)          # update which centroids is kept after merging.
                keep_mask[b] = False
        
                means_tensor[a] = merged
                sizes[a] = sizes[a] + sizes[b]
                parent_map[a] = -1
        
                means_tensor = means_tensor[keep_mask]
                sizes = sizes[keep_mask]
                parent_map = [
                    parent_map[i]
                    for i in range(M)
                    if bool(keep_mask[i])
                ]
        
                merge_taken += 1

        _, cap_labels, cap_counts, cap_soft_mass, cap_hard_mass = (     # After all proposed splits and ordinary merges, assign z to new centroids
            self._assign_to_centroids(z, means_tensor)
        )

        active_after_prop = (                                           # recalculate the active cluster count
            (cap_counts >= min_size_active)
            & (cap_soft_mass > tau_mass_lo)
        )
        n_active_prop = int(active_after_prop.sum().item())

        K_cap = int(max(                                                # establishe a new cap.
            K_floor,
            min(self.sm_Kmax, n_active_prop + headroom)
        ))

        if means_tensor.shape[0] > K_cap:                               # If too many centroids remain over the new cap
            C = means_tensor.clone()

            _, _, C_counts, _, _ = self._assign_to_centroids(z, C)
            C_sizes = C_counts.float().clamp_min(1.0)

            while C.shape[0] > K_cap and C.shape[0] > K_floor:          # repeatedly merges the closest centroid pair until the count satisfies the cap.
                                                                        # WARNING: This final cap stage can perform merges beyond sm_max_merges
                Dmat = torch.cdist(C, C)
                Dmat = Dmat + torch.eye(C.shape[0], device=device) * 1e9

                flat = torch.argmin(Dmat)
                a = int(flat // Dmat.shape[1])
                b = int(flat % Dmat.shape[1])

                wa = max(float(C_sizes[a].item()), 1.0)
                wb = max(float(C_sizes[b].item()), 1.0)

                merged = (wa * C[a] + wb * C[b]) / (wa + wb)

                keep = torch.ones(C.shape[0], dtype=torch.bool, device=device)
                keep[b] = False

                C[a] = merged
                C_sizes[a] = C_sizes[a] + C_sizes[b]

                C = C[keep]
                C_sizes = C_sizes[keep]

            means_tensor = C

        # ---- Commit the updated centroids
        K_new = int(max(self.sm_Kmin, min(self.sm_Kmax, means_tensor.shape[0])))

        # Do not force K_new above available centroids.
        K_new = min(K_new, means_tensor.shape[0])

        if K_new != K:                                              # if cluster count changes
            self.head.resize_centroids(means_tensor[:K_new])        #   the entire centroid parameter tensor is replaced.
            optimizer_reset_required = True                         # Important: if using an optimizer, recreate or update it after this.
        else:
            self.head.centroids.copy_(                              # otherwise, the centroid values are updated in place.
                means_tensor[:K_new].to(
                    device=self.head.centroids.device,
                    dtype=self.head.centroids.dtype,
                )
            )
            optimizer_reset_required = False

        # Assign under committed centroids.
        q_tmp, _ = self.head(z)
        labels_tmp = q_tmp.argmax(dim=1)

        # Refit centroids to hard labels.
        self.head.refit_centroids_from_labels(z, labels_tmp)

        # Recompute final statistics after refit.
        q_final, _ = self.head(z)
        labels_final = q_final.argmax(dim=1)

        K_final = self.head.centroids.shape[0]
        counts_final = torch.bincount(labels_final, minlength=K_final)
        soft_mass_final = q_final.sum(dim=0) / q_final.size(0)
        hard_mass_final = counts_final.float() / q_final.size(0)

        active_soft = int((soft_mass_final > tau_mass_lo).sum().item())
        active_hard = int((counts_final >= min_size_active).sum().item())
        active_both = int(
            ((soft_mass_final > tau_mass_lo) & (counts_final >= min_size_active))
            .sum()
            .item()
        )

        return labels_final, {
            "splits": int(split_taken),
            "merges": int(merge_taken),
            "K_old": int(K),
            "K_new": int(K_final),

            "active_soft": int(active_soft),
            "active_hard": int(active_hard),
            "active_both": int(active_both),

            "soft_mass_min": float(soft_mass_final.min().item()),
            "soft_mass_med": float(soft_mass_final.median().item()),
            "soft_mass_max": float(soft_mass_final.max().item()),

            "hard_count_min": int(counts_final.min().item()),
            "hard_count_med": float(counts_final.float().median().item()),
            "hard_count_max": int(counts_final.max().item()),

            "tau_mass_active": float(tau_mass_active),
            "tau_mass_split": float(tau_mass_split),
            "conf_thresh": float(conf_thresh),
            "cluster_conf_min": float(cluster_conf.min().item()) if cluster_conf.numel() > 0 else 0.0,
            "cluster_conf_med": float(cluster_conf.median().item()) if cluster_conf.numel() > 0 else 0.0,
            "cluster_conf_max": float(cluster_conf.max().item()) if cluster_conf.numel() > 0 else 0.0,

            "radius_thresh": float(radius_thresh.item())
            if torch.isfinite(radius_thresh)
            else float("inf"),

            "maxK_allowed": int(maxK_allowed),
            "K_cap": int(K_cap),
            "optimizer_reset_required": bool(optimizer_reset_required),
        }


# ── 4) Clustering loss helper ─────────────────────────────────────────────
def kmeanet_loss_nogate(q):
    p = KmeaNetHeadNoGate.target_distribution(q).clamp_min(1e-12)
    q = q.clamp_min(1e-12)
    loss_clus = (p * (p.log() - q.log())).sum(dim=1).mean()
    return loss_clus


# ── 5) Small utilities for split–merge ────────────────────────────────────
@torch.no_grad()
def _two_means(pts: torch.Tensor, iters: int = 10):
    """
    Tiny 2-means used for splitting a single cluster.
    k-means++ style init: random first point, then farthest point.
    """
    N, D = pts.shape

    if N < 2:                                                   # Only continue if cluster contain at least 2 nodes
        m = pts.mean(dim=0)
        return m.clone(), (m + 1e-3 * torch.randn_like(m))

    i0 = torch.randint(0, N, (1,), device=pts.device).item()    # randomly selects one node embedding as the first centroid.
    c1 = pts[i0].clone()

    d2 = ((pts - c1) ** 2).sum(dim=1)                           # calculates the squared Euclidean distance from every node embedding to the first centroid
    i1 = int(torch.argmax(d2).item())                           # selects the point farthest from the first centroid as second centroid
    c2 = pts[i1].clone()

    for _ in range(max(1, iters)):                              # Iteratively refine the two centroids
        d1 = ((pts - c1) ** 2).sum(dim=1)
        d2 = ((pts - c2) ** 2).sum(dim=1)

        m1 = d1 <= d2
        m2 = ~m1

        if m1.any():
            c1 = pts[m1].mean(dim=0)

        if m2.any():
            c2 = pts[m2].mean(dim=0)

    return c1, c2

@torch.no_grad()
def _nearest_other_excluding(C: torch.Tensor, i: int, excluded: set):
    """
    Index of nearest centroid to i, excluding itself and indices already removed.
    """
    if C.shape[0] <= 1:                             # Check whether another centroid exists
        return None

    d = torch.cdist(C[i:i + 1], C).squeeze(0)       # calculates Euclidean distance between i and every centroid in C, excluding itself
    d[i] = float("inf")

    for e in excluded:                              # also exclude previously removed centroids.
        if 0 <= e < d.numel():
            d[e] = float("inf")

    j = int(torch.argmin(d).item())                 # Find the nearest valid centroid.

    if not torch.isfinite(d[j]):
        return None

    return j