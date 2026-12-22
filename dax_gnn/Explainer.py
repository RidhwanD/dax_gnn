import math
import time
from operator import index
from collections import defaultdict, deque
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import add_self_loops, degree


class VGAE_Clust_DAX_Explainer(nn.Module):
    """DAX-GNN extractor for the no-gate VGAE-KMN head.
    Structural toggles
    ------------------
    handle_bias : bool
        Include GCNConv bias as an explicit constant relevance source.
    depth : int, optional
        Maximum number of recursive non-self hidden-neighbour expansions
        along a backpropagation path. Defaults to 0 (no hidden-neighbour
        expansion). A depth of 1 reproduces the original Bias-Deep setting.
        Top-k=10 and max expanded states=50 remain unchanged.
    deep : bool, optional
        Backward-compatible alias: False maps to depth=0, True to the
        original DEEP_DEPTH (1 by default), when depth is not provided.

    Relevance modes
    ---------------
    raw
        Ordinary signed LRP baseline.
    universal_signed_log
        Apply sign(z)*log(1+a|z|) everywhere and divide by its signed sum.
        No conservative fallback.
    selective_signed_log
        Signed-log redistribution, with conservative fallback when
        A_log = min(P_log,N_log)/|P_log-N_log| exceeds ``tau`` or the signed-log
        denominator is near zero.
    dynamic_signed_log
        Two-pass selective signed log.  Pass 1 audits A_log with universal
        signed log.  Pass 2 uses a node-specific quantile threshold, either
        combined across Stage 1 / Stage 2 / collapse or separate per stage.

    """

    EPS = 1e-12
    EDGE_EPS = 1e-15

    # Bias-Deep settings.
    DEEP_DEPTH = 1  # Original depth for legacy deep=True calls.
    DEEP_TOPK = 10
    DEEP_MAX_STATES = 50

    # Bounded histogram used only by dynamic signed-log pass 1.
    _ALOG_BOUNDS = (
        0.25, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0,
        7.5, 10.0, 12.5, 15.0, 17.5, 20.0, 22.5, 25.0,
        27.5, 28.0, 30.0, 32.0, 35.0, 40.0, 45.0, 50.0, 60.0,
        75.0, 100.0, 150.0, 250.0, 500.0, 1000.0,
    )

    _VALID_MODES = {
        "raw",
        "universal_signed_log",
        "selective_signed_log",
        "dynamic_signed_log",
    }

    def __init__(
        self,
        model: nn.Module,
        relation_characterisations: Dict[str, Callable[[float], bool]],
        pred_class: int,
        *,
        handle_bias: bool = False,
        depth: Optional[int] = None,
        deep: Optional[bool] = None,
        relevance_mode: str = "raw",
        log_scale: float = 1.0,
        tau: float = 1.0,
        dynamic_quantile: float = 0.925,
        dynamic_tau_mode: str = "combined",
    ):
        super().__init__()

        relevance_mode = str(relevance_mode).strip().lower()
        if relevance_mode not in self._VALID_MODES:
            raise ValueError(
                f"relevance_mode must be one of {sorted(self._VALID_MODES)}, "
                f"got {relevance_mode!r}"
            )
        if float(log_scale) <= 0.0:
            raise ValueError("log_scale must be > 0")
        if float(tau) < 0.0:
            raise ValueError("tau must be >= 0")
        if not (0.0 < float(dynamic_quantile) <= 1.0):
            raise ValueError("dynamic_quantile must be in (0, 1]")

        dynamic_tau_mode = str(dynamic_tau_mode).strip().lower()
        if dynamic_tau_mode not in {"combined", "separate"}:
            raise ValueError("dynamic_tau_mode must be 'combined' or 'separate'")

        self.model = model
        self.rel_chars = relation_characterisations
        self.pred_class = int(pred_class)

        # Integer depth is the primary control; retain the old keyword for
        # existing evaluation notebooks and scripts.
        if depth is None:
            depth = self.DEEP_DEPTH if deep else 0
        if isinstance(depth, bool):
            raise ValueError("depth must be a non-negative integer")
        try:
            depth = index(depth)
        except TypeError:
            raise ValueError("depth must be a non-negative integer") from None
        if depth < 0:
            raise ValueError("depth must be a non-negative integer")
        if deep is not None and bool(deep) != (depth > 0):
            raise ValueError("deep and depth specify conflicting expansion settings")

        self.handle_bias = bool(handle_bias)
        self.depth = depth
        self.deep = self.depth > 0  # Preserve the legacy attribute and metadata.
        self.relevance_mode = relevance_mode
        self.log_scale = float(log_scale)
        self.tau = float(tau)
        self.dynamic_quantile = float(dynamic_quantile)
        self.dynamic_tau_mode = dynamic_tau_mode

        self.activations: Dict[str, Dict[str, torch.Tensor]] = {}
        self.handles: List[Any] = []
        self._gcn_cache: Dict[str, Any] = {}
        self._neighbor_bp_stats: Dict[str, int] = {}
        self._numeric_stats: Dict[str, Any] = {}
        self._collapse_stats: Dict[str, Any] = {}
        self._reset_neighbor_stats()
        self._reset_stats()

        # Dynamic signed-log internal state.
        self._audit_enabled = False
        self._audit_hist: Dict[str, Dict[str, Any]] = {}
        self._active_stage_tau: Optional[Dict[str, float]] = None

        # Encoder GCN layers only.
        self.conv_names: List[str] = []
        self.conv_modules: List[GCNConv] = []
        for name, module in self.model.encoder.named_children():
            if isinstance(module, GCNConv):
                self.conv_names.append(f"encoder.{name}")
                self.conv_modules.append(module)
        self.layer_name_to_idx = {
            name: idx for idx, name in enumerate(self.conv_names)
        }

    # ------------------------------------------------------------------
    # Extraction statistics
    # ------------------------------------------------------------------
    def _reset_neighbor_stats(self) -> None:
        """Reset neighbour-expansion counters and the per-pass state budget."""
        self._neighbor_bp_stats = {
            "lrp_calls": 0,
            "max_neighbor_depth_used": 0,
            "hidden_neighbor_candidates": 0,
            "truncated_by_topk": 0,
            "truncated_by_depth": 0,
            "truncated_by_state_budget": 0,
            "expanded_hidden_states": 0,
            "opaque_hidden_states": 0,
        }

    def _reset_stats(self) -> None:
        """Reset numerical and collapse diagnostics for one extraction pass."""
        self._numeric_stats = {}
        self._collapse_stats = {
            "splits": 0,
            "skipped": 0,
            "log_fallback": 0,
            "pair_updates": 0,
            "boundary_internal_nodes": 0,
        }

    # ------------------------------------------------------------------
    # Hooks and GCN cache
    # ------------------------------------------------------------------
    def register_hooks(self) -> None:
        def save_activation(layer_name: str):
            def hook(module, inputs, output):
                h_in = inputs[0].detach()
                w = module.lin.weight.detach().t()  # [in, out]
                z_out = F.linear(h_in, module.lin.weight, bias=None)

                if getattr(module, "bias", None) is None:
                    bias = torch.zeros(
                        w.size(1), dtype=z_out.dtype, device=z_out.device
                    )
                else:
                    bias = module.bias.detach().to(
                        device=z_out.device, dtype=z_out.dtype
                    )

                self.activations[layer_name] = {
                    "H_in": h_in,
                    "W_weight": w,
                    "Z_out": z_out.detach(),
                    "bias": bias,
                    "layer_output": output.detach(),
                }

            return hook

        self.activations.clear()
        for name, module in zip(self.conv_names, self.conv_modules):
            self.handles.append(
                module.register_forward_hook(save_activation(name))
            )

    def clear_hooks(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.activations.clear()
        self._gcn_cache.clear()

    def _prepare_gcn_cache(self, data: Any) -> None:
        '''precomputes the normalized aggregation weights A`_{vu} and organizes the incoming edges of every node.'''
        n = data.x.size(0)                                                  # Number of nodes in the graph.
        edge_index, _ = add_self_loops(data.edge_index, num_nodes=n)        # Add self-loops
        row, col = edge_index                                               # Separate source and target indices. Each edge is represented as row[e] -> col[e].

        deg = degree(row, num_nodes=n)                                      # Calculate node degrees
        deg_inv_sqrt = deg.pow(-0.5)                                        # Calculate D^(-1/2).
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0                         # Replace infinite values caused by zero degrees with zero.
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]                        # Compute the normalized weight of every edge

        perm = torch.argsort(col)                                           # Obtain a permutation that orders all edges according to their target node indices.
        source_by_target = row.index_select(0, perm)                        # Reorder source indices using the target-based permutation.
        target_sorted = col.index_select(0, perm)                           # Sorted target node indices.
        norm_by_target = norm.index_select(0, perm)                         # Reorder normalized edge weights using the same permutation.

        counts = torch.bincount(target_sorted, minlength=n)                 # Count the number of incoming edges for every target node.
        ptr = torch.zeros(n + 1, dtype=torch.long, device=counts.device)    # Allocate an array of length n+1 for neighborhood boundaries.
        ptr[1:] = torch.cumsum(counts, dim=0)                               # Compute cumulative incoming-edge counts.


        self._gcn_cache = {
            "source_by_target": source_by_target,                           # Source node indices, grouped by target node.
            "norm_by_target": norm_by_target,                               # Corresponding normalized GCN aggregation weights.
            "target_ptr": ptr.detach().cpu().tolist(),                      # Neighborhood start/end pointers for each target.
        }

    def __GCN_neighborhood(self, target_node: int):
        target_node = int(target_node)
        ptr = self._gcn_cache.get("target_ptr")                             # Retrieve the cached neighborhood pointer array.
        if ptr is None:
            raise RuntimeError("GCN cache has not been prepared")
        if target_node < 0 or target_node + 1 >= len(ptr):
            raise IndexError(f"target_node out of range: {target_node}")

        start, end = ptr[target_node], ptr[target_node + 1]                 # Find the contiguous range containing all incoming edges of the requested target node.
        return (
            self._gcn_cache["norm_by_target"][start:end],
            self._gcn_cache["source_by_target"][start:end],
        )

    
    # ------------------------------------------------------------------
    # Dynamic signed-log histogram
    # ------------------------------------------------------------------
    def _audit_reset(self) -> None:
        '''Create three separate histograms, one for each extraction stage.'''
        self._audit_hist = {
            stage: {
                "counts": [0] * (len(self._ALOG_BOUNDS) + 1),
                "nonfinite": 0,
                "mixed": 0,
                "max_finite": 0.0,
            }
            for stage in ("stage1", "stage2", "collapse")
        }

    def _audit_add(
        self,
        stage: str,
        alog: torch.Tensor,
        eligible: Optional[torch.Tensor] = None,
    ) -> None:
        '''Record observed cancellation values'''
        if not self._audit_enabled or alog is None or alog.numel() == 0:
            return

        values = alog.detach()                                      # obtain eligible A_log values
        if eligible is not None:
            values = values[eligible.to(device=values.device, dtype=torch.bool)]
        values = values.reshape(-1)
        if values.numel() == 0:
            return

        # Only mixed-sign splits have A_log > 0 (or +inf).
        values = values[values > 0]
        if values.numel() == 0:
            return

        hist = self._audit_hist[stage]
        hist["mixed"] += int(values.numel())

        finite_mask = torch.isfinite(values)
        finite = values[finite_mask]
        hist["nonfinite"] += int((~finite_mask).sum().item())

        if finite.numel() == 0:
            return

        hist["max_finite"] = max(                                   # keep track of the largest finite A_log value observed so far.
            float(hist["max_finite"]), float(finite.max().item())
        )
        bounds = torch.tensor(
            self._ALOG_BOUNDS, dtype=finite.dtype, device=finite.device
        )
        ids = torch.bucketize(finite, bounds, right=False)          # Assign values to histogram bins.
        counts = torch.bincount(                                    # Count the observations in each bin.
            ids, minlength=len(self._ALOG_BOUNDS) + 1
        ).detach().cpu().tolist()
        for i, count in enumerate(counts):                          # Add the new observations to the existing histogram
            hist["counts"][i] += int(count)

    @classmethod
    def _hist_quantile(cls, hist: Dict[str, Any], q: float) -> float:
        '''This function estimates a requested quantile q of the collected A_log values.'''
        total = sum(hist["counts"]) + int(hist["nonfinite"])    # Count all observations
        if total <= 0:
            return float("nan")

        target = max(1, int(math.ceil(float(q) * total)))       # Determine the target position
        cumulative = 0
        for idx, count in enumerate(hist["counts"]):            # Locate the quantile bin
            cumulative += int(count)
            if cumulative >= target:
                if idx < len(cls._ALOG_BOUNDS):                 # If the quantile falls into a bounded bin, the function returns that bin's upper boundary.
                    return float(cls._ALOG_BOUNDS[idx])         
                return float(hist["max_finite"])                # If it falls into the final unbounded finite bin, it returns the largest finite value observed.
        return float("inf")                                     # If the requested position lies beyond all finite observations, it returns infinity.

    @staticmethod
    def _pool_hists(hists: List[Dict[str, Any]]) -> Dict[str, Any]:
        '''This combines histograms from multiple stages into one.'''
        pooled = {
            "counts": [0] * len(hists[0]["counts"]),
            "nonfinite": 0,
            "mixed": 0,
            "max_finite": 0.0,
        }
        for hist in hists:
            pooled["counts"] = [
                a + b for a, b in zip(pooled["counts"], hist["counts"])
            ]
            pooled["nonfinite"] += int(hist["nonfinite"])
            pooled["mixed"] += int(hist["mixed"])
            pooled["max_finite"] = max(
                float(pooled["max_finite"]), float(hist["max_finite"])
            )
        return pooled

    def _choose_dynamic_taus(self) -> Dict[str, Any]:
        q = self.dynamic_quantile
        stage_raw = {                                                           # Calculate one quantile per stage
            stage: self._hist_quantile(self._audit_hist[stage], q)
            for stage in ("stage1", "stage2", "collapse")
        }
        pooled_hist = self._pool_hists(list(self._audit_hist.values()))         # Calculate quantile from all stages combined.
        pooled_tau = self._hist_quantile(pooled_hist, q)

        # If the pooled threshold is invalid, it falls back to the maximum valid stage threshold or the configured self.tau.
        finite_candidates = [
            v for v in stage_raw.values() if math.isfinite(v) and v >= 0.0
        ]
        if not math.isfinite(pooled_tau):
            pooled_tau = (
                max(finite_candidates)
                if finite_candidates
                else float(self.tau)
            )

        for stage, value in list(stage_raw.items()):
            if not math.isfinite(value) or value < 0.0:
                fallback = float(self._audit_hist[stage]["max_finite"])
                stage_raw[stage] = (
                    fallback
                    if math.isfinite(fallback) and fallback >= 0.0
                    else pooled_tau
                )

        if self.dynamic_tau_mode == "combined":                                     # With combined, all three stages share one threshold.
            applied = {stage: float(pooled_tau) for stage in stage_raw}
        else:                                                                       # With separate, each stage uses its own estimate.
            applied = {stage: float(value) for stage, value in stage_raw.items()}

        return {
            "quantile": float(q),
            "mode": self.dynamic_tau_mode,
            "pooled_tau": float(pooled_tau),
            "stage_tau": {k: float(v) for k, v in stage_raw.items()},
            "applied": applied,
            "pooled_mixed": int(pooled_hist["mixed"]),
        }

    def _tau_for_stage(self, stage: str) -> float:
        '''Simple lookup to retrieve the threshold for the requested stage'''
        if self._active_stage_tau is not None:
            return float(self._active_stage_tau[stage])
        return float(self.tau)

    # ------------------------------------------------------------------
    # Relevance redistribution
    # ------------------------------------------------------------------
    @staticmethod
    def _stabilize(denom: torch.Tensor, eps: float) -> torch.Tensor:                        # Standard sign-aware epsilon stabilization used in LRP.
        sign = torch.where(denom >= 0, torch.ones_like(denom), -torch.ones_like(denom))
        return denom + float(eps) * sign

    def _conservative_coefficients(
        self,
        contributions: torch.Tensor,
        reduce_dim: int,
        *,
        share_values: Optional[torch.Tensor] = None,
        dominant_sum: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Cancellation-safe conservative coefficients; valid vectors sum to one.

        For mixed-sign splits, the opposing-channel fraction

            rho = min(P, N) / (P + N)

        sets the dominant-channel weight to 1 + rho and the opposing-channel
        subtraction weight to rho.  This is internal to the extractor and is
        not a configurable parameter.
        """
        values = contributions if share_values is None else share_values
        positive = torch.clamp(values, min=0)
        negative = torch.clamp(-values, min=0)

        p = positive.sum(dim=reduce_dim)
        n = negative.sum(dim=reduce_dim)
        total = p + n
        valid = total > 0

        safe_p = torch.where(p > 0, p, torch.ones_like(p))
        safe_n = torch.where(n > 0, n, torch.ones_like(n))
        pos_share = positive / safe_p.unsqueeze(reduce_dim)
        neg_share = negative / safe_n.unsqueeze(reduce_dim)

        safe_total = torch.where(total > 0, total, torch.ones_like(total))
        opposition_ratio = torch.minimum(p, n) / safe_total                 # Calculate redistribution coefficients
        dominant_weight = 1.0 + opposition_ratio
        opposing_weight = opposition_ratio

        if dominant_sum is None:
            dominant_sum = values.sum(dim=reduce_dim)
        raw_sum = contributions.sum(dim=reduce_dim)
        dominant_positive = (                                               # Chooses positive dominance when the signed sum is positive, or when it is zero and the raw sum is nonnegative.
            (dominant_sum > 0)
            | ((dominant_sum == 0) & (raw_sum >= 0))
        ).unsqueeze(reduce_dim)

        dominant_e = dominant_weight.unsqueeze(reduce_dim)
        opposing_e = opposing_weight.unsqueeze(reduce_dim)
        pos_dom = dominant_e * pos_share - opposing_e * neg_share           # If the positive channel is dominant, the redistribution coefficients are
        neg_dom = dominant_e * neg_share - opposing_e * pos_share           # Similarly, if the negative channel is dominant, the redistribution coefficients are
        coeff = torch.where(dominant_positive, pos_dom, neg_dom)
        coeff = torch.where(
            valid.unsqueeze(reduce_dim), coeff, torch.zeros_like(coeff)
        )
        return coeff, valid

    @staticmethod
    def _cancellation_amplification(
        transformed: torch.Tensor,
        reduce_dim: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        '''This function measures how strongly positive and negative contributions cancel each other.'''
        positive = torch.clamp(transformed, min=0)
        negative = torch.clamp(-transformed, min=0)
        p = positive.sum(dim=reduce_dim)
        n = negative.sum(dim=reduce_dim)
        signed = p - n
        abs_signed = torch.abs(signed)
        opposing = torch.minimum(p, n)
        mixed = (p > 0) & (n > 0)

        alog = torch.zeros_like(abs_signed)
        finite = mixed & (abs_signed > 0)
        alog = torch.where(                             # If finite, calculate amplification safely
            finite,
            opposing / torch.where(
                abs_signed > 0, abs_signed, torch.ones_like(abs_signed)
            ),
            alog,                                       # Otherwise, retain the existing zero.
        )
        alog = torch.where(                             # If both positive and negative contributions are present, but their sums are exactly equal.
            mixed & (abs_signed == 0),
            torch.full_like(alog, float("inf")),        # A_log is infinite
            alog,
        )
        return alog, signed, abs_signed, mixed, opposing

    def _log_coefficients(
        self,
        contributions: torch.Tensor,
        reduce_dim: int,
        *,
        stage: str,
        mode: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (coefficients, valid, fallback_mask) for a signed-log split."""
        transformed = torch.sign(contributions) * torch.log1p(                  # c_r' = sign(c_r) * ln(1+|c_r|)
            self.log_scale * torch.abs(contributions)
        )
        alog, signed, abs_signed, mixed, _ = self._cancellation_amplification(  # calculate cancellation severity
            transformed, reduce_dim
        )

        total_mass = torch.abs(transformed).sum(dim=reduce_dim)
        nonempty = total_mass > 0

        if mode == "universal_signed_log":                                      # relevance is redistributed using the ordinary signed-log rule
            valid = nonempty & (abs_signed >= self.EPS)
            safe = torch.where(valid, signed, torch.ones_like(signed))
            coeff = transformed / safe.unsqueeze(reduce_dim)                    # c_r' / sigma_q c_q'
            coeff = torch.where(                                                # Zero the invalid redistributions
                valid.unsqueeze(reduce_dim), coeff, torch.zeros_like(coeff)
            )
            fallback = torch.zeros_like(valid)                                  # No fallback
            return coeff, valid, fallback

        if mode != "selective_signed_log":
            raise ValueError(f"Unexpected log mode: {mode}")

        tau = self._tau_for_stage(stage)
        fallback = nonempty & (                             # Fallback if at least one transformed contribution is nonzero AND
            (abs_signed < self.EPS)                         # EITHER the transformed signed sum is numerically too close to zero OR
            | (mixed & (alog > float(tau)))                 # Both positive and negative contributions exist AND cancellation amplification exceeds the permitted threshold
        )

        safe = torch.where(
            abs_signed > 0, signed, torch.ones_like(signed)
        )
        ordinary = transformed / safe.unsqueeze(reduce_dim) # For non-fallback, use same one as universal_signed_log.
        conservative, conservative_valid = self._conservative_coefficients( # Otherwise, use conservative alpha-beta-LRP redistribution.
            contributions,
            reduce_dim,
            share_values=transformed,
            dominant_sum=signed,
        )

        valid = nonempty & torch.where(
            fallback, conservative_valid, abs_signed >= self.EPS
        )
        coeff = torch.where(                                                # if fallback use conservative, else use ordinary.
            fallback.unsqueeze(reduce_dim), conservative, ordinary
        )
        coeff = torch.where(                                                # ensure invalid redistributions receive zero coefficients.
            valid.unsqueeze(reduce_dim), coeff, torch.zeros_like(coeff)
        )
        return coeff, valid, fallback

    def _raw_coefficients(
        self,
        contributions: torch.Tensor,
        reduce_dim: int,
        *,
        stabilize: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Ordinary signed / epsilon-LRP coefficients."""
        signed = contributions.sum(dim=reduce_dim)
        abs_signed = torch.abs(signed)
        valid = abs_signed >= self.EPS

        if stabilize:
            denom = (
                self._stabilize(signed, self.EPS)
                if self.handle_bias
                else signed + self.EPS
            )
        else:
            # Collapse uses the exact signed flow denominator.
            denom = signed

        safe = torch.where(valid, denom, torch.ones_like(denom))
        coeff = contributions / safe.unsqueeze(reduce_dim)
        coeff = torch.where(
            valid.unsqueeze(reduce_dim), coeff, torch.zeros_like(coeff)
        )
        return coeff, valid, torch.zeros_like(valid)

    def _redistribution_coefficients(
        self,
        contributions: torch.Tensor,
        reduce_dim: int,
        *,
        stage: str,
        mode: str,
        eligible: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single dispatcher used by Stage 1, Stage 2, and collapse."""
        if mode == "raw":
            coeff, valid, fallback = self._raw_coefficients(
                contributions,
                reduce_dim,
                stabilize=(stage != "collapse"),
            )
        else:
            transformed = torch.sign(contributions) * torch.log1p(
                self.log_scale * torch.abs(contributions)
            )
            alog, _, _, _, _ = self._cancellation_amplification(
                transformed, reduce_dim
            )
            self._audit_add(stage, alog, eligible)

            coeff, valid, fallback = self._log_coefficients(
                contributions,
                reduce_dim,
                stage=stage,
                mode=mode,
            )

        if eligible is not None:                                                # eligible identifies which redistribution groups are actually allowed to contribute.
            eligible = eligible.to(device=valid.device, dtype=torch.bool)
            valid = valid & eligible
            fallback = fallback & eligible
        return coeff, valid, fallback

    # ------------------------------------------------------------------
    # Head decomposition
    # ------------------------------------------------------------------
    @staticmethod
    def _encoder_state_name(
        layer_name: str,
        node_idx: int,
        dim: int,
        root_target_node: int,
    ) -> str:
        if "conv_mu" in layer_name and int(node_idx) == int(root_target_node):
            return f"{layer_name}_{int(dim)}"
        return f"{layer_name}_n{int(node_idx)}_{int(dim)}"

    def _compute_pre_softmax_similarity(
        self, z_node: torch.Tensor, centroid_k: int
    ):
        # Compute the unnormalized distance-based similarity
        head = self.model.head
        centroids = head.centroids.detach()
        sigma2 = head.sigma2
        diff = z_node - centroids[centroid_k]
        dist_sq = (diff * diff).sum().item()
        y_k = math.exp(-dist_sq / max(sigma2, self.EPS))
        return y_k, diff.detach().clone(), dist_sq, sigma2

    def _decompose_head_similarity(
        self,
        z_node: torch.Tensor,
        centroid_k: int,
        r_total: float,
    ):
        y_k, diff, dist_sq, sigma2 = self._compute_pre_softmax_similarity(      # Retrieve the similarity and distance components
            z_node, centroid_k
        )
        graph: Dict[Tuple[str, str], float] = {}
        dist_node = f"dist_{centroid_k}"
        centroid_node = f"centroid_{centroid_k}"

        if abs(float(r_total)) > self.EDGE_EPS:                     # R_dist = R_root = h_{v,k}
            graph[(dist_node, centroid_node)] = float(r_total)

        d2 = diff ** 2                                              # (\tilde z_{v,d}-c_{k,d})^2
        d2_sum = max(d2.sum().item(), self.EPS)                     # \sum_{d'=1}^{D}(\tilde z_{v,d'}-c_{k,d'})^2
        for dim in range(d2.shape[0]):
            r_dim = float(r_total) * float(d2[dim].item() / d2_sum) # calculate R_{z_d}
            if abs(r_dim) >= self.EDGE_EPS:
                graph[(f"encoder.conv_mu_{dim}", dist_node)] = r_dim

        head_scores = {
            "h_k": float(r_total),
            "y_k": float(y_k),
            "g2_k": 1.0,
            "dist_sq": float(dist_sq),
            "sigma2": float(sigma2),
            "log_g2": 0.0,
            "dist_term": float(dist_sq / max(sigma2, self.EPS)),
            "R_gate": 0.0,
            "R_dist": float(r_total),
            "gate_ratio": 0.0,
            "dist_ratio": 1.0,
        }
        return graph, head_scores

    # ------------------------------------------------------------------
    # Encoder LRP
    # ------------------------------------------------------------------
    def _lrp_propagate_dimensions(
        self,
        data: Any,
        target_node: int,
        layer_name: str,
        output_dims: torch.Tensor,
        r_out_vec: torch.Tensor,
        inf_graph: Dict[Tuple[str, str], float],
        *,
        mode: str,
        root_target_node: Optional[int] = None,
        neighbor_depth_used: int = 0,
    ) -> float:
        if layer_name not in self.activations or output_dims.numel() == 0:      # Returns immediately if the requested layer has no saved activations or there are no dimensions to process.
            return 0.0

        if root_target_node is None:                                    # root_target_node is for identifying the node to explain. target_node can be neighbors
            root_target_node = int(target_node)
        target_node = int(target_node)
        root_target_node = int(root_target_node)
        neighbor_depth_used = int(neighbor_depth_used)

        self._neighbor_bp_stats["lrp_calls"] += 1
        self._neighbor_bp_stats["max_neighbor_depth_used"] = max(
            self._neighbor_bp_stats["max_neighbor_depth_used"],
            neighbor_depth_used,
        )

        act = self.activations[layer_name]                              # Retrieve saved GCN activations
        z_out = act["Z_out"]
        h_in = act["H_in"]
        w_weight = act["W_weight"]
        bias_all = act["bias"]

        device = z_out.device
        output_dims = output_dims.to(device=device, dtype=torch.long)
        r_out_vec = r_out_vec.to(device=device, dtype=z_out.dtype)

        ahat, neighbors = self.__GCN_neighborhood(target_node)          # Retrieve the target node's neighbourhood
        neighbors = neighbors.to(device)                                #   contains node indices for the target node's GCN neighbourhood
        ahat = ahat.to(device=device, dtype=z_out.dtype)                #   contains the corresponding normalized adjacency coefficients.
        if neighbors.numel() == 0:
            return 0.0

        layer_idx = self.layer_name_to_idx.get(layer_name, -1)          # position of the current layer to check if reaching input layer.

        # ------------------------------
        # Stage 1: neighbour aggregation
        # ------------------------------
        z_neighbors = z_out.index_select(0, neighbors)[:, output_dims]  # Selects only the requested output dimensions.
        weighted = z_neighbors * ahat.unsqueeze(1)  # [deg, D]          # weighted[u,j] = \hat A_{vu} * z_{u,j}

        if self.handle_bias:
            bias_vec = bias_all.index_select(0, output_dims)            # if self.handle_bias is enabled, the relevant bias values are extracted
            stage1_contribs = torch.cat(
                [weighted, bias_vec.unsqueeze(0)], dim=0                # concat bias and weighted as relevance contributions to be processed in stage 1.
            )
        else:
            bias_vec = torch.zeros(weighted.size(1), device=device, dtype=weighted.dtype)
            stage1_contribs = weighted                                  # otherwise relevance contributions is only from weighted

        stage1_for_rule = (
            torch.where(
                torch.abs(stage1_contribs) >= self.EPS,
                stage1_contribs,
                torch.zeros_like(stage1_contribs),
            )
            if mode in {"universal_signed_log", "selective_signed_log"}
            else stage1_contribs
        )
        coeff1, valid1, fallback1 = self._redistribution_coefficients(  # Calculate redistribution coefficients based on mode.
            stage1_for_rule,
            reduce_dim=0,
            stage="stage1",
            mode=mode,
        )

        if not torch.any(valid1):                                       # If no output dimension is valid, the function returns.
            return 0.0

        output_dims = output_dims[valid1]                               # Otherwise, remove invalid output dimensions from every tensors.
        r_out_vec = r_out_vec[valid1]
        z_neighbors = z_neighbors[:, valid1]
        weighted = weighted[:, valid1]
        coeff1 = coeff1[:, valid1]

        child1 = coeff1 * r_out_vec.unsqueeze(0)                        # R_{u -> v,j} = \rho_{u,j} * R_{v,j}
        r_message = child1[: weighted.size(0)]                          # split into relevance for neighbour messages
        r_bias_vec = (                                                  #   and relevance for the bias. 
            child1[-1] if self.handle_bias else torch.zeros_like(r_out_vec)
        )

        # ------------------------------
        # Stage 2: linear redistribution
        # ------------------------------
        h_neighbors = h_in.index_select(0, neighbors)       # [deg, Fin]    Extracts the input representations of the neighbours.
        w_sub = w_weight[:, output_dims]                    # [Fin, D]      Extracts the weight columns corresponding to the selected output dimensions.
        feature_contribs = h_neighbors.unsqueeze(2) * w_sub.unsqueeze(0)    # [deg, Fin, D]     calculates the individual feature contributions c_{u,i,j} = h_{u,i} * W_{ij}
        feature_for_rule = (
            torch.where(
                torch.abs(feature_contribs) >= self.EDGE_EPS,
                feature_contribs,
                torch.zeros_like(feature_contribs),
            )
            if mode in {"universal_signed_log", "selective_signed_log"}
            else feature_contribs
        )
        valid_msg = torch.abs(weighted) >= self.EPS         # [deg, D]      A message is eligible if its original weighted contribution has sufficient magnitude

        coeff2, valid2, fallback2 = self._redistribution_coefficients(      # calculate coefficients across input features depending on mode
            feature_for_rule,
            reduce_dim=1,
            stage="stage2",
            mode=mode,
            eligible=valid_msg,
        )

        r_features = coeff2 * r_message.unsqueeze(1)                        # R_{u,i\rightarrow v,j} = \rho_{u,i,j}^{(2)} * R_{u\rightarrow v,j}
        r_features = torch.where(                                           # remove invalid
            valid2.unsqueeze(1), r_features, torch.zeros_like(r_features)
        )
        r_features = torch.where(
            torch.abs(r_features) >= self.EDGE_EPS,
            r_features,
            torch.zeros_like(r_features),
        )

        total_propagated = float(                                           # combine feature relevance and bias relevance
            r_features.sum().item() + r_bias_vec.sum().item()
        )

        # Handling Bias as terminal constant contribution.
        neighbors_cpu = neighbors.detach().cpu()
        output_dims_cpu = output_dims.detach().cpu()
        current_state_names = [
            self._encoder_state_name(
                layer_name,
                target_node,
                int(dim.item()),
                root_target_node,
            )
            for dim in output_dims_cpu
        ]

        if self.handle_bias:                                                # If bias handling is enabled
            for local_d, out_dim in enumerate(output_dims_cpu): 
                r_bias = float(r_bias_vec[local_d].item())                  # retrieve valid bias relevance
                if abs(r_bias) < self.EDGE_EPS:
                    continue
                dim = int(out_dim.item())
                if target_node == root_target_node:
                    src = f"bias_{layer_name}_{dim}"
                else:
                    src = f"bias_{layer_name}_n{target_node}_{dim}"
                tgt = current_state_names[local_d]
                inf_graph[(src, tgt)] = inf_graph.get((src, tgt), 0.0) + r_bias     # add into influence graph

        # Deep expansion ranking uses Stage-1 message relevance.
        prev_relevance_all = r_features.sum(dim=2)  # [deg, Fin]              Combine relevance across output dimensions
        has_recursive = torch.any(                                          # check which neighbours have at least one input dimension with non-negligible net relevance.
            torch.abs(prev_relevance_all) >= self.EDGE_EPS, dim=1
        )
        selected_for_expansion = set()

        if layer_idx > 0:
            scores = torch.sum(torch.abs(r_message), dim=1)                 # \Gamma_{u|v} = \sum_j |R_{u->v,j}|
            candidates = [                                                  # list of eligible neighbour positions
                i
                for i, node in enumerate(neighbors_cpu)
                if int(node.item()) != target_node                          # cannot be the current target node
                and bool(has_recursive[i].item())                           # have at least one input dimension with non-negligible net relevance.
            ]
            self._neighbor_bp_stats["hidden_neighbor_candidates"] += len(candidates)

            depth_allowed = neighbor_depth_used < self.depth     # Limit recursive non-self expansions.
            if depth_allowed and candidates:
                ranked = sorted(                                                    # sorts the eligible neighbour positions according to their Stage-1 relevance scores.
                    candidates,
                    key=lambda i: float(scores[i].item()),
                    reverse=True,
                )
                ranked = ranked[: self.DEEP_TOPK]                                   # take only the top-k neighbours
                selected_for_expansion = set(ranked)
                self._neighbor_bp_stats["truncated_by_topk"] += (
                    len(candidates) - len(ranked)
                )
            elif candidates:
                self._neighbor_bp_stats["truncated_by_depth"] += len(candidates)

        recurse_jobs = []                                       # list the recursive calls that need to be executed later.

        for local_idx, neighbor in enumerate(neighbors_cpu):
            neighbor_idx = int(neighbor.item())
            rel_mat = r_features[local_idx]  # [Fin, D]     individual feature-to-output relevance values
            if not bool(torch.any(rel_mat).item()):
                continue

            nz = torch.nonzero(rel_mat, as_tuple=False)
            is_self = neighbor_idx == target_node

            if layer_idx <= 0:                                                              # Base case: reached the original input features
                for input_dim_t, local_d_t in nz.detach().cpu():
                    input_dim = int(input_dim_t.item())
                    local_d = int(local_d_t.item())
                    r_feature = float(rel_mat[input_dim, local_d].item())                   # retrieves every nonzero feature-to-output relevance value
                    src = (
                        f"input_feat_{input_dim}"
                        if neighbor_idx == root_target_node
                        else f"input_feat_n{neighbor_idx}_{input_dim}"
                    )
                    tgt = current_state_names[local_d]
                    inf_graph[(src, tgt)] = inf_graph.get((src, tgt), 0.0) + r_feature      # record into the influence graph
                continue

            prev_layer = self.conv_names[layer_idx - 1]                         # obtain previous layer and non-negligible relevances
            prev_relevance = prev_relevance_all[local_idx]
            prev_mask = torch.abs(prev_relevance) >= self.EDGE_EPS
            can_recurse = bool(has_recursive[local_idx].item())                 # decide whether to recurse

            expand_hidden = (                                                   # to expand, neighbour must be a non-self neighbour, be selected by the previous top-k process, and have eligible relevance
                (not is_self)
                and local_idx in selected_for_expansion
                and can_recurse
            )
            if expand_hidden and (                                              # enforce an overall budget on the number of non-self hidden states expanded.
                self._neighbor_bp_stats["expanded_hidden_states"]
                >= self.DEEP_MAX_STATES
            ):
                expand_hidden = False
                self._neighbor_bp_stats["truncated_by_state_budget"] += 1

            do_recurse = can_recurse and (is_self or expand_hidden)             # we continue recursing into deeper layer if can_recurse is true, and either it is a target node or a hidden neighbor that is eligible to recurse.

            if do_recurse:                                                      # If recursion is allowed: create hidden-state edges
                for input_dim_t, local_d_t in nz.detach().cpu():
                    input_dim = int(input_dim_t.item())
                    local_d = int(local_d_t.item())
                    r_feature = float(rel_mat[input_dim, local_d].item())
                    src = self._encoder_state_name(                             # source argument is a hidden state in the previous encoder layer.
                        prev_layer,
                        neighbor_idx,
                        input_dim,
                        root_target_node,
                    )
                    tgt = current_state_names[local_d]                          # target argument is the current encoder state.
                    inf_graph[(src, tgt)] = inf_graph.get((src, tgt), 0.0) + r_feature  # adds the influence edge to the graph as intermediate argument.

                prev_dims = torch.nonzero(prev_mask, as_tuple=False).flatten()  # identify the eligible previous-layer dimensions
                prev_r = prev_relevance[prev_dims]
                next_depth = neighbor_depth_used
                if not is_self:                                                 # For non-self recursion, the depth increases by one and the expanded-state counter is incremented.
                    next_depth += 1
                    self._neighbor_bp_stats["expanded_hidden_states"] += 1

                recurse_jobs.append(                                            # stores a future recursive call to propagate relevance backward.
                    (neighbor_idx, prev_layer, prev_dims, prev_r, next_depth)   # Node that becomes the target of the next call; Previous encoder layer; Input dimensions selected for propagation; Aggregated relevance for those dimensions; Updated non-self expansion depth
                )
            else:                                                               # If recursion is not allowed: create opaque arguments
                for input_dim_t, local_d_t in nz.detach().cpu():
                    input_dim = int(input_dim_t.item())
                    local_d = int(local_d_t.item())
                    r_feature = float(rel_mat[input_dim, local_d].item())
                    src = f"nbr{neighbor_idx}_{input_dim}_to{target_node}"
                    tgt = current_state_names[local_d]
                    inf_graph[(src, tgt)] = inf_graph.get((src, tgt), 0.0) + r_feature
                if not is_self:
                    self._neighbor_bp_stats["opaque_hidden_states"] += 1

        for next_node, prev_layer, prev_dims, prev_r, next_depth in recurse_jobs:   # Execute the accumulated recursive calls
            self._lrp_propagate_dimensions(
                data,
                next_node,
                prev_layer,
                prev_dims,
                prev_r,
                inf_graph,
                mode=mode,
                root_target_node=root_target_node,
                neighbor_depth_used=next_depth,
            )

        return total_propagated

    def propagate_through_encoder(
        self,
        data: Any,
        target_node: int,
        conv_mu_dims_relevances: List[Tuple[int, float]],
        *,
        mode: str,
    ) -> Dict[Tuple[str, str], float]:
        graph: Dict[Tuple[str, str], float] = {}                        # Empty dictionary to store influence graph edges.
        mu_layer = next(                                                # Specific to vgae-clust, find the conv_mu layer 
            (name for name in self.conv_names if "conv_mu" in name),
            self.conv_names[-1] if self.conv_names else None,
        )   
        if mu_layer is None:                                            # If there are none, return the empty graph.
            return graph

        dims, rels = [], []
        for dim, relevance in conv_mu_dims_relevances:                  # Filters out dimensions whose absolute relevance is smaller than EDGE_EPS.
            if abs(float(relevance)) >= self.EDGE_EPS:                  #   Aims to remove negligible relevances.
                dims.append(int(dim))
                rels.append(float(relevance))
        if not dims:                                                    # If no relevance left, return the empty graph.
            return graph

        any_act = next(iter(self.activations.values()))                 
        output_dims = torch.tensor(                                     # Converts lists into tensors.
            dims, dtype=torch.long, device=any_act["Z_out"].device
        )
        r_out = torch.tensor(
            rels, dtype=any_act["Z_out"].dtype, device=any_act["Z_out"].device
        )
        self._lrp_propagate_dimensions(                                 # Starts recursion into vgae encoder.
            data,
            target_node,
            mu_layer,
            output_dims,
            r_out,
            graph,
            mode=mode,
            root_target_node=target_node,
            neighbor_depth_used=0,
        )
        return graph

    # ------------------------------------------------------------------
    # Optimized layer collapse
    # ------------------------------------------------------------------
    @staticmethod
    def _is_internal_conv_state(node: Any) -> bool:
        return (                                        # check whether the current influence graph node is from convolution layer or not
            isinstance(node, str)
            and node.startswith("encoder.conv")
            and "conv_mu" not in node
        )

    def _collapse_conv_layers_to_mu(
        self,
        inf_graph: Dict[Tuple[str, str], float],
        *,
        mode: str,
    ) -> Dict[Tuple[str, str], float]:
        eps = self.EDGE_EPS
        internal_nodes = {                              # collect all internal nodes from the current influence graph
            node
            for edge in inf_graph
            for node in edge
            if self._is_internal_conv_state(node)
        }
        if not internal_nodes:                          # if nothing to collapse, return
            return dict(inf_graph)

        incoming: Dict[str, List[Tuple[str, float]]] = defaultdict(list)    # Stores incoming edges for each internal node
        downstream: Dict[str, Dict[str, float]] = defaultdict(dict)         # Stores accumulated relevance from an internal node toward downstream targets
        collapsed: Dict[Tuple[str, str], float] = {}                        # Stores the final collapsed graph
        successors: Dict[str, set] = defaultdict(set)                       # Stores internal-node dependencies for topological sorting
        indegree = {node: 0 for node in internal_nodes}                     # Counts incoming internal dependencies

        for (src, tgt), relevance in inf_graph.items():                     # for each influence graph entry
            relevance = float(relevance)
            if abs(relevance) < eps:
                continue
            src_internal = self._is_internal_conv_state(src)                # check if src and/or tgt is internal
            tgt_internal = self._is_internal_conv_state(tgt)

            if tgt_internal:                                                # if the target is internal, record the src and relevance into its incoming list.
                incoming[tgt].append((src, relevance))
                if src_internal and tgt not in successors[src]:             # record that tgt is the successor of src, if not yet recorded. add 1 in-degree of tgt
                    successors[src].add(tgt)                                
                    indegree[tgt] += 1

            if src_internal and not tgt_internal:                           # if source is internal but target is not, then add the relevance into the downstream list of tgt by src.
                downstream[src][tgt] = downstream[src].get(tgt, 0.0) + relevance
            elif not src_internal and not tgt_internal:                     # if both are not internal, no need to collapse them, and add directly into the resulting collapsed influence graph.
                collapsed[(src, tgt)] = collapsed.get((src, tgt), 0.0) + relevance

        # Determine the processing order using topological sorting.
        queue = deque(node for node, d in indegree.items() if d == 0)       # initially contains internal nodes with no incoming dependencies from other internal nodes.
        topo = []
        while queue:
            node = queue.popleft()
            topo.append(node)                           # adds the node to the topological ordering.
            for nxt in successors.get(node, ()):        # visits the node's internal successors
                indegree[nxt] -= 1                      #   removes one incoming dependency, because the current node has been processed.
                if indegree[nxt] == 0:                  #   if has no remaining unprocessed predecessors, add to queue.
                    queue.append(nxt)

        if len(topo) != len(internal_nodes):            # the influence graph cannot contain cycle, this is by definition of dax-gnn
            raise RuntimeError("Internal convolution relevance graph contains a cycle")

        for node in reversed(topo):                     # process in reversed order
            out_map = downstream.pop(node, {})          # retrieve nodes downstream relevance and incoming edges
            in_edges = incoming.get(node, [])

            if not in_edges or not out_map:             # if any of those are empty, nothing to collapse for this node.
                collapsible = False
                parent_ratios = None
            else:
                values = torch.tensor(                  # extracts the relevance value from every incoming edge.
                    [r for _, r in in_edges], dtype=torch.float64
                )
                values = torch.where(                   # safeguard against tiny relevance values.
                    torch.abs(values) >= eps,
                    values,
                    torch.zeros_like(values),
                )
                coeff, valid, fallback = self._redistribution_coefficients(     # Call the redistribution method according to mode
                    values,
                    reduce_dim=0,
                    stage="collapse",
                    mode=mode,
                )
                collapsible = bool(valid.item())                                # collapsible if the redistribution is valid
                parent_ratios = coeff.tolist() if collapsible else None         # coeff become parent ratios

                self._collapse_stats["splits"] += 1
                if not collapsible:
                    self._collapse_stats["skipped"] += 1
                if mode == "selective_signed_log" and bool(fallback.item()):
                    self._collapse_stats["log_fallback"] += 1

            if collapsible:                                                                         # if collapsible, perform collapse
                for (src, _), ratio in zip(in_edges, parent_ratios):
                    if self._is_internal_conv_state(src):                                           # if the parent is another internal node
                        src_map = downstream[src]                                                   #   retrieves the downstream dictionary of src
                        for tgt, r_out in out_map.items():                                          #   loops through every downstream target and calculates the new relevance.
                            r_new = float(r_out) * float(ratio)
                            if abs(r_new) >= eps:                                                   #   If the calculated relevance is large enough, add it to the parent's downstream map.
                                src_map[tgt] = src_map.get(tgt, 0.0) + r_new
                                self._collapse_stats["pair_updates"] += 1
                    else:                                                                           # if the parent is external
                        for tgt, r_out in out_map.items():                                          #   the new relevance is calculated in exactly the same way
                            r_new = float(r_out) * float(ratio)
                            if abs(r_new) >= eps:
                                collapsed[(src, tgt)] = collapsed.get((src, tgt), 0.0) + r_new      #   but, the result is now inserted into the final graph:
                                self._collapse_stats["pair_updates"] += 1
            else:                                                                                   # if an internal node cannot be collapsed
                self._collapse_stats["boundary_internal_nodes"] += 1
                for tgt, r_out in out_map.items():                                                  # preserve its outgoing edges
                    if abs(r_out) >= eps:
                        collapsed[(node, tgt)] = collapsed.get((node, tgt), 0.0) + float(r_out)
                for src, r_in in in_edges:                                                          # preserve incoming connections
                    if abs(r_in) < eps:
                        continue
                    if self._is_internal_conv_state(src):                                           # If an incoming parent is still internal
                        downstream[src][node] = downstream[src].get(node, 0.0) + float(r_in)        #    its connection to the uncollapsible node is added to that parent's downstream map.
                    else:
                        collapsed[(src, node)] = collapsed.get((src, node), 0.0) + float(r_in)      #    otherwise, can be inserted directly into the final graph.

        return collapsed

    # ------------------------------------------------------------------
    # GAF construction and summaries
    # ------------------------------------------------------------------
    def __generate_GAF(
        self,
        target_node: int,
        centroid_k: int,
        inf_graph: Dict[Tuple[str, str], float],
        h_k: float,
    ) -> Dict[str, Any]:
        centroid = f"centroid_{centroid_k}"
        gaf = {
            "arguments": {centroid},
            "strengths": {centroid: abs(float(h_k))},
            "signed_strengths": {centroid: float(h_k)},
            "root": centroid,
            "support": set(),
            "attack": set(),
        }
        for rel in self.rel_chars:
            gaf[rel] = set()

        edge2arg = {}
        for (src, tgt), relevance in inf_graph.items():
            relevance = float(relevance)
            if abs(relevance) < self.EDGE_EPS or (src == tgt == centroid):
                continue
            arg = f"alpha_{src}__{tgt}"
            edge2arg[(src, tgt)] = arg
            gaf["arguments"].add(arg)
            gaf["strengths"][arg] = abs(relevance)
            gaf["signed_strengths"][arg] = relevance

        edges_by_src: Dict[str, List[Tuple[str, str, float]]] = defaultdict(list)
        for (src, tgt), relevance in inf_graph.items():
            if abs(float(relevance)) >= self.EDGE_EPS:
                edges_by_src[src].append((src, tgt, float(relevance)))

        def centroid_for_target(tgt: str) -> str:
            if tgt.startswith("centroid_"):
                return tgt
            if tgt.startswith("dist_"):
                try:
                    return f"centroid_{tgt.split('_', 1)[1]}"
                except Exception:
                    pass
            return centroid

        for (src, tgt), relevance in inf_graph.items():
            relevance = float(relevance)
            if abs(relevance) < self.EDGE_EPS or (src == tgt == centroid):
                continue
            a1 = edge2arg.get((src, tgt))
            if a1 is None:
                continue

            next_edges = edges_by_src.get(tgt, [])
            if next_edges:
                destinations = [
                    edge2arg[(tgt, next_tgt)]
                    for _, next_tgt, _ in next_edges
                    if (tgt, next_tgt) in edge2arg
                ]
            else:
                destinations = [centroid_for_target(tgt)]

            for destination in destinations:
                for rel_name, cond in self.rel_chars.items():
                    try:
                        if cond(relevance):
                            gaf[rel_name].add((a1, destination))
                            gaf["arguments"].add(destination)
                    except Exception:
                        continue

        return gaf

    @classmethod
    def _collapsed_graph_summary(cls, graph: Dict[Tuple[str, str], float]):
        terminal, inputs, bias = [], [], []
        remaining_internal = 0
        for (src, tgt), relevance in graph.items():
            relevance = float(relevance)
            if abs(relevance) < cls.EDGE_EPS:
                continue
            if cls._is_internal_conv_state(src) or cls._is_internal_conv_state(tgt):
                remaining_internal += 1
            if not str(tgt).startswith("encoder.conv_mu_"):
                continue
            if str(src).startswith("encoder.conv"):
                continue
            terminal.append(relevance)
            (bias if str(src).startswith("bias_") else inputs).append(relevance)

        def summarize(values):
            return {
                "count": len(values),
                "signed_sum": float(sum(values)),
                "absolute_sum": float(sum(abs(v) for v in values)),
                "max_abs": float(max((abs(v) for v in values), default=0.0)),
            }

        return {
            "terminal": summarize(terminal),
            "input": summarize(inputs),
            "bias": summarize(bias),
            "remaining_internal_edges": int(remaining_internal),
        }

    # ------------------------------------------------------------------
    # One extraction pass
    # ------------------------------------------------------------------
    def _extract_once(
        self,
        data: Any,
        target_node: int,
        *,
        mode: str,
        build_gaf: bool = True,
        verbose: bool = True,
    ) -> Optional[Dict[str, Any]]:
        self.clear_hooks()
        self.register_hooks()
        self._reset_neighbor_stats()
        self._reset_stats()

        t0 = time.time()
        try:
            self.model.eval()

            t_forward0 = time.time()
            with torch.no_grad():
                z, _ = self.model(data.x, data.edge_index)
            t_forward1 = time.time()

            t_cache0 = time.time()
            self._prepare_gcn_cache(data)
            t_cache1 = time.time()

            centroid_k = self.pred_class
            z_node = z[target_node]

            t_head0 = time.time()
            h_k, _, _, _ = self._compute_pre_softmax_similarity(z_node, centroid_k)
            h_k = float(h_k)
            inf_graph, head_scores = self._decompose_head_similarity(
                z_node, centroid_k, h_k
            )
            dims_relevance = []
            for (src, tgt), relevance in list(inf_graph.items()):
                if src.startswith("encoder.conv_mu_") and tgt == f"dist_{centroid_k}":
                    try:
                        dims_relevance.append((int(src.rsplit("_", 1)[1]), float(relevance)))
                    except ValueError:
                        pass
            t_head1 = time.time()

            t_lrp0 = time.time()
            if dims_relevance and self.activations:
                lrp_graph = self.propagate_through_encoder(
                    data,
                    target_node,
                    dims_relevance,
                    mode=mode,
                )
                for edge, relevance in lrp_graph.items():
                    inf_graph[edge] = inf_graph.get(edge, 0.0) + float(relevance)
            t_lrp1 = time.time()

            before_collapse = len(inf_graph)
            t_collapse0 = time.time()
            collapsed = self._collapse_conv_layers_to_mu(inf_graph, mode=mode)
            t_collapse1 = time.time()

            # Dynamic audit pass needs Stage 1, Stage 2, and collapse, but not GAF build.
            if not build_gaf:
                return {
                    "timing_context": {
                        "forward_sec": t_forward1 - t_forward0,
                        "cache_sec": t_cache1 - t_cache0,
                        "head_sec": t_head1 - t_head0,
                        "lrp_sec": t_lrp1 - t_lrp0,
                        "collapse_sec": t_collapse1 - t_collapse0,
                        "total_sec": time.time() - t0,
                    }
                }

            t_gaf0 = time.time()
            gaf = self.__generate_GAF(target_node, centroid_k, collapsed, h_k)
            t_gaf1 = time.time()

            gaf["raw_signed_strengths"] = dict(gaf["signed_strengths"])
            gaf["raw_strengths"] = dict(gaf["strengths"])
            gaf["head_scores"] = head_scores
            gaf["score_context"] = {
                "dist_k": float(head_scores["R_dist"]),
                "gate_k": 0.0,
                "root_k": float(head_scores["h_k"]),
            }

            gaf["relevance_rule_context"] = {
                "mode": mode,
                "log_scale": float(self.log_scale),
                "tau": float(self.tau),
                "conservative_fallback": "adaptive cancellation-safe signed-channel redistribution",
                "dynamic_quantile": float(self.dynamic_quantile),
                "dynamic_tau_mode": self.dynamic_tau_mode,
                "applied_stage_tau": (
                    None
                    if self._active_stage_tau is None
                    else dict(self._active_stage_tau)
                ),
            }

            bias_edges = {
                edge: float(value)
                for edge, value in collapsed.items()
                if str(edge[0]).startswith("bias_")
            }
            gaf["bias_context"] = {
                "handle_bias": bool(self.handle_bias),
                "mode": "explicit_constant_input" if self.handle_bias else "ignored",
                "num_bias_edges": len(bias_edges),
                "signed_bias_relevance": float(sum(bias_edges.values())),
                "absolute_bias_relevance": float(sum(abs(v) for v in bias_edges.values())),
            }

            gaf["neighbor_backprop_context"] = {
                "deep": bool(self.deep),
                "depth": self.depth,
                "topk": self.DEEP_TOPK if self.deep else None,
                "max_states": self.DEEP_MAX_STATES if self.deep else None,
                **dict(self._neighbor_bp_stats),
            }
            gaf["lrp_numeric_context"] = dict(self._numeric_stats)
            gaf["collapse_numeric_context"] = dict(self._collapse_stats)
            gaf["optimized_collapse_summary"] = self._collapsed_graph_summary(collapsed)
            gaf["postprocess_relevance_context"] = {"enabled": False, "mode": "none"}
            gaf["collapse_comparison_context"] = {"enabled": False}

            t1 = time.time()
            gaf["timing_context"] = {
                "forward_sec": float(t_forward1 - t_forward0),
                "cache_sec": float(t_cache1 - t_cache0),
                "head_sec": float(t_head1 - t_head0),
                "lrp_sec": float(t_lrp1 - t_lrp0),
                "collapse_sec": float(t_collapse1 - t_collapse0),
                "gaf_build_sec": float(t_gaf1 - t_gaf0),
                "total_sec": float(t1 - t0),
                "inf_edges_before_collapse": int(before_collapse),
                "inf_edges_after_collapse": int(len(collapsed)),
                "gaf_arguments": int(len(gaf["arguments"])),
            }

            if verbose:
                print(
                    f"GAF extracted in {t1 - t0:.4f}s "
                    f"[mode={mode}; bias={self.handle_bias}; depth={self.depth}; "
                    f"expanded={self._neighbor_bp_stats['expanded_hidden_states']}]"
                )
            return gaf
        finally:
            self.clear_hooks()

    # ------------------------------------------------------------------
    # Public extraction
    # ------------------------------------------------------------------
    def extract(self, data: Any, target_node: int = 0) -> Dict[str, Any]:
        if self.relevance_mode != "dynamic_signed_log":
            result = self._extract_once(
                data,
                target_node,
                mode=self.relevance_mode,
                build_gaf=True,
                verbose=True,
            )
            assert result is not None
            return result

        # Pass 1: audit with universal signed log.
        self._audit_reset()
        self._audit_enabled = True
        self._active_stage_tau = None
        t0 = time.time()
        audit = self._extract_once(
            data,
            target_node,
            mode="universal_signed_log",
            build_gaf=False,
            verbose=False,
        )
        audit_sec = time.time() - t0

        dynamic = self._choose_dynamic_taus()
        self._audit_enabled = False
        self._active_stage_tau = dict(dynamic["applied"])

        # Pass 2: actual selective signed-log explanation.
        t1 = time.time()
        try:
            final = self._extract_once(
                data,
                target_node,
                mode="selective_signed_log",
                build_gaf=True,
                verbose=False,
            )
            assert final is not None
        finally:
            self._active_stage_tau = None
        final_sec = time.time() - t1

        final["relevance_rule_context"].update({
            "mode": "dynamic_signed_log",
            "dynamic_signed_log_enabled": True,
            "dynamic_quantile": float(dynamic["quantile"]),
            "dynamic_tau_mode": dynamic["mode"],
            "dynamic_pooled_tau": float(dynamic["pooled_tau"]),
            "dynamic_stage_tau": dict(dynamic["stage_tau"]),
            "dynamic_applied_tau": dict(dynamic["applied"]),
            "dynamic_pooled_mixed": int(dynamic["pooled_mixed"]),
        })
        final["lrp_numeric_context"]["relevance_mode"] = "dynamic_signed_log"
        final["timing_context"].update({
            "dynamic_audit_sec": float(audit_sec),
            "dynamic_final_sec": float(final_sec),
            "dynamic_total_sec": float(audit_sec + final_sec),
        })

        print(
            "Dynamic Signed-Log "
            f"[mode={self.dynamic_tau_mode}; q={self.dynamic_quantile:.3f}; "
            f"stage1={dynamic['applied']['stage1']:g}; "
            f"stage2={dynamic['applied']['stage2']:g}; "
            f"collapse={dynamic['applied']['collapse']:g}; "
            f"bias={self.handle_bias}; depth={self.depth}]"
        )
        return final


def prune_gaf_topk_backwards(gaf, k: int = 3, l: int = 8):
    strengths = gaf.get("strengths", {})
    signed_strengths = gaf.get("signed_strengths", {})
    root = gaf.get("root")

    # ------------------------------------------------------------
    # Argument-type helpers
    # ------------------------------------------------------------
    def get_argument_source(name: str) -> str:
        name = str(name)

        if not name.startswith("alpha_"):
            return ""

        body = name[len("alpha_"):]

        if "__" not in body:
            return body

        return body.split("__", 1)[0]

    def get_argument_type(name: str) -> str:
        src = get_argument_source(name)

        if src.startswith("bias_"):
            return "bias"

        if src.startswith("input_feat_n"):
            return "neighbor_feature"

        if src.startswith("nbr"):
            return "neighbor_opaque"

        if src.startswith("input_feat_"):
            return "target_feature"

        if src.startswith("encoder.conv") and "conv_mu" not in src:
            return "internal_encoder"

        return "structural"

    def is_bias_arg(name: str) -> bool:
        return get_argument_type(name) == "bias"

    def is_input_arg(name: str) -> bool:
        """
        Raw input-level arguments are terminal during pruning.

        This includes:
          - input_feat_{f}
          - input_feat_n{u}_{f}
        """
        return get_argument_type(name) in {
            "target_feature",
            "neighbor_feature",
        }

    # ------------------------------------------------------------
    # Predecessor maps
    #
    # Relations use:
    #     child/source -> parent/target
    #
    # Therefore, predecessors of curr are the arguments that
    # provide evidence for curr.
    # ------------------------------------------------------------
    support_pred = {}
    attack_pred = {}

    for src, tgt in gaf.get("support", []):
        support_pred.setdefault(tgt, []).append(src)

    for src, tgt in gaf.get("attack", []):
        attack_pred.setdefault(tgt, []).append(src)

    def has_predecessors(arg) -> bool:
        """
        Return True when the argument was expanded in the available GAF.

        For an opaque neighbor argument:
          - True  -> continue pruning into its descendants;
          - False -> retain it as terminal neighbor-only evidence.
        """
        return bool(
            support_pred.get(arg, [])
            or attack_pred.get(arg, [])
        )

    # ------------------------------------------------------------
    # Selected subgraph
    # ------------------------------------------------------------
    selected_args = {root} if root is not None else set()
    selected_support = set()
    selected_attack = set()
    frontier = [root] if root is not None else []

    neighbor_feature_buffer = []
    neighbor_opaque_buffer = []
    non_nbr_buffer = []

    def fast_topk(
        preds,
        strengths_dict,
        prefer_expanded_neighbors: bool = True,
    ):
        neighbor_feature_buffer.clear()
        neighbor_opaque_buffer.clear()
        non_nbr_buffer.clear()

        for p in preds:
            if p not in strengths_dict:
                continue

            arg_type = get_argument_type(p)

            # Bias is fixed model context, not selectable input evidence.
            if arg_type == "bias":
                continue

            if arg_type == "neighbor_feature":
                neighbor_feature_buffer.append(p)

            elif arg_type == "neighbor_opaque":
                neighbor_opaque_buffer.append(p)

            else:
                non_nbr_buffer.append(p)

        def ranked(values):
            return sorted(
                values,
                key=lambda p: strengths_dict[p],
                reverse=True,
            )

        feature_ranked = ranked(neighbor_feature_buffer)
        opaque_ranked = ranked(neighbor_opaque_buffer)
        non_nbr_ranked = ranked(non_nbr_buffer)

        if prefer_expanded_neighbors:
            # Prefer raw neighbor-feature evidence when it is directly
            # available at the current pruning step.
            top_nbr = feature_ranked[:k]

            remaining = k - len(top_nbr)
            if remaining > 0:
                top_nbr.extend(opaque_ranked[:remaining])

        else:
            # Shared neighbor budget without type preference.
            top_nbr = ranked(
                neighbor_feature_buffer
                + neighbor_opaque_buffer
            )[:k]

        top_non_nbr = non_nbr_ranked[:k]

        return top_nbr, top_non_nbr

    def add_selected_predecessor(
        src,
        curr,
        edge_set,
        next_frontier,
        next_frontier_seen,
    ):
        edge_set.add((src, curr))
        selected_args.add(src)

        # --------------------------------------------------------
        # Expansion policy
        # --------------------------------------------------------
        # Raw input arguments are terminal:
        #   input_feat_{f}
        #   input_feat_n{u}_{f}
        #
        # Bias is excluded.
        #
        # All other arguments, including opaque hidden-neighbor
        # arguments, continue backward when they have predecessors.
        #
        # Therefore:
        #
        #   expanded nbr{u}_{d}
        #       -> enters next_frontier
        #
        #   terminal nbr{u}_{d}
        #       -> remains a neighbor-only leaf
        # --------------------------------------------------------
        should_expand = (
            not is_input_arg(src)
            and not is_bias_arg(src)
            and has_predecessors(src)
        )

        if should_expand and src not in next_frontier_seen:
            next_frontier.append(src)
            next_frontier_seen.add(src)

    # ------------------------------------------------------------
    # Backward traversal
    # ------------------------------------------------------------
    depth = 0

    while frontier and depth < l:
        next_frontier = []
        next_frontier_seen = set()

        for curr in frontier:
            sup_preds = support_pred.get(curr, [])
            att_preds = attack_pred.get(curr, [])

            if not sup_preds and not att_preds:
                continue

            # ----------------------------------------------------
            # Supporting predecessors
            # ----------------------------------------------------
            sup_nbr, sup_non_nbr = fast_topk(
                sup_preds,
                strengths,
            )

            for src in sup_nbr + sup_non_nbr:
                add_selected_predecessor(
                    src=src,
                    curr=curr,
                    edge_set=selected_support,
                    next_frontier=next_frontier,
                    next_frontier_seen=next_frontier_seen,
                )

            # ----------------------------------------------------
            # Attacking predecessors
            # ----------------------------------------------------
            att_nbr, att_non_nbr = fast_topk(
                att_preds,
                strengths,
            )

            for src in att_nbr + att_non_nbr:
                add_selected_predecessor(
                    src=src,
                    curr=curr,
                    edge_set=selected_attack,
                    next_frontier=next_frontier,
                    next_frontier_seen=next_frontier_seen,
                )

        frontier = next_frontier
        depth += 1

    # ------------------------------------------------------------
    # Construct pruned input-evidence GAF
    # ------------------------------------------------------------
    pruned_strengths = {
        a: strengths[a]
        for a in selected_args
        if a in strengths
    }

    pruned_signed_strengths = {
        a: signed_strengths[a]
        for a in selected_args
        if a in signed_strengths
    }

    out = {
        "arguments": selected_args,
        "support": selected_support,
        "attack": selected_attack,
        "strengths": pruned_strengths,
        "signed_strengths": pruned_signed_strengths,
        "root": root,

        # Explicit pruning semantics.
        "bias_pruning_policy":
            "excluded_from_input_evidence",

        "neighbor_pruning_policy":
            "opaque_neighbor_expanded_when_predecessors_exist",

        "neighbor_feature_pruning_policy":
            "raw_neighbor_feature_is_terminal_input_evidence",

        "pruning_k": int(k),
        "pruning_l": int(l),
        "pruning_depth_reached": int(depth),
    }

    for key in (
        "head_scores",
        "score_context",
        "bias_context",
        "timing_context",
        "neighbor_backprop_context",
    ):
        if key in gaf:
            out[key] = gaf[key]

    return out