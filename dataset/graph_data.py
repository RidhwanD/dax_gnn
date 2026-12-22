from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.datasets import Actor, Coauthor, Planetoid
from torch_geometric.transforms import NormalizeFeatures


def select_single_split_masks(data, split_id: int = 0):
    """Select one of Actor's predefined splits without generating a new split."""
    for name in ("train_mask", "val_mask", "test_mask"):
        mask = getattr(data, name, None)
        if mask is None:
            raise AttributeError(f"Actor data.{name} is missing")
        if mask.ndim == 2:
            if not 0 <= split_id < mask.shape[1]:
                raise IndexError(f"{name}: split_id={split_id} outside {tuple(mask.shape)}")
            mask = mask[:, split_id]
        elif mask.ndim != 1:
            raise ValueError(f"Unexpected {name} shape: {tuple(mask.shape)}")
        setattr(data, name, mask.contiguous())
    return data


def add_stratified_masks(data, train_ratio=0.10, val_ratio=0.10, seed=0):
    """Create deterministic 10/10/80-style masks (evaluation only)."""
    if getattr(data, "train_mask", None) is not None:
        return data

    labels = data.y.detach().cpu()
    n = data.num_nodes
    train = torch.zeros(n, dtype=torch.bool)
    val = torch.zeros(n, dtype=torch.bool)
    test = torch.zeros(n, dtype=torch.bool)
    generator = torch.Generator().manual_seed(seed)

    for cls in labels.unique(sorted=True):
        idx = (labels == cls).nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(idx.numel(), generator=generator)]
        n_cls = idx.numel()
        n_train = max(1, int(round(train_ratio * n_cls)))
        n_val = max(1, int(round(val_ratio * n_cls)))
        if n_train + n_val >= n_cls:
            n_train = max(1, n_cls - 2)
            n_val = 1 if n_cls > 1 else 0
        train[idx[:n_train]] = True
        val[idx[n_train:n_train + n_val]] = True
        test[idx[n_train + n_val:]] = True

    data.train_mask = train.to(data.x.device)
    data.val_mask = val.to(data.x.device)
    data.test_mask = test.to(data.x.device)
    return data


DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
AMEC_NPZ = Path("Amazon/Electronics/tfidf/amazon_computers_with_vocab.npz")
AMEC_CLASSES = ("USB Cables", "Keyboards", "Mice")


class _AMECDataset(InMemoryDataset):
    """Single-graph PyG dataset with the original AMEC vocabulary and node IDs."""

    def __init__(self, data, class_names, feature_names, asins, original_node_ids):
        super().__init__(root=None)
        self.data, self.slices = self.collate([data])
        self.class_names = class_names
        self.feature_names = feature_names
        self.asins = asins
        self.original_node_ids = original_node_ids


def _csr_from_npz(f, prefix):
    return sp.csr_matrix(
        (f[f"{prefix}_data"], f[f"{prefix}_indices"], f[f"{prefix}_indptr"]),
        shape=tuple(f[f"{prefix}_shape"]),
    )


def _load_amec_dataset(root, train_ratio, val_ratio, mask_seed):
    """Load the AMEC-3 induced subgraph."""
    path = Path(root) / AMEC_NPZ
    with np.load(path, allow_pickle=True) as f:
        A = _csr_from_npz(f, "adj")
        X = _csr_from_npz(f, "attr")
        y_all = f["labels"].astype(np.int64)
        all_class_names = [str(v) for v in f["class_names"].tolist()]
        feature_names = [str(v) for v in f["attr_names"].tolist()]
        all_asins = [str(v) for v in f["asins"].tolist()]

    if X.shape[0] != len(y_all) or A.shape != (len(y_all), len(y_all)):
        raise ValueError("Inconsistent node dimension in AMEC NPZ")
    if X.shape[1] != len(feature_names) or len(all_asins) != len(y_all):
        raise ValueError("Feature vocabulary or ASIN list length mismatch")

    class_names = list(AMEC_CLASSES)
    old_class_ids = [all_class_names.index(name) for name in class_names]
    original_node_ids = np.flatnonzero(np.isin(y_all, old_class_ids))
    if not len(original_node_ids):
        raise ValueError(f"No nodes found for {class_names}")

    A = A[original_node_ids][:, original_node_ids].tocsr()
    X = X[original_node_ids].tocsr()
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(old_class_ids)}
    y = np.asarray([old_to_new[int(v)] for v in y_all[original_node_ids]], dtype=np.int64)
    asins = [all_asins[int(i)] for i in original_node_ids]

    # Undirected graph without self-loops; GCNConv adds its own.
    A = A.maximum(A.T).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    A.sum_duplicates()
    coo = A.tocoo()
    edge_index = torch.from_numpy(
        np.stack([coo.row, coo.col]).astype(np.int64, copy=False)
    )

    data = Data(
        x=torch.from_numpy(X.toarray()).float(),
        edge_index=edge_index,
        y=torch.from_numpy(y).long(),
    )
    data = add_stratified_masks(data, train_ratio, val_ratio, mask_seed)
    # AMEC uses TF-IDF and only L2 normalization, not NormalizeFeatures.
    data.x = F.normalize(data.x, p=2, dim=1)

    return _AMECDataset(data, class_names, feature_names, asins, original_node_ids)


def load_graph_dataset(
    name: str,
    *,
    root: str | Path | None = None,
    device: str | torch.device | None = None,
    actor_split_id: int = 0,
    mask_seed: int = 0,
    train_ratio: float = 0.10,
    val_ratio: float = 0.10,
    verbose: bool = True,
):
    """Return (dataset, data, class_names, feature_names).

    Built-in datasets use PyG NormalizeFeatures followed by L2 normalization.
    AMEC-3 uses only L2 normalization, matching its training notebook.
    The default root is the project-level data directory.
    """
    root = str(DEFAULT_DATA_ROOT if root is None else root)
    canonical = name.strip().lower().replace("-", "").replace("_", "")
    if canonical == "actor":
        display_name = "Actor"
        dataset = Actor(root=root + "/Actor", transform=NormalizeFeatures())
    elif canonical == "citeseer":
        display_name = "CiteSeer"
        dataset = Planetoid(root=root, name="CiteSeer", transform=NormalizeFeatures())
    elif canonical in ("cocs", "coauthorcs", "coauthor"):
        display_name = "COCS"
        dataset = Coauthor(root=root, name="CS", transform=NormalizeFeatures())
    elif canonical in ("amec", "amec3"):
        display_name = "AMEC-3"
        dataset = _load_amec_dataset(root, train_ratio, val_ratio, mask_seed)
    else:
        raise ValueError(f"Unknown dataset {name!r}; choose Actor, CiteSeer, COCS, or AMEC")

    data = dataset[0]
    if display_name == "Actor":
        data = select_single_split_masks(data, actor_split_id)
    elif display_name == "COCS":
        data = add_stratified_masks(data, train_ratio, val_ratio, mask_seed)
    # CiteSeer already supplies 1D train/val/test masks.

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = data.to(device)
    if not torch.is_floating_point(data.x):
        data.x = data.x.float()

    if display_name == "AMEC-3":
        class_names = dataset.class_names
        feature_names = dataset.feature_names
    else:
        prefix = "CS_Field" if display_name == "COCS" else "Class"
        class_names = [f"{prefix}_{i}" for i in range(dataset.num_classes)]
        feature_names = [f"feat_{i}" for i in range(dataset.num_node_features)]

    if verbose:
        print(f"{display_name} dataset summary:")
        print(f"  Nodes: {data.num_nodes} | Edges: {data.num_edges}")
        print(f"  Features: {dataset.num_node_features} | Classes: {dataset.num_classes}")
        print(f"  X: {tuple(data.x.shape)} | y: {tuple(data.y.shape)}")
        for mask in ("train_mask", "val_mask", "test_mask"):
            m = getattr(data, mask, None)
            print(f"  {mask}: {int(m.sum()) if m is not None else 'N/A'}")

    return dataset, data, class_names, feature_names


def get_feature_values(data: Data, target_idx: int):
    """Return the actual model input features for a node, after preprocessing."""
    x = data.x
    if not 0 <= int(target_idx) < x.shape[0]:
        raise IndexError(f"Node index {target_idx} out of range")
    return [str(float(v)) for v in x[int(target_idx)].detach().cpu().tolist()]


def get_active_feature_values(data: Data, target_idx: int):
    """Return nonzero model input features for a node, after preprocessing."""
    x = data.x
    if not 0 <= int(target_idx) < x.shape[0]:
        raise IndexError(f"Node index {target_idx} out of range")
    row = x[int(target_idx)].detach().cpu()
    return {int(j): float(row[j]) for j in row.nonzero(as_tuple=True)[0].tolist()}
