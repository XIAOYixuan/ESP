#!/usr/bin/env python3
"""
Compute pairwise cosine similarity of residual (group_label_effect) representations and plot heatmap.

For each (dataset, split, group_type), residuals are computed as:
- 2 labels: residual = X[label_i] - X[label_j]
- >2 labels: residual = X[label_i] - mean(X for all other labels in same group)
Then column z-score -> row L2 normalize -> cosine similarity.

Reads global_info.pkl and global_representation_matrix.npy from
analysis/global_representation/{model_name}/; writes to analysis/residual_cos_similarity_heatmap/{model_name}/.

Run from project root:
  python analysis/residual_cos_similarity_heatmap.py --model_name xlsr
  python analysis/residual_cos_similarity_heatmap.py --model_name xlsr --groups groups/group_silence groups/group_attacks
"""

import argparse
import pickle
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def cosine_similarity_matrix(
    X: np.ndarray,
    eps: float = 1e-12,
    drop_low_var: bool = True,
    min_std: float = 1e-6,
    clip: bool = True,
):
    """
    Column z-score -> row L2 normalize -> cosine similarity.
    Returns sim [n_items, n_items].
    """
    if X.ndim != 2:
        raise ValueError(f"X must be 2D [n_items, n_features], got shape {X.shape}")

    Xc = X - X.mean(axis=0, keepdims=True)
    std = Xc.std(axis=0, keepdims=True)

    if drop_low_var:
        mask = (std.reshape(-1) > min_std)
        if mask.sum() == 0:
            raise ValueError("All features have std <= min_std; cannot compute meaningful similarity.")
        Xc = Xc[:, mask]
        std = std[:, mask]
    else:
        std = np.maximum(std, min_std)

    Xs = Xc / (std + eps)
    norms = np.linalg.norm(Xs, axis=1, keepdims=True)
    norms = np.maximum(norms, 1.0)
    sim = (Xs / norms) @ (Xs / norms).T

    if clip:
        sim = np.clip(sim, -1.0, 1.0)
    return sim


def build_residual_matrix(M: np.ndarray, global_list: list) -> np.ndarray:
    """
    Build residual representation matrix: each row = group_label_effect for that global_id.

    Groups by (dataset, split, group_type). Within each group:
    - 2 labels: residual[i] = X[i] - X[j], residual[j] = X[j] - X[i]
    - >2: residual[i] = X[i] - mean(X for other labels in group)

    Args:
        M: [n_items, n_features] global representation matrix
        global_list: list of (dataset, split, group_type, group_name, group_label)

    Returns:
        R: [n_items, n_features] residual matrix
    """
    # M: [n_items, num_layers*num_neurons]
    n_items, n_features = M.shape
    R = np.zeros_like(M, dtype=np.float64)

    # group by (dataset, split, group_type) -> list of (global_id, group_label)
    group_to_ids = defaultdict(list)
    for global_id, key in enumerate(global_list):
        dataset, split, group_type, _, group_label = key
        group_to_ids[(dataset, split, group_type)].append((global_id, group_label))

    for (dataset, split, group_type), ids_and_labels in group_to_ids.items():
        ids = [x[0] for x in ids_and_labels]
        if len(ids) == 1:
            R[ids[0]] = M[ids[0]]
            continue
        if len(ids) == 2:
            i, j = ids[0], ids[1]
            R[i] = M[i] - M[j]
            R[j] = M[j] - M[i]
        else:
            for global_id in ids:
                others = [k for k in ids if k != global_id]
                other_mean = M[others].mean(axis=0)
                R[global_id] = M[global_id] - other_mean
    return R


def main():
    parser = argparse.ArgumentParser(
        description="Residual cosine similarity heatmap from global representation matrix."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="xlsr",
        help="Model name (default: xlsr)",
    )
    parser.add_argument(
        "--representation_dir",
        type=Path,
        default=None,
        help="Override dir containing global_info.pkl and global_representation_matrix.npy",
    )
    parser.add_argument(
        "--groups",
        type=str,
        nargs="*",
        default=None,
        help="If set, only plot heatmap for rows/cols with these group_type values (e.g. group_silence, group_attacks); figure filename prefix is '-'.join(groups). Prefix 'groups/' is stripped.",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    if args.representation_dir is not None:
        rep_dir = Path(args.representation_dir)
    else:
        rep_dir = script_dir / "global_representation" / args.model_name

    info_path = rep_dir / "global_info.pkl"
    matrix_path = rep_dir / "global_representation_matrix.npy"
    if not info_path.is_file():
        raise SystemExit(f"Missing {info_path}. Run global_representation.py first.")
    if not matrix_path.is_file():
        raise SystemExit(f"Missing {matrix_path}. Run global_representation.py first.")

    with open(info_path, "rb") as f:
        global_info = pickle.load(f)
    global_list = global_info["global_list"]

    # global_representation_matrix: [n_items, num_layers*num_neurons]
    M = np.load(matrix_path)
    non_zero = (np.linalg.norm(M, axis=1) > 0)
    M = M[non_zero]
    global_list = [x for x, keep in zip(global_list, non_zero) if keep]
    n_items = M.shape[0]

    R = build_residual_matrix(M, global_list)
    sim = cosine_similarity_matrix(R)

    out_dir = script_dir / "residual_cos_similarity_heatmap" / args.model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = [
        f"{dataset}/{split}/{group_name}"
        for (dataset, split, group_type, group_name, group_label) in global_list
    ]

    if args.groups is not None and len(args.groups) > 0:
        group_names = [g.removeprefix("groups/") for g in args.groups]
        group_set = set(group_names)
        indices = [i for i, (_, _, group_type, _, _) in enumerate(global_list) if group_type in group_set]
        if not indices:
            raise SystemExit(f"No rows with group_type in {args.groups}.")
        sim = sim[np.ix_(indices, indices)]
        labels = [labels[i] for i in indices]
        n_items = len(indices)
        heatmap_prefix = "-".join(group_names)
    else:
        heatmap_prefix = "residual_cosine_similarity_heatmap"
        n_items = sim.shape[0]

    sim_rounded = np.round(sim, 4).astype(np.float32)
    df = pd.DataFrame(sim_rounded, index=labels, columns=labels)
    df.index.name = "row_index"
    df = df.reset_index()
    parquet_path = out_dir / f"{heatmap_prefix}.parquet"
    df.to_parquet(parquet_path, index=False)
    print(f"Saved: {parquet_path}")
    npy_path = out_dir / f"{heatmap_prefix}.npy"
    np.save(npy_path, sim_rounded)
    print(f"Saved: {npy_path}")

    fig, ax = plt.subplots(figsize=(max(8, n_items * 0.4), max(6, n_items * 0.35)))
    im = ax.imshow(sim, aspect="auto", cmap="RdYlBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(n_items))
    ax.set_yticks(range(n_items))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Global id")
    ax.set_ylabel("Global id")
    ax.set_title(f"Residual cosine similarity ({args.model_name})")
    plt.colorbar(im, ax=ax, label="Cosine similarity")
    plt.tight_layout()
    heatmap_path = out_dir / f"{heatmap_prefix}.png"
    plt.savefig(heatmap_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {heatmap_path}")


if __name__ == "__main__":
    main()
