#!/usr/bin/env python3
"""
Compute pairwise cosine similarity of global representation rows and plot heatmap.

Reads global_info.pkl and global_representation_matrix.npy from
analysis/global_representation/{model_name}/, computes similarity matrix [n_items, n_items],
and writes outputs to analysis/global_cos_similarity_heatmap/{model_name}/.

Run from project root:
  python analysis/global_cos_similarity_heatmap.py --model_name xlsr
"""

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def cosine_similarity_matrix_old(X: np.ndarray) -> np.ndarray:
    """
    Args:
        X: [n_items, n_features]

    Returns:
        sim: [n_items, n_items], values in [-1, 1]
    """
    Xc = X - X.mean(axis=0, keepdims=True)
    Xs = Xc / (Xc.std(axis=0, keepdims=True) + 1e-12)
    norms = np.linalg.norm(Xs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X_norm = Xs / norms
    return X_norm @ X_norm.T

def cosine_similarity_matrix(
    X: np.ndarray,
    eps: float = 1e-12,
    drop_low_var: bool = True,
    min_std: float = 1e-6,
    clip: bool = True,
    return_mask: bool = False,
):
    """
    Column z-score -> row L2 normalize -> cosine similarity. Optionally drop low-var features.
    Returns sim [n_items, n_items]; if return_mask, also returns boolean mask of kept features.
    """
    if X.ndim != 2:
        raise ValueError(f"X must be 2D [n_items, n_features], got shape {X.shape}")

    Xc = X - X.mean(axis=0, keepdims=True)
    std = Xc.std(axis=0, keepdims=True)

    if drop_low_var:
        mask = (std.reshape(-1) > min_std)
        if mask.sum() == 0:
            raise ValueError("All features have std <= min_std; cannot compute meaningful similarity.")
        Xc, std = Xc[:, mask], std[:, mask]
    else:
        std = np.maximum(std, min_std)
        mask = np.ones(X.shape[1], dtype=bool)

    Xs = Xc / (std + eps)
    norms = np.linalg.norm(Xs, axis=1, keepdims=True)
    norms = np.maximum(norms, 1.0)
    sim = (Xs / norms) @ (Xs / norms).T

    if clip:
        sim = np.clip(sim, -1.0, 1.0)
    return (sim, mask) if return_mask else sim


def main():
    parser = argparse.ArgumentParser(
        description="Global cosine similarity heatmap from global representation matrix."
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
        help="If set, only plot fig for rows/cols with these group_types(e.g. group_silence, group_attacks); fig filename prefix is '-'.join(groups)",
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

    # sim: [n_items, n_items]
    sim = cosine_similarity_matrix(M)

    out_dir = script_dir / "global_cos_similarity_heatmap" / args.model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    sim_path = out_dir / "cosine_similarity_matrix.npy"
    np.save(sim_path, sim)
    print(f"Saved: {sim_path}")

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
        heatmap_prefix = "cosine_similarity_heatmap"

    fig, ax = plt.subplots(figsize=(max(8, n_items * 0.4), max(6, n_items * 0.35)))
    im = ax.imshow(sim, aspect="auto", cmap="RdYlBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(n_items))
    ax.set_yticks(range(n_items))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Global id")
    ax.set_ylabel("Global id")
    ax.set_title(f"Global cosine similarity ({args.model_name})")
    plt.colorbar(im, ax=ax, label="Cosine similarity")
    plt.tight_layout()
    heatmap_path = out_dir / f"{heatmap_prefix}.png"
    plt.savefig(heatmap_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {heatmap_path}")


if __name__ == "__main__":
    main()
