#!/usr/bin/env python3
"""
Build a unified global representation for (dataset, split, group, group_label).

Creates global_id mapping and a matrix [n_items, num_layers*num_neurons] for
cross-dataset, cross-group analysis.

Run from project root:
  python analysis/global_representation.py
  python analysis/global_representation.py --model_name xlsr --groups path/to/groups

Outputs: analysis/global_representation/{model_name}/global_info.pkl and
  analysis/global_representation/{model_name}/global_representation_matrix.npy

TODO:
- Need to rebuild the global id set for whenever we have new datasets/splits/groups/group_labels.
- Would be nice if we incrementally build the global ids.
- But the current implementation is simple and less error-prone.
"""

import argparse
import csv
import pickle
from pathlib import Path

import numpy as np


def discover_group_dirs(groups_root: Path, model_name: str):
    """
    Find all group split dirs under groups_root that have group_names.csv
    and activation_percentage.npy. Path layout: groups/group_type/model_name/dataset/split/.

    Yields (split_dir, activation_path) for each valid split.
    """
    groups_root = Path(groups_root)
    for group_type in sorted(groups_root.iterdir()):
        if not group_type.is_dir():
            continue
        model_dir = group_type / model_name
        if not model_dir.is_dir():
            continue
        for dataset in sorted(model_dir.iterdir()):
            if not dataset.is_dir():
                continue
            for split_dir in sorted(dataset.iterdir()):
                if not split_dir.is_dir():
                    continue
                names_csv = split_dir / "group_names.csv"
                if not names_csv.exists():
                    raise FileNotFoundError(f"No group_names.csv for {group_type}/{model_name}/{dataset}/split_dir")
                act_path = split_dir / "activation_percentage.npy"
                if not act_path.exists():
                    raise FileNotFoundError(f"No activation_percentage.npy for {group_type}/{model_name}/{dataset}/split_dir")
                yield split_dir, act_path


def build_global_info(groups_root: Path, model_name: str):
    """
    Build global_dict and global_list from all.

    Returns:
        global_dict: (dataset, split, group, group_name, group_label) -> global_id (int), aka inverted idx.
        global_list: list of those tuples, index = global_id
    """
    global_list = []
    global_dict = {}
    for split_dir, _ in discover_group_dirs(groups_root, model_name):
        names_csv = split_dir / "group_names.csv"
        with open(names_csv, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                group_label = int(row["group_label"])
                group_name = row["group_name"].strip()
                # split_dir = .../group_type/model_name/dataset/split
                key = (
                    split_dir.parent.name,
                    split_dir.name,
                    split_dir.parent.parent.parent.name,
                    group_name,
                    group_label,
                )
                if key in global_dict:
                    continue
                global_id = len(global_list)
                global_dict[key] = global_id
                global_list.append(key)
    return global_dict, global_list


def build_global_representation(
    groups_root: Path,
    global_dict: dict,
    global_list: list,
    model_name: str,
):
    """
    Build global_representation_matrix [n_items, num_layers*num_neurons] by
    loading activation_percentage.npy per split and indexing by group_label.
    """
    n_items = len(global_list)
    split_to_global_ids = {}
    for global_id, key in enumerate(global_list):
        dataset, split, group_type, _, _ = key
        t = (group_type, dataset, split)
        split_to_global_ids.setdefault(t, []).append((global_id, key))

    loaded = {}
    for (group_type, dataset, split), ids_and_keys in sorted(split_to_global_ids.items()):
        split_dir = groups_root / group_type / model_name / dataset / split
        act_path = split_dir / "activation_percentage.npy"
        if not act_path.is_file():
            continue
        # activation_percentage: [num_groups, num_layers, n_neurons]
        act = np.load(act_path)
        loaded[(group_type, dataset, split)] = act

    num_layers, n_neurons = None, None
    rows = []
    for global_id in range(n_items):
        key = global_list[global_id]
        dataset, split, group_type, _, group_label = key
        t = (group_type, dataset, split)
        act = loaded.get(t)
        if act is None:
            raise FileNotFoundError(
                f"No activation_percentage.npy for {group_type}/{dataset}/{split}"
            )
        # row: [num_layers, n_neurons] -> flatten
        row = act[group_label]
        if num_layers is None:
            num_layers, n_neurons = row.shape
        rows.append(row.ravel())
    # global_representation_matrix: [n_items, num_layers*num_neurons]
    global_representation_matrix = np.stack(rows, axis=0)
    return global_representation_matrix


def main():
    parser = argparse.ArgumentParser(
        description="Build global representation matrix for cross-dataset/group analysis."
    )
    parser.add_argument(
        "--groups",
        type=Path,
        default=Path("groups"),
        help="Root path to groups dir (default: groups/)",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="xlsr",
        help="Model name; xlsr means activation_percentage.npy is directly under split (default: xlsr)",
    )
    args = parser.parse_args()

    global_dict, global_list = build_global_info(args.groups, args.model_name)
    if not global_list:
        raise SystemExit("No group_names.csv found under --groups. Nothing to do.")

    global_representation_matrix = build_global_representation(
        args.groups, global_dict, global_list, args.model_name
    )

    out_dir = Path(__file__).resolve().parent / "global_representation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir = out_dir / args.model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    global_info = {"global_dict": global_dict, "global_list": global_list}
    info_path = out_dir / "global_info.pkl"
    with open(info_path, "wb") as f:
        pickle.dump(global_info, f)
    print(f"Saved: {info_path}")

    matrix_path = out_dir / "global_representation_matrix.npy"
    np.save(matrix_path, global_representation_matrix)
    print(f"Saved: {matrix_path}")


if __name__ == "__main__":
    main()
