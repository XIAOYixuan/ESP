#!/usr/bin/env python3
"""Create group_labels.csv and group_names.csv for Group Authenticity (Bonafide vs Spoof)."""

import argparse
import csv
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "txt_file",
        type=str,
        help="Path to the txt file with format: uttid \\t dataset_name \\t speaker \\t attacker \\t label"
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--split_name",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="xlsr",
        help="Model name; output is written under group_authenticity/{model_name}/{dataset}/{split} (default: xlsr)",
    )
    return parser.parse_args()


def extract_dataset_name(txt_file_path):
    # format: .../dataset_meta/{dataset_name}/{split_name}.txt
    path = Path(txt_file_path)
    parts = path.parts
    try:
        idx = parts.index("dataset_meta")
        if idx + 1 < len(parts):
            dataset_name = parts[idx + 1]
            if dataset_name:
                return dataset_name
    except ValueError:
        pass
    # fallback: use parent directory name
    parent_name = path.parent.name
    if parent_name and parent_name != path.name:
        return parent_name
    return None


def extract_split_name(txt_file_path):
    # format: .../dataset_meta/{dataset_name}/{split_name}.txt
    path = Path(txt_file_path)
    split_name = path.stem
    if split_name:
        return split_name
    return None


def map_label_to_group_id(label):
    label_lower = label.lower().strip()
    if label_lower == "bonafide":
        return 0
    elif label_lower == "spoof":
        return 1
    else:
        raise ValueError(f"Unknown label: {label}. Expected 'bonafide' or 'spoof'")


def main():
    args = parse_args()
    
    dataset_name = args.dataset_name
    if dataset_name is None:
        dataset_name = extract_dataset_name(args.txt_file)
        if dataset_name is None:
            print("Error: Could not extract dataset_name from path. Please provide --dataset_name argument.", file=sys.stderr)
            sys.exit(1)
    
    if not dataset_name:
        print("Error: dataset_name is empty. Please provide a valid --dataset_name argument.", file=sys.stderr)
        sys.exit(1)
    
    split_name = args.split_name
    if split_name is None:
        split_name = extract_split_name(args.txt_file)
        if split_name is None:
            print("Error: Could not extract split_name from path. Please provide --split_name argument.", file=sys.stderr)
            sys.exit(1)
    
    if not split_name:
        print("Error: split_name is empty. Please provide a valid --split_name argument.", file=sys.stderr)
        sys.exit(1)
    
    output_dir = Path(__file__).parent / args.model_name / dataset_name / split_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # read uttid <tab> dataset_name <tab> speaker <tab> attacker <tab> label
    samples = []
    with open(args.txt_file, 'r') as f:
        for line in f:
            uttid, _, _, _, label = line.strip().split('\t')
            group_id = map_label_to_group_id(label)
            samples.append((uttid, group_id))
    
    # Write group_labels.csv
    group_labels_path = output_dir / "group_labels.csv"
    with open(group_labels_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['sample_id', 'group_labels'])
        for uttid, group_id in samples:
            writer.writerow([uttid, group_id])
    
    # Write group_names.csv
    group_names_path = output_dir / "group_names.csv"
    with open(group_names_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['group_label', 'group_name'])
        writer.writerow([0, 'bonafide'])
        writer.writerow([1, 'spoof'])
    
    print(f"Created group_labels.csv and group_names.csv in {output_dir}")
    print(f"Processed {len(samples)} samples")


if __name__ == "__main__":
    main()
