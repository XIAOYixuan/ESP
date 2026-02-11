#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path
import pandas as pd

# Bonafide id 0; attack algorithms A01–A19 ids 1–19
ATTACKER_MAP = {
    '-': 0,
    'A01': 1, 'A02': 2, 'A03': 3, 'A04': 4,
    'A05': 5, 'A06': 6,
    'A07': 7, 'A08': 8, 'A09': 9, 'A10': 10, 'A11': 11, 'A12': 12,
    'A13': 13, 'A14': 14, 'A15': 15,
    'A16': 16,
    'A17': 17, 'A18': 18, 'A19': 19,
}

GROUP_NAMES = {0: 'Bonafide'} | {i: f'A{i:02d}' for i in range(1, 20)}


def parse_args():
    parser = argparse.ArgumentParser(description="Create group labels for ASV19 Attacks (one group per algorithm)")
    parser.add_argument("txt_file", help="Path to txt file: uttid \\t dataset_name \\t speaker \\t attacker \\t label")
    parser.add_argument("--dataset_name", help="Dataset name (auto-extracted if not provided)")
    parser.add_argument("--split_name", help="Split name (auto-extracted if not provided)")
    parser.add_argument("--model_name", default="xlsr", help="Model name; output under group_asv19_attacks/{model_name}/{dataset}/{split} (default: xlsr)")
    return parser.parse_args()


def extract_names(txt_file):
    """Extract dataset_name and split_name from path."""
    path = Path(txt_file)
    parts = path.parts
    try:
        idx = parts.index("dataset_meta")
        dataset_name = parts[idx + 1] if idx + 1 < len(parts) else None
    except ValueError:
        dataset_name = path.parent.name if path.parent.name != path.name else None
    split_name = path.stem
    return dataset_name, split_name


def main():
    args = parse_args()

    dn, sn = extract_names(args.txt_file)
    dataset_name = args.dataset_name or dn
    split_name = args.split_name or sn

    if not dataset_name or not split_name:
        print("Error: Could not extract dataset_name/split_name. Provide --dataset_name and --split_name.", file=sys.stderr)
        sys.exit(1)

    output_dir = Path(__file__).parent / args.model_name / dataset_name / split_name
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.txt_file, sep='\t', header=None, names=['uttid', 'dataset_name', 'speaker', 'attacker', 'label'])
    unmapped = df[~df['attacker'].isin(ATTACKER_MAP)]['attacker'].unique()
    if len(unmapped) > 0:
        raise ValueError(f"Unmapped attackers found: {sorted(unmapped)}")
    df['group_label'] = df['attacker'].map(ATTACKER_MAP)

    df[['uttid', 'group_label']].rename(columns={'uttid': 'sample_id', 'group_label': 'group_labels'}).to_csv(
        output_dir / "group_labels.csv", index=False
    )

    pd.DataFrame({
        'group_label': sorted(GROUP_NAMES.keys()),
        'group_name': [GROUP_NAMES[gid] for gid in sorted(GROUP_NAMES.keys())]
    }).to_csv(output_dir / "group_names.csv", index=False)

    print(f"Created files in {output_dir}")
    print(f"Processed {len(df)} samples")


if __name__ == "__main__":
    main()
