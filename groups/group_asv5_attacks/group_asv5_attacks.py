#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path
import pandas as pd

DATASET_NAME = "ASVSpoof5"
META_DIR = Path(__file__).parent.parent / "dataset_meta" / DATASET_NAME


def parse_args():
    parser = argparse.ArgumentParser(description="Create group labels for ASV5 Attacks (one group per attacker)")
    parser.add_argument("--split", default="test", help="Split name; meta file {split}.txt (default: test)")
    parser.add_argument("--dataset_name", default=DATASET_NAME, help=f"Dataset name for output path (default: {DATASET_NAME})")
    parser.add_argument("--model_name", default="xlsr", help="Model name; output under group_asv5_attacks/{model_name}/{dataset}/{split} (default: xlsr)")
    parser.add_argument("--txt_file", help="Override meta path; if set, split/dataset_name can be inferred from path")
    return parser.parse_args()


def is_bonafide(attacker):
    return attacker == '-' or (isinstance(attacker, str) and attacker.lower() == 'bonafide')


def build_attacker_map(attackers_series):
    """Build ATTACKER_MAP: Bonafide ('-' or 'bonafide') gets 0, then other attackers sorted and assigned 1, 2, ..."""
    unique = attackers_series.unique()
    bonafide_keys = [a for a in unique if is_bonafide(a)]
    others = sorted(a for a in unique if not is_bonafide(a))
    ordered = bonafide_keys + others
    return {a: i for i, a in enumerate(ordered)}


def extract_names(txt_file):
    """Extract dataset_name and split_name from path (e.g. .../dataset_meta/ASVSpoof5/test.txt)."""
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

    if args.txt_file:
        txt_file = Path(args.txt_file)
        if not txt_file.is_file():
            print(f"Error: File not found: {txt_file}", file=sys.stderr)
            sys.exit(1)
        dn, sn = extract_names(txt_file)
        dataset_name = args.dataset_name or dn or DATASET_NAME
        split_name = args.split or sn
    else:
        txt_file = META_DIR / f"{args.split}.txt"
        if not txt_file.is_file():
            print(f"Error: Meta file not found: {txt_file}", file=sys.stderr)
            sys.exit(1)
        dataset_name = args.dataset_name
        split_name = args.split

    if not split_name:
        print("Error: Could not determine split name.", file=sys.stderr)
        sys.exit(1)

    output_dir = Path(__file__).parent / args.model_name / dataset_name / split_name
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(txt_file, sep='\t', header=None, names=['uttid', 'dataset_name', 'speaker', 'attacker', 'label'])
    ATTACKER_MAP = build_attacker_map(df['attacker'])
    GROUP_NAMES = {label: ("Bonafide" if is_bonafide(attacker) else attacker) for attacker, label in ATTACKER_MAP.items()}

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
