#!/usr/bin/env python3
import argparse
import ast
import csv
from pathlib import Path
from typing import Tuple

from tqdm import tqdm
import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", type=str, required=True)
    parser.add_argument("--b", type=str, required=True)
    return parser.parse_args()

def get_group_names(path: Path) -> pd.DataFrame:
    return pd.read_csv(path / "group_names.csv")

def combine_group_labels(path_a: Path, 
                         path_b: Path, 
                         names_a: pd.DataFrame, 
                         names_b: pd.DataFrame, 
                         out_dir: Path):
    labels_a = pd.read_csv(path_a / "group_labels.csv")
    labels_b = pd.read_csv(path_b / "group_labels.csv")

    if len(labels_a) != len(labels_b):
        raise ValueError(f"Number of rows in labels_a and labels_b should be the same: {len(labels_a)} != {len(labels_b)}")

    def convert_to_array(label):
        if isinstance(label, str):
            return np.array(ast.literal_eval(label))
        return np.array(label) if not isinstance(label, np.ndarray) else label
    
    labels_a['group_labels'] = labels_a['group_labels'].apply(convert_to_array)
    labels_b['group_labels'] = labels_b['group_labels'].apply(convert_to_array)
    
    with open(out_dir / "group_labels.csv", 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['sample_id', 'group_labels'])
        for i in tqdm(range(len(labels_a))):
            sample_id = labels_a.iloc[i]['sample_id']
            label_a = labels_a.iloc[i]['group_labels']
            label_b = labels_b.iloc[i]['group_labels']
            combined = label_a * len(names_b) + label_b
            if isinstance(combined, np.ndarray):
                if combined.ndim == 0:
                    labels_str = str(int(combined))
                else:
                    labels_str = '[' + ','.join(map(str, combined)) + ']'
            else:
                labels_str = str(combined)
            writer.writerow([sample_id, labels_str])
    print(f"Combined group labels and saved to {out_dir / 'group_labels.csv'}")

def combine_group_names(path_a: Path, path_b: Path, out_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    names_a = get_group_names(path_a)
    names_b = get_group_names(path_b)

    # names_a
    # group_label,group_name
    # names_b
    # group_label,group_name
    combined = pd.merge(
        names_a[['group_name']].rename(columns={'group_name': 'group_name_a'}),
        names_b[['group_name']].rename(columns={'group_name': 'group_name_b'}),
        how='cross'
    )
    
    result = pd.DataFrame({
        'group_label': range(len(combined)),
        'group_name': combined['group_name_a'] + '::' + combined['group_name_b']
    })
    result.to_csv(out_dir / "group_names.csv", index=False)
    print(f"Combined group names and saved to {out_dir / 'group_names.csv'}")
    return result, names_a, names_b

def combine_groups(path_a: Path, path_b: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    result, names_a, names_b = combine_group_names(path_a, path_b, out_dir)
    combine_group_labels(path_a, path_b, names_a, names_b, out_dir)
    

def main():
    args = parse_args()
    path_a = Path(args.a)
    path_b = Path(args.b)

    # format: groups/{group_type}/{model_name}/{dataset_name}/{split_name}/
    if len(path_a.parts) < 5 or len(path_b.parts) < 5:
        raise ValueError("Path must have at least 5 components: group_type/model_name/dataset_name/split_name")
    group_type_a = path_a.parts[-4]
    model_name_a = path_a.parts[-3]
    dataset_name_a = path_a.parts[-2]
    split_name_a = path_a.parts[-1]
    model_name_b = path_b.parts[-3]
    cmp_a = "/".join(path_a.parts[-3:])
    cmp_b = "/".join(path_b.parts[-3:])
    if cmp_a != cmp_b:
        raise ValueError(f"Model/dataset/split of both paths must match: {cmp_a} != {cmp_b}")
    if model_name_a != model_name_b:
        raise ValueError(f"Model name must match: {model_name_a} != {model_name_b}")

    output_dir = Path(f"combinatorial_groups_AXB/{group_type_a}::{group_type_b}/{model_name_a}/{dataset_name_a}/{split_name_a}")

    combine_groups(path_a, path_b, output_dir)

if __name__ == "__main__":
    main()