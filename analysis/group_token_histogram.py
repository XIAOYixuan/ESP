#!/usr/bin/env python3

import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_dir', type=str) 
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    
    token_count_path = input_dir / 'group_token_count.pkl'
    if not token_count_path.exists():
        raise FileNotFoundError(f"group_token_count.pkl not found in {input_dir}")
    
    with open(token_count_path, 'rb') as f:
        data = pickle.load(f)
    
    token_count = data['token_count']
    group_names = data['group_names']
    
    # [num_groups, n_tokens] 
    num_groups, n_tokens = token_count.shape
    
    output_dir = input_dir / 'group_token_histogram'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for group_idx in range(num_groups):
        counts = token_count[group_idx, :]  # [n_tokens]
        
        token_indices = np.arange(n_tokens)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(token_indices, counts, width=1.0)
        ax.set_xlabel('Token Index')
        ax.set_ylabel('Count of the Token')
        ax.set_title(f'Group: {group_names[group_idx]["group_name"]}')
        ax.grid(True, alpha=0.3)
        
        output_path = output_dir / 'histogram.png'
        if num_groups > 1:
            output_path = output_dir / f'histogram_group{group_idx}.png'
        
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"Saved histogram to {output_path}")


if __name__ == '__main__':
    main()
