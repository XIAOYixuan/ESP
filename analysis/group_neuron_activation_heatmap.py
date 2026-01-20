#!/usr/bin/env python3

import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_dir', type=str)
    parser.add_argument('layer', type=int)
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    layer_idx = args.layer - 1
    
    p_group_path = input_dir / 'p_group.pkl'
    with open(p_group_path, 'rb') as f:
        data = pickle.load(f)
    
    p_group = data['p_group']
    group_names = data['group_names']
    
    num_groups, num_layers, n_tokens, n_neurons = p_group.shape
    
    if layer_idx < 0 or layer_idx >= num_layers:
        raise ValueError(f"Layer index {args.layer} is out of range [1, {num_layers}]")
    
    output_dir = input_dir / 'group_neuron_activation' / 'heatmap'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for group_idx in range(num_groups):
        group_data = p_group[group_idx, layer_idx, :, :]
        
        fig, ax = plt.subplots(figsize=(12, 8))
        im = ax.imshow(group_data, aspect='auto', cmap='viridis', interpolation='nearest')
        ax.set_xlabel('Neuron Index')
        ax.set_ylabel('Token Index')
        ax.set_title(f'Group: {group_names[group_idx]["group_name"]}, Layer: {args.layer}')
        plt.colorbar(im, ax=ax, label='P_group(neuron|token)')
        
        output_path = output_dir / f'{args.layer}.png'
        if num_groups > 1:
            output_path = output_dir / f'{args.layer}_group{group_idx}.png'
        
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()


if __name__ == '__main__':
    main()
