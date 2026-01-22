#!/usr/bin/env python3

import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_dir', type=str)
    parser.add_argument('-l', '--layer', type=int, required=True)
    parser.add_argument('-t', '--token', type=int, required=True)
    parser.add_argument('--unsort', action='store_true', help='Do not sort probabilities (default: sorted)')
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    layer_idx = args.layer - 1
    token_idx = args.token
    
    p_group_path = input_dir / 'p_group.pkl'
    with open(p_group_path, 'rb') as f:
        data = pickle.load(f)
    
    p_group = data['p_group']
    group_names = data['group_names']
    
    num_groups, num_layers, n_tokens, n_neurons = p_group.shape
    
    if layer_idx < 0 or layer_idx >= num_layers:
        raise ValueError(f"Layer index {args.layer} is out of range [1, {num_layers}]")
    
    if token_idx < 0 or token_idx >= n_tokens:
        raise ValueError(f"Token index {args.token} is out of range [0, {n_tokens-1}]")
    
    output_dir = input_dir / 'group_neuron_activation' / 'histogram'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for group_idx in range(num_groups):
        probabilities = p_group[group_idx, layer_idx, token_idx, :]
        
        if args.unsort:
            probs_to_plot = probabilities
        else:
            sorted_indices = np.argsort(probabilities)[::-1]
            probs_to_plot = probabilities[sorted_indices]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(np.arange(len(probs_to_plot)), probs_to_plot, width=1.0)
        ax.set_ylabel('P_group(neuron|token)')
        ax.set_title(f'Group: {group_names[group_idx]["group_name"]}, Layer: {args.layer}, Token: {args.token}')
        ax.grid(True, alpha=0.3)
        
        suffix = '_unsort' if args.unsort else ''
        output_path = output_dir / f'{args.layer}_{args.token}{suffix}.png'
        if num_groups > 1:
            output_path = output_dir / f'{args.layer}_{args.token}_group{group_idx}{suffix}.png'
        
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()


if __name__ == '__main__':
    main()
