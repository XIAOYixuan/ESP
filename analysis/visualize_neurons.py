#!/usr/bin/env python3
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--neurons', required=True, help='Path to neurons.json file')
    parser.add_argument('--n_layer', type=int, default=24, help='Number of layers (default: 24)')
    parser.add_argument('--n_token', type=int, default=4096, help='Number of tokens/neurons per layer (default: 4096)')
    args = parser.parse_args()
    
    with open(args.neurons, 'r') as f:
        data = json.load(f)
    
    all_groups = set()
    
    for layer_data in data.values():
        for group, neurons in layer_data.items():
            all_groups.add(group)
    
    neurons_path = Path(args.neurons)
    parent_dir = neurons_path.parent
    
    if parent_dir.name in ['upset_plot']:
        output_dir = parent_dir
    else:
        output_dir = parent_dir / 'visualize_neurons'
    
    output_dir.mkdir(exist_ok=True)
    
    for group in sorted(all_groups):
        matrix = np.zeros((args.n_layer, args.n_token), dtype=int)
        
        for layer_key, layer_data in data.items():
            layer_idx = int(layer_key) - 1  # Convert from 1-indexed to 0-indexed
            if 0 <= layer_idx < args.n_layer and group in layer_data:
                for neuron_idx in layer_data[group]:
                    if 0 <= neuron_idx < args.n_token:
                        matrix[layer_idx, neuron_idx] = 1
        
        plt.figure(figsize=(12, max(6, args.n_layer * 0.5)))
        plt.imshow(matrix, aspect='auto', cmap='YlOrRd', interpolation='nearest')
        plt.colorbar(label='Neuron Included')
        plt.xlabel('Neuron Index')
        plt.ylabel('Layer Index')
        plt.title(f'Neuron Heatmap: {group}')
        plt.yticks(range(args.n_layer), range(1, args.n_layer + 1))
        
        output_path = output_dir / f'{group}.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'Saved: {output_path}')
        
        npy_path = output_dir / f'{group}.npy'
        np.save(npy_path, matrix)
        print(f'Saved: {npy_path}')


if __name__ == '__main__':
    main()
