#!/usr/bin/env python3
"""
Compute group neurons from P_group(neuron|token) matrix.

This implements the algorithm described in the document [compute_group_neurons.md](docs/compute_group_neurons.md):
1. Get activation indicator matrix: P_group(neuron|token) > random_baseline
2. Get activation percentage matrix: Sum over tokens, divide by number of token types in the group
3. Get group neurons: activated neurons > group_threshold

Outputs: group_neurons.json and activation_percentage.npy [num_groups, num_layers, n_neurons].
"""

import pickle
import json
import warnings
from pathlib import Path
import numpy as np
import torch
import argparse


def compute_group_neurons(
    p_group_dir: Path,
    device: str = 'cuda',
    random_baseline_parameter: float = 0.01,
    group_threshold: float = 0.8
):
    """
    Compute group neurons from P_group(neuron|token) matrix.
    
    Args:
        p_group_dir: Directory containing p_group.pkl file
        device: Device to use ('cuda' or 'cpu')
        random_baseline_parameter: Parameter for random baseline (default: 0.01)
        group_threshold: Threshold for group neurons (default: 0.8)
    
    Returns:
        Tuple of (group_neurons_dict, activation_percentage_np).
        group_neurons_dict: group neurons in the format:
        {
            "layer_idx+1": {
                "group_name": [neuron_idx1, neuron_idx2, ...]
            },
            ...
        }
        activation_percentage_np: [num_groups, num_layers, n_neurons] float array.
    """
    p_group_path = p_group_dir / 'p_group.pkl'
    with open(p_group_path, 'rb') as f:
        data = pickle.load(f)
    group_token_count_path = p_group_dir / 'group_token_count.pkl'
    with open(group_token_count_path, 'rb') as f:
        group_token_count_data = pickle.load(f)
    # [num_groups, n_tokens]
    group_token_count = group_token_count_data['token_count']
    # [num_groups, n_tokens]
    group_token_exists = group_token_count > 0
    
    p_group = data['p_group']
    group_names = data['group_names']
    metadata = data['metadata']
    
    n_neurons = metadata['n_neurons']
    num_layers = metadata['num_layers']
    num_groups = p_group.shape[0]
    
    group_label_to_name = {item['group_label']: item['group_name'] for item in group_names}
    
    device_obj = torch.device(device)
    p_group_tensor = torch.from_numpy(p_group).to(device_obj)

    if torch.isnan(p_group_tensor).any():
        raise ValueError("p_group_tensor contains NaN values. Results would be invalid.")

    # [num_groups]
    group_total_token = np.sum(group_token_exists, axis=-1)
    group_total_token = torch.from_numpy(group_total_token).float().to(device_obj)
    if (group_total_token == 0).any():
        zero_count = (group_total_token == 0).sum().item()
        warnings.warn(
            f"group_total_token is 0 for {zero_count} group(s). "
            "Activation percentage will be set to 0 for those groups to avoid division by zero.",
            UserWarning,
            stacklevel=2,
        )
    # [num_groups, 1, 1]; clamp to avoid division by zero
    group_total_token = group_total_token.unsqueeze(-1).unsqueeze(-1).clamp(min=1.0)

    random_baseline = round(n_neurons * random_baseline_parameter) / n_neurons

    # shape: [num_groups, num_layers, n_tokens, n_neurons]
    indicator_matrix = p_group_tensor > random_baseline
    # shape: [num_groups, num_layers, n_neurons]
    activation_percentage = indicator_matrix.sum(dim=2).float() / group_total_token
    # shape: [num_groups, num_layers, n_neurons] bool
    group_neurons = activation_percentage > group_threshold
    
    group_neurons_np = group_neurons.cpu().numpy()
    activation_percentage_np = activation_percentage.cpu().numpy()

    result = {}
    for layer_idx in range(num_layers):
        layer_key = str(layer_idx + 1)
        result[layer_key] = {}
        
        for group_idx in range(num_groups):
            group_name = group_label_to_name[group_idx]
            neuron_indices = np.where(group_neurons_np[group_idx, layer_idx, :])[0].tolist()
            result[layer_key][group_name] = neuron_indices

    return result, activation_percentage_np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'p_group_dir',
        type=str,
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
    )
    parser.add_argument(
        '--random-baseline-parameter',
        type=float,
        default=0.01,
    )
    parser.add_argument(
        '--group-threshold',
        type=float,
        default=0.8,
    )
    
    args = parser.parse_args()
    
    p_group_dir = Path(args.p_group_dir)
    
    if not (p_group_dir / 'p_group.pkl').exists():
        raise FileNotFoundError(f"p_group.pkl not found in {p_group_dir}")
    print(f"Computing group neurons on {args.device}...")

    if not (p_group_dir / 'group_token_count.pkl').exists():
        raise FileNotFoundError(f"group_token_count.pkl not found in {p_group_dir}")
    
    group_neurons, activation_percentage = compute_group_neurons(
        p_group_dir=p_group_dir,
        device=args.device,
        random_baseline_parameter=args.random_baseline_parameter,
        group_threshold=args.group_threshold
    )

    group_neurons_path = p_group_dir / 'group_neurons.json'
    with open(group_neurons_path, 'w') as f:
        json.dump(group_neurons, f, indent=2)
    print(f"Saved group neurons to {group_neurons_path}")

    activation_percentage_path = p_group_dir / 'activation_percentage.npy'
    np.save(activation_percentage_path, activation_percentage)
    print(f"Saved activation percentage matrix to {activation_percentage_path}")

    print("Done!")


if __name__ == '__main__':
    main()
