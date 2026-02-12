#!/usr/bin/env python3
"""
Compute P_group(neuron|token) parallelly using GPU-optimized approach.

This implements the optimized algorithm described in [compute_p_group.md](docs/compute_p_group.md):
1. Get neuron_count matrix [num_groups, num_layers, n_tokens, n_neurons]
2. Get token_count matrix [num_groups, num_layers, n_tokens, 1]
3. Normalize to get P_group(neuron|token)
"""
from typing import Any, Dict, Optional
import pickle
import ast
from pathlib import Path
from typing import Union
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def load_group_labels(group_labels_path: Path) -> Dict[str, Union[int, np.ndarray]]:
    df = pd.read_csv(group_labels_path)
    group_labels_dict = {}
    for _, row in df.iterrows():
        sample_id = str(row['sample_id'])
        group_label = row['group_labels']
        # list of ids, e.g., "[0, 1, 2]"
        if isinstance(group_label, str) and group_label.startswith('['):
            group_label = ast.literal_eval(group_label)
            group_labels_dict[sample_id] = np.array(group_label, dtype=np.int64)
        else:
            group_labels_dict[sample_id] = int(group_label)
    return group_labels_dict


def validate_indices(
    sample_id: str,
    group_flat: torch.Tensor,
    layer_flat: torch.Tensor,
    token_flat: torch.Tensor,
    neuron_flat: torch.Tensor,
    num_groups: int,
    num_layers: int,
    n_tokens: int,
    n_neurons: int
) -> None:
    """
    Validate that all indices are within their expected ranges.
    
    Args:
        sample_id: Sample identifier for error messages
        group_flat: Flattened group indices tensor
        layer_flat: Flattened layer indices tensor
        token_flat: Flattened token indices tensor
        neuron_flat: Flattened neuron indices tensor
        num_groups: Expected number of groups (exclusive upper bound)
        num_layers: Expected number of layers (exclusive upper bound)
        n_tokens: Expected number of tokens (exclusive upper bound)
        n_neurons: Expected number of neurons (exclusive upper bound)
    
    Raises:
        ValueError: If any indices are out of range
    """
    if torch.any(group_flat < 0) or torch.any(group_flat >= num_groups):
        invalid_groups = group_flat[(group_flat < 0) | (group_flat >= num_groups)]
        raise ValueError(
            f"Sample {sample_id}: Invalid group indices found. "
            f"Expected range [0, {num_groups-1}], but found values: {invalid_groups.unique().cpu().tolist()}"
        )
    
    if torch.any(layer_flat < 0) or torch.any(layer_flat >= num_layers):
        invalid_layers = layer_flat[(layer_flat < 0) | (layer_flat >= num_layers)]
        raise ValueError(
            f"Sample {sample_id}: Invalid layer indices found. "
            f"Expected range [0, {num_layers-1}], but found values: {invalid_layers.unique().cpu().tolist()}"
        )
    
    if torch.any(token_flat < 0) or torch.any(token_flat >= n_tokens):
        invalid_tokens = token_flat[(token_flat < 0) | (token_flat >= n_tokens)]
        raise ValueError(
            f"Sample {sample_id}: Invalid token indices found. "
            f"Expected range [0, {n_tokens-1}], but found values: {invalid_tokens.unique().cpu().tolist()}"
        )
    
    if torch.any(neuron_flat < 0) or torch.any(neuron_flat >= n_neurons):
        invalid_neurons = neuron_flat[(neuron_flat < 0) | (neuron_flat >= n_neurons)]
        raise ValueError(
            f"Sample {sample_id}: Invalid neuron indices found. "
            f"Expected range [0, {n_neurons-1}], but found values: {invalid_neurons.unique().cpu().tolist()}"
        )

def can_fast_load(chosen_neurons_table_path: Path) -> Optional[Path]:
    """Check if the path also exist in /dev/shm"""
    # format: ../{model_name}/{dataset}/{partition}/chosen_neurons_table.pkl
    model_name, dataset, partition = chosen_neurons_table_path.parts[-4:-1]
    shm_path = Path(f"/dev/shm/{model_name}/{dataset}/{partition}/chosen_neurons_table.pkl")
    print(f"Checking if {shm_path} exists...")
    if shm_path.exists():
        return shm_path
    return None

def compute_p_group(
    chosen_neurons_data: Dict[str, Any],
    group_dir: Path,
    device: str = 'cuda'
) -> np.ndarray:
    metadata = chosen_neurons_data['metadata']
    samples = chosen_neurons_data['samples']
    num_layers = metadata['num_layers']
    n_tokens = metadata['n_tokens']
    n_neurons = metadata['n_neurons']
    tau = metadata['tau']

    group_labels_path = group_dir / 'group_labels.csv'
    group_names_path = group_dir / 'group_names.csv'

    # prompt if both *.csv does not exist
    if not (group_labels_path.exists() and group_names_path.exists()):
        raise FileNotFoundError(f"group_labels.csv and group_names.csv not found in {group_dir}")
    
    group_labels_dict = load_group_labels(group_labels_path)
    group_names_df = pd.read_csv(group_names_path)
    num_groups = len(group_names_df)
    
    device_obj = torch.device(device)
    neuron_count = torch.zeros(
        num_groups, num_layers, n_tokens, n_neurons,
        dtype=torch.int64, device=device_obj
    )
    
    for sample_data in tqdm(samples):
        sample_id = sample_data['sample_id']
        
        if sample_id not in group_labels_dict:
            raise ValueError(f"Sample {sample_id} not found in group_labels.csv")
        
        group_label = group_labels_dict[sample_id]
        
        topk_indices = torch.from_numpy(sample_data['topk_indices']).to(device_obj)  # [L, T, tau]
        token_sequence = torch.from_numpy(sample_data['token_sequence']).to(device_obj)  # [T]

        L, T, _ = topk_indices.shape
        
        # create index using broadcasting
        # group index: [1, 1, 1] -> [L, T, tau]
        if isinstance(group_label, (int, np.integer)):
            group_index = torch.full((L, T, tau), int(group_label), device=device_obj, dtype=torch.long)
        else:
            if len(group_label) != T:
                raise ValueError(f"Sample {sample_id}: {T} frames but {len(group_label)} group labels")
            group_index = torch.from_numpy(group_label).to(device_obj).long().view(1, -1, 1).expand(L, -1, tau)
        
        # layer index: [L, 1, 1]-> [L, T, tau]
        layer_index = torch.arange(L, device=device_obj, dtype=torch.long).view(-1, 1, 1).expand(-1, T, tau)
        
        # token index: [1, T, 1] -> [L, T, tau]
        token_index = token_sequence.long().view(1, -1, 1).expand(L, -1, tau)
        
        # neuron index: already [L, T, tau]
        neuron_index = topk_indices.long()
        
        group_flat = group_index.flatten()
        layer_flat = layer_index.flatten()
        token_flat = token_index.flatten()
        neuron_flat = neuron_index.flatten()

        # some ugly func call to check the range of the indices
        validate_indices(
            sample_id=sample_id,
            group_flat=group_flat,
            layer_flat=layer_flat,
            token_flat=token_flat,
            neuron_flat=neuron_flat,
            num_groups=num_groups,
            num_layers=num_layers,
            n_tokens=n_tokens,
            n_neurons=n_neurons
        )
        
        # Compute linear indices: group * (L * n_tokens * n_neurons) + 
        #                          layer * (n_tokens * n_neurons) + 
        #                          token * n_neurons + neuron
        index_matrix = (
            group_flat * num_layers * n_tokens * n_neurons +
            layer_flat * n_tokens * n_neurons +
            token_flat * n_neurons +
            neuron_flat
        )
        
        ones = torch.ones(index_matrix.shape[0], device=device_obj, dtype=torch.int64)
        neuron_count.view(-1).index_add_(0, index_matrix, ones)
        
    # compute token_count: sum over neurons
    token_count = neuron_count.sum(dim=-1, keepdim=True)  # [num_groups, num_layers, n_tokens, 1]
    token_count = token_count / tau
    
    # Normalize: P_group(neuron|token) = neuron_count / token_count
    p_group = neuron_count.float() / token_count.float()
    
    # corner case: set to 0 where token_count is 0
    p_group = p_group.masked_fill_(token_count == 0, 0.0)
    
    # Extract token_count for layer 0 only and reshape to [num_groups, n_tokens]
    token_count_single_layer = token_count[:, 0, :, 0].cpu().numpy()  # [num_groups, n_tokens]
    
    return p_group.cpu().numpy(), token_count_single_layer


def save_p_group(
    p_group: np.ndarray,
    output_path: Path,
    group_names_df: pd.DataFrame,
    metadata: Dict
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    save_dict = {
        'metadata': metadata,
        'group_names': group_names_df.to_dict('records'),
        'p_group': p_group
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(save_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print(f"Saved P_group to {output_path}")


def save_token_count(
    token_count: np.ndarray,
    output_path: Path,
    group_names_df: pd.DataFrame,
    metadata: Dict
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    save_dict = {
        'metadata': metadata,
        'group_names': group_names_df.to_dict('records'),
        'token_count': token_count
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(save_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print(f"Saved token_count to {output_path}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'chosen_neurons_table_path',
        type=str,
    )
    parser.add_argument(
        'group_dir',
        type=str,
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
    )
    
    args = parser.parse_args()
    
    chosen_neurons_table_path = Path(args.chosen_neurons_table_path)
    group_dir = Path(args.group_dir)
    output_path = group_dir / 'p_group.pkl'

    print(f"Loading chosen_neurons_table from {chosen_neurons_table_path}...")
    shm_path = can_fast_load(chosen_neurons_table_path)
    if shm_path is not None:
        print(f"Fast loading from {shm_path}...")
        with open(shm_path, 'rb') as f:
            data = pickle.load(f)
    else:
        with open(chosen_neurons_table_path, 'rb') as f:
            data = pickle.load(f)
    print(f"Loading chosen_neurons_table done.")

    metadata = data['metadata']
    group_names_df = pd.read_csv(group_dir / 'group_names.csv')

    print(f"Computing P_group(neuron|token) on {args.device}...")
    p_group, token_count = compute_p_group(
        chosen_neurons_data=data,
        group_dir=group_dir,
        device=args.device
    )
    
    print(f"P_group shape: {p_group.shape}")
    print(f"P_group dtype: {p_group.dtype}")
    print(f"P_group range: [{p_group.min():.6f}, {p_group.max():.6f}]")
    
    save_p_group(p_group, output_path, group_names_df, metadata)
    
    token_count_path = group_dir / 'group_token_count.pkl'
    save_token_count(token_count, token_count_path, group_names_df, metadata)
    
    print("Done!")


if __name__ == '__main__':
    main()
