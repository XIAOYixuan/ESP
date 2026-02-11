#!/usr/bin/env python3
"""
Generate UpSet plot to visualize overlap between group labels.

This script reads a group_neurons.json file and creates:
1. An UpSet plot showing overlaps between groups for each layer
2. A JSON file with unique group neurons for each layer
"""

import json
import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning, module="upsetplot")
from upsetplot import from_memberships, UpSet
import matplotlib.pyplot as plt


def create_upset_plot_for_layer(layer_data, layer_name, output_path):
    """
    Create an UpSet plot for a single layer.
    
    Args:
        layer_data: Dictionary mapping group_name to list of neuron indices
        layer_name: Name of the layer (for title)
        output_path: Path to save the plot
    """
    # Prepare data for UpSet plot
    # Each neuron can belong to multiple groups
    neuron_to_groups = {}
    all_neurons = set()
    
    for group_name, neuron_list in layer_data.items():
        for neuron_idx in neuron_list:
            all_neurons.add(neuron_idx)
            if neuron_idx not in neuron_to_groups:
                neuron_to_groups[neuron_idx] = []
            neuron_to_groups[neuron_idx].append(group_name)
    
    # Create membership list for UpSet
    memberships = []
    for neuron_idx in sorted(all_neurons):
        groups = sorted(neuron_to_groups[neuron_idx])
        memberships.append(tuple(groups))
    
    # Create UpSet plot
    if len(memberships) > 0:
        upset_data = from_memberships(memberships)
        upset = UpSet(upset_data, subset_size='count', show_counts=True, sort_by='cardinality')
        fig = plt.figure(figsize=(12, 8))
        upset.plot(fig=fig)
        plt.suptitle(f'Layer {layer_name}: Group Neuron Overlaps', y=1.02, fontsize=14)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        # Create empty plot if no data
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.text(0.5, 0.5, f'No group neurons found for Layer {layer_name}', 
                ha='center', va='center', fontsize=14)
        ax.set_title(f'Layer {layer_name}: Group Neuron Overlaps')
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()


def get_unique_group_neurons(layer_data):
    """
    Get unique group neurons (neurons that belong to only one group) for a layer.
    
    Args:
        layer_data: Dictionary mapping group_name to list of neuron indices
    
    Returns:
        Dictionary mapping group_name to list of unique neuron indices
    """
    # Count how many groups each neuron belongs to
    neuron_counts = {}
    for group_name, neuron_list in layer_data.items():
        for neuron_idx in neuron_list:
            if neuron_idx not in neuron_counts:
                neuron_counts[neuron_idx] = []
            neuron_counts[neuron_idx].append(group_name)
    
    # Find neurons that belong to only one group
    unique_neurons = {}
    for neuron_idx, groups in neuron_counts.items():
        if len(groups) == 1:
            group_name = groups[0]
            if group_name not in unique_neurons:
                unique_neurons[group_name] = []
            unique_neurons[group_name].append(neuron_idx)
    
    # Sort neuron indices for each group
    for group_name in unique_neurons:
        unique_neurons[group_name] = sorted(unique_neurons[group_name])
    
    return unique_neurons


def main():
    parser = argparse.ArgumentParser(
        description='Generate UpSet plot to visualize overlap between group labels'
    )
    parser.add_argument(
        'input_json',
        type=str,
        help='Path to group_neurons.json file'
    )
    args = parser.parse_args()
    
    input_path = Path(args.input_json)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    # Read the JSON file
    with open(input_path, 'r') as f:
        group_neurons = json.load(f)
    
    # Determine output directory
    # Input path format: {working_dir}/groups/{group_dir}/{dataset_name}/{split_name}/group_neurons.json
    # Output should be: {working_dir}/groups/{group_dir}/{dataset_name}/{split_name}/upset_plot/
    input_dir = input_path.parent
    output_dir = input_dir / 'upset_plot'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each layer
    unique_group_neurons = {}
    
    for layer_name, layer_data in group_neurons.items():
        # Create UpSet plot for this layer
        plot_path = output_dir / f'upset_plot_layer_{layer_name}.png'
        create_upset_plot_for_layer(layer_data, layer_name, plot_path)
        
        # Get unique group neurons for this layer
        unique_group_neurons[layer_name] = get_unique_group_neurons(layer_data)
    
    # Create the main plot (upset_plot.png)
    # Use the first layer as the main plot, or create a summary if multiple layers
    first_layer_name = list(group_neurons.keys())[0]
    first_layer_data = group_neurons[first_layer_name]
    main_plot_path = output_dir / 'upset_plot.png'
    create_upset_plot_for_layer(first_layer_data, first_layer_name, main_plot_path)
    
    # Save unique group neurons
    unique_neurons_path = output_dir / 'unique_group_neurons.json'
    with open(unique_neurons_path, 'w') as f:
        json.dump(unique_group_neurons, f, indent=2)
    
    print(f"UpSet plots saved to: {output_dir}")
    print(f"Unique group neurons saved to: {unique_neurons_path}")


if __name__ == '__main__':
    main()
