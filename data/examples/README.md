# Example Data Files

This directory contains example files and scripts demonstrating the expected formats for property neuron computation data structures.

## Table of Contents

- [Chosen Neurons Table](#chosen-neurons-table)
- [Group Labels](#group-labels)
  - [Sample-wise Labels](#sample-wise-labels)
  - [Frame-wise Labels](#frame-wise-labels)
  - [Group Names](#group-names)
- [Group Neurons](#group-neurons)
- [Documentation](#documentation)

## Chosen Neurons Table

The chosen neurons table stores top-k neuron activations for each frame across all layers.

### Format

The `chosen_neurons_table.pkl` file is a pickle file containing:

```python
{
    'metadata': {
        'num_layers': int,      # Number of layers in the model
        'n_tokens': int,        # Number of unique tokens
        'n_neurons': int,      # Number of neurons per layer
        'tau': int,             # Number of top-k neurons selected (optional)
        'num_samples': int      # Number of samples (optional)
    },
    'samples': [
        {
            'sample_id': str,                    # Sample identifier
            'token_sequence': np.ndarray,        # Shape: [T], dtype: uint16
            'topk_indices': np.ndarray           # Shape: [L, T, tau], dtype: uint16
        },
        ...
    ]
}
```

**Key Fields:**
- `metadata.num_layers`: Number of transformer layers
- `metadata.n_tokens`: Vocabulary size
- `metadata.n_neurons`: Number of neurons per layer
- `metadata.tau`: Top-k neurons per frame (typically `round(n_neurons * 0.01)`)
- `samples[].sample_id`: Unique identifier (must match IDs in `group_labels.csv`)
- `samples[].token_sequence`: Token sequence, shape `[T]` where T = number of frames
- `samples[].topk_indices`: Top-k neuron indices, shape `[L, T, tau]` where L = layers, T = frames, tau = top-k count

### Generate Example

```bash
python create_example_chosen_neurons_table.py
```

This creates `example_chosen_neurons_table.pkl` in this directory.

## Group Labels

Group labels categorize samples or frames into groups. Labels can be **sample-wise** (one label per sample) or **frame-wise** (one label per frame).

**Note**: The `sample_id` values in `group_labels.csv` must match the `sample_id` values in the `chosen_neurons_table.pkl` file.

### Sample-wise Labels

Format for `group_labels.csv` with one group label per sample:

```csv
sample_id,group_label
0,0
1,1
2,2
```

**Example file**: `group_labels_samplewise.csv`

### Frame-wise Labels

Format for `group_labels.csv` with a list of group labels for each frame:

```csv
sample_id,group_labels
0,[0,1,2]
1,[1,2,3]
2,[2,3,4]
```

**Example file**: `group_labels_framewise.csv`

### Group Names

The `group_names.csv` file maps group label IDs to group names:

```csv
group_label,group_name
0,bonafide
1,spoof
```

**Example file**: `group_names.csv`

## Group Neurons

The group neurons JSON file stores identified group neurons for each layer and group.

### Format

The `group_neurons.json` file structure:

```json
{
    "layer_idx+1": {
        "group_name": [neuron_idx1, neuron_idx2, ...]
    },
    ...
}
```

**Key Fields:**
- `layer_idx+1`: Layer index as string (1-indexed, so layer 0 → "1")
- `group_name`: Group name (must match values in `group_names.csv`)
- `neuron_idx`: List of neuron indices (0-indexed) for this layer and group

**Example:**
```json
{
    "1": {
        "bonafide": [6, 7, 8],
        "spoof": [3, 4, 5]
    },
    "2": {
        "bonafide": [10, 11, 20],
        "spoof": [1, 2, 9]
    }
}
```

**Example file**: `example_group_neurons.json`

## Documentation

For detailed information about the computation pipeline and how these formats are used, see:
- [Property Neuron Frontend Explanation](../../docs/pn_fn_frontend_explain.md)

For usage instructions, see the main [README.md](../../README.md).
