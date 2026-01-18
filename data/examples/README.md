# Example Chosen Neurons Table

This directory contains an example script to generate a sample `chosen_neurons_table.pkl` file that demonstrates the expected format.

## Format Specification

The `chosen_neurons_table.pkl` file must be a pickle file containing a dictionary with the following structure:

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

### Field Descriptions

- **metadata.num_layers**: Number of transformer layers in the SSL model
- **metadata.n_tokens**: Vocabulary size (number of unique token IDs)
- **metadata.n_neurons**: Number of neurons (hidden units) per layer
- **metadata.tau**: Number of top-k neurons selected per frame (typically `round(n_neurons * 0.01)`)
- **samples[].sample_id**: Unique identifier for each audio sample (must match IDs in `group_labels.csv`)
- **samples[].token_sequence**: Token sequence for the sample, shape `[T]` where T is the number of frames
- **samples[].topk_indices**: Top-k neuron indices for each layer and frame, shape `[L, T, tau]` where:
  - L = number of layers
  - T = number of frames (must match length of `token_sequence`)
  - tau = number of top-k neurons

## Generate Example File

Run the example script to generate a sample file:

```bash
python create_example_chosen_neurons_table.py
```

This will create `example_chosen_neurons_table.pkl` in this directory.

## Group Labels Format Examples

This directory also contains example files demonstrating the format for group labels:

- **`group_labels_samplewise.csv`**: Example of sample-wise labels (one label per audio sample)
- **`group_labels_framewise.csv`**: Example of frame-wise labels (one label per audio frame)
- **`group_names.csv`**: Example mapping of group label IDs to group names

See the main [README.md](../../README.md) for usage instructions.

## Documentation

For detailed information about the chosen neurons table format and how it's generated, see:
- [Property Neuron Frontend Explanation](../../docs/pn_fn_frontend_explain.md)
