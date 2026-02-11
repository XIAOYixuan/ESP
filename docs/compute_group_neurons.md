# How to compute group neurons?

This md describes how to compute group neurons.

Before using the corresponding script, we should have the P_group(neuron|token) matrix ready. How to get that matrix is described in the [compute_p_group.md](compute_p_group.md) document.

## Algorithm

The input is the P_group(neuron|token) matrix, shape [num_group, num_layers, n_tokens, n_neurons].

According to [pn_fn_frontend_explain.md](pn_fn_frontend_explain.md), there are three steps to compute the group neurons:
1. Get the activation indicator matrix:
    - P_group(neuron|token) > random_baseline
    - Shape: [num_group, num_layers, n_tokens, n_neurons]
    - Value True means the neuron is activated
    - The random_baseline calculation can be found in the [pn_fn_frontend_explain.md](pn_fn_frontend_explain.md).
2. Get the activation percentage matrix:
    - Sum over the tokens dimension, then divide by number of token types that exist in the group [num_group, num_layers, n_neurons]
3. Get the group neurons:
    - activated neurons > group_threshold
    - Shape: [num_group, num_layers, n_neurons]
    - Value True means the neuron is a group neuron

- compute: 24x500x4096 = 5120 0000
    - better to run on GPU

## Inputs

- p_group_dir: the dir has a p_group.pkl file
- device: --device cuda or --device cpu, default is cuda

## Outputs
- a json file with the group neurons for each group and layer, the file name is group_neurons.json and saved under the p_group_dir
- the activation percentage matrix, shape [num_group, num_layers, n_neurons]

The format is described in [Group Neurons Documentation](../data/examples/README.md#group-neurons)

## Usage

```bash
python compute_group_neurons.py p_group_dir 
```

A more complete example:
```bash
python compute_group_neurons.py group_silence/xlsr/ASVSpoof19/dev 
```

