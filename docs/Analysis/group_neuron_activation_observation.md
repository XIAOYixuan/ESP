# Group Neuron Activation Observation

Idea: similar to the original paper, we analyze the activation situation of the group neurons.

We need the P_group(neuron|token) matrix, provided by the python script `compute_p_group.py`.

Input:
- P_group(neuron|token) matrix, shape [num_group, num_layers, n_tokens, n_neurons]

## Heatmap

Script name: `group_neuron_activation_heatmap.py`

X-axis: neuron index
Y-axis: token index
Value: P_group(neuron|token)

Script parameters:
- (default 1st arg) input: path to the dir that contains the P_group(neuron|token) matrix, format can be found in the [p_group.pkl format](../compute_p_group.md#output-format) document.
    - path format: {working_dir}/data/{group_name}/{dataset_name}/{split}
    - path example: {working_dir}/data/group_silence/ASVSpoof19/dev
- (default 2nd arg) layer index: 1, 2, ..., num_layers

Output:
Create a subdir named "group_neuron_activation/heatmap" under {working_dir}/data/{group_name}/{dataset_name}/{split}. Then save the heatmap with the layer index as the file name.
example: {working_dir}/data/group_silence/ASVSpoof19/dev/group_neuron_activation/heatmap/1.png, {working_dir}/data/group_silence/ASVSpoof19/dev/group_neuron_activation/heatmap/2.png, ...

Usage:
```bash
python group_neuron_activation_heatmap.py {working_dir}/data/group_silence/ASVSpoof19/dev 1
```

## Histogram

Script name: `group_neuron_activation_histogram.py`

X-axis: neuron index
Y-axis: P_group(neuron|token)

Generate the probability of P_group(neuron|token) when a token id is given. By default, the neurons are sorted by the probability in descending order. Use the `--unsort` flag to preserve the original neuron order.

Script parameters:
- (default 1st arg) input: path to the dir that contains the P_group(neuron|token) matrix, format can be found in the [p_group.pkl format](../compute_p_group.md#output-format) document.
    - path format: {working_dir}/data/{group_name}/{dataset_name}/{split}
    - path example: {working_dir}/data/group_silence/ASVSpoof19/dev
- (-l) layer index: 1, 2, ..., num_layers
- (-t) token index: 0, 1, ..., n_tokens-1
- (--unsort) optional flag: if set, neurons are not sorted (preserves original order). When used, the output filename will include `_unsort` suffix.

Output:
Create a subdir named "group_neuron_activation/histogram" under {working_dir}/data/{group_name}/{dataset_name}/{split}. Then save the histogram with the layer index and token index as the file name.
- Default (sorted): {working_dir}/data/group_silence/ASVSpoof19/dev/group_neuron_activation/histogram/1_0.png, {working_dir}/data/group_silence/ASVSpoof19/dev/group_neuron_activation/histogram/1_1.png, ...
- With --unsort flag: {working_dir}/data/group_silence/ASVSpoof19/dev/group_neuron_activation/histogram/1_0_unsort.png, {working_dir}/data/group_silence/ASVSpoof19/dev/group_neuron_activation/histogram/1_1_unsort.png, ...

Usage:
```bash
# Default (sorted)
python analysis/group_neuron_activation_histogram.py {working_dir}/data/group_silence/ASVSpoof19/dev -l 1 -t 0

# Unsorted (preserves original neuron order)
python analysis/group_neuron_activation_histogram.py {working_dir}/data/group_silence/ASVSpoof19/dev -l 1 -t 0 --unsort
```