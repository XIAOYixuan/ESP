# Visualize Neurons

Given a neurons.json file, visualize the neurons.

## Input Format

A json file, documenting the group neurons. 
```json
{
    "layer_idx+1": {
        "group_name": [neuron_idx1, neuron_idx2, ...]
    },
    ...
}
```

## Output 

It should generate a 2D heatmap for each group, with the x-axis being the neuron index, and the y-axis being the layer index. 
If the neuron is included for that group, the value should be 1, otherwise 0.

## Usage

```bash
python analysis/visualize_neurons.py --neurons path/to/neurons.json [--n_layer 24] [--n_token 4096]
```

Parameters:
- `--neurons`: Path to neurons.json file (required)
- `--n_layer`: Number of layers (default: 24)
- `--n_token`: Number of tokens/neurons per layer (default: 4096)

Output:
1. A 2D heatmap for each group, saved under neurons.json's parent directory
Naming:
{group_name}.png
2. Also store the matrix as a numpy array, named {group_name}.npy


Example:
```bash
python analysis/visualize_neurons.py --neurons groups/group_authenticity/xlsr/ASVSpoof19/dev/group_neurons.json
```
The output will be saved under groups/group_authenticity/xlsr/ASVSpoof19/dev/visualize_neurons/

or with custom layer and token counts:
```bash
python analysis/visualize_neurons.py --neurons groups/group_authenticity/xlsr/ASVSpoof19/dev/group_neurons.json --n_layer 24 --n_token 4096
```

or 
```bash
python analysis/visualize_neurons.py --neurons groups/group_authenticity/xlsr/ASVSpoof19/dev/upset_plot/unique_group_neurons.json
```
The output will be saved under groups/group_authenticity/xlsr/ASVSpoof19/dev/upset_plot/
