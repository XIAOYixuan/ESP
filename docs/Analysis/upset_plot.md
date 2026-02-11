# UpSet Plot

The idea is to visualize the overlap between the group labels.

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

## Usage

```bash
python upset_plot.py {working_dir}/groups/{group_dir}/{model_name}/{dataset_name}/{split_name}/group_neurons.json
```

Output:
1. 'upset_plot.png': the main plot
2. 'unique_group_neurons.json': the unique group neurons for each layer

They should be saved under {working_dir}/groups/{group_dir}/{model_name}/{dataset_name}/{split_name}/upset_plot/
The output will be a png file, named `upset_plot.png`.