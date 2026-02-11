# Global Representation 

Idea: Build a unified representation for each 
```
global_id = (dataset D, split, group g, group_label l) 
```
e.g., 
```
(ASVSpoof19, dev, group_silence, unvoiced)
```

that has more info than a hard-thresholded group neuron set, so we can perform a more global comparison. 

The ultimate goal is to create a big matrix with the shape of [n_item, num_layers*num_neurons]

n_items = num_splits * num_different_groups_labels

In this way, we are able to perform cross datasets, cross groups analysis. Since all of them are in the same space.

## Main Steps

1. Global ID Mapping: Create a mapping between the global_id and its tuple
2. Extract the activation percentage matrix for each global_id


### Global ID Mapping

Input: 
1. path/to/groups: default is groups/

Steps:
1. Loop over all the groups dirs `groups/group_types/model_name/dataset/split/`
2. For each group dir, get the group_label and group_name using `group_labels.csv` and `group_names.csv`
3. Collect all the tuples and create mapping

Output: 

A big dictionary called global_info. 
```
global_info = {
    global_dict: ...,
    global_list: ...,
}
```
1. global_dict: a mapping between the global_id and its tuple
```
{
    # (dataset, split, group, group_name[str], group_label[int])
    (ASVSpoof19, dev, group_silence, unvoiced, 0): 0,
    (ASVSpoof19, dev, group_silence, voiced, 1): 1,  
    ...
}
```
2. global_list: a list of all the tuples, so we can map the global_id to its meta info

### Extract the activation percentage matrix for each global_id

Input:
1. global_info: the output of the Global ID Mapping
2. model name: default is xlsr

Steps:
1. Loop over all the model output dirs `groups/group_types/model_name/dataset/split/`
    - Each model has its own level (e.g. xlsr), so results for that model are under the group dir at `groups/group_types/model_name/dataset/split/`.
2. For each model output dir, load the activation percentage matrix from `activation_percentage.npy` [num_groups, num_layers, n_neurons]
3. Create a global representation matrix [n_items, num_layers*num_neurons]

Hint: we can use the global_list to know the group_label of the global_id, then using the group_label we can locate the [num_layers, n_neurons] in the activation percentage matrix.

Outputs:
1. global_representation_matrix: [n_items, num_layers*num_neurons]

## Output directory

Outputs are written under `analysis/global_representation/{model_name}/`, so each model has its own subdir (e.g. `analysis/global_representation/xlsr/`).

## Usage

```bash
python analysis/global_representation.py --model_name xlsr --groups path/to/groups
```

Default (from project root):
```bash
python analysis/global_representation.py
```

Outputs (under `analysis/global_representation/{model_name}/`):
1. `global_info.pkl`: pickle file with `global_dict` and `global_list`
2. `global_representation_matrix.npy`: array of shape [n_items, num_layers*num_neurons]
