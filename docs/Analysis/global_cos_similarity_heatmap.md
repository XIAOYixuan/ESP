# Global Cosine Similarity Heatmap

## Idea

Calculate the cosine similarity between the global representation matrix and the global representation matrix of the other model.

## Input

1. global_info.pkl 
2. global_representation_matrix.npy

Format is introduced in the [global_representation.md](global_representation.md) document.

## Output

A heatmap of the cosine similarity between the global ids.

Shape: [n_items, n_items]

output to the dir `analysis/global_cos_similarity_heatmap/{model_name}/`

## Usage

```bash
python analysis/global_cos_similarity_heatmap.py --model_name xlsr
python analysis/global_cos_similarity_heatmap.py --model_name xlsr --groups group_silence group_attacks
python analysis/global_cos_similarity_heatmap.py --model_name xlsr --groups groups/group_silence groups/group_attacks
```

1. model_name: the model name, default is xlsr
2. groups: optional list of group types (e.g. group_silence, group_attacks), not group labels (e.g. voiced, unvoiced). If set, only plot the heatmap for those rows/cols. Figure filename prefix is `'-'.join(groups)` (e.g. `group_silence-group_attacks.png`). Group names may be passed with a `groups/` prefix (e.g. `groups/group_silence`); the script strips that prefix before matching and for the filename.