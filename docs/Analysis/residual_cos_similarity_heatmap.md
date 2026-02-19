# Residual Cosine Similarity Heatmap

## Idea

Some neurons are widely activated across all tokens, we want to focus on specific neurons, so we compute the residual between two representations 

We can view each representation as 

X[global_id] = common + dataset_shift[D] + group_label_effect[global_id]

We just want to compare the group_label_effect[global_id] between two representations. 

## Algorithm

If the group only has two labels, then we can easily get the group_label_effect by subtracting the common part from the two representations.

residualX = X[group_label_1] - X[group_label_2]

If there are more than two labels, we can use the following methods:

residualX = X[group_label_1] - weighted_mean(X for all other group_labels)

the above two is actually equivalent, it's one vs the rest, like exclusion operation.

Then we apply column z-score -> row L2 normalize -> cosine similarity. Similar to the [global_cos_similarity_heatmap.md](global_cos_similarity_heatmap.md). Implementation can be found in [analysis/residual_cos_similarity_heatmap.py](../analysis/residual_cos_similarity_heatmap.py).

### Weighted Mean

We don't simply compute the mean of the other group_labels, we use a weighted mean.

For utterance-wise group labels, the weighted mean for a group label i is defined by:
num_of_utterances_in_group_label_i / num_of_utterances_in_all_group_labels

For frame-wise group labels, the weighted mean for a group label i is defined by:
num_of_frames_in_group_label_i / num_of_frames_in_all_group_labels

The count is loaded from precomputed cache:
`analysis/group_label_distribution/group_label_distribution.pkl`.

Generate the cache first with:
`python analysis/group_label_distribution.py`

One can also find the int id to str meaning using the group_names.csv file, which is under the same dir as the group_labels.csv file.

### How to get all the group_ids corresponding to a group_label?

We can find the mapping between group_label and group_ids in the [global_info.pkl](global_representation.md#global-id-mapping).
So we need to loop over the global_info dataset, for each data, for each group_types, we perform the algorithm to extract the group_label specific representation.

## Output

A heatmap of the cosine similarity between the residual representations.

Shape: [n_items, n_items]. Values are rounded to 4 decimal places (%.4f).

Output directory: `analysis/residual_cos_similarity_heatmap/{model_name}/`

For each run the script writes three files with the same stem (e.g. `residual_cosine_similarity_heatmap` or `group_authenticity-group_silence` when using `--groups`):

- **`{stem}.png`** — Heatmap figure.
- **`{stem}.parquet`** — Similarity matrix as a pandas DataFrame. Has a `row_index` column (row labels); remaining columns use the same labels (column index). Values are float32, 4 decimals. Read with `pd.read_parquet(...)` to get row_index + similarity columns.
- **`{stem}.npy`** — Same matrix as NumPy array `[n_items, n_items]`, float32, 4 decimals.

## Usage

```bash
python analysis/residual_cos_similarity_heatmap.py --model_name xlsr
python analysis/residual_cos_similarity_heatmap.py --model_name xlsr --groups groups/group_silence groups/group_attacks
```

1. model_name: the model name, default is xlsr
2. groups: optional list of group types (e.g. group_silence, group_attacks), not group labels (e.g. voiced, unvoiced). If set, only plot the heatmap for those rows/cols. Figure filename prefix is `'-'.join(groups)` (e.g. `group_silence-group_attacks.png`). Group names may be passed with a `groups/` prefix (e.g. `groups/group_silence`); the script strips that prefix before matching and for the filename.