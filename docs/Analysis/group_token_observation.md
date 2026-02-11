# Group Token Observation

Idea
- Study the token distribution across different group labels.

Histogram

X-axis: token index
Y-axis: count of the token

Script name: `group_token_histogram.py`

Script parameters:
- (default 1st arg) input: path to the dir that contains the group_token_count matrix, format can be found in the [group_token_count.pkl format](../compute_p_group.md#output-format) document.
    - path format: {working_dir}/data/{group_name}/{dataset_name}/{split}
    - path example: {working_dir}/data/group_silence/ASVSpoof19/dev

Note: The token_count matrix only contains data for layer 0, so no layer parameter is needed.

Output:
Create a subdir named "group_token_histogram" under {working_dir}/data/{group_name}/{dataset_name}/{split}. Then save the histogram with the file name.
example: {working_dir}/data/group_silence/ASVSpoof19/dev/group_token_histogram/histogram.png, {working_dir}/data/group_silence/ASVSpoof19/dev/group_token_histogram/histogram_group0.png, ...

Usage:
```bash
python analysis/group_token_histogram.py {working_dir}/data/group_silence/ASVSpoof19/dev
```

A more complete example:
```bash
python analysis/group_token_histogram.py groups/group_silence/xlsr/ASVSpoof19/dev
```