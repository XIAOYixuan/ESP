# Create groups from the group neurons 

Algorithm description can be found in the document [pn_fn_frontend_explain.md](../docs/pn_fn_frontend_explain.md).

This document describes the format of the `group_labels.csv` and `group_names.csv` files, and the groups we plan to study.

## Groups

### Group Authenticity

See [group_authenticity/README.md](group_authenticity/README.md) for documentation on the Bonafide vs Spoof group.

### Group Silence

See [group_silence/README.md](group_silence/README.md) for documentation on the Silence group.

## Output format

The group info for a given dataset must be stored in the following sub dir:
.../model_name/dataset_name/split/

Under the split dir, there should be two files:
- group_labels.csv
- group_names.csv

group_labels.csv should have the following columns:
```
sample_id,group_labels
```

group_names.csv should have the following columns:
```
group_labels,group_name
```

For detailed format specifications and example files, see:
- [Group Labels Documentation](../data/examples/README.md#group-labels)