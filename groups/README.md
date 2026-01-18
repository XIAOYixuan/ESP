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
.../dataset_name/split/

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

Examples:

If the group label is sample-wise, then group_labels.csv has the following format, only one item for the attribute "group_labels" for each sample.
```csv
sample_id,group_labels
0,0
1,1
2,2
```

If the group label is frame-wise, then group_labels.csv has the following format, a list of group labels for the attribute "group_labels" for each frame.
```csv
sample_id,group_labels
0,[0,1,2]
1,[1,2,3]
2,[2,3,4]
```

The group_names.csv has the following format:
```csv
group_label, group_name
0,bonafide
1,spoof
```