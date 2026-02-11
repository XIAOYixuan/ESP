# Combinatorial Groups AXB

Given two groups A and B, we perform Cartesian product of the two groups, and generate a new group AxB.

Group label documentation can be found in the document [group_labels.md](../data/examples/README.md#group-labels).

There are four possible scenarios:

1. A is sample-wise, B is sample-wise
2. A is sample-wise, B is frame-wise
3. A is frame-wise, B is sample-wise
4. A is frame-wise, B is frame-wise

# Group Names Construction

Group names construction is the same for all scenarios.
The new `grou_names.csv` file will be:
```csv
group_label,group_name
0, A1_B1
1, A1_B2
2. A1_B3
...
(n*m), An-1_Bm-1
```

Example:
For group A, it has the labels: bonafide, spoof
For group B, it has the labels: unvoiced, voiced
The new `group_names.csv` file will be:
```csv
group_label,group_name
0, bonafide_unvoiced
1, bonafide_voiced
2, spoof_unvoiced
3, spoof_voiced
```

# Group Labels Construction

Algorithm description:

The script combines `group_labels.csv` from group A and group B **row-by-row** using a Cartesian-product index mapping. It supports both **scalar** labels (sample-wise) and **list/array** labels (e.g., frame-wise) by applying the same formula element-wise.

- **Step 1 (load + parse)**: read `group_labels.csv` from A and B. Each row’s `group_labels` may be:
  - an integer (or numeric scalar), or
  - a string representation of a Python list like `[0, 1, 0]` (parsed via `ast.literal_eval`), which becomes a numpy array.
- **Step 2 (alignment checks)**:
  - A and B must have the **same number of rows** (same number of samples).
  - Rows are assumed to be in the **same order** in both files (the script does not join by `sample_id`).
- **Step 3 (Cartesian product mapping)**:
  - For each row \(i\), take labels \(a_i\) from A and \(b_i\) from B (each can be scalar or array-like).
  - Compute:
    - `combined_i = a_i * num_groups_B + b_i`
    - where `num_groups_B = len(group_names.csv of B)`.
  - If either side is array-like, numpy applies this **element-wise** (and will broadcast if shapes allow).
- **Step 4 (write output)**:
  - Write `group_labels.csv` with columns `sample_id,group_labels`.
  - If `combined_i` is scalar → write a single integer like `3`.
  - If `combined_i` is an array → write a list string like `[3,7,3]`.

# Usage

```bash
python combinatorial_groups_AXB/combine.py --a /path/to/group_a --b /path/to/group_b
```

Input:
- /path/to/group_a
- /path/to/group_b

Under these directory, there should be two files:
- group_labels.csv
- group_names.csv

The group path format is:
groups/{group_type}/{model_name}/{dataset_name}/{split_name}/

Output:
It creates a new directory with the naming format: group_AXB/{model_name}/{dataset_name}/{split_name}


Example:
```bash

python combinatorial_groups_AXB/combine.py --a groups/group_authenticity/xlsr/ASVSpoof19/dev --b groups/group_silence/xlsr/ASVSpoof19/dev
```

It creates a new directory `group_authenticity_silence/xlsr/ASVSpoof19/dev`
