# Group Authenticity: Bonafide vs Spoof

Bonafide id: 0  
Spoof id: 1

In this group, each sample has only one group label, either "bonafide" or "spoof".

## Input Format

The label can be found in a txt file with the following format:
```
uttid \t dataset_name \t speaker \t attacker \t label
```

## Usage

The script `group_authenticity.py` will create the `group_labels.csv` and `group_names.csv` files from a given txt file.

Basic usage:
```bash
python group_authenticity.py /path/to/dataset_meta/ASVSpoof19/test.txt
```

The output files will be saved under `group_authenticity/{model_name}/{dataset_name}/{split_name}/`

The dataset name can be automatically extracted from the txt path: `.../dataset_meta/{dataset_name}/{split_name}.txt`

If automatic extraction fails, you can provide the dataset name and split name as arguments:

```bash
python group_authenticity.py /path/to/dataset_meta/ASVSpoof19/test.txt --dataset_name ASVSpoof19 --split_name test
```

## Output Files

- `group_labels.csv`: Contains sample_id and group_label columns
- `group_names.csv`: Contains group_label and group_name columns mapping 0->bonafide, 1->spoof
