# Group ASV19 Attacks: One Group per Algorithm

For ASVSpoof19, each attack algorithm is a separate group. Unlike `group_attacks`, there is no grouping by type (TTS/VC/Hybrid); all algorithms A01–A19 are covered individually, plus Bonafide.

```yaml
Bonafide id: 0
A01 id: 1
A02 id: 2
A03 id: 3
A04 id: 4
A05 id: 5
A06 id: 6
A07 id: 7
A08 id: 8
A09 id: 9
A10 id: 10
A11 id: 11
A12 id: 12
A13 id: 13
A14 id: 14
A15 id: 15
A16 id: 16
A17 id: 17
A18 id: 18
A19 id: 19
```

In this group, each sample has exactly one group label: the attack algorithm (A01–A19) or Bonafide.

## Input Format

The label can be found in a txt file with the following format:
```
uttid \t dataset_name \t speaker \t attacker \t label
```

In ASVSpoof19, the attacker column contains the algorithm code (A01–A19) or `-` for bonafide.

## Usage

```bash
python group_asv19_attacks.py /path/to/dataset_meta/ASVSpoof19/dev.txt
```

The output files will be saved under `group_asv19_attacks/{model_name}/{dataset_name}/{split_name}/`

The dataset name can be automatically extracted from the txt path: `.../dataset_meta/{dataset_name}/{split_name}.txt`

If automatic extraction fails, you can provide the dataset name and split name as arguments:

```bash
python group_asv19_attacks.py /path/to/dataset_meta/ASVSpoof19/dev.txt --dataset_name ASVSpoof19 --split_name dev
```

## Output Files

- `group_labels.csv`: Contains sample_id and group_labels columns
- `group_names.csv`: Contains group_label and group_name columns mapping 0→Bonafide, 1→A01, 2→A02, …, 19→A19
