# Group Attacks: TTS vs VC vs Hybrid vs Bonafide

For ASVSpoof19
```yaml
TTS id: 0
VC id: 1
Hybrid id: 2
Bonafide id: 3
```

In this group, each sample has only one group label, either "TTS" or "VC".

## Input Format

The label can be found in a txt file with the following format:
```
uttid \t dataset_name \t speaker \t attacker \t label
```

In ASVSpoof19 dev set, the mapping between attacker and TTS/VC is:

```yaml
A01: TTS
A02: TTS
A03: TTS
A04: TTS
A05: VC
A06: VC
A07: TTS
A08: TTS
A09: TTS
A10: TTS
A11: TTS
A12: TTS
A13: Hybrid
A14: Hybrid
A15: Hybrid
A16: TTS
A17: VC
A18: VC
A19: VC
-: Bonafide
```

## Usage

```bash
python group_attacks.py /path/to/dataset_meta/ASVSpoof19/dev.txt
```

The output files will be saved under `group_attacks/{model_name}/{dataset_name}/{split_name}/`

The dataset name can be automatically extracted from the txt path: `.../dataset_meta/{dataset_name}/{split_name}.txt`

If automatic extraction fails, you can provide the dataset name and split name as arguments:

```bash
python group_attacks.py /path/to/dataset_meta/ASVSpoof19/dev.txt --dataset_name ASVSpoof19 --split_name dev
```

## Output Files

- `group_labels.csv`: Contains sample_id and group_labels columns
- `group_names.csv`: Contains group_label and group_name columns mapping 0->TTS, 1->VC, 2->Hybrid, 3->Bonafide