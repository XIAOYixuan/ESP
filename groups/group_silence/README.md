# Group Silence: voiced vs unvoiced

Unvoiced id: 0
Voiced id: 1

In this group, each sample has only one group label, either "unvoiced" or "voiced".

## Input Format

The label can be found in a tsv file with the following format:
```
uttid \t audio_path 
```

It also accepts a pkl file which implies after processed by an SSL model, what's the final length of the audio.
The pkl is called the "Chosen Neuron Table" in the [pn_fn_frontend_explain.md](../../docs/pn_fn_frontend_explain.md) document.

The `saved_data` contains a list of dicts (`sample_data`), and for each `sample_data`, it contains the following keys:
- `sample_id`: the sample id
- `token_sequence`: the token sequence
- `topk_indices`: the topk indices

The length of the `token_sequence` is the number of frames in the audio.

## Output Format
- `group_labels.csv`: Contains sample_id and group_label columns
- `group_names.csv`: Contains group_label and group_name columns mapping 0->unvoiced, 1->voiced

In this group, the group label is frame-wise. For detailed format specifications and example files, see:
- [Group Labels Documentation](../../data/examples/README.md#group-labels)

## Algorithm

Preprocessing:
- We create a dictionary to map the sample_id to the num of frames using the pkl file, it's called `utt2frames`

1. From the tsv file, we can load the raw audio, then we use the `trim_silence` function to find which part has been trimmed. Those values are considered as unvoiced. The `trim_silence` function uses librosa's `trim` function.
    - Notice that the `trim` function from librosa can return the index
    ```python
    y_trimmed : np.ndarray, shape=(..., m)
        The trimmed signal
    index : np.ndarray, shape=(2,)
        the interval of ``y`` corresponding to the non-silent region:
        ``y_trimmed = y[index[0]:index[1]]`` (for mono) or
        ``y_trimmed = y[:, index[0]:index[1]]`` (for stereo).
    ```
    - Also, all audio is mono.
2. Then we align the length of the raw audio to the num of frames using the `utt2frames` dictionary.
    - We need very simple evenly sampling strategy to align the length of the raw audio to the num of frames.
    - e.g., if the raw singles have the label [0, 0, 1, 1, 0, 0], and the num of frames is half of the length of the raw audio, then the aligned singles should have the label [0, 1, 0].
3. Then we can generate the group label for each frame.

## Usage

Basic usage:
```bash
python group_silence.py /path/to/dataset_meta/ASVSpoof19/test.tsv /path/to/chosen_neurons_table.pkl
```

The output files will be saved under `group_silence/{model_name}/{dataset_name}/{split_name}/`
The dataset name can be automatically extracted from the tsv path: `.../dataset_meta/{dataset_name}/{split_name}.tsv`
Otherwise, the user should provide the dataset name and split name as arguments.

Example usage:
```bash
python group_silence.py /path/to/dataset_meta/ASVSpoof19/test.tsv /path/to/chosen_neurons_table.pkl --dataset_name ASVSpoof19 --split_name test
```