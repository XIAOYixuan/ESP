# Frame-Level Frequency Binning Algorithm

This method generates multi-label vectors for audio frames to identify active frequency bands. It normalizes spectral energy and applies adaptive statistical thresholds to ensure both high and low frequency activities are detected equally.

## Input Format

The label can be found in a tsv file with the following format:
```
uttid \t audio_path
```

It also accepts a pkl file which indicates, after processing by an SSL model, the final length of the audio (number of frames per sample).
The pkl is called the "Chosen Neuron Table" in the [pn_fn_frontend_explain.md](../../docs/pn_fn_frontend_explain.md) document.

The `saved_data` contains a list of dicts (`sample_data`), and for each `sample_data`, it contains the following keys:
- `sample_id`: the sample id
- `token_sequence`: the token sequence
- `topk_indices`: the topk indices

The length of the `token_sequence` is the number of frames in the audio.

## Output Format

- `group_labels.csv`: Contains sample_id and group_label columns (frame-level: each row is one frame, group_label is the pattern ID 0–(2^n_bins − 1)).
- `group_names.csv`: Contains group_label and group_name columns mapping each pattern ID to a name (e.g. the bin pattern or ID).

For detailed format specifications and example files, see:
- [Group Labels Documentation](../../data/examples/README.md#group-labels)

## Usage

Basic usage:
```bash
python group_frequency.py /path/to/dataset_meta/ASVSpoof19/test.tsv /path/to/chosen_neurons_table.pkl
```

The output files will be saved under `group_frequency/{model_name}/{dataset_name}/{split_name}/`
The dataset name can be automatically extracted from the tsv path: `.../dataset_meta/{dataset_name}/{split_name}.tsv`
Otherwise, the user should provide the dataset name and split name as arguments.

**Arguments:**
- `--n_bins`: Number of frequency bins. The frequency range is always 0–8 kHz (assuming 16 kHz sampling rate). Default is 8. The user can set it to e.g. 4 for coarser bands.

Example usage:
```bash
python group_frequency.py /path/to/dataset_meta/ASVSpoof19/test.tsv /path/to/chosen_neurons_table.pkl --dataset_name ASVSpoof19 --split_name test
```

Example with 4 bins:
```bash
python group_frequency.py /path/to/dataset_meta/ASVSpoof19/test.tsv /path/to/chosen_neurons_table.pkl --n_bins 4
```

## Algorithm Steps

preprocessing: we need to first normalize the energy distribution, otherwise the the low-freq bands are always picked since it might have higher energy.
labelling:
- the core is how to define whether a bin is active
  - if it's higher than the mead
  - why don't use threhsold: because for some frames, the energy might be lower (e.g., acoustic background noise/plosives vs vowels)
  - so we need to do some adaptive labeling

steps:
- we get the stft and take the log
- we can perform spetral whitening
- then we divide the freq into n different bins, and calculate the max energy values for each bin
- labeling: for each frame, we calculate the mean and std, activated bins are those with energy > mean + alpha * std (now it's set to 0.5)

## Encoding: Bins and Pattern ID

The number of bins is set by `--n_bins` (default 8). The frequency range is always 0–8 kHz (Nyquist at 16 kHz sampling rate).

* **Bins (n_bins=8)**: 8 bands in 1 kHz steps: 0–1 kHz (bin 0), 1–2 kHz (bin 1), …, 7–8 kHz (bin 7). Pattern ID range: 0–255 (2^8 combinations).
* **Bins (n_bins=4)**: 4 bands in 2 kHz steps: 0–2 kHz (bin 0), 2–4 kHz (bin 1), 4–6 kHz (bin 2), 6–8 kHz (bin 3). Pattern ID range: 0–15 (2^4 combinations).
* **Pattern ID**: The multi-hot vector is encoded as an integer. Bit *i* = 1 means bin *i* is chosen (LSB = bin 0, MSB = bin (n_bins−1)). There are 2^n_bins possible combinations.
* **Example (n_bins=8)**: 7 = 0b00000111 → bits 0, 1, 2 set → bins 0, 1, 2 (lowest three bands: 0–1 kHz, 1–2 kHz, 2–3 kHz).