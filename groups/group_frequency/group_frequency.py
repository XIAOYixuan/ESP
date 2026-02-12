#!/usr/bin/env python3
"""Create group_labels.csv and group_names.csv for frame-level frequency binning."""

import argparse
import csv
import pickle
import sys
from pathlib import Path

import librosa
import numpy as np
from tqdm import tqdm

SR = 16000
N_FFT = 512
HOP_LENGTH = 160
MAX_FREQ_HZ = 8000


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create group labels and names for frame-level frequency bins"
    )
    parser.add_argument(
        "tsv_file",
        type=str,
    )
    parser.add_argument(
        "pkl_file",
        type=str,
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--split_name",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="xlsr",
    )
    parser.add_argument(
        "--n_bins",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Z-score factor: bin is active if energy > mean + alpha * std. Default 0.5.",
    )
    return parser.parse_args()


def extract_dataset_name(tsv_file_path):
    # format: .../dataset_meta/{dataset_name}/{split_name}.tsv
    path = Path(tsv_file_path)
    parts = path.parts
    try:
        idx = parts.index("dataset_meta")
        if idx + 1 < len(parts):
            return parts[idx + 1] or None
    except ValueError:
        pass
    return None


def extract_split_name(tsv_file_path):
    # format: .../dataset_meta/{dataset_name}/{split_name}.tsv
    path = Path(tsv_file_path)
    return path.stem or None


def load_utt2frames(pkl_file):
    with open(pkl_file, "rb") as f:
        data = pickle.load(f)
    utt2frames = {}
    for sample_data in tqdm(data["samples"], desc="Loading utt2frames"):
        sample_id = sample_data["sample_id"]
        num_frames = len(sample_data["token_sequence"])
        utt2frames[sample_id] = num_frames
    return utt2frames


def stft_log_magnitude(audio):
    """
    Compute log-magnitude spectrogram. Frequency range 0--MAX_FREQ_HZ.
    Returns: log_spec [n_freq, n_time]
    """
    # spec: [n_fft//2+1, n_time]
    spec = np.abs(librosa.stft(audio, n_fft=N_FFT, hop_length=HOP_LENGTH))
    n_freq, n_time = spec.shape
    freq_res = SR / N_FFT
    max_bin = int(MAX_FREQ_HZ / freq_res)
    if max_bin >= n_freq:
        max_bin = n_freq - 1
    spec = spec[: max_bin + 1, :]
    # log_spec: [n_freq, n_time]
    log_spec = np.log(spec + 1e-10)
    return log_spec


def spectral_whitening(log_spec):
    """Subtract per-frame mean (spectral tilt) from log-spectrum. [n_freq, n_time] -> same shape."""
    # log_spec: [n_freq, n_time]
    mean_per_frame = log_spec.mean(axis=0, keepdims=True)
    return log_spec - mean_per_frame


def bin_pooling(flat_spec, n_bins):
    """
    Pool frequency axis into n_bins bands; max energy per band per frame.
    flat_spec: [n_freq, n_time]. Returns: [n_bins, n_time].
    """
    n_freq, n_time = flat_spec.shape
    bin_size = n_freq // n_bins
    energy = np.zeros((n_bins, n_time), dtype=flat_spec.dtype)
    for i in range(n_bins):
        start = i * bin_size
        end = (i + 1) * bin_size if i < n_bins - 1 else n_freq
        energy[i, :] = np.max(flat_spec[start:end, :], axis=0)
    return energy


def adaptive_labeling_zscore(energy, alpha):
    """
    For each time frame: multi-hot = 1 where energy > mean + alpha * std.
    energy: [n_bins, n_time]. Returns: pattern_ids [n_time], each in 0..2^n_bins-1.
    """
    n_bins, n_time = energy.shape
    mean_per_time = energy.mean(axis=0)
    std_per_time = energy.std(axis=0)
    std_per_time = np.maximum(std_per_time, 1e-10)
    threshold = mean_per_time + alpha * std_per_time
    multi_hot = energy > threshold
    pattern_ids = np.zeros(n_time, dtype=np.int64)
    for i in range(n_bins):
        pattern_ids += (multi_hot[i].astype(np.int64)) << i
    return pattern_ids


def align_to_frames(pattern_ids, num_frames):
    """Map pattern_ids (one per STFT frame) to num_frames by nearest-neighbor."""
    n_stft = len(pattern_ids)
    if n_stft == 0:
        return np.zeros(num_frames, dtype=np.int64)
    if num_frames == 0:
        return np.array([], dtype=np.int64)
    indices = np.round(
        np.linspace(0, n_stft - 1, num_frames)
    ).astype(np.int64)
    return pattern_ids[indices]


def frames_to_pattern_ids(audio_path, n_bins, alpha):
    """
    Run full pipeline: load audio -> STFT -> log -> whitening -> bin pool -> z-score -> pattern IDs.
    Returns 1D array of pattern IDs (one per STFT frame).
    """
    audio, _ = librosa.load(audio_path, sr=SR, mono=True)
    log_spec = stft_log_magnitude(audio)
    flat_spec = spectral_whitening(log_spec)
    # energy: [n_bins, n_time]
    energy = bin_pooling(flat_spec, n_bins)
    pattern_ids = adaptive_labeling_zscore(energy, alpha)
    return pattern_ids


def process_sample(audio_path, num_frames, n_bins, alpha):
    """Compute frame-level group labels for one sample; align to num_frames."""
    pattern_ids = frames_to_pattern_ids(audio_path, n_bins, alpha)
    aligned = align_to_frames(pattern_ids, num_frames)
    return aligned.tolist()


def main():
    args = parse_args()

    tsv_file = Path(args.tsv_file).resolve()
    pkl_file = Path(args.pkl_file).resolve()

    dataset_name = args.dataset_name or extract_dataset_name(str(tsv_file))
    if not dataset_name:
        print(
            "Error: Could not extract dataset_name from path. Use --dataset_name.",
            file=sys.stderr,
        )
        sys.exit(1)

    split_name = args.split_name or extract_split_name(str(tsv_file))
    if not split_name:
        print(
            "Error: Could not extract split_name from path. Use --split_name.",
            file=sys.stderr,
        )
        sys.exit(1)

    output_dir = Path(__file__).resolve().parent / args.model_name / dataset_name / split_name
    output_dir.mkdir(parents=True, exist_ok=True)

    utt2frames = load_utt2frames(str(pkl_file))

    tsv_entries = []
    with open(tsv_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            tsv_entries.append((parts[0], str(Path(parts[1]).resolve())))

    samples = []
    for uttid, audio_path in tqdm(tsv_entries, desc="Processing samples"):
        if uttid not in utt2frames:
            print(f"Warning: {uttid} not in pkl, skipping", file=sys.stderr)
            continue
        num_frames = utt2frames[uttid]
        try:
            group_labels = process_sample(
                audio_path, num_frames, args.n_bins, args.alpha
            )
            samples.append((uttid, group_labels))
        except Exception as e:
            print(f"Error processing {uttid}: {e}", file=sys.stderr)
            continue

    group_labels_path = output_dir / "group_labels.csv"
    with open(group_labels_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "group_labels"])
        for uttid, group_labels in samples:
            labels_str = "[" + ",".join(map(str, group_labels)) + "]"
            writer.writerow([uttid, labels_str])

    n_patterns = 2 ** args.n_bins
    group_names_path = output_dir / "group_names.csv"
    with open(group_names_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_label", "group_name"])
        for pid in range(n_patterns):
            name = format(pid, f"0{args.n_bins}b")
            writer.writerow([pid, name])

    print(f"Created group_labels.csv and group_names.csv in {output_dir}")
    print(f"Processed {len(samples)} samples, n_bins={args.n_bins}, patterns 0..{n_patterns - 1}")


if __name__ == "__main__":
    main()
