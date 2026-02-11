#!/usr/bin/env python3
import argparse
import csv
import pickle
import sys
from pathlib import Path

import librosa
import numpy as np
from tqdm import tqdm

def parse_args():
    parser = argparse.ArgumentParser()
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
    return parser.parse_args()


def extract_dataset_name(tsv_file_path):
    # format: .../dataset_meta/{dataset_name}/{split_name}.tsv
    path = Path(tsv_file_path)
    parts = path.parts
    try:
        idx = parts.index("dataset_meta")
        if idx + 1 < len(parts):
            dataset_name = parts[idx + 1]
            if dataset_name:
                return dataset_name
    except ValueError:
        pass
    return None


def extract_split_name(tsv_file_path):
    # format: .../dataset_meta/{dataset_name}/{split_name}.tsv
    path = Path(tsv_file_path)
    split_name = path.stem
    if split_name:
        return split_name
    return None


def load_utt2frames(pkl_file):
    """Load pkl file and create mapping from sample_id to number of frames."""

    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    
    utt2frames = {}
    for sample_data in data['samples']:
        sample_id = sample_data['sample_id']
        num_frames = len(sample_data['token_sequence'])
        utt2frames[sample_id] = num_frames
    
    return utt2frames


def align_labels(raw_labels, num_frames):
    # even sampling
    raw_len = len(raw_labels)
    if raw_len == 0:
        return []
    
    aligned = []
    for i in range(num_frames):
        # ori len / tgt len * i, then let's round
        j = int(round(i * raw_len / num_frames))
        j = min(j, raw_len - 1)
        aligned.append(int(raw_labels[j]))
    return aligned


def process_audio(audio_path, num_frames):
    audio, sr = librosa.load(audio_path, sr=16000, mono=True)
    
    trimmed_audio, index = librosa.effects.trim(
        y=audio,
        top_db=30,
        frame_length=1024,
        hop_length=256
    )
    
    raw_labels = np.zeros(len(audio), dtype=int)
    raw_labels[index[0]:index[1]] = 1
    
    aligned_labels = align_labels(raw_labels, num_frames)
    
    return aligned_labels


def main():
    args = parse_args()
    
    dataset_name = args.dataset_name
    if dataset_name is None:
        dataset_name = extract_dataset_name(args.tsv_file)
        if dataset_name is None:
            print("Error: Could not extract dataset_name from path. Please provide --dataset_name argument.", file=sys.stderr)
            sys.exit(1)
    
    split_name = args.split_name
    if split_name is None:
        split_name = extract_split_name(args.tsv_file)
        if split_name is None:
            print("Error: Could not extract split_name from path. Please provide --split_name argument.", file=sys.stderr)
            sys.exit(1)
    
    output_dir = Path(__file__).parent / args.model_name / dataset_name / split_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    utt2frames = load_utt2frames(args.pkl_file)

    # uttid <tab> audio_path 
    tsv_entries = []
    with open(args.tsv_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) < 2:
                continue
            uttid, audio_path = parts[0], parts[1]
            tsv_entries.append((uttid, audio_path))
    
    samples = []
    for uttid, audio_path in tqdm(tsv_entries, desc="Processing samples"):
        if uttid not in utt2frames:
            print(f"Warning: sample_id {uttid} not found in pkl file, skipping", file=sys.stderr)
            continue
        
        num_frames = utt2frames[uttid]
        # 0 vs 1, frame-wise
        group_labels = process_audio(audio_path, num_frames)
        samples.append((uttid, group_labels))
    
    group_labels_path = output_dir / "group_labels.csv"
    with open(group_labels_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['sample_id', 'group_labels'])
        for uttid, group_labels in samples:
            # Format as list string: [0,1,1]
            labels_str = '[' + ','.join(map(str, group_labels)) + ']'
            writer.writerow([uttid, labels_str])
    
    group_names_path = output_dir / "group_names.csv"
    with open(group_names_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['group_label', 'group_name'])
        writer.writerow([0, 'unvoiced'])
        writer.writerow([1, 'voiced'])
    
    print(f"Created group_labels.csv and group_names.csv in {output_dir}")
    print(f"Processed {len(samples)} samples")


if __name__ == "__main__":
    main()
