#!/usr/bin/env python3
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--matrix1', required=True)
    parser.add_argument('--matrix2', required=True)
    parser.add_argument('--output_dir', required=True)
    args = parser.parse_args()
    
    matrix1 = np.load(args.matrix1)
    matrix2 = np.load(args.matrix2)
    
    if matrix1.shape != matrix2.shape:
        raise ValueError(f"Shape mismatch: {matrix1.shape} != {matrix2.shape}")
    
    p1, p2 = Path(args.matrix1), Path(args.matrix2)
    d1, g1 = f'{p1.parent.parent.parent.name}-{p1.parent.parent.name}', p1.stem
    d2, g2 = f'{p2.parent.parent.parent.name}-{p2.parent.parent.name}', p2.stem
    
    similarities = []
    for i in range(matrix1.shape[0]):
        a, b = matrix1[i].astype(bool), matrix2[i].astype(bool)
        inter, union = np.sum(a & b), np.sum(a | b)
        similarities.append(float(inter / union) if union > 0 else 0.0)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f'{d1}-{g1}-{d2}-{g2}.json'
    
    with open(output_path, 'w') as f:
        json.dump({
            'dataset1': d1, 'group_label1': g1,
            'dataset2': d2, 'group_label2': g2,
            'similarities': similarities,
            'num_layers': len(similarities)
        }, f, indent=2)
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(range(1, len(similarities) + 1), similarities)
    for i, (bar, sim) in enumerate(zip(bars, similarities)):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{sim:.3f}', ha='center', va='bottom', fontsize=8)
    plt.xlabel('Layer Index')
    plt.ylabel('Jaccard Similarity')
    plt.title(f'{d1}-{g1} vs {d2}-{g2}')
    plt.grid(True, axis='y')
    plt.savefig(output_path.with_suffix('.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f'Saved: {output_path.resolve()}')
    print(f'Saved: {output_path.with_suffix(".png").resolve()}')


if __name__ == '__main__':
    main()
