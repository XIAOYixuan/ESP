# Matrix Similarity

Calculate Jaccard similarity per layer between two neuron matrices.

## Input Format

Are the output files from `visualize_neurons.py`
Format can be found in [visualize_neurons.md](visualize_neurons.md)

## Output

A JSON file containing per-layer Jaccard similarities between the two matrices.

## Usage

```bash
python analysis/matrix_similarity.py --matrix1 path/to/matrix1.npy --matrix2 path/to/matrix2.npy --output_dir path/to/output
```

The dataset name and group label are automatically inferred from the matrix paths.

**Path Format:**
Expected path structure: `.../{dataset}/{split}/visualize_neurons/{group_label}.npy`
or: `.../{dataset}/{split}/upset_plot/{group_label}.npy`

- Dataset name is inferred as `{dataset}-{split}` (e.g., `ASVSpoof19-dev`)
- Group label is inferred from the filename (e.g., `bonafide.npy` → `bonafide`)

Output:
1. A JSON file named `{dataset1}-{group_label1}-{dataset2}-{group_label2}.json`
2. The JSON contains:
   - `dataset1`, `group_label1`, `dataset2`, `group_label2`: Inferred from input paths
   - `similarities`: Array of Jaccard similarity values, one per layer
   - `num_layers`: Number of layers

Example:
```bash
python analysis/matrix_similarity.py \
    --matrix1 groups/group_authenticity/xlsr/ASVSpoof19/dev/visualize_neurons/bonafide.npy \
    --matrix2 groups/group_authenticity/xlsr/ASVSpoof19/test/visualize_neurons/bonafide.npy \
    --output_dir groups/group_authenticity/xlsr/ASVSpoof19/similarity
```

The output will be saved as:
`groups/group_authenticity/xlsr/ASVSpoof19/similarity/ASVSpoof19-dev-bonafide-ASVSpoof19-test-bonafide.json`
