# LLaGA Reproduction Results

Reproduction of LLaGA (ICML'24) node classification results using [LLMNodeBed](https://github.com/your-repo/LLMNodeBed) benchmark.

## Environment

- **Model**: Mistral-7B-Instruct-v0.2 (frozen, linear projection only)
- **Encoder**: RoBERTa embeddings
- **Setting**: Supervised 6:2:2 split (re_split=1)
- **Hardware**: 8x NVIDIA A100-SXM4-80GB
- **Dependencies**: torch==2.0.0, torch-geometric==2.5.0, transformers==4.42.4, scikit-learn==1.0.2

## 1. HO (Hopfield) Reproduction vs Paper

| Dataset   | Paper LLaGA | HO (Ours) | Diff   | Seeds |
|-----------|-------------|-----------|--------|-------|
| cora      | 87.55       | 89.13     | +1.58  | 10    |
| citeseer  | 76.73       | 78.31     | +1.58  | 10    |
| pubmed    | 90.28       | 89.97     | -0.31  | 4     |
| arxiv     | 74.49       | 75.76     | +1.27  | 1     |
| wikics    | 84.03       | 83.93     | -0.10  | 4     |
| instagram | 69.16       | 68.20     | -0.96  | 4     |

All results within +/-1.6% of the paper. WikiCS (-0.10) and PubMed (-0.31) nearly perfectly match.

## 2. HO vs ND (nd_mean=0) Comparison

ND uses explicit k-hop neighbor sampling (2-hop, sample_size=10, 111 tokens per node) with Laplacian positional encoding. Each neighbor is kept as an independent token (no mean pooling), matching the original LLaGA implementation.

| Dataset   | HO    | ND    | HO-ND  | Winner |
|-----------|-------|-------|--------|--------|
| cora      | 89.13 | 86.07 | +3.07  | **HO** |
| citeseer  | 78.31 | 78.78 | -0.47  | ~TIE   |
| pubmed    | 89.97 | 90.07 | -0.09  | ~TIE   |
| arxiv     | 75.76 | 76.17 | -0.41  | ~TIE   |
| wikics    | 83.93 | 83.42 | +0.51  | **HO** |
| instagram | 68.20 | 67.95 | +0.25  | ~TIE   |

**Summary**: HO wins 2, ND wins 0, Tie 4.

### Key Findings

1. **HO is clearly better only on cora (+3.07)** and marginally on wikics (+0.51).
2. **4 out of 6 datasets show no significant difference** between HO and ND (within +/-0.5%).
3. **ND without mean pooling is critical**: Using `nd_mean=1` (mean pooling 111 tokens into 1) degrades ND by 1-5% across datasets. The original LLaGA does NOT use mean pooling for ND.
4. **HO is more parameter-efficient**: HO uses only 5 tokens per node (hopfield_layers+1) vs ND's 111 tokens, making it ~22x faster with comparable or better accuracy.

### ND with vs without Mean Pooling

| Dataset   | ND (mean=0) | ND (mean=1) | Improvement |
|-----------|-------------|-------------|-------------|
| cora      | 86.07       | 85.06       | +1.01       |
| citeseer  | 78.78       | 78.34       | +0.44       |
| pubmed    | 90.07       | 84.84       | **+5.23**   |
| wikics    | 83.42       | 78.86       | **+4.56**   |
| instagram | 67.95       | 66.67       | +1.28       |

## Per-seed Results

### HO (Hopfield)

**Cora** (10 seeds): 85.1, 84.1, 89.8, 90.4, 86.3, 93.0, 90.6, 88.8, 92.1, 91.1 → **Avg: 89.13**

**Citeseer** (10 seeds): 75.1, 81.5, 77.3, 75.4, 72.7, 81.3, 74.8, 79.3, 82.8, 82.9 → **Avg: 78.31**

**PubMed** (4 seeds): 89.5, 89.8, 90.4, 90.3 → **Avg: 89.97**

**Arxiv** (1 seed): 75.8 → **Avg: 75.76**

**WikiCS** (4 seeds): 83.9, 83.4, 83.0, 85.3 → **Avg: 83.93**

**Instagram** (4 seeds): 68.3, 68.4, 67.8, 68.2 → **Avg: 68.20**

### ND (nd_mean=0)

**Cora** (10 seeds): 82.1, 82.1, 78.8, 85.1, 91.1, 88.2, 85.8, 89.1, 89.7, 88.8 → **Avg: 86.07**

**Citeseer** (10 seeds): 82.6, 74.3, 74.6, 76.0, 74.3, 76.7, 82.5, 81.3, 81.3, 84.2 → **Avg: 78.78**

**PubMed** (4 seeds): 90.4, 90.2, 89.9, 89.8 → **Avg: 90.07**

**Arxiv** (1 seed): 76.2 → **Avg: 76.17**

**WikiCS** (4 seeds): 82.2, 83.8, 83.6, 84.1 → **Avg: 83.42**

**Instagram** (4 seeds): 68.6, 67.2, 68.4, 67.5 → **Avg: 67.95**
