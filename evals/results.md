# rerank-lab results

Dataset: **scifact** (test split), 300 queries, 5183 docs. Reranker: `Xenova/ms-marco-MiniLM-L-6-v2`. Hybrid alpha (dense weight), tuned on dev: **0.0**.

## Retrieval quality

| retriever | config | nDCG@10 | Recall@100 | MRR@10 | top-1 |
|---|---|--:|--:|--:|--:|
| BM25 | stage-1 only | 0.6625 | 0.8759 | 0.6310 | 0.5467 |
| BM25 | + rerank k=10 | 0.6677 | 0.8759 | 0.6457 | 0.5700 |
| BM25 | + rerank k=20 | 0.6819 | 0.8759 | 0.6533 | 0.5733 |
| BM25 | + rerank k=50 | 0.6817 | 0.8759 | 0.6554 | 0.5767 |
| BM25 | + rerank k=100 | 0.6798 | 0.8759 | 0.6523 | 0.5733 |
| dense | stage-1 only | 0.5064 | 0.8590 | 0.4666 | 0.3767 |
| dense | + rerank k=10 | 0.5816 | 0.8590 | 0.5659 | 0.5067 |
| dense | + rerank k=20 | 0.6159 | 0.8590 | 0.5946 | 0.5333 |
| dense | + rerank k=50 | 0.6562 | 0.8590 | 0.6309 | 0.5667 |
| dense | + rerank k=100 | 0.6712 | 0.8590 | 0.6419 | 0.5700 |
| hybrid | stage-1 only | 0.6625 | 0.8759 | 0.6310 | 0.5467 |
| hybrid | + rerank k=10 | 0.6677 | 0.8759 | 0.6457 | 0.5700 |
| hybrid | + rerank k=20 | 0.6819 | 0.8759 | 0.6533 | 0.5733 |
| hybrid | + rerank k=50 | 0.6817 | 0.8759 | 0.6554 | 0.5767 |
| hybrid | + rerank k=100 | 0.6798 | 0.8759 | 0.6523 | 0.5733 |

## Quality vs latency

| retriever | k | nDCG@10 | added rerank latency p50 (ms) | p95 (ms) |
|---|--:|--:|--:|--:|
| BM25 | 10 | 0.6677 | 267.54 | 326.88 |
| BM25 | 20 | 0.6819 | 497.85 | 616.56 |
| BM25 | 50 | 0.6817 | 1196.57 | 1426.81 |
| BM25 | 100 | 0.6798 | 2344.21 | 2943.65 |
| dense | 10 | 0.5816 | 267.54 | 326.88 |
| dense | 20 | 0.6159 | 497.85 | 616.56 |
| dense | 50 | 0.6562 | 1196.57 | 1426.81 |
| dense | 100 | 0.6712 | 2344.21 | 2943.65 |
| hybrid | 10 | 0.6677 | 267.54 | 326.88 |
| hybrid | 20 | 0.6819 | 497.85 | 616.56 |
| hybrid | 50 | 0.6817 | 1196.57 | 1426.81 |
| hybrid | 100 | 0.6798 | 2344.21 | 2943.65 |

## Latency

Measured on 50 queries. Machine: macOS-14.4.1-arm64-arm-64bit | arm | Python 3.12.12.

| stage | config | p50 (ms) | p95 (ms) | mean (ms) |
|---|---|--:|--:|--:|
| stage-1 | BM25 retrieve top-100 | 1.09 | 2.38 | 1.10 |
| stage-1 | dense retrieve top-100 | 0.36 | 0.38 | 0.36 |
| stage-1 | hybrid retrieve top-100 | 2.89 | 4.22 | 2.96 |
| stage-2 | rerank k=10 | 267.54 | 326.88 | 263.51 |
| stage-2 | rerank k=20 | 497.85 | 616.56 | 499.53 |
| stage-2 | rerank k=50 | 1196.57 | 1426.81 | 1215.21 |
| stage-2 | rerank k=100 | 2344.21 | 2943.65 | 2414.71 |

## Failure analysis

Configuration analysed: **BM25 + rerank k=20** (the best test nDCG@10).

Reranking broke a correct top-1 on **22 of 164** queries that stage-1 already had right at rank 1 (**13.4%**).

### 5 queries reranking made worse

| query_id | relevant doc(s) | stage-1 rank | rerank rank | nDCG@10 delta | reason |
|---|---|--:|--:|--:|---|
| `660` (Ivermectin is used to treat onchocerciasis.) | `1215116` (“Rapid-Impact Interventions”: How a Policy of Integrated Control for Africa's Neglected Tropical Diseases Could Benefit the Poor) | 1 | 12 | -1.0000 | cross-encoder moved the first relevant doc from rank 1 to 12 |
| `70` (Activation of PPM1D suppresses p53 function.) | `4414547` (Mosaic PPM1D mutations are associated with predisposition to breast and ovarian cancer), `5956380` (Exome sequencing identifies somatic gain-of-function PPM1D mutations in brainstem gliomas) | 1 | 16 | -1.0000 | cross-encoder moved the first relevant doc from rank 1 to 16 |
| `303` (DMRT1 is a sex-determining gene that is epigenet) | `4388470` (Somatic sex identity is cell-autonomous in the chicken) | 2 | 13 | -0.6309 | cross-encoder moved the first relevant doc from rank 2 to 13 |
| `198` (CCL19 is absent within dLNs.) | `2177022` (Immobilized chemokine fields and soluble chemokine gradients cooperatively shape migration patterns of dendritic cells.) | 1 | 5 | -0.6131 | cross-encoder moved the first relevant doc from rank 1 to 5 |
| `94` (Albendazole is used to treat lymphatic filariasi) | `1215116` (“Rapid-Impact Interventions”: How a Policy of Integrated Control for Africa's Neglected Tropical Diseases Could Benefit the Poor) | 1 | 5 | -0.6131 | cross-encoder moved the first relevant doc from rank 1 to 5 |

### 5 queries reranking fixed

| query_id | relevant doc(s) | stage-1 rank | rerank rank | nDCG@10 delta | reason |
|---|---|--:|--:|--:|---|
| `1382` (aPKCz causes tumour enhancement by affecting glu) | `17755060` (Control of Nutrient Stress-Induced Metabolic Reprogramming by PKCζ in Tumorigenesis) | 14 | 1 | +1.0000 | cross-encoder lifted the first relevant doc from rank 14 to 1 |
| `183` (Bone marrow cells contribute to adult macrophage) | `12827098` (Tissue-resident macrophages self-maintain locally throughout adult life with minimal contribution from circulating monocytes.) | 12 | 1 | +1.0000 | cross-encoder lifted the first relevant doc from rank 12 to 1 |
| `575` (In domesticated populations of Saccharomyces cer) | `10300888` (Domestication and Divergence of Saccharomyces cerevisiae Beer Yeasts) | 16 | 1 | +1.0000 | cross-encoder lifted the first relevant doc from rank 16 to 1 |
| `72` (Activator-inhibitor pairs are provided dorsally ) | `6076903` (Regulation of ADMP and BMP2/4/7 at Opposite Embryonic Poles Generates a Self-Regulating Morphogenetic Field) | 12 | 1 | +1.0000 | cross-encoder lifted the first relevant doc from rank 12 to 1 |
| `637` (Input from  mental and physical health care prof) | `25649714` (Mental health problems of homeless children and families: longitudinal study.) | 8 | 1 | +0.6845 | cross-encoder lifted the first relevant doc from rank 8 to 1 |
