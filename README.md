<img width="3741" height="2494" alt="martin-adams-a_PDPUPuNZ8-unsplash" src="https://github.com/user-attachments/assets/ad03a729-c9d7-4809-ba7f-0ed87d5a84d3" />

# facieslog

**Leave-one-well-out lithofacies classification from wireline logs using gradient-boosted trees and stratigraphic smoothing.**

Pulling physical core samples from drilled wells is expensive, so subsurface teams rely on continuous wireline sensor logs (`GR`, `ILD_log10`, `DeltaPHI`, `PHIND`, `PE`) to map underground formations. `facieslog` predicts 9 rock facies every 0.5 ft on **completely unseen wells** using a 10-fold Leave-One-Well-Out `CatBoostClassifier` ensemble, avoiding the severe depth-row data leakage common in random train/test splits.

## Key Results (10-Fold Leave-One-Well-Out CV)

Evaluated on the public **SEG 2016 Council Grove** gas reservoir benchmark (4,149 depth samples, 10 wells, 9 facies, 917 rows missing `PE`), trained on an **NVIDIA Tesla T4 GPU**.

| Metric | Score | Notes |
| --- | ---: | --- |
| **Adjacent Facies Accuracy** | **90.91%** | Exact rock type or immediate geological neighbor |
| **Exact Accuracy** | **55.07%** | Strict 9-class match (random baseline: 11.1%) |
| **Weighted F1** | **0.5325** | Class-frequency weighted across 4,149 OOF rows |
| **Macro F1** | **0.4870** | Unweighted mean across all 9 facies |
| **Multi-class Log-Loss** | **1.0976** | After per-well Gaussian smoothing (`σ = 1.2`) |

![Benchmark Summary](assets/benchmark_summary.png)

## Per-Well Generalization

Every fold holds out one complete well during training and feature validation. Performance varies with well geology and missing `PE` logs—`Recruit F9` and `LUKE G U` reach the highest scores, while `CROSS H CATTLE` remains the hardest held-out well.

![Per-Well Performance](assets/per_well_performance.png)

## Per-Class Breakdown

Siltstones (`CSiS`, `FSiS`), marine shale (`SiSH`), and packstone/bafflestone limestones (`PS`, `BS`) generalize well. The most difficult class is **Mudstone Limestone (`MS`)**, which shares overlapping log signatures with adjacent `Wackestone (WS)` and `Marine Silt/Shale (SiSH)`.

![Per-Class Metrics](assets/class_metrics.png)

| Facies Code | Rock Type | Precision | Recall | F1-Score | Support |
| --- | --- | ---: | ---: | ---: | ---: |
| `SS` | Nonmarine sandstone | 0.660 | 0.239 | 0.351 | 268 |
| `CSiS` | Nonmarine coarse siltstone | 0.572 | 0.711 | 0.634 | 940 |
| `FSiS` | Nonmarine fine siltstone | 0.613 | 0.596 | 0.605 | 780 |
| `SiSH` | Marine siltstone and shale | 0.555 | 0.594 | 0.574 | 271 |
| `MS` | Mudstone limestone | 0.145 | 0.037 | 0.059 | 296 |
| `WS` | Wackestone limestone | 0.432 | 0.562 | 0.488 | 582 |
| `D` | Dolomite | 0.466 | 0.390 | 0.425 | 141 |
| `PS` | Packstone limestone | 0.577 | 0.621 | 0.598 | 686 |
| `BS` | Bafflestone limestone | 0.730 | 0.584 | 0.649 | 185 |

## Methodology

1. **Leakage-free validation:** Splits strictly by `Well Name` (10-fold LOWO CV). Random splitting inflates accuracy by pairing near-identical 0.5-ft samples inside the same well.
2. **Elevation-safe features (60 total):** Raw `Depth` is intentionally excluded because structural dip varies across wells. `src/features.py` builds:
   - Missing-sensor indicator for `PE` (`22.1%` missing)
   - Petrophysical cross-terms (`GR * ILD_log10`, `PHIND - DeltaPHI`, `PHIND / GR`, `ILD_log10 / GR`, `PE * PHIND`)
   - Per-well z-scores and percentile ranks to reduce tool-calibration drift
   - Vertical stratigraphic context within each well: `±0.5 ft` shifts, centered gradient, and rolling mean/std (`5` and `11` samples)
   - Formation boundary transition indicator
3. **Why 10 saved fold models?** Each LOWO fold trains one `CatBoostClassifier` on 9 wells and validates on 1 unseen well. Averaging predicted probabilities across all 10 saved `.cbm` models reduces variance during inference on new wells.
4. **Stratigraphic smoothing:** Applies a 1D Gaussian filter (`σ = 1.2`) to predicted class probabilities along depth within each well boundary.

## Repository Structure

```text
facieslog/
├── assets/
│   ├── benchmark_summary.png
│   ├── class_metrics.png
│   └── per_well_performance.png
├── configs/
│   └── model_card.json
├── src/
│   ├── __init__.py
│   ├── config.py        # Constants, facies maps, hyperparameters
│   ├── data.py          # Automatic dataset download & depth sorting
│   ├── features.py      # 60 petrophysical & vertical context features
│   ├── postprocess.py   # Per-well smoothing & adjacent accuracy
│   ├── train.py         # 10-fold LOWO CatBoost CLI trainer (GPU/CPU)
│   └── predict.py       # Multi-fold probability averaging inference
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train --output-dir outputs
```

`src.train` automatically downloads `facies_vectors.csv` from the public SEG 2016 repository, detects CUDA GPU via PyTorch, trains all 10 folds, saves `.cbm` weights locally under `outputs/models/` (gitignored), and writes `outputs/metrics_summary.json`.

### Inference on New Wells

```python
import pandas as pd
from src.predict import predict_well_log_facies

new_well = pd.read_csv("path/to/uncored_well.csv")
preds = predict_well_log_facies(new_well, models_dir="outputs/models")
print(preds.head())
```

## Data & Citation

- Source: [SEG 2016 Machine Learning Contest](https://github.com/seg/2016-ml-contest) (`facies_vectors.csv`, Council Grove gas reservoir, Kansas).
- Hall, B. (2016). *Facies classification using machine learning*. The Leading Edge, 35(10), 906–909.
