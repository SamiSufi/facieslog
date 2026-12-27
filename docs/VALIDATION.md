# Integration smoke validation

Tested the actual SEG 2016 benchmark (4,149 raw rows), dropping 1 identical duplicate and 4 rows with ambiguous repeated depths. Remaining 4,144 samples. Ten leave-one-well-out fits with **20 iterations per fold** (reduced smoke configuration, not the default 1,500-iteration production research configuration). No held-out well was passed to CatBoost fit.

| Metric | Smoke run |
|---|---:|
| Exact accuracy | 52.56% |
| Adjacent accuracy | 90.13% |
| Weighted F1 | 0.4882 |
| Macro F1 | 0.3949 |
| Log loss | 1.5528 |

Do not compare these metrics directly with the original README's reported metrics: iterations, held-out early stopping policy and duplicate handling differ. These are development results on one public benchmark, not independent field validation. Model output checks: class range 1–9, per-row probability sum approximately one, successful inference and demonstration endpoint using actual trained models.

- Python integration: 8/8 tests passed, including actual model inference, schema checks, conservative mapping, API and simulator route checks.
- Original Node engine: 9 assertions passed.
- JavaScript syntax checked. Browser rendering and full Docker build were not tested.
- Full 1,500-iteration training not executed in this verification run; Docker file is configured to run it during build.
