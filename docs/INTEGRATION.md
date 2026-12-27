# FaciesLab 2.0 — integration design

## Architecture
- `src/`: Rumi's original CatBoost feature engineering, model code and benchmark trainer (unchanged).
- `workbench/train.py`: independent fixed-iteration leave-one-well-out training path; no held-out evaluation set in model.fit. Class order is explicit. The manifest is written only once all folds succeed; stores SHA-256 per weight, input dataset hash, feature names, fold identities and metrics.
- `workbench/models.py`: checks model artifacts and feature/class schema, predicts nine facies with equal fold probability averaging and original Gaussian smoothing. No hidden retraining on user data.
- `workbench/schema.py`: CSV validation and conservative grid mapping.
- `workbench/api.py`: FastAPI service; requests limited to 5 MB, single inference at a time; no file persistence of user data.
- `web/`: prediction workbench and unchanged original FaciesLab v0.4 source and built 3D interface.

## Scientific controls
Original benchmark metrics in the README reference the original training procedure. Its validation well was used by early stopping, so those numbers must not be described as an independent assessment. Integrated metrics are computed afresh with fixed iterations; no claim of new-field validation. Fixed hyperparameters were inherited, not selected by a new nested validation. Demo data are familiar to the ensemble. No uncertainty calibration or domain adaptation. Geological inputs NM_M and RELPOS must be supplied consistently, not guessed. Approximately 0.5-ft regular sampling is required for inference; the training benchmark contains some discontinuities and original sample-based context is retained for comparability.

Binary conversion is not a scientific facies equivalence. No default mapping is provided. Grid cell height and absolute top must use the same vertical datum as both wells; coordinate inputs are zero-based simulation indices, not geographic coordinates. Export only unanimous mapped samples above the selected score threshold; mixed/uncertain cells omitted. This does not assess unsampled intervals or substitute core observations. Simulator uses the existing finite-candidate direct-sampling-inspired binary method and six-neighbor geometry; no hydraulic connectivity or reservoir forecasts.

## Deployment
Docker builds the training artifacts on CPU, which may take several minutes or longer and requires access to the SEG public dataset. Use a Hugging Face Docker Space with app port 7860; copy this repository and set README metadata `sdk: docker` and `app_port: 7860` in that Space. Do not replace the old static Space without preserving a backup. For local work, use commands in the main README. Models are generated locally during training; never commit confidential logs, credentials, or proprietary models. Public deployments need authentication, resource limits and a data-governance review for private logs. No server-side user data persistence by design, but cloud provider logging and access policies must also be evaluated.
