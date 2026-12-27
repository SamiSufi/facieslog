"""Leave-One-Well-Out CatBoost training script (GPU/CPU auto-detected)."""

import argparse
import json
import os
import time
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss, classification_report

from .config import (
    CAT_COLS,
    DEFAULT_CATBOOST_PARAMS,
    FACIES_NAMES,
    GROUP_COL,
    RANDOM_SEED,
    SMOOTHING_SIGMA,
    TARGET_COL,
)
from .data import load_well_logs
from .features import build_features, get_feature_columns
from .postprocess import adjacent_accuracy, smooth_probabilities_by_well


def detect_task_type() -> str:
    """Use torch.cuda.is_available() when installed; fall back safely to CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"GPU detected: {torch.cuda.get_device_name(0)}")
            return "GPU"
    except Exception:
        pass
    print("No CUDA GPU detected; using CPU.")
    return "CPU"


def train(output_dir: str = "outputs", data_path: str = "data/facies_vectors.csv") -> dict:
    os.makedirs(os.path.join(output_dir, "models"), exist_ok=True)
    task_type = detect_task_type()

    df = load_well_logs(csv_path=data_path)
    feat_df = build_features(df)
    feature_cols = get_feature_columns(feat_df)

    y = feat_df[TARGET_COL].values - 1
    groups = feat_df[GROUP_COL].values
    wells = sorted(feat_df[GROUP_COL].unique())
    n_classes = len(FACIES_NAMES)

    oof_probs = np.zeros((len(feat_df), n_classes), dtype=np.float64)
    per_well = []
    t0 = time.time()

    for fold, test_well in enumerate(wells):
        tr_idx = np.where(groups != test_well)[0]
        va_idx = np.where(groups == test_well)[0]

        params = dict(DEFAULT_CATBOOST_PARAMS)
        params["task_type"] = task_type
        params["random_seed"] = RANDOM_SEED + fold

        model = CatBoostClassifier(**params)
        model.fit(
            feat_df.iloc[tr_idx][feature_cols],
            y[tr_idx],
            cat_features=CAT_COLS,
            eval_set=(feat_df.iloc[va_idx][feature_cols], y[va_idx]),
            use_best_model=True,
        )
        oof_probs[va_idx] = model.predict_proba(feat_df.iloc[va_idx][feature_cols])
        model.save_model(os.path.join(output_dir, "models", f"catboost_fold_{fold}.cbm"))

        fold_pred = oof_probs[va_idx].argmax(axis=1)
        fold_acc = float(accuracy_score(y[va_idx], fold_pred))
        fold_f1 = float(f1_score(y[va_idx], fold_pred, average="weighted"))
        per_well.append({
            "well": test_well,
            "n_samples": int(len(va_idx)),
            "exact_accuracy": round(fold_acc, 4),
            "weighted_f1": round(fold_f1, 4),
        })
        print(f"Fold {fold+1:>2}/{len(wells)} | {test_well:<16} | n={len(va_idx):>3} | Acc: {fold_acc:.4f} | Weighted F1: {fold_f1:.4f}")

    runtime = round(time.time() - t0, 1)
    oof_smooth = smooth_probabilities_by_well(oof_probs, groups, sigma=SMOOTHING_SIGMA)
    y_true = y + 1
    y_pred = oof_smooth.argmax(axis=1) + 1

    metrics = {
        "exact_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "adjacent_accuracy": round(float(adjacent_accuracy(y_true, y_pred)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "log_loss": round(float(log_loss(y, np.clip(oof_smooth, 1e-12, 1.0))), 4),
        "runtime_seconds": runtime,
        "task_type": task_type,
        "n_features": len(feature_cols),
        "per_well": per_well,
    }

    with open(os.path.join(output_dir, "metrics_summary.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nFinished {len(wells)}-fold LOWO CV in {runtime}s")
    print(f"Exact Accuracy: {metrics['exact_accuracy']:.4f} | Adjacent Accuracy: {metrics['adjacent_accuracy']:.4f}")
    print(f"Weighted F1:    {metrics['weighted_f1']:.4f} | Macro F1:          {metrics['macro_f1']:.4f}")
    print("\n" + classification_report(y_true, y_pred, target_names=[FACIES_NAMES[i] for i in range(1, 10)], digits=3))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train facieslog CatBoost LOWO ensemble.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for saved fold models and metrics.")
    parser.add_argument("--data-path", default="data/facies_vectors.csv", help="Path to wireline CSV (auto-downloaded if missing).")
    args = parser.parse_args()
    train(output_dir=args.output_dir, data_path=args.data_path)
