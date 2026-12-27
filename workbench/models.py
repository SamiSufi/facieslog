"""Manifest-backed CatBoost inference; compatible only with integrated training."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .schema import validate

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class Ensemble:
    def __init__(self, directory):
        from catboost import CatBoostClassifier
        directory = Path(directory)
        self.manifest = json.loads((directory / "manifest.json").read_text())
        if self.manifest["schema_version"] != 1 or len(self.manifest["folds"]) < 2:
            raise ValueError("Unsupported or incomplete model manifest.")
        self.models = []
        for item in self.manifest["folds"]:
            path = directory / item["file"]
            if path.parent.resolve() != directory.resolve() or sha(path) != item["sha256"]:
                raise ValueError("Model checksum mismatch.")
            model = CatBoostClassifier()
            model.load_model(str(path))
            if list(model.feature_names_) != self.manifest["features"] or set(model.classes_) != set(range(9)):
                raise ValueError("Model feature or class schema mismatch.")
            self.models.append(model)

    def predict(self, frame):
        from src.features import build_features
        from src.config import FACIES_NAMES
        from src.postprocess import smooth_probabilities_by_well
        frame, warnings = validate(frame)
        feat = build_features(frame)
        names = self.manifest["features"]
        probs = np.zeros((len(frame),9), dtype=float)
        for model in self.models:
            p = model.predict_proba(feat[names], thread_count=2)
            probs[:, np.asarray(model.classes_,dtype=int)] += p / len(self.models)
        probs = smooth_probabilities_by_well(probs, frame["Well Name"].to_numpy(), sigma=self.manifest["sigma"])
        if not np.isfinite(probs).all() or not np.allclose(probs.sum(axis=1),1):
            raise ValueError("Invalid model probabilities.")
        out = frame.copy()
        out["Predicted_Facies_ID"] = probs.argmax(axis=1)+1
        out["Predicted_Facies_Name"] = out["Predicted_Facies_ID"].map(FACIES_NAMES)
        out["Confidence"] = probs.max(axis=1)
        for i in range(9):
            out[f"P_{i+1}"] = probs[:,i]
        unseen = sorted(set(frame["Formation"])-set(self.manifest["formations"]))
        if unseen:
            warnings.append("Out-of-distribution warning: unknown formations: " + ", ".join(unseen[:10]))
        warnings.append("Scores are uncalibrated; predictions are not measured lithofacies or field-validated.")
        return out, warnings
