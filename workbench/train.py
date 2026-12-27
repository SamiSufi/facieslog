"""Reproducible leave-one-well-out training without selecting iterations on held-out wells."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .schema import validate
from .models import sha

def train(data_path, output, iterations=1500, threads=4):
    from catboost import CatBoostClassifier
    from sklearn.metrics import accuracy_score, f1_score, log_loss
    from src.config import CAT_COLS, DEFAULT_CATBOOST_PARAMS, RANDOM_SEED, SMOOTHING_SIGMA
    from src.data import load_well_logs
    from src.features import build_features, get_feature_columns
    from src.postprocess import adjacent_accuracy, smooth_probabilities_by_well
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Never serve partial artifacts if a training run fails.
    if (output/"manifest.json").exists():
        raise ValueError("Choose a fresh output directory to avoid overwriting a published model.")
    raw = load_well_logs(str(data_path))
    original_rows = len(raw)
    raw = raw.drop_duplicates().copy()
    # Conflicting depth observations are removed rather than arbitrarily selected.
    raw = raw.loc[~raw.duplicated(["Well Name","Depth"],keep=False)].copy()
    frame, warnings = validate(raw, strict_spacing=False)
    warnings.append(f"Excluded {original_rows-len(raw)} duplicate/conflicting benchmark rows.")
    frame = frame.merge(raw[["Well Name","Depth","Facies"]],on=["Well Name","Depth"],how="left",validate="one_to_one")
    y = frame["Facies"].to_numpy()-1
    if set(y) != set(range(9)):
        raise ValueError("Training requires all nine SEG classes.")
    features = build_features(frame)
    cols = get_feature_columns(features)
    groups = frame["Well Name"].to_numpy()
    wells = sorted(set(groups))
    if len(wells)<3:
        raise ValueError("At least three wells required.")
    oof = np.zeros((len(frame),9))
    folds = []
    start = time.time()
    params = dict(DEFAULT_CATBOOST_PARAMS)
    params.pop("early_stopping_rounds",None)
    params.update(iterations=iterations,task_type="CPU",thread_count=threads,allow_writing_files=False)
    for i, well in enumerate(wells):
        train_i = groups != well
        test_i = ~train_i
        if set(y[train_i]) != set(range(9)):
            raise ValueError(f"Missing class in training fold {well}.")
        model = CatBoostClassifier(**params, random_seed=RANDOM_SEED+i)
        # Fixed iteration count; held-out well is never passed to fit or early stopping.
        model.fit(features.loc[train_i,cols],y[train_i],cat_features=CAT_COLS)
        oof[np.ix_(test_i, np.asarray(model.classes_,dtype=int))] = model.predict_proba(features.loc[test_i,cols])
        filename = f"catboost_fold_{i:02d}.cbm"
        model.save_model(str(output/filename))
        folds.append({"well":well,"file":filename,"sha256":sha(output/filename),"rows":int(test_i.sum())})
        print(f"Fold {i+1}/{len(wells)}: {well}",flush=True)
    p = smooth_probabilities_by_well(oof,groups,sigma=SMOOTHING_SIGMA)
    pred = p.argmax(axis=1)
    metrics = {"exact_accuracy":float(accuracy_score(y,pred)), "adjacent_accuracy":float(adjacent_accuracy(y+1,pred+1)), "weighted_f1":float(f1_score(y,pred,average="weighted")), "macro_f1":float(f1_score(y,pred,average="macro")), "log_loss":float(log_loss(y,p,labels=list(range(9)))), "seconds":round(time.time()-start,1), "per_well":[{"well":w,"exact_accuracy":float(accuracy_score(y[groups==w],pred[groups==w]))} for w in wells]}
    manifest = {"schema_version":1,"dataset_sha256":sha(data_path),"features":cols,"formations":sorted(frame["Formation"].unique()),"sigma":SMOOTHING_SIGMA,"iterations":iterations,"folds":folds,"metrics":metrics,"warnings":warnings,"validation":"Fixed-iteration leave-one-well-out; not external field validation."}
    (output/"manifest.tmp").write_text(json.dumps(manifest,indent=2))
    (output/"manifest.tmp").replace(output/"manifest.json")
    print(json.dumps(metrics,indent=2))
    return manifest

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-path",default="data/facies_vectors.csv")
    p.add_argument("--output",default="artifacts/models")
    p.add_argument("--iterations",type=int,default=1500)
    p.add_argument("--threads",type=int,default=4)
    a=p.parse_args()
    if a.iterations<1 or a.threads<1: p.error("Positive iterations and threads required.")
    train(a.data_path,a.output,a.iterations,a.threads)
