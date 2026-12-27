"""Command-line batch prediction using the integrated model bundle."""
import argparse
from pathlib import Path
from .schema import read_csv
from .models import Ensemble

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    p.add_argument("--models",default="artifacts/models")
    p.add_argument("--output",type=Path,default=Path("facies_predictions.csv"))
    a=p.parse_args()
    model=Ensemble(a.models)
    out,warnings=model.predict(read_csv(a.csv.read_bytes()))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(a.output,index=False)
    for warning in warnings:print("WARNING:",warning)
    print(f"Wrote {len(out)} predictions to {a.output}")
