"""Input contract shared by training and inference."""
import io
import csv
import re
import numpy as np
import pandas as pd

COLUMNS = ["Formation", "Well Name", "Depth", "GR", "ILD_log10", "DeltaPHI", "PHIND", "PE", "NM_M", "RELPOS"]
MAX_ROWS = 30_000
MAX_BYTES = 5_000_000

def read_csv(raw: bytes) -> pd.DataFrame:
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("CSV must be nonempty and no larger than 5 MB.")
    try:
        text = raw.decode("utf-8-sig")
        header = next(csv.reader(io.StringIO(text)))
        if len(set(c.strip() for c in header)) != len(header):
            raise ValueError("Duplicate CSV headers.")
        return pd.read_csv(io.StringIO(text))
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError, StopIteration) as exc:
        raise ValueError("Invalid UTF-8 CSV.") from exc

def validate(frame: pd.DataFrame, strict_spacing=True):
    frame = frame.copy()
    frame.columns = frame.columns.str.strip()
    if not frame.columns.is_unique:
        raise ValueError("Duplicate CSV headers.")
    missing = [c for c in COLUMNS if c not in frame]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if not 0 < len(frame) <= MAX_ROWS:
        raise ValueError(f"Input must contain 1–{MAX_ROWS} rows.")
    frame = frame[COLUMNS].copy()
    for key in ("Formation", "Well Name"):
        if frame[key].isna().any():
            raise ValueError(f"Blank {key}.")
        frame[key] = frame[key].astype(str).str.strip()
        if frame[key].eq("").any() or frame[key].str.len().gt(100).any():
            raise ValueError(f"Invalid {key}.")
    for key in COLUMNS[2:]:
        frame[key] = pd.to_numeric(frame[key], errors="raise")
        if np.isinf(frame[key]).any() or (key != "PE" and frame[key].isna().any()):
            raise ValueError(f"Invalid numeric data in {key}.")
    if not frame["NM_M"].isin([1, 2]).all() or not frame["RELPOS"].between(0, 1).all():
        raise ValueError("NM_M must be 1 or 2; RELPOS must be in [0,1].")
    frame = frame.sort_values(["Well Name", "Depth"]).reset_index(drop=True)
    if frame.duplicated(["Well Name", "Depth"]).any():
        raise ValueError("Duplicate depths within a well.")
    steps = frame.groupby("Well Name")["Depth"].diff().dropna()
    warnings = []
    if len(steps) and not np.allclose(steps, .5, atol=.05, rtol=0):
        if strict_spacing:
            raise ValueError("Depth must use approximately 0.5-ft regular sampling. Review gaps and resample explicitly.")
        warnings.append("Benchmark has non-0.5-ft intervals; vertical context is sample-based.")
    if frame.groupby("Well Name").size().min() < 11:
        warnings.append("At least one well has fewer than 11 samples; rolling features have limited context.")
    return frame, warnings

def grid_export(predictions, mapping, locations, min_score, top_ft, cell_ft, nx, ny, nz):
    """Explicit binary mapping. Mixed cells are omitted, never forced to majority."""
    if not 0 <= min_score <= 1 or not np.isfinite([top_ft, cell_ft]).all() or cell_ft <= 0:
        raise ValueError("Invalid depth or confidence settings.")
    if (nx, ny, nz) not in {(36,30,14),(48,36,18),(60,44,22)}:
        raise ValueError("Invalid grid dimensions.")
    if set(mapping) != {str(i) for i in range(1,10)} or any(v not in (-1,0,1) for v in mapping.values()):
        raise ValueError("Map all nine classes to exclude (-1), shale (0), or sand (1).")
    if not 0 < len(predictions) <= MAX_ROWS:
        raise ValueError("Invalid prediction row count.")
    for key in ["Depth", "Predicted_Facies_ID", "Confidence"]:
        predictions[key] = pd.to_numeric(predictions[key], errors="raise")
        if not np.isfinite(predictions[key]).all():
            raise ValueError(f"Invalid {key}.")
    if not predictions["Predicted_Facies_ID"].isin(range(1,10)).all() or not predictions["Confidence"].between(0,1).all():
        raise ValueError("Invalid prediction classes or scores.")
    if predictions.duplicated(["Well Name","Depth"]).any():
        raise ValueError("Duplicate prediction depths.")
    wells = set(predictions["Well Name"])
    if not 2 <= len(wells) <= 16 or set(locations) != wells:
        raise ValueError("Provide coordinates for 2–16 predicted wells.")
    coords = set()
    for name, xy in locations.items():
        if not re.fullmatch(r"[\w .-]{1,40}", name, flags=re.ASCII):
            raise ValueError("Simulation well names require 1–40 ASCII letters, numbers, spaces, dots or hyphens.")
        if len(xy) != 2 or any(type(v) is not int for v in xy) or not (0<=xy[0]<nx and 0<=xy[1]<ny):
            raise ValueError(f"Grid coordinate outside bounds: {name}")
        if tuple(xy) in coords:
            raise ValueError("Each well must have a distinct grid location.")
        coords.add(tuple(xy))
    cells = {}
    audit = {"outside_grid":0,"excluded_or_low_score":0,"mixed_cells":0}
    for _, row in predictions.iterrows():
        k = int(np.floor((row["Depth"]-top_ft)/cell_ft))
        if not 0 <= k < nz:
            audit["outside_grid"] += 1
            continue
        v = mapping[str(int(row["Predicted_Facies_ID"]))]
        key = (row["Well Name"], k)
        if v < 0 or row["Confidence"] < min_score:
            audit["excluded_or_low_score"] += 1
            # Uncertain evidence must not silently condition an otherwise mixed cell.
            cells.setdefault(key,set()).add(-1)
        else:
            cells.setdefault(key,set()).add(v)
    rows = []
    for (name,k), values in sorted(cells.items()):
        if len(values) != 1 or -1 in values:
            audit["mixed_cells"] += int(len(values)>1)
            continue
        rows.append([name,*locations[name],k,next(iter(values))])
    if len({r[0] for r in rows}) < 2:
        raise ValueError("Fewer than two wells have accepted cells. Adjust mapping only with geological justification.")
    audit["exported_cells"] = len(rows)
    return pd.DataFrame(rows,columns=["Well","I","J","K","Facies"]),audit
