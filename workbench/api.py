"""Local/Docker browser service. No model uploads or user-data persistence."""
import io
import os
from pathlib import Path
import threading
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from .schema import read_csv, MAX_BYTES, COLUMNS, grid_export
from .models import Ensemble

ROOT=Path(__file__).resolve().parents[1]
MODEL_DIR=Path(os.getenv("FACIES_MODEL_DIR", str(ROOT/"artifacts/models")))
DATA_PATH=Path(os.getenv("FACIES_BENCHMARK_CSV", str(ROOT/"data/facies_vectors.csv")))
app=FastAPI(title="FaciesLab 2",version="2.0.0")
model=None
lock=threading.Lock()
inference_lock=threading.Lock()

def get_model():
    global model
    with lock:
        if model is None:
            model=Ensemble(MODEL_DIR)
        return model

@app.get("/api/status")
def status():
    try:
        m=get_model().manifest
        return {"ready":True,"metrics":m["metrics"],"folds":len(m["folds"]),"validation":m["validation"]}
    except Exception:
        return {"ready":False,"message":"Trained integrated model artifacts are missing or incompatible. Run the training command in the README."}

async def bounded_body(request, max_bytes=MAX_BYTES):
    data=bytearray()
    async for chunk in request.stream():
        data.extend(chunk)
        if len(data)>max_bytes:
            raise HTTPException(413,"Request exceeds size limit.")
    return bytes(data)

def predict(frame):
    try:
        ensemble=get_model()
    except Exception as e:
        raise HTTPException(503,"Model not ready. Train integrated artifacts first.") from e
    try:
        with inference_lock:
            result,warnings=ensemble.predict(frame)
        return {"rows":result.astype(object).where(pd.notna(result),None).to_dict("records"),"warnings":warnings}
    except ValueError as e:
        raise HTTPException(422,str(e)) from e

@app.post("/api/predict")
async def predict_csv(request: Request):
    try:
        raw=await bounded_body(request)
        frame=await run_in_threadpool(read_csv,raw)
        return await run_in_threadpool(predict,frame)
    except ValueError as e:
        raise HTTPException(422,str(e)) from e

@app.get("/api/demo")
def demo():
    if not DATA_PATH.is_file():
        raise HTTPException(503,"Benchmark dataset missing.")
    data=pd.read_csv(DATA_PATH).drop_duplicates().sort_values(["Well Name","Depth"])
    data=data.loc[~data.duplicated(["Well Name","Depth"],keep=False)]
    # Select longest regular contiguous segment of each of two benchmark wells.
    segments=[]
    for _,w in data.groupby("Well Name"):
        blocks=(~np.isclose(w["Depth"].diff().fillna(.5),.5,atol=.05,rtol=0)).cumsum()
        segment=max((part for _,part in w.groupby(blocks)),key=len)
        if len(segment)>=11:
            segments.append(segment)
        if len(segments)==2: break
    result=predict(pd.concat(segments,ignore_index=True)[COLUMNS])
    result["warnings"].insert(0,"Demo wells were included in ensemble training. This is a demonstration, not independent validation.")
    return result

@app.post("/api/grid")
async def grid(request: Request):
    import json
    try:
        p=json.loads(await bounded_body(request))
        out,audit=await run_in_threadpool(grid_export,pd.DataFrame(p["rows"]),p["mapping"],p["locations"],float(p["min_score"]),float(p["top_ft"]),float(p["cell_ft"]),int(p["nx"]),int(p["ny"]),int(p["nz"]))
        return {"csv":out.to_csv(index=False),"audit":audit}
    except (ValueError,KeyError,TypeError,OverflowError) as e:
        raise HTTPException(422,str(e)) from e

app.mount("/", StaticFiles(directory=ROOT/"web",html=True),name="web")
