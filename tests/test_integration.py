"""Run with python -m unittest discover -s tests -v."""
import unittest
import os
from pathlib import Path
import pandas as pd
import numpy as np
from workbench.schema import COLUMNS,read_csv,validate,grid_export

def sample():
    data=[]
    for w in ["A","B"]:
        for i in range(12):
            data.append(["A1 SH",w,100+i*.5,80,.8,3,12,np.nan,1,.5])
    return pd.DataFrame(data,columns=COLUMNS)

class Tests(unittest.TestCase):
    def test_order_and_missing_pe(self):
        f,w=validate(sample().sample(frac=1))
        self.assertEqual(f.iloc[0]["Depth"],100)
        self.assertTrue(f.PE.isna().all())
    def test_missing_curve(self):
        with self.assertRaises(ValueError):validate(sample().drop(columns=["GR"]))
    def test_gap(self):
        with self.assertRaises(ValueError):validate(sample().drop(index=3))
    def test_duplicate(self):
        with self.assertRaises(ValueError):validate(pd.concat([sample(),sample()]))
    def test_duplicate_header(self):
        with self.assertRaises(ValueError):read_csv(b"GR,GR\n1,2")
    def test_binary_conservative(self):
        p=sample().assign(Predicted_Facies_ID=1,Confidence=.9)
        p.loc[1,"Predicted_Facies_ID"]=2
        mapping={str(i):-1 for i in range(1,10)}
        mapping.update({"1":1,"2":0})
        cells,audit=grid_export(p,mapping,{"A":[2,3],"B":[4,5]},.7,100,1,48,36,18)
        self.assertEqual(audit["mixed_cells"],1)
        self.assertFalse(((cells.Well=="A")&(cells.K==0)).any())
        self.assertTrue(cells.Facies.eq(1).all())
    def test_ensemble_when_available(self):
        path=Path(os.getenv("FACIES_TEST_ARTIFACTS","artifacts/smoke"))
        if not (path/"manifest.json").exists():self.skipTest("No trained artifacts.")
        from workbench.models import Ensemble
        model=Ensemble(path)
        p,_=model.predict(sample())
        self.assertEqual(len(p),24)
        self.assertTrue(np.allclose(p[[f"P_{i}" for i in range(1,10)]].sum(axis=1),1))
        self.assertTrue(p.Predicted_Facies_ID.between(1,9).all())
    def test_api(self):
        from fastapi.testclient import TestClient
        from workbench.api import app
        c=TestClient(app)
        self.assertEqual(c.get("/").status_code,200)
        self.assertEqual(c.get("/simulation/index.html").status_code,200)
        self.assertEqual(c.get("/api/status").status_code,200)
        self.assertEqual(c.post("/api/predict",content=b"").status_code,422)
        if c.get("/api/status").json()["ready"]:
            p=c.post("/api/predict",content=sample().to_csv(index=False))
            self.assertEqual(p.status_code,200,p.text)
            self.assertEqual(len(p.json()["rows"]),24)
            demo=c.get("/api/demo")
            self.assertEqual(demo.status_code,200,demo.text)

if __name__=="__main__":unittest.main()
