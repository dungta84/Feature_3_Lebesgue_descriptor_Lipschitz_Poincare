# -*- coding: utf-8 -*-
"""Example 5.1: grid refinement of C_emp/C_PW (steps 0.05, 0.025, 0.0125 m).
Output: results_example51/poincare_refine.csv
"""
import sys, os; sys.path.insert(0,'.')
import pandas as pd, numpy as np
from multiprocessing import Pool
import run_example51 as E, analyse_example51_poincare as P
b,nfz,fr=E.load_map()
envs={s:E.make_setting(s,b,nfz,fr) for s in "AB"}
pA=pd.read_csv('results_example51/points.csv'); pB=pd.read_csv('results_example51/B/points.csv')
jobs=[("A",i,r.x,r.y) for i,r in pA.iterrows()]+[("B",0,pB.iloc[0].x,pB.iloc[0].y)]
def run(j):
    st,i,x,y=j; env,R=envs[st]; out={"setting":st,"i":i}
    for s in (0.05,0.025,0.0125):
        P.STEP=s; d=P.one_point(env,R,x,y)
        out[f"r{s}"]=d["C_emp"]/d["C_PW"]; out["convex"]=d["convex"]; out[f"C{s}"]=d["C_emp"]; out["diam"]=d["diam"]
    return out
if __name__ == "__main__":
  with Pool(os.cpu_count()) as pool: res=pool.map(run,jobs)
  pd.DataFrame(res).to_csv('results_example51/poincare_refine.csv',index=False)
