"""Offline synthetic integration test; no OpenML download."""
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from boostbench.config import configurations,W,candidates
from run import fit
rng=np.random.default_rng(42)
for categorical,d in [(False,1063),(True,50)]:
 X=pd.DataFrame(rng.normal(size=(90,3)),columns=['a','b','c']); y=np.tile(np.arange(3),30); cols=[]
 if categorical: X['cat']=pd.Categorical(np.tile(['a','b','c','d','e'],18)); cols=['cat']
 tr,te=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=42)
 for k,m in configurations(d,'DWP'):
  params={'max_iter' if m=='HGB' else 'iterations' if m=='Cat' else 'n_estimators':3}
  result=fit(X,y,tr,te,cols,m,k,42,1,params); assert np.isfinite(result['log_loss']); print(k,categorical,result,flush=True)
