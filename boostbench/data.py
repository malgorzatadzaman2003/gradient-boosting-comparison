import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from .config import CATEGORICAL

def load(dataset,seed):
 import openml
 ds=openml.datasets.get_dataset(dataset)
 X,y,cat,_=ds.get_data(target=ds.default_target_attribute,dataset_format='dataframe')
 if X.isna().any().any() or y.isna().any() or len(X)>70000 or X.shape[1]>100: raise ValueError(f'Dataset {dataset}: violates plan criteria')
 cols=list(X.columns[np.asarray(cat,dtype=bool)])
 if bool(cols)!=(dataset in CATEGORICAL): raise ValueError('Categorical metadata differs from plan')
 X=X.loc[:,X.nunique()>1].copy(); cols=[c for c in cols if c in X]
 y=LabelEncoder().fit_transform(y)
 if len(X)>5000:
  idx,_=train_test_split(np.arange(len(X)),train_size=5000,stratify=y,random_state=seed); X=X.iloc[idx]; y=y[idx]
 return X.reset_index(drop=True),y,cols

def prepare(train,test,cols,model,config):
 a=train.copy(); b=test.copy(); numeric=[c for c in a if c not in cols]
 for c in numeric: a[c]=pd.to_numeric(a[c]).astype(float); b[c]=pd.to_numeric(b[c]).astype(float)
 if model=='GB' or config in ('P5','P6'):
  if not cols: return a.to_numpy(),b.to_numpy(),[]
  enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
  return np.column_stack([a[numeric],enc.fit_transform(a[cols])]),np.column_stack([b[numeric],enc.transform(b[cols])]),[]
 for c in cols:
  if model=='Cat': a[c]=a[c].astype(str); b[c]=b[c].astype(str)
  else:
   categories=pd.Index(a[c].unique()); a[c]=pd.Categorical(a[c],categories=categories); b[c]=pd.Categorical(b[c],categories=categories)
 return a,b,cols
