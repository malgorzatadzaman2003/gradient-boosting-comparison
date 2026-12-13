from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from .config import W,P

def build(model,config,seed,threads,cols,params=None):
 p={} if config.startswith('D_') else W[model].copy()
 if config in P: p.update(P[config][1])
 if params is not None: p.update(params)
 if model=='GB': return GradientBoostingClassifier(random_state=seed,**p)
 if model=='HGB': return HistGradientBoostingClassifier(random_state=seed,early_stopping=False,categorical_features='from_dtype',**p)
 if model=='XGB':
  from xgboost import XGBClassifier
  if config=='P2': p.pop('max_bin',None)
  return XGBClassifier(random_state=seed,n_jobs=threads,enable_categorical=bool(cols),**p)
 if model=='LGBM':
  from lightgbm import LGBMClassifier
  return LGBMClassifier(random_state=seed,n_jobs=threads,verbosity=-1,**p)
 from catboost import CatBoostClassifier
 return CatBoostClassifier(random_seed=seed,thread_count=threads,task_type='CPU',verbose=False,allow_writing_files=False,use_best_model=False,cat_features=cols or None,**p)
