import argparse,json,time,os,platform,importlib.metadata as md
from pathlib import Path
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold,train_test_split
from sklearn.metrics import log_loss,balanced_accuracy_score
from threadpoolctl import threadpool_limits
from boostbench.config import DATASETS,configurations,candidates
from boostbench.data import load,prepare
from boostbench.models import build

def save(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); os.replace(tmp,path)

def fit(X,y,tr,te,cols,m,k,seed,threads,params=None):
 a,b,c=prepare(X.iloc[tr],X.iloc[te],cols,m,k)
 model=build(m,k,seed,threads,c,params)
 with threadpool_limits(limits=threads):
  start=time.perf_counter(); model.fit(a,y[tr]); elapsed=time.perf_counter()-start
  prob=model.predict_proba(b)
 labels=np.arange(len(np.unique(y)))
 if not np.array_equal(model.classes_,labels): raise ValueError('Unexpected class ordering or missing class')
 return dict(log_loss=float(log_loss(y[te],prob,labels=labels)),balanced_accuracy=float(balanced_accuracy_score(y[te],labels[prob.argmax(axis=1)])),fit_seconds=elapsed)

def main():
 p=argparse.ArgumentParser(); p.add_argument('--datasets',nargs='+',type=int,default=list(DATASETS)); p.add_argument('--groups',nargs='+',choices=list('DWSP'),default=list('DWSP')); p.add_argument('--folds',type=int,default=5); p.add_argument('--repeats',type=int,default=2); p.add_argument('--trials',type=int,default=30); p.add_argument('--seed',type=int,default=42); p.add_argument('--threads',type=int,default=1); p.add_argument('--out',type=Path,default=Path('results/full')); args=p.parse_args()
 if min(args.trials,args.repeats,args.threads)<1 or args.folds<2: p.error('Invalid settings')
 settings=dict(folds=args.folds,repeats=args.repeats,trials=args.trials,seed=args.seed,threads=args.threads,python=platform.python_version(),platform=platform.platform(),versions={x:md.version(x) for x in ['scikit-learn','xgboost','lightgbm','catboost','openml','numpy','pandas','scipy','statsmodels','matplotlib','threadpoolctl']})
 meta=args.out/'metadata.json'
 if meta.exists() and json.loads(meta.read_text())!=settings: raise ValueError('Use a new output directory for changed settings')
 save(meta,settings)
 for d in args.datasets:
  X,y,cols=load(d,args.seed); cv=RepeatedStratifiedKFold(n_splits=args.folds,n_repeats=args.repeats,random_state=args.seed)
  for fold,(tr,te) in enumerate(cv.split(X,y)):
   seed=args.seed+fold
   for k,m in configurations(d,args.groups):
    path=args.out/'folds'/str(d)/f'{fold:02d}_{k}.json'
    if path.exists(): continue
    params=None; tuning=0.; scores=[]
    if k.startswith('S_'):
     it,iv=train_test_split(tr,test_size=.2,stratify=y[tr],random_state=seed)
     for i,params_i in enumerate(candidates(m,args.seed,args.trials)):
      trial_path=args.out/'trials'/str(d)/f'{fold:02d}_{k}_{i:02d}.json'
      if trial_path.exists(): trial=json.loads(trial_path.read_text())
      else:
       result=fit(X,y,it,iv,cols,m,k,seed,args.threads,params_i); trial=dict(params=params_i,**result); save(trial_path,trial)
      scores.append(trial); tuning+=trial['fit_seconds']
     params=min(scores,key=lambda x:x['log_loss'])['params']
    result=fit(X,y,tr,te,cols,m,k,seed,args.threads,params)
    save(path,dict(dataset=d,name=DATASETS[d],categorical=bool(cols),fold=fold,config=k,model=m,seed=seed,params=params,tuning_seconds=tuning,**result)); print(d,fold,k,result,flush=True)
if __name__=='__main__': main()
