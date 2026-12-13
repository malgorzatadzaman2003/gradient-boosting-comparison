import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from boostbench.config import MODELS,DATASETS,CATEGORICAL,P

def test(d):
 d=np.round(d.dropna().to_numpy(),12); nz=d[d!=0]
 if not len(nz): p=1. if len(d) else np.nan
 else: p=wilcoxon(nz,alternative='two-sided',method='exact' if len(np.unique(abs(nz)))==len(nz) else 'approx').pvalue
 return dict(n=len(d),median=float(np.median(d)) if len(d) else np.nan,positive=int(sum(d>0)),negative=int(sum(d<0)),ties=int(sum(d==0)),p=p)

def comparisons(w):
 def col(k): return w[k] if k in w else pd.Series(np.nan,index=w.index)
 for b in MODELS[:-1]:
  base=col('D_'+b)-col('D_Cat'); yield 'H1',b,base,44
  yield 'H2',b,base-(col('W_'+b)-col('W_Cat')),44
  yield 'H4',b,base-(col('S_'+b)-col('S_Cat')),44
 yield 'H3','P5', (col('P5')-col('W_Cat')).loc[w.index.isin(CATEGORICAL)],14
 for k,(m,_) in P.items():
  if k=='P5': continue
  d=col(k)-col('W_'+m); n=44
  if k=='P2': d=d.loc[~d.index.isin(CATEGORICAL)]; n=30
  if k=='P6': d=d.loc[d.index.isin(CATEGORICAL)]; n=14
  yield 'PB5',k,d,n

def main():
 p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=Path('results/full')); a=p.parse_args(); root=a.out; dest=root/'analysis'; dest.mkdir(parents=True,exist_ok=True)
 meta=json.loads((root/'metadata.json').read_text()); rows=[json.loads(f.read_text()) for f in (root/'folds').glob('*/*.json')]; df=pd.DataFrame(rows)
 if df.empty: raise ValueError('No results')
 df.to_csv(dest/'fold_results.csv',index=False)
 keys=['dataset','config']; counts=df.groupby(keys).fold.nunique(); complete=counts[counts==meta['folds']*meta['repeats']].index
 agg=df.groupby(keys)[['log_loss','balanced_accuracy','fit_seconds','tuning_seconds']].mean().loc[complete].reset_index(); agg.to_csv(dest/'dataset_means.csv',index=False)
 if agg.empty: raise ValueError('No complete configurations')
 full_protocol=(meta['folds'],meta['repeats'],meta['trials'])==(5,2,30)
 for metric in ['log_loss','balanced_accuracy']:
  w=agg.pivot(index='dataset',columns='config',values=metric); w=w if metric=='log_loss' else -w
  records=[]; diffs=[]
  for family,name,d,n in comparisons(w):
   records.append(dict(family=family,comparison=name,expected=n,**test(d)))
   diffs.extend(dict(family=family,comparison=name,dataset=i,categorical=i in CATEGORICAL,delta=v) for i,v in d.dropna().items())
  t=pd.DataFrame(records); t['p_holm']=np.nan; ix=t.family=='PB5'
  if t.loc[ix,'p'].notna().all() and (t.loc[ix,'n']==t.loc[ix,'expected']).all() and full_protocol: t.loc[ix,'p_holm']=multipletests(t.loc[ix,'p'],method='holm')[1]
  t.to_csv(dest/f'{metric}_tests.csv',index=False); pd.DataFrame(diffs).to_csv(dest/f'{metric}_differences.csv',index=False)
  if metric=='log_loss':
   status={}
   for h,g in t.groupby('family'):
    if h=='PB5': continue
    status[h]='incomplete/pilot' if not full_protocol or not (g.n==g.expected).all() else ('supported' if ((g.p<.05)&(g['median']>0)).all() else 'not supported')
   (dest/'hypotheses.json').write_text(json.dumps(status,indent=2))
   for family in ['H1','H2','H3','H4','PB5']:
    subset=[(name,d.dropna()) for f,name,d,n in comparisons(w) if f==family and d.notna().any()]
    if subset:
     fig,ax=plt.subplots(); ax.boxplot([d for _,d in subset]); ax.set_xticks(range(1,len(subset)+1),[n for n,_ in subset]); ax.axhline(0,color='gray'); ax.set_ylabel('Log loss difference'); fig.tight_layout(); fig.savefig(dest/f'{family}.png'); plt.close(fig)
   ranks={}
   for g in 'DWS':
    cols=[g+'_'+m for m in MODELS]; z=w.reindex(columns=cols).dropna()
    if len(z): ranks[g]=z.rank(axis=1).mean().rename(index=lambda x:x[2:])
   if ranks:
    r=pd.DataFrame(ranks); r.to_csv(dest/'ranks.csv'); ax=r.plot.bar(); ax.set_ylabel('Mean rank (lower is better)'); ax.figure.tight_layout(); ax.figure.savefig(dest/'ranks.png'); plt.close(ax.figure)
   for g in 'DWS':
    z=w.reindex(columns=[g+'_'+m for m in MODELS]); delta=z.subtract(z[g+'_Cat'],axis=0).drop(columns=g+'_Cat'); delta.columns=MODELS[:-1]
    for cat in [False,True]:
     q=delta.loc[delta.index.isin(CATEGORICAL)==cat].dropna(how='all')
     if len(q):
      ax=q.plot.bar(figsize=(max(8,len(q)*.35),5)); ax.set_ylabel('Other minus Cat log loss'); ax.figure.tight_layout(); ax.figure.savefig(dest/f'gap_{g}_{cat}.png'); plt.close(ax.figure)
 time=agg[agg.config.str.startswith(('D_','W_','S_'))].copy();
 if time.empty: return
 time['total_seconds']=time.fit_seconds+time.tuning_seconds; time.groupby('config')[['fit_seconds','tuning_seconds','total_seconds']].median().to_csv(dest/'times.csv'); ax=time.groupby('config').total_seconds.median().plot.bar(); ax.set_ylabel('Median total seconds'); ax.figure.tight_layout(); ax.figure.savefig(dest/'times.png'); plt.close(ax.figure)
if __name__=='__main__': main()
