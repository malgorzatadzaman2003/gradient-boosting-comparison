import numpy as np
MODELS = ['GB','HGB','XGB','LGBM','Cat']
DATASETS = dict(zip([1063,40994,1510,1480,11,1464,37,469,458,54,50,307,31,1494,1068,1462,1049,23,1050,40975,40982,14,1067,40984,1487,46,3,44,40983,40701,1489,1497,40499,28,1475,182,4538,32,4534,6,41027,1461,151,40668], ['kc2','climate','wdbc','ilpd','balance','blood','diabetes','dmft','authorship','vehicle','tic-tac-toe','vowel','credit-g','qsar','pc1','banknote','pc4','cmc','pc3','car','steel','mfeat-fourier','kc1','segment','ozone','splice','kr-vs-kp','spambase','wilt','churn','phoneme','wall-robot','texture','optdigits','theorem','satimage','gesture','pendigits','phishing','letter','chess','bank-marketing','electricity','connect-4']))
CATEGORICAL = {1480,469,50,307,31,23,40975,46,3,40701,4534,1461,151,40668}
W = {
 'GB':dict(n_estimators=500,learning_rate=.05,max_depth=6,min_samples_leaf=1,subsample=1.,max_features=None),
 'HGB':dict(max_iter=500,learning_rate=.05,max_depth=6,max_leaf_nodes=64,min_samples_leaf=1,l2_regularization=1,max_bins=255),
 'XGB':dict(n_estimators=500,learning_rate=.05,max_depth=6,reg_lambda=1,min_child_weight=.001,max_bin=255,subsample=1.,colsample_bytree=1.,tree_method='hist',grow_policy='depthwise'),
 'LGBM':dict(n_estimators=500,learning_rate=.05,max_depth=6,num_leaves=64,min_child_samples=1,reg_lambda=1,max_bin=255,subsample=1.,colsample_bytree=1.),
 'Cat':dict(iterations=500,learning_rate=.05,depth=6,l2_leaf_reg=1,border_count=255,bootstrap_type='No',boosting_type='Plain',grow_policy='SymmetricTree',rsm=1.)}
P = {'P1':('XGB',dict(grow_policy='lossguide',max_depth=0,max_leaves=64)), 'P2':('XGB',dict(tree_method='exact')), 'P3':('Cat',dict(grow_policy='Depthwise')), 'P4':('Cat',dict(boosting_type='Ordered')), 'P5':('Cat',{}), 'P6':('LGBM',{}), 'P7':('Cat',dict(random_strength=0))}
def configurations(dataset, groups):
 for g in groups:
  if g=='P':
   for p,(m,_) in P.items():
    if p=='P2' and dataset in CATEGORICAL or p in ('P5','P6') and dataset not in CATEGORICAL: continue
    yield p,m
  else:
   for m in MODELS: yield f'{g}_{m}',m

def candidates(model,seed=42,n=30):
 rng=np.random.default_rng(seed+MODELS.index(model)); yield W[model].copy()
 def log(a,b): return float(np.exp(rng.uniform(np.log(a),np.log(b))))
 for _ in range(n-1):
  p=W[model].copy(); p['learning_rate']=log(.01,.3)
  if model in ('GB','XGB','Cat'): p['depth' if model=='Cat' else 'max_depth']=round(log(2,12))
  if model=='HGB': p.update(max_depth=None,max_leaf_nodes=round(log(2,4096)),l2_regularization=log(1e-8,10))
  if model=='LGBM': p.update(max_depth=-1,num_leaves=round(log(2,4096)),reg_alpha=log(1e-8,10),reg_lambda=log(1e-8,10))
  if model=='XGB': p.update(reg_alpha=log(1e-8,1),reg_lambda=log(1e-8,1))
  if model=='Cat': p['l2_leaf_reg']=log(.5,30)
  yield p
