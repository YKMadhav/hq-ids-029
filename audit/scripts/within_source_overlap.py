import sys,numpy as np,pandas as pd,xgboost as xgb
from sklearn.metrics import roc_auc_score
R='.'; S=sys.argv[1]; sys.path.insert(0,R+'/benchmark'); import os  # run from repo root; S holds nf3/ with the four v3 samples
os.environ['HQIDS_NF3']=S+'/nf3'; import bcommon3 as B
D=B.load(); COLS=B.feats(D['NF3_UNSW']); X={s:B.X_of(D[s],COLS) for s in B.SRC}
XG=lambda:xgb.XGBClassifier(n_estimators=150,max_depth=6,learning_rate=.1,subsample=.8,colsample_bytree=.8,tree_method='hist',n_jobs=1,random_state=0,verbosity=0)
res=pd.read_csv(R+'/benchmark/results/v3_novelty.csv'); ref=res[res.arm=='within_source_family_unseen']
out=[]
for _,r in ref.iterrows():
    F,T=r.family,r.target; d=D[T]; fam=d.fam.values; y=d.Label.values
    iF=np.flatnonzero(fam==F); iB=np.flatnonzero(fam=='Benign')
    rs=np.random.RandomState(2); pF=rs.permutation(iF); pB=rs.permutation(iB)[300:]
    iT=np.flatnonzero((d.pool=='balanced').values&(fam!=F)); sel=np.random.RandomState(0).choice(iT,min(8000,len(iT)),replace=False)
    m=XG(); m.fit(X[T][sel],y[sel])
    def score(bt):
        te=np.r_[pF,bt]; return roc_auc_score(np.r_[np.ones(len(pF)),np.zeros(len(bt))],m.predict_proba(X[T][te])[:,1])
    bt=pB[:20000]; ov=np.intersect1d(sel,bt)
    h=pd.util.hash_pandas_object(pd.DataFrame(X[T]).round(6),index=False).values
    clean=bt[~np.isin(h[bt],h[sel])]
    out.append(dict(F=F,T=T,committed=r.auc,rerun=score(bt),n_bt=len(bt),row_overlap=len(ov),vec_twin=len(bt)-len(clean),no_overlap=score(clean)))
o=pd.DataFrame(out); print(o.round(4).to_string(index=False)); print(o[['committed','rerun','no_overlap']].mean().round(4).to_string())
