import sys,pandas as pd,numpy as np
sys.path[:0]=['.','experiments','scripts']  # run from repo root; argv[1] = dir with test.csv, p1.csv, p2.csv
from common import *
from run_official_heldout_eval import build_official_partitions,row_hashes
S=sys.argv[1]
te=pd.read_csv(S+'/test.csv',encoding='utf-8-sig')
tr=pd.concat([pd.read_csv(S+'/p1.csv',encoding='utf-8-sig'),pd.read_csv(S+'/p2.csv',encoding='utf-8-sig')],ignore_index=True)
tr.to_csv(S+'/train.csv',index=False)
pool,test,info=build_official_partitions(tr,te); print(info)
h=row_hashes(test); print('final test',len(test),'within-test dup rows beyond first',int(h.duplicated().sum()),'rows sharing a vector',int(h.duplicated(keep=False).sum()),'attack share of dup rows',test[h.duplicated().values].label.mean())
num=[c for c in test.columns if c not in IDENTIFIER_AND_LABEL_COLUMNS+('proto','service','state')]
print('within-test numeric dups',int(test.duplicated(subset=num).sum()))
# conflicting labels
for nm,fr in (('train',tr),('test',test)):
    k=row_hashes(fr); g=fr.groupby(k.values).label.nunique(); print(nm,'label-conflict vectors',int((g>1).sum()),'rows',int(k.isin(g[g>1].index).sum()))
# five-field ceiling
A=['proto','sttl','dttl','swin','dwin']
full_te=te; g=full_te.groupby(A).label.agg(['sum','size']); ceil=np.maximum(g['sum'],g['size']-g['sum']).sum()/len(full_te); print('P4 test ceiling (best per-vector decision on full official test)',ceil,len(full_te))
