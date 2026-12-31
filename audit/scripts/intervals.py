import pandas as pd,numpy as np
from scipy import stats
def ci(d,infl=None):
    d=np.asarray(d,float);n=len(d);v=d.var(ddof=1)
    se=np.sqrt(v*(1/n if infl is None else 1/n+infl));t=stats.t.ppf(.975,n-1);return "%+.4f [%+.4f,%+.4f]"%(d.mean(),d.mean()-t*se,d.mean()+t*se)
g=pd.read_csv('benchmark/results/v3_gap.csv')
for ep in (8,20):
    w=g[g.epochs==ep].pivot_table(index=['family','target','seed'],columns='model',values='auc')
    per=(w.full-w.classical).groupby(level=['family','target']).mean()
    print('gap ep',ep,'over PAIRS',ci(per),'wins',(per>0).sum(),'/',len(per),'median %+.4f'%per.median())
a=pd.concat([pd.read_csv('quantum/results/ablation_30seeds.csv'),pd.read_csv('quantum/results/control_30seeds.csv')])
w=a[a['eval']=='in_domain'].pivot_table(index=['dataset','seed'],columns='model',values='auc')
for ds,x in w.groupby(level=0):
    for m in ('bypass','frozen','classical'):
        d=x.full-x[m]; print('NB-corrected',ds,'full-'+m,ci(d,0.2/0.7),'| plain',ci(d))
i=pd.read_csv('benchmark/results/v3_invariant.csv'); print(i[i.k==-1].pivot_table(index='target',columns='method',values='auc').round(4))
print(pd.read_csv('benchmark/results/v3_invariant_diag.csv').pivot_table(index='target',columns='rep',values='source_id_acc').round(3).to_string())
