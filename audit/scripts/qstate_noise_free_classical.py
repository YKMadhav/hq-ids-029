import sys,json,math,numpy as np
sys.path.insert(0,'qadv/qstate')
src=open('qadv/qstate/hw_run.py').read()
ns={'np':np,'math':math}
prior=dict(attack='rotate',dmax=.2,pmax=.12,flo=.5,fhi=.9)
s=src.index('def bayes_table_X'); e=src.index('def get_backend'); ns['DEFAULT_PRIOR']=prior; exec(src[s:e],ns)
for N in (3,):
    t=ns['bayes_table_X'](N,prior); G=200
    d=(np.arange(G)+.5)*.2/G; p=(np.arange(G)+.5)*.12/G; f=(np.arange(40)+.5)*.4/40+.5
    D,P=np.meshgrid(d,p,indexing='ij'); xc=((1-P)*np.cos(D)).ravel()
    D3,P3,F3=np.meshgrid(d,p,f,indexing='ij'); xa=((1-P3)*np.cos(D3+F3)).ravel()
    for name,x,c in (('clean',xc,0),('att',xa,1)):
        pp=(1+x)/2; ns[name]=sum(math.comb(N,k)*np.mean(pp**k*(1-pp)**(N-k))*(t[k]!=c) for k in range(N+1))
    print('N',N,'table',t,'ideal fixed-X classical error',0.5*(ns['clean']+ns['att']))
