import pandas as pd, numpy as np, sys
from scipy import stats
import scikit_posthocs as sp
r=pd.read_csv(sys.argv[1])
P=r.pivot_table(index=['origen','unique_id'],columns='metodo',values='RMSSE').dropna()
print('bloques',P.shape, 'series',r.unique_id.nunique())
print(P.mean().round(4).sort_values())
rng=np.random.default_rng(42); ids=P.index.get_level_values('unique_id').unique()
for ch in ['Chronos-mediana','Chronos-media']:
    d=(P[ch]-P['GRU']).groupby(level='unique_id').apply(list)
    arr=[np.array(d[i]) for i in ids]
    sums=np.array([a.sum() for a in arr]); cnt=np.array([len(a) for a in arr])
    bs=[]
    for b in range(5000):
        s=rng.integers(0,len(ids),len(ids)); bs.append(sums[s].sum()/cnt[s].sum())
    lo,hi=np.percentile(bs,[2.5,97.5]); delta=0.02*P['GRU'].mean()
    print(ch,'diff media %.4f IC95 [%.4f, %.4f] delta %.4f noinf=%s'%((P[ch]-P.GRU).mean(),lo,hi,delta,hi<delta), 'mejor que GRU %.1f%%'%((P[ch]<P.GRU).mean()*100))
fr=stats.friedmanchisquare(*[P[c] for c in P.columns]); print('Friedman chi2=%.1f p=%.3g k=%d N=%d'%(fr.statistic,fr.pvalue,P.shape[1],P.shape[0]))
rk=P.rank(axis=1).mean().sort_values(); print(rk.round(3))
k=P.shape[1];N=P.shape[0]; q=3.102 # k=9
print('CD %.4f'%(q*np.sqrt(k*(k+1)/(6*N))))
rows=[]
for a in ['Chronos-mediana','Chronos-media']:
  for b in ['GRU','LSTM','TSB','MediaMovil13','SBA','Croston','NaiveEstacional']:
    w=stats.wilcoxon(P[a],P[b]); rows.append(dict(a=a,b=b,p=w.pvalue,med=(P[a]-P[b]).median(),win=(P[a]<P[b]).mean()*100))
df=pd.DataFrame(rows); m=len(df); o=np.argsort(df.p.values); adj=np.empty(m); run=0
for rank,i in enumerate(o): run=max(run,min(1,(m-rank)*df.p.values[i])); adj[i]=run
df['p_holm']=adj; print(df.to_string())
cl=r.drop_duplicates(['origen','unique_id']).set_index(['origen','unique_id'])['clase']; P2=P.join(cl)
for c,g in P2.groupby('clase'):
  g=g.drop(columns='clase'); rr=g.rank(axis=1).mean().sort_values()
  print(c,len(g),dict(rr.round(2).head(4)), 'ChrMed<GRU %.1f%% p=%.3g'%((g['Chronos-mediana']<g.GRU).mean()*100, stats.wilcoxon(g['Chronos-mediana'],g.GRU).pvalue))
print((P.idxmin(axis=1).value_counts(normalize=True)*100).round(1))
PM=r.pivot_table(index=['origen','unique_id'],columns='metodo',values='MASE').dropna()
print('Friedman MASE',stats.friedmanchisquare(*[PM[c] for c in PM.columns]).pvalue)
