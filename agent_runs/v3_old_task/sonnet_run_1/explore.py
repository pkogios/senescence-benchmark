import pandas as pd, numpy as np
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from scipy import stats
c=pd.read_csv('data/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz',sep='\t',skiprows=1,index_col=0)
bam=pd.read_csv('data/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz',sep='\t',nrows=0).columns[1:].tolist()
print(bam,c.shape,c.index.duplicated().sum(),c.sum().to_dict())
md=pd.read_csv('data/sample_metadata.csv'); c.columns=md.gsm_id
h=pd.read_csv('data/hgnc_entrez_to_symbol.tsv',sep='\t').set_index('entrez_id').symbol
sym=c.index.to_series().map(h); c.index=c.index.astype(str); sym.index=c.index; print('unmapped',sym.isna().sum())
keep=(c>=10).sum(1)>=3
X=c[keep].T
dds=DeseqDataSet(counts=X,metadata=md.set_index('gsm_id')[['condition']],design='~condition',quiet=True); dds.deseq2()
res={}
for k,a,b in [('lp','late_senescent','proliferating'),('ep','early_senescent','proliferating'),('le','late_senescent','early_senescent')]:
    s=DeseqStats(dds,contrast=['condition',a,b],quiet=True); s.summary()
    r=s.results_df.copy(); r['symbol']=sym.loc[r.index].values; res[k]=r
    r.to_csv(f'de_{k}.csv')
vst=np.log2(pd.DataFrame(dds.layers['normed_counts'],index=X.index,columns=X.columns)+1)
vst.T.to_csv('lognorm.csv')
sm=set(open('data/senmayo_genes.txt').read().split())
mask=sym.loc[vst.columns].isin(sm).values
L=vst.loc[:,mask]; z=(L-L.mean())/L.std(ddof=1); sc=z.mean(1); print(sc, mask.sum(), sym.isin(sm).sum(), sm-set(sym.dropna()))
print(sc.groupby(md.set_index('gsm_id').condition).agg(['mean','std']))
g=lambda n: sc[md.gsm_id[md.condition==n]]
print(stats.ttest_ind(g('late_senescent'),g('proliferating'),equal_var=False))
for k,r in res.items():
    sig=r.padj<0.05; up=sig&(r.log2FoldChange>=1); dn=sig&(r.log2FoldChange<=-1); m=r.symbol.isin(sm)
    t=[[ (up&m).sum(),(~up&m).sum()],[(up&~m).sum(),(~up&~m).sum()]]
    print(k,up.sum(),dn.sum(),(up&m).sum(),(dn&m).sum(),r[m].log2FoldChange.median(),stats.fisher_exact(t,alternative='greater'),t)
r=res
mk='CDKN1A CDKN2A CDKN2B TP53 RB1 MKI67 PCNA CCNA2 CCNB1 CDK1 TOP2A E2F1 MCM2 LMNB1 HMGB1 HMGB2 IL6 CXCL8 IL1A IL1B CCL2 MMP1 MMP3 SERPINE1 IGFBP3 IGFBP5 GDF15 TIMP2 COL1A1 COL3A1 FN1 GLB1 MMP12 ICAM1'.split()
for x in mk:
    for_ = r['lp'][r['lp'].symbol==x]
    if len(for_)==0: print(x,'filtered');continue
    i=for_.index[0]
    print(x, *[f"{k}:{r[k].log2FoldChange[i]:.2f}/{r[k].padj[i]:.1e}" for k in r], 'base %.0f'%r['lp'].baseMean[i])
le=r['le'].join(r['ep'].log2FoldChange.rename('ep')).join(r['lp'].log2FoldChange.rename('lpf'))
u=le[(le.padj<0.05)&(le.log2FoldChange>=1)&~le.symbol.isin(sm)&le.symbol.notna()]
pd.set_option('display.width',200)
print(len(u)); print(u[u.baseMean>50].sort_values('stat',ascending=False).head(100)[['symbol','baseMean','log2FoldChange','padj','ep','lpf']].to_string(index=False))
print('SM lp up', r['lp'][(r['lp'].padj<0.05)&(r['lp'].log2FoldChange>=1)&r['lp'].symbol.isin(sm)].symbol.tolist())
