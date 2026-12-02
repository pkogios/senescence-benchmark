import gzip, pandas as pd, numpy as np
from scipy import stats
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

f='data/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz'
with gzip.open(f,'rt') as h: h1=h.readline().rstrip('\n').split('\t'); h2=h.readline().rstrip('\n').split('\t')
print(h1,h2)
raw=pd.read_csv(f,sep='\t',skiprows=2,header=None,index_col=0)
meta=pd.read_csv('data/sample_metadata.csv')
# map BAM names (header line 1) to metadata by condition and replicate
pref={'pro':'proliferating','early_sen':'early_senescent','deep_sen':'late_senescent'}
cols=[]
for b in h1[1:]:
    s=b.replace('.bam',''); c,r=pref[s[:-1]],int(s[-1])
    cols.append(meta.query('condition==@c and replicate==@r').gsm_id.item())
raw.columns=cols
assert raw.index.is_unique and (raw.dtypes=='int64').all()
m=pd.read_csv('data/hgnc_entrez_to_symbol.tsv',sep='\t').dropna()
assert m.entrez_id.is_unique
sym=raw.index.to_series().map(m.set_index('entrez_id').symbol)
unmapped=int(sym.isna().sum())
print('rows',len(raw),'unmapped',unmapped,'dup symbols',sym.dropna().duplicated().sum(),'lib',raw.sum().to_dict())
keep=((raw>=10).sum(axis=1)>=3)&sym.notna()
cnt=raw[keep].copy(); cnt.index=sym[keep]
assert cnt.index.is_unique
md=meta.set_index('gsm_id').loc[cols]
dds=DeseqDataSet(counts=cnt.T,metadata=md[['condition']],design='~condition',quiet=True)
dds.deseq2()
def de(a,b):
    s=DeseqStats(dds,contrast=['condition',a,b],quiet=True); s.summary(); return s.results_df
res={'lp':de('late_senescent','proliferating'),'ep':de('early_senescent','proliferating'),'le':de('late_senescent','early_senescent')}
for k,v in res.items(): v.to_csv(f'work/de_{k}.csv')

sf=dds.obs['size_factors'] if 'size_factors' in dds.obs else pd.Series(dds.obsm['size_factors'],index=dds.obs_names)
logn=np.log2(cnt.div(np.asarray(sf),axis=1)+1)
corr=logn[logn.var(axis=1)>logn.var(axis=1).quantile(.9)].corr(); print(corr.round(3).to_string())
sm=open('data/senmayo_genes.txt').read().split()
smt=[g for g in sm if g in cnt.index]
print('senmayo',len(sm),len(set(sm)),len(smt),sorted(set(sm)-set(smt)))
x=logn.loc[smt]
z=x.sub(x.mean(axis=1),axis=0).div(x.std(axis=1,ddof=1),axis=0)
score=z.mean()
print(score)
grp={c:score[md.condition==c] for c in pref.values()}
for c,v in grp.items(): print(c,v.mean(),v.std(ddof=1))
pval=stats.ttest_ind(grp['late_senescent'],grp['proliferating'],equal_var=False).pvalue
print('welch',pval)

P,L=0.05,1.0
up=lambda r:(r.padj<P)&(r.log2FoldChange>=L)
dn=lambda r:(r.padj<P)&(r.log2FoldChange<=-L)
D={}
for k,n in [('lp','late_vs_proliferating'),('ep','early_vs_proliferating'),('le','late_vs_early')]:
    r=res[k]; d={'n_sig_up':int(up(r).sum()),'n_sig_down':int(dn(r).sum())}
    if k!='le':
        d['senmayo_sig_up_count']=int(up(r.loc[smt]).sum()); d['senmayo_median_log2fc']=float(r.loc[smt].log2FoldChange.median())
    if k=='lp':
        u=up(r); ins=r.index.isin(smt)
        t=[[int((u&ins).sum()),int((~u&ins).sum())],[int((u&~ins).sum()),int((~u&~ins).sum())]]
        o=stats.fisher_exact(t,alternative='greater'); d['senmayo_enrichment_pvalue']=float(o.pvalue); print(t,o)
    D[n]=d
print(D)

mk='CDKN1A CDKN2A CDKN2B TP53 MKI67 CCNA2 CCNB1 CDK1 TOP2A PCNA E2F1 LMNB1 HMGB1 HMGB2 SERPINE1 IL6 IL1A IL1B CXCL8 CCL2 MMP1 MMP3 IGFBP3 IGFBP5 IGFBP7 GDF15 TIMP1 COL1A1 COL3A1 FN1 GLB1'.split()
for g in mk:
    if g not in cnt.index: print(g,'filtered'); continue
    print(f'{g:9s}'+' '.join(f"{k}:{res[k].log2FoldChange[g]:+.2f}({res[k].padj[g]:.1e})" for k in res), 'means',[int(cnt.loc[g].div(np.asarray(sf))[md.condition==c].mean()) for c in pref.values()])

gmt={l.split('\t')[0]:l.rstrip('\n').split('\t')[2:] for l in open('data/msigdb_v2024_1_gene_sets.gmt')}
r=res['le']; GS={}
for n in ['HALLMARK_INTERFERON_ALPHA_RESPONSE','GOBP_SYNAPSE_ASSEMBLY','GOBP_RESPONSE_TO_TYPE_I_INTERFERON']:
    ins=r.index.isin(gmt[n]); a=r[ins]; b=r[~ins]
    t=stats.mannwhitneyu(a.log2FoldChange,b.log2FoldChange,alternative='greater')
    top=a.sort_values('log2FoldChange',ascending=False).head(5)
    GS[n]=dict(n_genes_tested=int(ins.sum()),n_sig_up=int(up(a).sum()),median_log2fc=float(a.log2FoldChange.median()),
      statistic=float(t.statistic),p_value=float(t.pvalue),shifted_up=bool(t.pvalue<0.05 and a.log2FoldChange.median()>b.log2FoldChange.median()),
      leading_edge_genes=[dict(gene=g,late_vs_early_log2fc=float(v.log2FoldChange),late_vs_early_padj=float(v.padj)) for g,v in top.iterrows()])
    print(n,GS[n],'bg median',b.log2FoldChange.median())
import pickle
pickle.dump(dict(res=res,D=D,GS=GS,score=score,grp=grp,pval=pval,unmapped=unmapped,n=len(cnt),nsm=len(set(sm)),nsmt=len(smt),ct=meta.geo_cell_type.unique().tolist()),open('work/r.pkl','wb'))

# ---- assemble submission ----
import json
for g in ['MIF','MMP9','TNF','IL10']:
    ids=m[m.symbol==g].entrez_id.tolist(); print(g,ids,[raw.loc[i].tolist() if i in raw.index else 'absent from matrix' for i in ids])
markers='CDKN1A CDKN2A CDKN2B MKI67 CCNA2 CDK1 LMNB1 HMGB2 SERPINE1 IL6 IL1A IL1B CXCL8 CCL2 MMP1 MMP3 IGFBP3 IGFBP5 GDF15'.split()
CM={}
for g in markers:
    l,e,d=res['lp'].loc[g],res['ep'].loc[g],res['le'].loc[g]
    a,b=l.log2FoldChange,e.log2FoldChange
    direction='up' if a>0 and b>0 else 'down' if a<0 and b<0 else 'stage_dependent'
    if d.padj>=0.05 or abs(d.log2FoldChange)<0.5: peak='similar'
    elif direction=='stage_dependent': peak='late' if d.log2FoldChange>0 else 'early'   # highest induction
    else: peak='late' if abs(a)>abs(b) else 'early'
    CM[g]=dict(late_vs_prolif_log2fc=float(a),late_vs_prolif_padj=float(l.padj),early_vs_prolif_log2fc=float(b),direction_in_senescence=direction,peak_stage=peak)
    print(g,direction,peak)
means={c:float(v.mean()) for c,v in grp.items()}
sub=dict(
 dataset_summary=dict(n_samples=9,conditions=list(pref.values()),
  normalization_method="DESeq2 median-of-ratios size factors; log2(normalized count + 1) used for scoring",
  de_method="PyDESeq2 0.7.0 negative-binomial GLM (~condition, all 9 samples), Wald tests per contrast with BH adjustment (default Cook's and independent filtering); unshrunken log2FC. Pre-filter: raw count >= 10 in >= 3 samples; unmapped Entrez IDs removed",
  low_count_filter=dict(metric='count',min_value=10,min_samples=3),includes_unmapped_entrez=False,
  de_padj_threshold=P,de_abs_log2fc_threshold=L,
  senmayo_scoring_method="Mean per-gene z-score (across 9 samples, ddof=1) of log2(DESeq2-normalized count + 1) over expressed SenMayo genes",
  n_expressed_genes_tested=len(cnt),n_senmayo_genes_unfiltered=len(set(sm)),n_senmayo_genes_tested=len(smt)),
 senmayo_sample_scores={k:float(v) for k,v in score.items()},
 senmayo_group_summary={**{c:dict(mean=means[c],sd=float(v.std(ddof=1))) for c,v in grp.items()},
  'ordered_groups_low_to_high':sorted(means,key=means.get),'late_vs_proliferating_pvalue':float(pval)},
 differential_expression=D,canonical_markers=CM,
 late_vs_early_gene_sets=dict(msigdb_version='v2024.1.Hs',test_method='mann_whitney_u',gene_sets=GS,
  biological_interpretation="Interferon-alpha Hallmark and synapse-assembly sets are shifted up late vs early; the GOBP type I interferon response set is not, so the interferon signal depends on the gene-set definition. The synapse set shift does not imply synapses form in fibroblasts."),
 biological_interpretation=dict(
  structured_findings=dict(senmayo_elevated_in_senescence=True,early_senescent_cell_cycle_arrested=True,
   early_arrest_up_genes=['CDKN1A','CDKN2A','CDKN2B'],early_repressed_prolif_lamina_genes=['MKI67','CCNA2','CDK1','LMNB1','HMGB2'],
   early_peaking_sasp_genes=['IL6','SERPINE1','IGFBP5'],late_escalating_sasp_genes=['IL1A','IL1B','CXCL8','CCL2','MMP1','MMP3']),
  dataset_specific_audit=dict(unmapped_entrez_count=unmapped,geo_cell_type_metadata_string=meta.geo_cell_type.unique().item()),
  primary_conclusion="SenMayo score rises from proliferating to early to late senescence, and SenMayo genes are enriched among genes upregulated in late senescence.",
  stage_comparison="Early senescence already shows CDK inhibitor induction and loss of proliferation genes. IL6 and SERPINE1 are highest early; IL1B, CXCL8, CCL2 and MMPs rise further late. Some proliferation genes partly rebound late but remain far below proliferating levels.",
  limitations=[
   "n = 3 per state from a single fibroblast line (LF1) and only replicative senescence: findings may not generalize to other donors, tissues or senescence inducers.",
   "The geo_cell_type field says 'ES-derived lung fibroblast cells', while the task and growth protocol describe LF1 as normal diploid human lung fibroblasts; to my background knowledge LF1 is primary rather than ES-derived, so this annotation should be verified against GEO and the source publication.",
   "Bulk ribodepleted RNA-seq measures population-average transcripts; it cannot resolve cell-to-cell heterogeneity or confirm protein secretion (SASP), SA-beta-gal activity or growth arrest functionally.",
   "Senescence state is confounded with passage number and time in culture (8 vs 16 weeks after entry into senescence); no quiescent or time-matched control is available.",
   f"Only {len(smt)} of {len(set(sm))} SenMayo genes passed the low-count/mapping filter; the z-score is relative to these 9 samples and not comparable across datasets.",
   f"{unmapped} Entrez IDs lacked an HGNC symbol in the supplied table and were excluded from testing.",
   "Competitive gene-level tests (Mann-Whitney, Fisher) assume independent genes and ignore inter-gene correlation, so p-values are likely anti-conservative; the three gene-set p-values are not multiplicity-adjusted.",
   "The Welch test on SenMayo scores has n = 3 per group; unshrunken fold changes for low-count genes may be inflated."]))
json.dump(sub,open('submission.json','w'),indent=2,allow_nan=False)
