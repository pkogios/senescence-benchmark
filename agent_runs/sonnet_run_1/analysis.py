import pandas as pd, numpy as np, json, gzip
from scipy import stats
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
meta=pd.read_csv('data/sample_metadata.csv')
c=pd.read_csv('data/GSE109700_LF1_Counts_HiSat2_FeatureCounts.txt.gz',sep='\t',skiprows=1,index_col=0)
gsm=list(meta.gsm_id); c.columns=gsm
cond=dict(zip(meta.gsm_id,meta.condition))
m=pd.read_csv('data/hgnc_entrez_to_symbol.tsv',sep='\t').dropna()
m=m.drop_duplicates('entrez_id')
mp=dict(zip(m.entrez_id.astype(int),m.symbol))
c.index=c.index.astype(int)
unm=int((~c.index.isin(mp)).sum()); print('unmapped',unm,len(c))
c=c[c.index.isin(mp)].copy(); c['sym']=[mp[i] for i in c.index]
c=c.groupby('sym').sum()  # collapse duplicate symbols
keep=(c>=10).sum(axis=1)>=3; c=c[keep]; print('tested',len(c))
cm=pd.DataFrame({'condition':[cond[g] for g in gsm]},index=gsm)
dds=DeseqDataSet(counts=c.T.astype(int),metadata=cm,design='~condition',refit_cooks=True,quiet=True)
dds.deseq2()
res={}
for k,(a,b) in {'late_vs_prolif':('late_senescent','proliferating'),'early_vs_prolif':('early_senescent','proliferating'),'late_vs_early':('late_senescent','early_senescent')}.items():
    ds=DeseqStats(dds,contrast=['condition',a,b],quiet=True); ds.summary(); r=ds.results_df.copy()
    r['padj']=r.padj.fillna(1.0); res[k]=r
PA,LF=0.05,1.0
sm=[l.strip() for l in open('data/senmayo_genes.txt') if l.strip()]
smt=[g for g in sm if g in c.index]
# score: mean per-gene z-score of log2CPM
lcpm=np.log2(c/c.sum()*1e6+1)
z=lcpm.loc[smt].sub(lcpm.loc[smt].mean(1),axis=0).div(lcpm.loc[smt].std(1,ddof=1),axis=0)
sc=z.mean(0)
grp={g:[x for x in gsm if cond[x]==g] for g in ['proliferating','early_senescent','late_senescent']}
gs={g:{'mean':float(sc[v].mean()),'sd':float(sc[v].std(ddof=1))} for g,v in grp.items()}
order=sorted(gs,key=lambda g:gs[g]['mean'])
gs['ordered_groups_low_to_high']=order
gs['late_vs_proliferating_pvalue']=float(stats.ttest_ind(sc[grp['late_senescent']],sc[grp['proliferating']],equal_var=False).pvalue)
def up(r): return (r.padj<PA)&(r.log2FoldChange>=LF)
def dn(r): return (r.padj<PA)&(r.log2FoldChange<=-LF)
de={}
for k in res:
    r=res[k]; d={'n_sig_up':int(up(r).sum()),'n_sig_down':int(dn(r).sum())}
    if k!='late_vs_early':
        s=r.loc[smt]; d['senmayo_sig_up_count']=int(up(s).sum()); d['senmayo_median_log2fc']=float(s.log2FoldChange.median())
    if k=='late_vs_prolif':
        u=up(r); ins=r.index.isin(smt)
        t=[[int((u&ins).sum()),int((u&~ins).sum())],[int((~u&ins).sum()),int((~u&~ins).sum())]]
        d['senmayo_enrichment_pvalue']=float(stats.fisher_exact(t,alternative='greater')[1])
    de[{'late_vs_prolif':'late_vs_proliferating','early_vs_prolif':'early_vs_proliferating'}.get(k,k)]=d
L,E,LE=res['late_vs_prolif'],res['early_vs_prolif'],res['late_vs_early']
markers={'CDKN1A':0,'CDKN2A':0,'TP53':0,'LMNB1':0,'MKI67':0,'PCNA':0,'CCNB1':0,'E2F1':0,'IL6':0,'CXCL8':0,'MMP1':0,'MMP3':0,'SERPINE1':0,'IGFBP7':0,'CDKN2B':0,'CCNA2':0,'TOP2A':0,'IL1B':0,'CCL2':0,'FN1':0}
cm_={}
for g in markers:
    if g not in L.index: print('missing',g); continue
    l,e=L.loc[g,'log2FoldChange'],E.loc[g,'log2FoldChange']; le=LE.loc[g]
    if l>0 and e>0: dr='up'
    elif l<0 and e<0: dr='down'
    else: dr='stage_dependent'
    if le.padj>=0.05 or abs(le.log2FoldChange)<0.5: ps='similar'
    elif l>0 or e>0: ps='late' if l>e else 'early'
    else: ps='late' if l<e else 'early'
    cm_[g]=dict(late_vs_prolif_log2fc=float(l),late_vs_prolif_padj=float(L.loc[g,'padj']),early_vs_prolif_log2fc=float(e),direction_in_senescence=dr,peak_stage=ps)
    print(g,round(e,2),round(l,2),round(le.log2FoldChange,2),le.padj,dr,ps)
# gene sets
gmt={l.split('\t')[0]:l.strip().split('\t')[2:] for l in open('data/msigdb_v2024_1_gene_sets.gmt')}
gsr={}
for n in ['HALLMARK_INTERFERON_ALPHA_RESPONSE','GOBP_SYNAPSE_ASSEMBLY','GOBP_RESPONSE_TO_TYPE_I_INTERFERON']:
    ge=[g for g in set(gmt[n]) if g in LE.index]; ins=LE.index.isin(ge)
    a=LE.log2FoldChange[ins]; b=LE.log2FoldChange[~ins]
    U,p=stats.mannwhitneyu(a,b,alternative='greater')
    top=LE.loc[ge].sort_values('log2FoldChange',ascending=False).head(5)
    gsr[n]=dict(n_genes_tested=len(ge),n_sig_up=int(up(LE.loc[ge]).sum()),median_log2fc=float(a.median()),statistic=float(U),p_value=float(p),shifted_up=bool(p<0.05 and a.median()>0),
      leading_edge_genes=[dict(gene=g,late_vs_early_log2fc=float(r.log2FoldChange),late_vs_early_padj=float(r.padj)) for g,r in top.iterrows()])
    print(n,len(gmt[n]),gsr[n]['n_genes_tested'],gsr[n]['p_value'],gsr[n]['median_log2fc'])
mk=cm_
prolif_arrest=[g for g in ['CDKN1A','CDKN2A','CDKN2B','TP53'] if g in mk and mk[g]['early_vs_prolif_log2fc']>0 and E.loc[g,'padj']<0.05]
rep=[g for g in ['LMNB1','MKI67','PCNA','CCNB1','E2F1','CCNA2','TOP2A'] if g in mk and mk[g]['early_vs_prolif_log2fc']<0 and E.loc[g,'padj']<0.05]
sasp=['IL6','CXCL8','MMP1','MMP3','SERPINE1','IGFBP7','IL1B','CCL2','FN1']
ep=[g for g in sasp if g in mk and mk[g]['peak_stage']=='early']
lp=[g for g in sasp if g in mk and mk[g]['peak_stage']=='late' and mk[g]['late_vs_prolif_log2fc']>0]
out=dict(dataset_summary=dict(n_samples=9,conditions=['proliferating','early_senescent','late_senescent'],
 normalization_method='DESeq2 median-of-ratios size factors for DE; log2(CPM+1) with per-gene z-scoring for SenMayo scoring',
 de_method='PyDESeq2 (negative binomial Wald test, design ~condition, no LFC shrinkage, Cook refit); genes kept if raw count>=10 in >=3 of 9 samples; mapped HGNC genes only',
 low_count_filter=dict(metric='count',min_value=10.0,min_samples=3),includes_unmapped_entrez=False,de_padj_threshold=PA,de_abs_log2fc_threshold=LF,
 senmayo_scoring_method='Mean across SenMayo genes (expressed/tested) of per-gene z-scored log2(CPM+1); late vs proliferating by Welch t-test',
 n_expressed_genes_tested=len(c),n_senmayo_genes_unfiltered=len(set(sm)),n_senmayo_genes_tested=len(smt)),
 senmayo_sample_scores={g:float(sc[g]) for g in gsm},senmayo_group_summary=gs,differential_expression=de,canonical_markers=mk,
 late_vs_early_gene_sets=dict(msigdb_version='v2024.1.Hs',test_method='mann_whitney_u',gene_sets=gsr,biological_interpretation='One-sided Mann-Whitney U of set log2FC vs all other tested genes.'),
 biological_interpretation=dict(structured_findings=dict(senmayo_elevated_in_senescence=bool(gs['late_senescent']['mean']>gs['proliferating']['mean'] and gs['early_senescent']['mean']>gs['proliferating']['mean']),
  early_senescent_cell_cycle_arrested=bool(len(rep)>=2 and len(prolif_arrest)>=1),early_arrest_up_genes=prolif_arrest,early_repressed_prolif_lamina_genes=rep,early_peaking_sasp_genes=ep,late_escalating_sasp_genes=lp),
  dataset_specific_audit=dict(unmapped_entrez_count=unm,geo_cell_type_metadata_string=str(meta.geo_cell_type.iloc[0])),
  primary_conclusion='SenMayo score and SASP genes rise with senescence; proliferation/lamina genes fall.',
  stage_comparison='See canonical_markers peak_stage and late_vs_early DE counts.',
  limitations=['n=3 replicates per state gives limited power and unstable dispersion estimates; no LFC shrinkage so low-count genes may have inflated log2FC.',
  'Metadata labels the cells as ES-derived lung fibroblasts while the task describes LF1 primary lung fibroblasts; cell-type provenance is ambiguous.',
  'Replicative senescence stages are confounded with passage/time in culture (8 vs 16 weeks) and possible batch effects; ribodepleted total RNA with featureCounts and gene-level collapsing of duplicate symbols.',
  'Unmapped Entrez IDs were excluded, and SenMayo scoring uses only the genes passing the expression filter; z-scored log-CPM scoring is sensitive to composition shifts.']))
json.dump(out,open('submission.json','w'),indent=1)
print(gs,de,out['biological_interpretation']['structured_findings'])
