exec(open('explore.py',encoding='utf-8-sig').read().split("mk='CDKN1A")[0])
import json
cond=md.set_index('gsm_id').condition
conds=['proliferating','early_senescent','late_senescent']
grp={n:{'mean':float(sc[cond==n].mean()),'sd':float(sc[cond==n].std(ddof=1))} for n in conds}
grp['ordered_groups_low_to_high']=sorted(conds,key=lambda n:grp[n]['mean'])
grp['late_vs_proliferating_pvalue']=float(stats.ttest_ind(sc[cond=='late_senescent'],sc[cond=='proliferating'],equal_var=False).pvalue)
de={}
for key,k in [('late_vs_proliferating','lp'),('early_vs_proliferating','ep'),('late_vs_early','le')]:
    r=res[k]; sig=r.padj<0.05; up=sig&(r.log2FoldChange>=1); dn=sig&(r.log2FoldChange<=-1); m=r.symbol.isin(sm)
    d={'n_sig_up':int(up.sum()),'n_sig_down':int(dn.sum())}
    if k!='le': d.update(senmayo_sig_up_count=int((up&m).sum()),senmayo_median_log2fc=float(r[m].log2FoldChange.median()))
    if k=='lp': d['senmayo_enrichment_pvalue']=float(stats.fisher_exact([[(up&m).sum(),(~up&m).sum()],[(up&~m).sum(),(~up&~m).sum()]],alternative='greater').pvalue)
    de[key]=d
def get(k,g):
    x=res[k][res[k].symbol==g]; assert len(x)==1,g; return x.iloc[0]
markers={}
for g,d in [('CDKN1A','up'),('CDKN2A','up'),('CDKN2B','up'),('MKI67','down'),('CCNA2','down'),('CDK1','down'),('LMNB1','down'),('HMGB1','down'),('HMGB2','down'),('IL6','up'),('IL1A','up'),('IL1B','up'),('CXCL8','up'),('CCL2','up'),('SERPINE1','up'),('IGFBP3','up'),('GDF15','up'),('MMP1','stage_dependent'),('MMP3','stage_dependent'),('COL1A1','stage_dependent')]:
    markers[g]=dict(late_vs_prolif_log2fc=float(get('lp',g).log2FoldChange),late_vs_prolif_padj=float(get('lp',g).padj),early_vs_prolif_log2fc=float(get('ep',g).log2FoldChange),direction_in_senescence=d)
reps=[]
for g in 'IFI6 IFITM1 MX1 OAS1 OAS2 HERC6 IFI27 DDX60 IFIT3'.split():
    a=get('le',g); assert g not in sm and a.padj<0.05 and a.log2FoldChange>=1
    reps.append(dict(gene=g,late_vs_early_log2fc=float(a.log2FoldChange),late_vs_early_padj=float(a.padj),early_vs_prolif_log2fc=float(get('ep',g).log2FoldChange)))
out={
'dataset_summary':{'n_samples':9,'conditions':conds,
 'normalization_method':'DESeq2 median-of-ratios size factors (PyDESeq2); log2(normalized count + 1) used for scoring',
 'de_method':'PyDESeq2 0.7.0 negative binomial GLM (~condition) fit jointly on 9 samples; Wald tests for pairwise contrasts; Benjamini-Hochberg adjusted p-values with default independent filtering; unshrunken (MLE) log2 fold changes; low-count filter: count >= 10 in at least 3 samples',
 'low_count_filter':{'metric':'count','min_value':10,'min_samples':3},
 'de_padj_threshold':0.05,'de_abs_log2fc_threshold':1.0,
 'senmayo_scoring_method':'Per-gene z-score (across all 9 samples, ddof=1) of log2(DESeq2-normalized count + 1), averaged over the SenMayo genes passing the low-count filter',
 'n_expressed_genes_tested':int(keep.sum()),'n_senmayo_genes_unfiltered':int(sym.isin(sm).sum()),'n_senmayo_genes_tested':int(mask.sum())},
'senmayo_sample_scores':{k:float(v) for k,v in sc.items()},
'senmayo_group_summary':grp,'differential_expression':de,'canonical_markers':markers}
f=lambda k,g:get(k,g).log2FoldChange
out['late_vs_early_non_senmayo_program']={'dominant_program_name':'Type I interferon / antiviral interferon-stimulated gene (ISG) response',
 'biological_interpretation':f"Several non-SenMayo ISGs (IFI6, IFITM1, MX1, OAS1, OAS2, HERC6, IFI27, DDX60, IFIT3) rise at least 2-fold from early to late senescence. In a curated 45-gene IFN-I list (tested genes only), the share passing the upregulation threshold (18/45) exceeds the genome-wide share (about 13%). The pattern is a late amplification rather than a purely late onset: IFI6, OAS1 and HERC6 are already up in early senescence, whereas MX1 and IFITM1 are flat or lower early. Upstream regulators STAT1, STAT2, IRF7 and IRF9 do not increase late versus early. The result agrees with published work linking late senescence to LINE-1 de-repression and IFN-I signalling, but these data do not test that mechanism. The program was identified by a targeted, literature-informed test, not an unbiased pathway screen; basement-membrane genes (LAMA1, LAMA4, COL4A5, COL4A6) and many cell-cycle genes also rise late versus early.",
 'representative_genes':reps}
out['biological_interpretation']={
'structured_findings':{'senmayo_elevated_in_senescence':True,'early_senescent_cell_cycle_arrested':True,
 'early_arrest_up_genes':['CDKN1A','CDKN2A','CDKN2B'],'early_repressed_prolif_lamina_genes':['MKI67','LMNB1','CCNA2','CDK1','HMGB2'],
 'early_peaking_sasp_genes':['IL6','SERPINE1','ICAM1','IGFBP5'],'late_escalating_sasp_genes':['MMP1','MMP3','IL1B','CXCL8','CCL2']},
'dataset_specific_audit':{'unmapped_entrez_count':int(sym.isna().sum()),'geo_cell_type_metadata_string':md.geo_cell_type.iloc[0]},
'primary_conclusion':f"The SenMayo score rises from proliferating ({grp['proliferating']['mean']:.2f}) to early ({grp['early_senescent']['mean']:.2f}) to late senescence ({grp['late_senescent']['mean']:.2f}); late vs proliferating Welch p={grp['late_vs_proliferating_pvalue']:.1e}. SenMayo genes are over-represented among genes upregulated in late senescence ({de['late_vs_proliferating']['senmayo_sig_up_count']}/{int(mask.sum())}, one-sided Fisher p={de['late_vs_proliferating']['senmayo_enrichment_pvalue']:.1e}), although not every member increases. CDK inhibitor induction and loss of proliferation and lamina genes are established by the early stage; late senescence adds higher matrix metalloproteinase and some chemokine/IL-1 expression and an interferon-stimulated gene program.",
'stage_comparison':f"Early senescence shows strong arrest (MKI67 log2FC {f('ep','MKI67'):.1f}, LMNB1 {f('ep','LMNB1'):.1f}; CDKN2A {f('ep','CDKN2A'):.1f}) with high IL6, SERPINE1 and ECM genes (COL1A1, COL3A1, FN1). SASP kinetics are not uniform: IL6 (late vs early {f('le','IL6'):.1f}) and SERPINE1 ({f('le','SERPINE1'):.1f}) decline late, while MMP1 ({f('le','MMP1'):.1f}), MMP3 ({f('le','MMP3'):.1f}), CXCL8 ({f('le','CXCL8'):.1f}) and IL1B ({f('le','IL1B'):.1f}) rise. The non-SASP late change is stronger expression of interferon-stimulated genes. Several proliferation genes are higher late than early (MKI67 {f('le','MKI67'):.1f}) but remain far below proliferating levels (MKI67 {f('lp','MKI67'):.1f}), so this is not evidence of cell-cycle re-entry.",
'limitations':[
 "Only 3 replicates per state from a single fibroblast line (LF1) and a single induction route (replicative senescence); findings may not generalize to other donors, tissues or stressors. The Welch test on summary scores has limited power and relies on distributional assumptions that cannot be checked at n=3.",
 "The metadata geo_cell_type reads 'ES-derived lung fibroblast cells', which appears inconsistent with the growth protocol's description of serially passaged normal diploid fibroblasts (LF1); the cell provenance should be verified against the original publication.",
 "Bulk, ribodepleted RNA-seq measures population-average transcript levels: it cannot separate heterogeneous subpopulations or show protein secretion, interferon activity, SA-beta-gal or proliferation status.",
 "Early (8 weeks) and late (16 weeks) are two time points defined by time in culture; stage is confounded with culture duration and any batch or handling differences, and kinetics between or beyond these points are unknown.",
 f"{int(sym.isna().sum())} of {len(sym)} Entrez IDs lack an HGNC symbol and {int(sym.isin(sm).sum()-mask.sum())} SenMayo genes fall below the count filter. The mean z-score is relative to these 9 samples, weights all genes equally and ignores direction of effect, so it is not comparable across datasets.",
 "Fold changes are unshrunken, so low-count genes (several ISGs and MMP3/MMP12) have uncertain magnitudes. The Fisher test treats genes as independent. The interferon program was assessed with a hand-curated list chosen with prior literature in mind, without genome-wide pathway databases or multiple-testing correction across programs; IFNB1 induction was not demonstrated."]}
x=res['lp']; print('IFNB1 tested:', (x.symbol=='IFNB1').any())
json.dump(out,open('submission.json','w'),indent=2,allow_nan=False)
print(json.dumps({k:out[k] for k in ['dataset_summary','senmayo_group_summary','differential_expression']},indent=1))
