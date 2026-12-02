import pandas as pd, numpy as np
from scipy import stats
r={k:pd.read_csv(f'de_{k}.csv') for k in ['le','ep','lp']}
sets={'IFN-I':'IFNB1 IFNA1 IRF7 IRF9 IRF1 STAT1 STAT2 ISG15 ISG20 MX1 MX2 OAS1 OAS2 OAS3 OASL IFI6 IFI27 IFI35 IFI44 IFI44L IFIT1 IFIT2 IFIT3 IFIT5 IFITM1 IFITM2 IFITM3 IFIH1 DDX58 RIGI DDX60 XAF1 RSAD2 USP18 BST2 SAMD9 SAMD9L EPSTI1 PARP9 PARP12 HERC6 CMPK2 RTP4 PLSCR1 LAMP3 TRIM22 IFI16 STING1 CGAS'.split(),
'basement_membrane/ECM':'LAMA1 LAMA2 LAMA4 LAMB1 LAMC1 COL4A1 COL4A2 COL4A5 COL4A6 NID1 NID2 HSPG2 COL15A1 COL18A1 COL1A1 COL1A2 COL3A1 COL5A1 FN1'.split(),
'antigen':'HLA-A HLA-B HLA-C HLA-E HLA-F B2M TAP1 PSMB8 PSMB9'.split()}
bg=r['le'].dropna(subset=['padj','symbol'])
rank=bg.stat.rank()
for n,g in sets.items():
    m=bg.symbol.isin(g)
    up=(bg.padj<0.05)&(bg.log2FoldChange>=1)
    print('\n',n,m.sum(),'up',(up&m).sum(),'bg frac',up.mean(),'med',bg[m].log2FoldChange.median(),stats.mannwhitneyu(bg.stat[m],bg.stat[~m],alternative='greater').pvalue,stats.fisher_exact([[(up&m).sum(),(~up&m).sum()],[(up&~m).sum(),(~up&~m).sum()]],alternative='greater').pvalue)
    for x in g:
        i=r['le'].index[r['le'].symbol==x]
        if len(i): 
            i=i[0]; print(x,*[f"{k}:{r[k].log2FoldChange[i]:.2f}/{r[k].padj[i]:.0e}" for k in r],'%.0f'%r['le'].baseMean[i])
