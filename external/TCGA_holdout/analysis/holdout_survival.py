import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
p=pd.read_csv('out/holdout_omics_predictions.csv',index_col=0)
c=pd.read_csv('data/032e15fc-lgggbm_tcga_pub_clinical_data.tsv',sep='\t').drop_duplicates('Patient ID').set_index('Patient ID')
d=p.join(c[['Diagnosis Age','Overall Survival (Months)','Overall Survival Status']])
d['yr']=d['Overall Survival (Months)']/12; d['e']=d['Overall Survival Status'].astype(str).str.startswith('1').astype(int); d['age']=d['Diagnosis Age']
d['g3']=d.true_class.str.endswith('G3').astype(int); d['oligo']=d.true_class.str.startswith('Oligo').astype(int)
f=lambda r:f"{r['exp(coef)']:.2f} ({r['exp(coef) lower 95%']:.2f} to {r['exp(coef) upper 95%']:.2f}), P = {r['p']:.2g}"
print('follow-up available',int(d.yr.notna().sum()),'of',len(d))
for tag,name in (('omics','Omics model'),('lr','Logistic regression')):
    d['risk']=1-d[f'p_{tag}_Astro_G2']-d[f'p_{tag}_Oligo_G2']
    for grp,x in (('IDH-mutant grade 2-3',d[d.true_class.isin(['Astro_G2','Astro_G3','Oligo_G2','Oligo_G3'])]),('Astrocytoma grade 2-3',d[d.true_class.isin(['Astro_G2','Astro_G3'])]),('Oligodendroglioma grade 2-3',d[d.true_class.isin(['Oligo_G2','Oligo_G3'])])):
        x=x.dropna(subset=['yr','age']); x=x[x.yr>0].copy(); x['r']=(x.risk-x.risk.mean())/x.risk.std()
        cov=['r','age','g3']+(['oligo'] if grp.startswith('IDH') else [])
        line=f"{name} | {grp}: n = {len(x)}, deaths = {int(x.e.sum())} | C risk {concordance_index(x.yr,-x.risk,x.e):.3f}, C grade {concordance_index(x.yr,-x.g3,x.e):.3f}"
        if x.e.sum()>=10:
            u=CoxPHFitter().fit(x[['yr','e','r']],'yr','e').summary.loc['r']; a=CoxPHFitter().fit(x[['yr','e']+cov],'yr','e').summary.loc['r']
            hi=x.risk>x.risk.median(); lr=logrank_test(x.yr[hi],x.yr[~hi],x.e[hi],x.e[~hi]).p_value
            g=logrank_test(x.yr[x.g3==1],x.yr[x.g3==0],x.e[x.g3==1],x.e[x.g3==0]).p_value
            line+=f" | HR/SD {f(u)} | adjusted {f(a)} | median split log-rank P = {lr:.2g} (deaths {int(x.e[hi].sum())}/{int(hi.sum())} vs {int(x.e[~hi].sum())}/{int((~hi).sum())}) | grade log-rank P = {g:.2g}"
        print(line)
    if tag=='omics': d[d.true_class.isin(['Astro_G2','Astro_G3','Oligo_G2','Oligo_G3'])][['true_class','age','yr','e','risk']].to_csv('out/holdout_idhmut_g23_scores.csv')
