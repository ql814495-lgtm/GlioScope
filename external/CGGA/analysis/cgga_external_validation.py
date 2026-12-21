import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import f_classif
from sklearn.metrics import roc_auc_score
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
SIX=["Astro_G2","Astro_G3","Astro_G4","GBM_G4","Oligo_G2","Oligo_G3"]; SUB=np.array([0,0,0,1,2,2])
U='data/TCGA_GLIOMA/RNA/'
T=pd.read_parquet(U+'TCGA-Glioma_FINAL_expression_patient_level.parquet')
if 'patient_id' in T.columns: T=T.set_index('patient_id')
g=pd.read_csv(U+'raw_star_counts/TCGA-02-0003/dc528d13-8cd7-475f-a1c5-d710b36199bb.rna_seq.augmented_star_gene_counts.tsv',sep='\t',comment='#')
g=g[g.gene_id.str.startswith('ENSG')&(g.gene_type=='protein_coding')].drop_duplicates('gene_name')
T=T[[c for c in g.gene_id if c in T.columns]]; T.columns=g.set_index('gene_id').gene_name.reindex(T.columns).values
C={b:(pd.read_pickle(f'expr_{b}.pkl'),pd.read_pickle(f'clin_{b}.pkl')) for b in ('693','325')}
common=[x for x in T.columns if x in C['693'][0].index and x in C['325'][0].index]; print('TCGA',T.shape,'common genes',len(common), 'TCGA value range',float(T.values.min()),float(T.values.max()))
oof=pd.read_csv('work/cv/oof_predictions_all_models.csv'); oo=oof[oof.model=='Omics model'].set_index('patient_id')
tr=oo.index.intersection(T.index); X=T.loc[tr,common]; y=oo.y.reindex(tr).values; fold=oo.fold.reindex(tr).values; print('TCGA training patients with expression',len(tr))
def fit(Xa,ya):
    mu,sd=Xa.mean(0),Xa.std(0).replace(0,1); Z=(Xa-mu)/sd
    F=np.nan_to_num(f_classif(Z.values,ya)[0]); cols=Z.columns[np.argsort(-F)[:1000]]
    return LogisticRegression(C=0.05,max_iter=5000).fit(Z[cols].values,ya),cols
def z(X): return (X-X.mean(0))/X.std(0).replace(0,1)
def prob(m,cols,Z):
    P=np.zeros((len(Z),6)); P[:,m.classes_]=m.predict_proba(Z[cols].values); return P
# TCGA out-of-fold check of the expression-only model
P=np.zeros((len(tr),6))
for k in range(5):
    a=fold!=k; m,cols=fit(X[a],y[a]); mu,sd=X[a].mean(0),X[a].std(0).replace(0,1); P[~a]=prob(m,cols,(X[~a]-mu)/sd)
print('TCGA OOF expression-only LR: acc %.3f subtype %.3f'%((P.argmax(1)==y).mean(),(SUB[P.argmax(1)]==SUB[y]).mean()))
def surv(d,label,strata=None):
    d=d.dropna(subset=['yr','e','risk','age']).copy(); d=d[d.yr>0]; d['r']=(d.risk-d.risk.mean())/d.risk.std()
    cov=['r','age','g3','oligo']+([strata] if strata else [])
    cu=CoxPHFitter(penalizer=0.01).fit(d[['yr','e','r']+([strata] if strata else [])],'yr','e',strata=[strata] if strata else None).summary.loc['r']
    ca=CoxPHFitter(penalizer=0.01).fit(d[['yr','e']+cov],'yr','e',strata=[strata] if strata else None).summary.loc['r']
    hi=d.risk>d.risk.median(); lr=logrank_test(d.yr[hi],d.yr[~hi],d.e[hi],d.e[~hi]).p_value
    f=lambda r:f"{r['exp(coef)']:.2f} ({r['exp(coef) lower 95%']:.2f}-{r['exp(coef) upper 95%']:.2f}) p={r['p']:.2g}"
    print(f"{label}: n={len(d)} deaths={int(d.e.sum())} | C risk {concordance_index(d.yr,-d.risk,d.e):.3f} vs grade {concordance_index(d.yr,-d.g3,d.e):.3f} | HR/SD uni {f(cu)} | adj age+grade+subtype {f(ca)} | median-split log-rank p={lr:.2g} (deaths {int(d.e[hi].sum())}/{int(hi.sum())} vs {int(d.e[~hi].sum())}/{int((~hi).sum())})")
    return d
t=pd.read_csv('/tmp/ds/fold0/omics_table.csv',usecols=range(13)).drop_duplicates('patient_id').set_index('patient_id').reindex(tr)
d=pd.DataFrame({'risk':1-P[:,0]-P[:,4],'y':y,'yr':t.OS_days.values/365.25,'e':(t.vital_status.str.lower()=='dead').astype(int).values,'age':pd.to_numeric(t.age,errors='coerce').values},index=tr)
d['g3']=d.y.isin([1,5]).astype(int); d['oligo']=d.y.isin([4,5]).astype(int)
surv(d[d.y.isin([0,1,4,5])],'TCGA IDH-mutant G2-3, expression-only LR (out-of-fold)')
# train on all TCGA cohort patients, apply to CGGA
m,cols=fit(X,y); out=[]
for b,(E,cl) in C.items():
    cl=cl.set_index('CGGA_ID'); E=np.log2(E.loc[common].T.astype(float)+1)
    cl=cl[(cl.PRS_type=='Primary')].reindex(E.index.intersection(cl.index[cl.PRS_type=='Primary']))
    Z=z(E.loc[cl.index]); Pc=prob(m,cols,Z)
    q=pd.DataFrame(Pc,columns=['p_'+c for c in SIX],index=cl.index); q['batch']=b
    q['idh']=cl.IDH_mutation_status; q['codel']=cl['1p19q_codeletion_status']; q['grade']=cl.Grade.str.replace('WHO ','').map({'II':2,'III':3,'IV':4})
    q['age']=pd.to_numeric(cl.Age,errors='coerce'); q['yr']=pd.to_numeric(cl.OS,errors='coerce')/365.25; q['e']=pd.to_numeric(cl['Censor (alive=0; dead=1)'],errors='coerce'); out.append(q)
Q=pd.concat(out)
def lab(r):
    if pd.isna(r.grade) or pd.isna(r.idh): return None
    if r.idh=='Mutant':
        if r.codel=='Codel': return {2:'Oligo_G2',3:'Oligo_G3'}.get(r.grade)
        if r.codel=='Non-codel': return {2:'Astro_G2',3:'Astro_G3',4:'Astro_G4'}.get(r.grade)
        return None
    return 'GBM_G4' if r.grade==4 else None
Q['cls']=Q.apply(lab,axis=1); print('CGGA primary',len(Q),'| labelled',Q.cls.notna().sum(),Q.cls.value_counts().reindex(SIX).to_dict(),'| OS median days check',round(float(Q.yr.median()*365.25)))
L=Q[Q.cls.notna()].copy(); L['y']=L.cls.map(SIX.index); Pm=L[['p_'+c for c in SIX]].values; pr=Pm.argmax(1); yv=L.y.values; st=SUB[yv]
ag=st==0; og=st==2
print('CGGA: acc %.3f | subtype %.3f | astro grade %.3f (n=%d) | oligo grade %.3f (n=%d) | macro AUC %.3f'%((pr==yv).mean(),(SUB[pr]==st).mean(),(np.array([0,1,2])[Pm[ag][:,:3].argmax(1)]==yv[ag]).mean(),ag.sum(),(np.array([4,5])[Pm[og][:,4:].argmax(1)]==yv[og]).mean(),og.sum(),roc_auc_score(yv,Pm,multi_class='ovr')))
for b in ('693','325'):
    s=L.batch==b; print('  batch',b,'n',s.sum(),'acc %.3f subtype %.3f'%((pr[s]==yv[s]).mean(),(SUB[pr[s]]==st[s]).mean()))
print(pd.crosstab(L.cls,pd.Series([SIX[i] for i in pr],index=L.index,name='pred')).reindex(index=SIX,columns=SIX).fillna(0).astype(int).to_string())
L['risk']=1-L.p_Astro_G2-L.p_Oligo_G2; L['g3']=(L.grade==3).astype(int); L['oligo']=L.cls.str.startswith('Oligo').astype(int); L['bt']=(L.batch=='693').astype(int)
S=L[L.cls.isin(['Astro_G2','Astro_G3','Oligo_G2','Oligo_G3'])]
dd=surv(S,'CGGA IDH-mutant G2-3 (both batches, stratified by batch)','bt'); dd.to_csv('cgga_idhmut_g23_scores.csv')
for b in ('693','325'): surv(S[S.batch==b],f'  CGGA batch {b}')
surv(S[S.oligo==0],'  CGGA astrocytoma G2-3','bt'); surv(S[S.oligo==1],'  CGGA oligodendroglioma G2-3','bt')
L.to_csv('cgga_primary_predictions.csv')
