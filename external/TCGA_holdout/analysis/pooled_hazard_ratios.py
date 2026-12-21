# Expression classifier on the hold-out cohort, then pooled adjusted hazard ratios of the three cohorts
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from lifelines import CoxPHFitter
from scipy import stats
t=open('work/cgga/cgga.py').read(); t=t[:t.index("L['risk']")]
exec(t)                                               # leaves: T (TCGA expression, gene names), common, fit/prob, m, cols (trained on 342 patients), X, L, Pm, SIX
hp=pd.read_csv('work/hold/out/holdout_omics_predictions.csv',index_col=0)
assert not set(hp.index)&set(X.index)
H=T.loc[hp.index,common]; mu,sd=X.mean(0),X.std(0).replace(0,1); Ph=prob(m,cols,(H-mu)/sd)
yh=hp.true_class.map(SIX.index).values; print('hold-out, expression classifier: acc %.3f subtype %.3f'%((Ph.argmax(1)==yh).mean(),(SUB[Ph.argmax(1)]==SUB[yh]).mean()))
c=pd.read_csv('data/032e15fc-lgggbm_tcga_pub_clinical_data.tsv',sep='\t').drop_duplicates('Patient ID').set_index('Patient ID').reindex(hp.index)
d=pd.DataFrame({'risk':1-Ph[:,0]-Ph[:,4],'cls':hp.true_class,'yr':c['Overall Survival (Months)']/12,'e':c['Overall Survival Status'].astype(str).str.startswith('1').astype(int),'age':c['Diagnosis Age']},index=hp.index)
d=d[d.cls.isin(['Astro_G2','Astro_G3','Oligo_G2','Oligo_G3'])].dropna(); d=d[d.yr>0]; d['g3']=d.cls.str.endswith('G3').astype(int); d['oligo']=d.cls.str.startswith('Oligo').astype(int); d['r']=(d.risk-d.risk.mean())/d.risk.std()
a=CoxPHFitter().fit(d[['yr','e','r','age','g3','oligo']],'yr','e').summary.loc['r']
print('hold-out expression classifier adjusted HR %.2f (%.2f to %.2f) P=%.2g n=%d deaths=%d'%(a['exp(coef)'],a['exp(coef) lower 95%'],a['exp(coef) upper 95%'],a['p'],len(d),d.e.sum()))
pd.DataFrame(Ph,columns=['p_'+x for x in SIX],index=hp.index).to_csv('work/hold/out/holdout_expression_classifier_predictions.csv')
def pool(rows,label):
    b=np.array([np.log(r[1]) for r in rows]); se=np.array([(np.log(r[3])-np.log(r[2]))/3.92 for r in rows]); w=1/se**2
    est=(w*b).sum()/w.sum(); s=np.sqrt(1/w.sum()); Q=(w*(b-est)**2).sum(); df=len(b)-1; I2=max(0,(Q-df)/Q) if Q>0 else 0
    tau2=max(0,(Q-df)/(w.sum()-(w**2).sum()/w.sum())); wr=1/(se**2+tau2); er=(wr*b).sum()/wr.sum(); sr=np.sqrt(1/wr.sum())
    print(f"\n{label}")
    for r,wi in zip(rows,w): print(f"  {r[0]:<34} HR {r[1]:.2f} ({r[2]:.2f} to {r[3]:.2f}) | deaths {r[4]} | weight {100*wi/w.sum():.0f}%")
    print(f"  fixed effect  HR {np.exp(est):.2f} ({np.exp(est-1.96*s):.2f} to {np.exp(est+1.96*s):.2f}), P = {2*stats.norm.sf(abs(est/s)):.2g}")
    print(f"  random effects HR {np.exp(er):.2f} ({np.exp(er-1.96*sr):.2f} to {np.exp(er+1.96*sr):.2f}) | Q = {Q:.2f}, P = {stats.chi2.sf(Q,df):.2f}, I2 = {100*I2:.0f}%")
    return dict(score=label,HR=np.exp(est),lo=np.exp(est-1.96*s),hi=np.exp(est+1.96*s),P=2*stats.norm.sf(abs(est/s)),Q=Q,P_Q=stats.chi2.sf(Q,df),I2=100*I2)
R=[pool([('TCGA development (out-of-fold)',1.57,1.08,2.27,27),('TCGA hold-out',1.32,0.86,2.02,22),('CGGA, expression input',1.15,0.90,1.47,89)],'Omics model risk score, adjusted for age, grade and subtype'),
   pool([('TCGA development (out-of-fold)',1.31,0.87,1.97,27),('TCGA hold-out',a['exp(coef)'],a['exp(coef) lower 95%'],a['exp(coef) upper 95%'],int(d.e.sum())),('CGGA',1.29,1.04,1.61,89)],'Expression classifier risk score, adjusted for age, grade and subtype')]
pd.DataFrame(R).to_csv('work/hold/out/pooled_adjusted_hazard_ratios.csv',index=False)
