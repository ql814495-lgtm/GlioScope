# Cells of the in silico perturbation, the latent-space UMAPs and Fig. 6 and 7, in the order they were run.
# Paths are those of the analysis workspace.

import os, torch, torch.nn as nn, numpy as np, pandas as pd, pickle, warnings; warnings.filterwarnings('ignore')
B='./glioscope/'; D=B+'dataset_v2/'; RUNS=B+'runs/'; LATENT=128
SIX=["Astro_G2","Astro_G3","Astro_G4","GBM_G4","Oligo_G2","Oligo_G3"]; SUB_SHORT={"Astrocytoma":"Astro","Oligodendroglioma":"Oligo","GBM":"GBM"}
class VAE(nn.Module):
    def __init__(s):
        super().__init__(); s.encoder=nn.Sequential(nn.Linear(1350,512),nn.BatchNorm1d(512),nn.ReLU(),nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU()); s.fc_mu=nn.Linear(256,LATENT); s.fc_logvar=nn.Linear(256,LATENT)
        s.decoder=nn.Sequential(nn.Linear(LATENT,256),nn.ReLU(),nn.Linear(256,512),nn.ReLU(),nn.Linear(512,1350))
    def forward(s,x): return s.fc_mu(s.encoder(x))
class Branch(nn.Module):
    def __init__(s,o): super().__init__(); s.net=nn.Sequential(nn.Linear(LATENT,32),nn.ReLU(),nn.Dropout(0.2),nn.Linear(32,o))
    def forward(s,x): return s.net(x)
class Cascade(nn.Module):
    def __init__(s): super().__init__(); s.sub_net,s.ast_net,s.oli_net=Branch(3),Branch(3),Branch(2)
EGFR_LOCUS=['EGFR','SEC61G','LANCL2','VOPP1','VSTM2A','SEPT14','FKBP9L','MRPS17','GBAS','ZNF713','PSPH']; CDKN_LOCUS=['CDKN2A','CDKN2B','MTAP','C9orf53','MIR31HG','MIR31','IFNA1','IFNE']
snv=lambda gs:[f'SNV_{g}_snv' for g in gs]; cnv=lambda gs:[f'CNV_{g}_cnv' for g in gs]
# name, features, new raw value, patients (subtype), condition on the current raw values, expected direction
PERT=[('IDH1 mutation removed',snv(['IDH1']),0,('Astro','Oligo'),lambda r:r.max(1)==1,'GBM'),
      ('IDH1 mutation added',snv(['IDH1']),1,('GBM',),lambda r:r.max(1)==0,'Astro'),
      ('TP53 and ATRX mutation added',snv(['TP53','ATRX']),1,('Oligo',),lambda r:r.max(1)==0,'Astro'),
      ('TP53 and ATRX mutation removed',snv(['TP53','ATRX']),0,('Astro',),lambda r:r.max(1)==1,'Oligo'),
      ('CIC and FUBP1 mutation added',snv(['CIC','FUBP1']),1,('Astro',),lambda r:r.max(1)==0,'Oligo'),
      ('CIC and FUBP1 mutation removed',snv(['CIC','FUBP1']),0,('Oligo',),lambda r:r.max(1)==1,'Astro'),
      ('EGFR amplification added',cnv(EGFR_LOCUS),2,('Astro','Oligo'),lambda r:r[:,0]<2,'GBM'),
      ('EGFR amplification removed',cnv(EGFR_LOCUS),0,('GBM',),lambda r:r[:,0]==2,'Astro'),
      ('CDKN2A/B homozygous deletion added',cnv(CDKN_LOCUS),-2,('Astro',),lambda r:r[:,0]>-2,'G4'),
      ('CDKN2A/B homozygous deletion removed',cnv(CDKN_LOCUS),0,('Astro',),lambda r:r[:,0]==-2,'G4')]
rows=[]; rng=np.random.default_rng(2026); NCTRL=20; emb=[]
for k in range(5):
    d=D+f'fold{k}/'; tab=pd.read_csv(d+'omics_table.csv',low_memory=False); msk=pd.read_csv(d+'omics_mask.csv'); spl=pd.read_csv(d+'slide_split_summary.csv'); first=~tab.patient_id.duplicated(); feats=list(tab.columns[13:]); fi={f:j for j,f in enumerate(feats)}
    te=(spl.split[first]=='test').values; R=tab.loc[first,feats].values.astype(float)[te]; M=msk.loc[first,feats].values.astype(float)[te]; pid=tab.patient_id[first].values[te]
    sub=tab.subtype[first].map(SUB_SHORT).values[te]; y6=np.array([SIX.index(a+'_'+str(b)) for a,b in zip(sub,tab.grade[first].values[te])])
    sc=pd.read_csv(RUNS+f'fold{k}/omics/snv_cnv_scaling.csv').set_index('feature'); mu=np.array([sc.train_mean.get(f,0.0) for f in feats]); sd=np.array([sc.train_sd.get(f,1.0) for f in feats]); scaled=np.array([f in sc.index for f in feats])
    def scale(Rr): return np.where(M==1,np.where(scaled,(Rr-mu)/sd,Rr),0.0)
    vae,cas=VAE(),Cascade(); vae.load_state_dict(torch.load(RUNS+f'fold{k}/omics/vae_model.pth',map_location='cpu')); cas.load_state_dict(torch.load(RUNS+f'fold{k}/omics/best_cascade.pth',map_location='cpu')); vae.eval(); cas.eval()
    def prob(Rr):
        with torch.no_grad():
            z=vae(torch.tensor(scale(Rr),dtype=torch.float32)); ps=torch.softmax(cas.sub_net(z),1).numpy(); pa=torch.softmax(cas.ast_net(z),1).numpy()
        return ps,pa,z.numpy()   # ps columns: Astro, Oligo, GBM ; pa: grade 2,3,4 among astrocytomas
    ps0,pa0,z0=prob(R); emb.append(pd.DataFrame(z0,index=pid).assign(fold=k,y6=y6))
    if k==0: print('check against stored predictions:',np.abs(pd.read_csv(RUNS+'fold0/omics/test_predictions.csv').filter(like='p_').values.max(1)-np.max(np.c_[ps0[:,[0]]*pa0, ps0[:,[2]]],1)).max() if False else 'skipped')
    snv_all=[j for f,j in fi.items() if f.startswith('SNV_')]; cnv_all=[j for f,j in fi.items() if f.startswith('CNV_')]
    for name,fl,val,subs,cond,exp in PERT:
        idx=[fi[f] for f in fl if f in fi]
        if fl[0] not in fi: print('fold',k,'missing',fl[0]); continue
        obs=(M[:,idx]==1).all(1); sel=np.isin(sub,subs)&obs&cond(R[:,idx])
        if sel.sum()==0: continue
        Rp=R.copy(); Rp[np.ix_(sel,idx)]=val; ps1,pa1,_=prob(Rp)
        # control: the same change applied to the same number of randomly chosen features of the same data type
        pool=[j for j in (snv_all if fl[0].startswith('SNV') else cnv_all) if j not in idx]; cs,ca=np.zeros_like(ps0),np.zeros_like(pa0); csw=np.zeros(len(R))
        for _ in range(NCTRL):
            ridx=rng.choice(pool,len(idx),replace=False); Rc=R.copy(); Rc[np.ix_(sel,ridx)]=val; a,b,_=prob(Rc); cs+=a/NCTRL; ca+=b/NCTRL; csw+=(a.argmax(1)!=ps0.argmax(1))/NCTRL
        for i in np.where(sel)[0]:
            rows.append(dict(perturbation=name,expected=exp,fold=k,patient=pid[i],subtype=sub[i],y6=SIX[y6[i]],n_features=len(idx),
                             dA=ps1[i,0]-ps0[i,0],dO=ps1[i,1]-ps0[i,1],dG=ps1[i,2]-ps0[i,2],dG4=pa1[i,2]-pa0[i,2],switch=int(ps1[i].argmax()!=ps0[i].argmax()),to=['Astro','Oligo','GBM'][ps1[i].argmax()],frm=['Astro','Oligo','GBM'][ps0[i].argmax()],
                             g4_before=int(pa0[i].argmax()==2),g4_after=int(pa1[i].argmax()==2),cA=cs[i,0]-ps0[i,0],cO=cs[i,1]-ps0[i,1],cG=cs[i,2]-ps0[i,2],cG4=ca[i,2]-pa0[i,2],c_switch=csw[i]))
P=pd.DataFrame(rows); E=pd.concat(emb); os.makedirs('work/results/perturbation',exist_ok=True); P.to_csv('work/results/perturbation/omics_in_silico_perturbation_per_patient.csv',index=False)
def ci(x,n=2000):
    x=np.asarray(x,float); b=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(n)]; return x.mean(),np.percentile(b,2.5),np.percentile(b,97.5)
out=[]
for name,g in P.groupby('perturbation',sort=False):
    r=dict(perturbation=name,patients=len(g),features_changed=g.n_features.median(),expected=g.expected.iloc[0])
    for c,l in (('dA','P(astrocytoma)'),('dO','P(oligodendroglioma)'),('dG','P(glioblastoma)'),('dG4','P(grade 4 | astrocytoma)'),('switch','subtype changed'),('c_switch','subtype changed, control'),('cA','control P(astrocytoma)'),('cO','control P(oligodendroglioma)'),('cG','control P(glioblastoma)'),('cG4','control P(grade 4 | astrocytoma)')):
        m,lo,hi=ci(g[c]); r[l]=m; r[l+' lo']=lo; r[l+' hi']=hi
    r['predicted grade 4 before']=g.g4_before.mean(); r['predicted grade 4 after']=g.g4_after.mean(); r['switched to']=g[g.switch==1].to.value_counts().to_dict()
    out.append(r)
S=pd.DataFrame(out); S.to_csv('work/results/perturbation/omics_in_silico_perturbation_summary.csv',index=False)
pd.set_option('display.width',250); print(S[['perturbation','patients','features_changed','P(astrocytoma)','P(oligodendroglioma)','P(glioblastoma)','P(grade 4 | astrocytoma)','subtype changed','subtype changed, control','predicted grade 4 before','predicted grade 4 after','switched to']].round(3).to_string(index=False))
print('control mean changes:\n',S[['perturbation','control P(astrocytoma)','control P(oligodendroglioma)','control P(glioblastoma)','control P(grade 4 | astrocytoma)']].round(3).to_string(index=False))
pickle.dump(E,open('work/.cache/omics_latent_oof.pkl','wb')); print(E.shape)

# %% ---------------------------------------------------------------
PERT2=PERT+[('Astrocytoma to oligodendroglioma profile',[(snv(['TP53','ATRX']),0),(snv(['CIC','FUBP1']),1)],None,('Astro',),None,'Oligo'),
            ('Oligodendroglioma to astrocytoma profile',[(snv(['TP53','ATRX']),1),(snv(['CIC','FUBP1']),0)],None,('Oligo',),None,'Astro'),
            ('IDH-mutant to glioblastoma profile',[(snv(['IDH1']),0),(cnv(EGFR_LOCUS),2),(cnv(CDKN_LOCUS),-2)],None,('Astro','Oligo'),None,'GBM'),
            ('Glioblastoma to astrocytoma profile',[(snv(['IDH1','TP53','ATRX']),1),(cnv(EGFR_LOCUS),0),(cnv(CDKN_LOCUS),0)],None,('GBM',),None,'Astro')]
rows=[]; rng=np.random.default_rng(2026); NCTRL=20
for k in range(5):
    d=D+f'fold{k}/'; tab=pd.read_csv(d+'omics_table.csv',low_memory=False); msk=pd.read_csv(d+'omics_mask.csv'); spl=pd.read_csv(d+'slide_split_summary.csv'); first=~tab.patient_id.duplicated(); feats=list(tab.columns[13:]); fi={f:j for j,f in enumerate(feats)}
    te=(spl.split[first]=='test').values; R=tab.loc[first,feats].values.astype(float)[te]; M0=msk.loc[first,feats].values.astype(float)[te]; pid=tab.patient_id[first].values[te]
    sub=tab.subtype[first].map(SUB_SHORT).values[te]; y6=np.array([SIX.index(a+'_'+str(b)) for a,b in zip(sub,tab.grade[first].values[te])])
    sc=pd.read_csv(RUNS+f'fold{k}/omics/snv_cnv_scaling.csv').set_index('feature'); mu=np.array([sc.train_mean.get(f,0.0) for f in feats]); sd=np.array([sc.train_sd.get(f,1.0) for f in feats]); scaled=np.array([f in sc.index for f in feats])
    typ=np.array([f.split('_')[0] for f in feats]); vae,cas=VAE(),Cascade(); vae.load_state_dict(torch.load(RUNS+f'fold{k}/omics/vae_model.pth',map_location='cpu')); cas.load_state_dict(torch.load(RUNS+f'fold{k}/omics/best_cascade.pth',map_location='cpu')); vae.eval(); cas.eval()
    snv_all=[j for j in range(len(feats)) if typ[j]=='SNV']; cnv_all=[j for j in range(len(feats)) if typ[j]=='CNV']
    for ctx in ('All data types','Mutation and copy number only'):
        M=M0.copy()
        if ctx!='All data types': M[:,np.isin(typ,['EXP','METH'])]=0
        def prob(Rr):
            with torch.no_grad():
                z=vae(torch.tensor(np.where(M==1,np.where(scaled,(Rr-mu)/sd,Rr),0.0),dtype=torch.float32)); return torch.softmax(cas.sub_net(z),1).numpy(),torch.softmax(cas.ast_net(z),1).numpy()
        ps0,pa0=prob(R)
        for name,fl,val,subs,cond,exp in PERT2:
            steps=[(fl,val)] if val is not None else fl; steps=[([fi[f] for f in a if f in fi],v) for a,v in steps]; allidx=[j for a,_ in steps for j in a]
            obs=(M0[:,allidx]==1).all(1); sel=np.isin(sub,subs)&obs
            if cond is not None: sel&=cond(R[:,steps[0][0]])
            if sel.sum()==0: continue
            Rp=R.copy()
            for a,v in steps: Rp[np.ix_(sel,a)]=v
            ps1,pa1=prob(Rp); cs,ca,csw=np.zeros_like(ps0),np.zeros_like(pa0),np.zeros(len(R))
            for _ in range(NCTRL):
                Rc=R.copy(); used=set(allidx)
                for a,v in steps:
                    pool=[j for j in (snv_all if typ[a[0]]=='SNV' else cnv_all) if j not in used]; ridx=rng.choice(pool,len(a),replace=False); used|=set(ridx); Rc[np.ix_(sel,ridx)]=v
                a_,b_=prob(Rc); cs+=a_/NCTRL; ca+=b_/NCTRL; csw+=(a_.argmax(1)!=ps0.argmax(1))/NCTRL
            for i in np.where(sel)[0]:
                rows.append(dict(setting=ctx,perturbation=name,expected=exp,fold=k,patient=pid[i],subtype=sub[i],y6=SIX[y6[i]],n_features=len(allidx),pA0=ps0[i,0],pO0=ps0[i,1],pG0=ps0[i,2],pA1=ps1[i,0],pO1=ps1[i,1],pG1=ps1[i,2],pG4_0=pa0[i,2],pG4_1=pa1[i,2],
                                 switch=int(ps1[i].argmax()!=ps0[i].argmax()),frm=['Astro','Oligo','GBM'][ps0[i].argmax()],to=['Astro','Oligo','GBM'][ps1[i].argmax()],cA=cs[i,0],cO=cs[i,1],cG=cs[i,2],cG4=ca[i,2],c_switch=csw[i]))
P=pd.DataFrame(rows); P.to_csv('work/results/perturbation/omics_in_silico_perturbation_per_patient.csv',index=False)
COL={'Astro':'A','Oligo':'O','GBM':'G'}
def ci(x,n=2000): x=np.asarray(x,float); b=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(n)]; return x.mean(),np.percentile(b,2.5),np.percentile(b,97.5)
out=[]
for (ctx,name),g in P.groupby(['setting','perturbation'],sort=False):
    e=g.expected.iloc[0]; tgt=(g.pG4_1-g.pG4_0) if e=='G4' else (g[f'p{COL[e]}1']-g[f'p{COL[e]}0']); ctl=(g.cG4-g.pG4_0) if e=='G4' else (g[f'c{COL[e]}']-g[f'p{COL[e]}0'])
    to_t=((g.to==e)&(g.frm!=e)).astype(float) if e!='G4' else ((g.pG4_1>g[['pG4_0']].values[:,0])&False).astype(float)
    elig=(g.frm!=e) if e!='G4' else np.ones(len(g),bool)
    m,lo,hi=ci(tgt); c,clo,chi=ci(ctl); s,slo,shi=ci(g.switch); cs_,cslo,cshi=ci(g.c_switch)
    out.append(dict(setting=ctx,perturbation=name,patients=len(g),features_changed=int(g.n_features.median()),target='P(grade 4 | astrocytoma)' if e=='G4' else {'Astro':'P(astrocytoma)','Oligo':'P(oligodendroglioma)','GBM':'P(glioblastoma)'}[e],
                    change=m,change_lo=lo,change_hi=hi,control_change=c,control_lo=clo,control_hi=chi,dA=(g.pA1-g.pA0).mean(),dO=(g.pO1-g.pO0).mean(),dG=(g.pG1-g.pG0).mean(),dG4=(g.pG4_1-g.pG4_0).mean(),
                    subtype_changed=s,sw_lo=slo,sw_hi=shi,control_subtype_changed=cs_,csw_lo=cslo,csw_hi=cshi,reassigned_to_target=float(((g.to==e)&(g.frm!=e)).sum()/max(1,(g.frm!=e).sum())) if e!='G4' else np.nan))
S=pd.DataFrame(out); S.to_csv('work/results/perturbation/omics_in_silico_perturbation_summary.csv',index=False)
pd.set_option('display.width',260); pd.set_option('display.max_colwidth',44)
print(S[['setting','perturbation','patients','features_changed','target','change','change_lo','change_hi','control_change','subtype_changed','control_subtype_changed','reassigned_to_target']].round(3).to_string(index=False))
b=P[P.perturbation=='IDH1 mutation removed'].groupby('setting')[['pA0','pO0','pG0']].mean(); print(b.round(3))
for ctx,g in P[P.perturbation.isin(['IDH1 mutation removed','IDH1 mutation added'])].groupby('setting'): print(ctx,'baseline subtype accuracy among these patients',(g.frm==g.subtype).mean().round(3))

# %% ---------------------------------------------------------------
import os, torch, torch.nn as nn, numpy as np, pandas as pd, pickle, warnings; warnings.filterwarnings('ignore')
import umap
from sklearn.neighbors import KNeighborsClassifier
B='./glioscope/'; D=B+'dataset_v2/'; RUNS=B+'runs/'; LATENT=128; H='work/hold/out/'
SIX=["Astro_G2","Astro_G3","Astro_G4","GBM_G4","Oligo_G2","Oligo_G3"]; SUB_SHORT={"Astrocytoma":"Astro","Oligodendroglioma":"Oligo","GBM":"GBM"}
class VAE(nn.Module):
    def __init__(s):
        super().__init__(); s.encoder=nn.Sequential(nn.Linear(1350,512),nn.BatchNorm1d(512),nn.ReLU(),nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU()); s.fc_mu=nn.Linear(256,LATENT); s.fc_logvar=nn.Linear(256,LATENT)
        s.decoder=nn.Sequential(nn.Linear(LATENT,256),nn.ReLU(),nn.Linear(256,512),nn.ReLU(),nn.Linear(512,1350))
    def forward(s,x): return s.fc_mu(s.encoder(x))
z=np.load(H+'holdout_features_round0.npz',allow_pickle=True); print({k:(z[k].shape,z[k].dtype) for k in z.files})
e=np.load(RUNS+'fold0/omics/holdout_omics_embeddings.npz',allow_pickle=True)
def dev_latent(k):
    d=D+f'fold{k}/'; tab=pd.read_csv(d+'omics_table.csv',low_memory=False); msk=pd.read_csv(d+'omics_mask.csv'); spl=pd.read_csv(d+'slide_split_summary.csv'); first=~tab.patient_id.duplicated(); feats=list(tab.columns[13:])
    R=tab.loc[first,feats].values.astype(float); M=msk.loc[first,feats].values.astype(float); sc=pd.read_csv(RUNS+f'fold{k}/omics/snv_cnv_scaling.csv').set_index('feature')
    mu=np.array([sc.train_mean.get(f,0.0) for f in feats]); sd=np.array([sc.train_sd.get(f,1.0) for f in feats]); scaled=np.array([f in sc.index for f in feats])
    vae=VAE(); vae.load_state_dict(torch.load(RUNS+f'fold{k}/omics/vae_model.pth',map_location='cpu')); vae.eval()
    with torch.no_grad(): Z=vae(torch.tensor(np.where(M==1,np.where(scaled,(R-mu)/sd,R),0.0),dtype=torch.float32)).numpy()
    y=[SIX.index(a+'_'+str(b)) for a,b in zip(tab.subtype[first].map(SUB_SHORT),tab.grade[first])]
    return pd.DataFrame(Z,index=tab.patient_id[first].values),np.array(y),spl.split[first].values
rows=[]
for k in range(5):
    Zd,yd,sp=dev_latent(k); eh=np.load(RUNS+f'fold{k}/omics/holdout_omics_embeddings.npz',allow_pickle=True); Zh=eh['observed']; yh=np.array([SIX.index(x) if isinstance(x,str) else int(x) for x in eh['label6']])
    tr=sp!='test'; knn=KNeighborsClassifier(15).fit(Zd[tr].values,yd[tr]); sub=np.array([0,0,0,1,2,2])
    rows.append(dict(encoder=k,holdout_six=(knn.predict(Zh)==yh).mean(),holdout_subtype=(sub[knn.predict(Zh)]==sub[yh]).mean(),dev_test_six=(knn.predict(Zd[~tr].values)==yd[~tr]).mean(),dev_test_subtype=(sub[knn.predict(Zd[~tr].values)]==sub[yd[~tr]]).mean()))
    if k==0: Z0d,y0d,sp0,Z0h,y0h,pidh=Zd,yd,sp,Zh,yh,eh['patient_id']
print('15-nearest-neighbour classification in the latent space, neighbours taken from the training patients of each encoder'); print(pd.DataFrame(rows).round(3).to_string(index=False))
X=np.vstack([Z0d.values,Z0h]); um=umap.UMAP(n_neighbors=30,min_dist=0.3,random_state=7).fit(X); U=um.embedding_
T=pd.DataFrame({'patient_id':list(Z0d.index)+list(pidh),'u1':U[:,0],'u2':U[:,1],'y6':np.r_[y0d,y0h],'cohort':['Development']*len(Z0d)+['Hold-out']*len(Z0h),'role':list(np.where(sp0=='test','Development, test of encoder','Development, training or validation of encoder'))+['Hold-out']*len(Z0h)})
L=pd.read_csv(B+'WHO2021_rule_based_labels_all_TCGA_glioma.csv').set_index('patient_id'); T=T.join(L[['IDH status','1p/19q codeletion','CDKN2A','EGFR','grade_used']],on='patient_id')
oof=pd.read_csv('work/cv/oof_predictions_all_models.csv'); o=oof[oof.model=='Omics model'].set_index('patient_id'); hr=pd.read_csv('work/base2/holdout_risk_scores_all_models.csv').set_index('patient_id')
T['risk']=np.nan; m=T.cohort=='Development'; T.loc[m,'risk']=(1-o.p_Astro_G2-o.p_Oligo_G2).reindex(T.patient_id[m]).values; T.loc[~m,'risk']=hr.risk_omics_model.reindex(T.patient_id[~m]).values
T.loc[~(T['IDH status'].eq('Mutant')&T.grade_used.isin(['G2','G3'])),'risk']=np.nan
os.makedirs('work/results/embedding',exist_ok=True); T.to_csv('work/results/embedding/omics_latent_umap_fold0_encoder.csv',index=False)
pickle.dump(dict(um=um,T=T),open('work/.cache/omics_umap.pkl','wb'))
print(T.groupby(['cohort','y6']).size().unstack().to_string()); print(T[['IDH status','1p/19q codeletion']].value_counts(dropna=False).to_dict()); print('risk available',T.risk.notna().sum(), T.groupby('cohort').risk.count().to_dict())

# %% ---------------------------------------------------------------
import sys, os, pickle, torch, torch.nn as nn, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'work/results/style_v7'); from gs_style import *
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
C='work/.cache/'; d_=pickle.load(open(C+'omics_umap.pkl','rb')); um,T=d_['um'],d_['T']
S=pd.read_csv('work/results/perturbation/omics_in_silico_perturbation_summary.csv')
# ---- displacement of hold-out patients in the latent space after a profile swap (fold-0 encoder, patients unseen by it)
B='./glioscope/'; LATENT=128
class VAE(nn.Module):
    def __init__(s):
        super().__init__(); s.encoder=nn.Sequential(nn.Linear(1350,512),nn.BatchNorm1d(512),nn.ReLU(),nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU()); s.fc_mu=nn.Linear(256,LATENT); s.fc_logvar=nn.Linear(256,LATENT)
        s.decoder=nn.Sequential(nn.Linear(LATENT,256),nn.ReLU(),nn.Linear(256,512),nn.ReLU(),nn.Linear(512,1350))
    def forward(s,x): return s.fc_mu(s.encoder(x))
z=np.load('work/hold/out/holdout_features_round0.npz',allow_pickle=True); X=z['X'].copy(); feats=list(z['feats']); fi={f:j for j,f in enumerate(feats)}
e=np.load(B+'runs/fold0/omics/holdout_omics_embeddings.npz',allow_pickle=True); pid=e['patient_id'].astype(str)
vae=VAE(); vae.load_state_dict(torch.load(B+'runs/fold0/omics/vae_model.pth',map_location='cpu')); vae.eval()
enc=lambda A: vae(torch.tensor(A,dtype=torch.float32)).detach().numpy()
print('stored hold-out embedding reproduced, max difference',np.abs(enc(X)-e['observed']).max())
sc=pd.read_csv(B+'runs/fold0/omics/snv_cnv_scaling.csv').set_index('feature'); sv=lambda f,v:(v-sc.train_mean[f])/sc.train_sd[f]
H=T[T.cohort=='Hold-out'].set_index('patient_id').reindex(pid); y=H.y6.values
def swap(mask,steps):
    Xp=X.copy(); ok=mask.copy()
    for f,v in steps: ok&=(X[:,fi[f]]!=0)|True
    for f,v in steps: Xp[mask,fi[f]]=sv(f,v)
    return um.transform(enc(Xp)[mask])
oli=np.isin(y,[4,5]); ast=np.isin(y,[0,1])
U_o=swap(oli,[('SNV_TP53_snv',1),('SNV_ATRX_snv',1),('SNV_CIC_snv',0),('SNV_FUBP1_snv',0)]); U_a=swap(ast,[('SNV_TP53_snv',0),('SNV_ATRX_snv',0),('SNV_CIC_snv',1),('SNV_FUBP1_snv',1)])
pickle.dump(dict(U_o=U_o,U_a=U_a,oli=oli,ast=ast,H=H),open(C+'umap_swap.pkl','wb'))
FR=tint(INK,0.35)
def umap_axes(ax,title,first=False):
    ax.set_xticks([]); ax.set_yticks([]); [(s.set_edgecolor(FR),s.set_linewidth(0.4)) for s in ax.spines.values()]; ax.set_xlabel('UMAP 1'); ax.set_ylabel('UMAP 2'); ax.set_title(title,fontsize=7,loc='left',pad=3)
    ax.set_xlim(T.u1.min()-1,T.u1.max()+1); ax.set_ylim(T.u2.min()-1,T.u2.max()+1)
def draw(out):
    fig=plt.figure(figsize=(7.2,6.7)); XS=[0.045,0.29,0.535,0.78]; W=0.205; Hh=W*7.2/6.7; Y=0.70; ax=[fig.add_axes([x,Y,W,Hh]) for x in XS]; KS=dict(s=5,linewidths=0)
    for c in range(6): q=T[T.y6==c]; ax[0].scatter(q.u1,q.u2,color=CLS[c],label=f'{SHORT[c]} (n = {len(q)})',**KS)
    umap_axes(ax[0],'WHO 2021 class'); ax[0].legend(loc='upper left',bbox_to_anchor=(-0.03,-0.10),ncol=2,fontsize=6.0,handletextpad=0.1,columnspacing=0.6,labelspacing=0.25,markerscale=1.6)
    for k,(nm,col) in enumerate((('Development',COHORT['dev']),('Hold-out',COHORT['hold']))): q=T[T.cohort==nm]; ax[1].scatter(q.u1,q.u2,color=col,label=f'{nm} (n = {len(q)})',zorder=2+k,**KS)
    umap_axes(ax[1],'Cohort'); ax[1].legend(loc='upper left',bbox_to_anchor=(-0.03,-0.10),ncol=1,fontsize=6.0,handletextpad=0.1,labelspacing=0.25,markerscale=1.6)
    q=T[T.risk.isna()]; ax[2].scatter(q.u1,q.u2,color='#E4E9EC',**KS); q=T[T.risk.notna()].sort_values('risk'); RC=LinearSegmentedColormap.from_list('r',['#3F6F8E','#F3E7C9','#A63D33'])
    scm=ax[2].scatter(q.u1,q.u2,c=q.risk,cmap=RC,vmin=0,vmax=1,**KS); umap_axes(ax[2],'Risk score of GlioScope-O')
    cax=fig.add_axes([XS[2]+0.005,Y-0.062,0.11,0.010]); cb=fig.colorbar(scm,cax=cax,orientation='horizontal',ticks=[0,0.5,1]); cb.ax.tick_params(labelsize=6,length=1.5,width=0.4); cb.outline.set_linewidth(0.4); cb.set_label('Risk score, IDH-mutant grade 2 or 3',fontsize=6,labelpad=1)
    fig.legend([Line2D([],[],marker='o',ls='',ms=3,color='#E4E9EC')],['Other patients'],loc='upper left',bbox_to_anchor=(XS[2]+0.118,Y-0.048),fontsize=6.0,handletextpad=0.1)
    a=ax[3]; a.scatter(T.u1,T.u2,color=[tint(CLS[c],0.35) for c in T.y6],**KS)
    P0=H.loc[oli,['u1','u2']].values
    for p0,p1 in zip(P0,U_o): a.annotate('',xy=p1,xytext=p0,arrowprops=dict(arrowstyle='-|>,head_length=0.25,head_width=0.12',lw=0.35,color=shade(CLS[5],0.8),shrinkA=0,shrinkB=0,alpha=0.75))
    a.scatter(P0[:,0],P0[:,1],color=CLS[5],s=6,linewidths=0,zorder=3)
    umap_axes(a,'Oligodendroglioma, mutations swapped'); a.legend([Line2D([],[],marker='o',ls='',ms=3,color=CLS[5]),Line2D([],[],color=shade(CLS[5],0.8),lw=0.6)],[f'Hold-out oligodendroglioma (n = {int(oli.sum())})','Displacement after the swap'],loc='upper left',bbox_to_anchor=(-0.03,-0.10),fontsize=6.0,handletextpad=0.3,labelspacing=0.25,handlelength=1.2)
    for a_,s in zip(ax,'abcd'): letter(fig,a_,s,0.03,0.012)
    # ---- e : change in predicted probability
    order=list(dict.fromkeys(S.perturbation)); cols=[('dA','Astro-\ncytoma'),('dO','Oligodendro-\nglioma'),('dG','Glio-\nblastoma'),('dG4','Grade 4,\nastrocytoma')]
    DV=LinearSegmentedColormap.from_list('d',['#3F6F8E','#FFFFFF','#A63D33']); x0=0.305
    for b,(ctx,ttl) in enumerate((('All data types','All data types'),('Mutation and copy number only','Mutation and copy number only'))):
        a=fig.add_axes([x0+b*0.185,0.075,0.17,0.40]); g=S[S.setting==ctx].set_index('perturbation').reindex(order); M=g[[c for c,_ in cols]].values
        im=a.imshow(M,cmap=DV,vmin=-0.8,vmax=0.8,aspect='auto')
        for i in range(M.shape[0]):
            for j in range(4): a.text(j,i,f'{M[i,j]:+.2f}'.replace('-','−'),ha='center',va='center',fontsize=5.6,color='white' if abs(M[i,j])>0.5 else INK)
        a.axhline(9.5,color=INK,lw=0.5); a.set_xticks(range(4)); a.set_xticklabels([c for _,c in cols],fontsize=5.8,linespacing=0.95); a.tick_params(length=0); a.set_title(ttl,fontsize=6.6,loc='left',pad=3); a.set_xlabel('Predicted probability of')
        [(s.set_linewidth(0.4)) for s in a.spines.values()]
        if b==0:
            a.set_yticks(range(len(order))); a.set_yticklabels([f'{o}  (n = {int(g.patients[o])})' for o in order],fontsize=6.0); a.set_ylabel('Perturbation of the input'); letter(fig,a,'e',0.295,0.03)
        else: a.set_yticks([])
    cax=fig.add_axes([0.685,0.075,0.009,0.14]); cb=fig.colorbar(im,cax=cax,ticks=[-0.8,0,0.8]); cb.ax.set_yticklabels(['−0.8','0','0.8']); cb.ax.tick_params(labelsize=6,length=1.5,width=0.4); cb.outline.set_linewidth(0.4); cb.set_label('Mean change in probability',fontsize=6,labelpad=1)
    # ---- f : share of patients reassigned, profile swaps
    a=fig.add_axes([0.80,0.215,0.185,0.26]); comb=order[10:]; SH=['Astro to\noligo','Oligo to\nastro','IDH-mutant\nto GBM','GBM to\nastro']; CX={'All data types':MODEL['O'],'Mutation and copy number only':DTYPE['SNV']}
    for b,ctx in enumerate(CX):
        g=S[S.setting==ctx].set_index('perturbation').reindex(comb); x=np.arange(4)+(b-0.5)*0.42
        bars(a,x-0.1,g.subtype_changed,g.sw_lo,g.sw_hi,0.19,CX[ctx]); bars(a,x+0.1,g.control_subtype_changed,g.csw_lo,g.csw_hi,0.19,tint(CX[ctx],0.4))
    a.set_xticks(range(4)); a.set_xticklabels(SH,fontsize=5.8,linespacing=0.95); a.set_ylim(0,1); a.set_yticks(np.arange(0,1.01,0.2)); a.set_ylabel('Share of patients with a changed subtype'); a.set_xlabel('Profile swap'); open_axes(a); a.set_title('Predicted subtype after a swap',fontsize=6.6,loc='left',pad=3); letter(fig,a,'f',0.055,0.03)
    a.legend([Patch(fc=CX[c],lw=0) for c in CX]+[Patch(fc=tint(MODEL['O'],0.4),lw=0)],['All data types','Mutation and copy\nnumber only','Light shade, same change\nin random features'],loc='upper left',bbox_to_anchor=(-0.05,-0.30),labelspacing=0.3,**KW)
    fig.savefig(out,dpi=400); plt.close(fig)
# Methods:
# 1. Panels a to c: 128-dimensional omics latent of 640 patients (development and hold-out cohorts) from the encoder of the first cross-validation round, projected with UMAP (30 neighbours, minimum distance 0.3); coloured by class, cohort and the GlioScope-O risk score (IDH-mutant grade 2 or 3).
# 2. Panel d: hold-out oligodendroglioma patients; TP53 and ATRX set to mutant and CIC and FUBP1 set to wild type in the input, re-encoded and placed in the same map; arrows join the original and the new position.
# 3. Panel e: out-of-fold development patients; the listed input features set to the stated value in the patients who did not carry it; mean change of the predicted probabilities, with all data types supplied or with expression and methylation masked.
# 4. Panel f: share of patients whose predicted subtype changes after the four combined swaps, and after the same change applied to equally many randomly chosen features of the same data type (20 draws); error bars, 95% bootstrap confidence intervals.
os.makedirs('work/results/new_figs',exist_ok=True); draw('work/results/new_figs/Fig6_latent_space_and_perturbation_draft.png')
D0=H.loc[oli,['u1','u2']].values; print('median displacement, oligodendroglioma swap (UMAP units):',np.median(np.linalg.norm(U_o-D0,axis=1)).round(2))

# %% ---------------------------------------------------------------
import numpy as np, pandas as pd, pickle, os, warnings; warnings.filterwarnings('ignore')
import umap
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import StandardScaler
U='./'; SIX=["Astro_G2","Astro_G3","Astro_G4","GBM_G4","Oligo_G2","Oligo_G3"]; SUB=np.array([0,0,0,1,2,2]); rng=np.random.default_rng(2026)
z=np.load(U+'external/TCGA_holdout/analysis/embeddings/holdout_slide_embeddings_round0.npz',allow_pickle=False); print({k:z[k].shape for k in z.files})
S=pd.DataFrame({'slide':z['slide'],'patient_id':z['patient_id'],'y':[SIX.index(c) for c in z['true_class']]})
def pat(A): d=pd.DataFrame(A,index=S.patient_id); return d.groupby(level=0).mean()
PI,PF=pat(z['image_prob']),pat(z['fusion_prob']); y=S.drop_duplicates('patient_id').set_index('patient_id').y.reindex(PI.index).values
print('patients',len(y),'| round-0 models alone, six-class accuracy: image %.3f, fusion %.3f | subtype: image %.3f, fusion %.3f'%((PI.values.argmax(1)==y).mean(),(PF.values.argmax(1)==y).mean(),(SUB[PI.values.argmax(1)]==SUB[y]).mean(),(SUB[PF.values.argmax(1)]==SUB[y]).mean()))
e=np.load(U+'glioscope/runs/fold0/omics/holdout_omics_embeddings.npz',allow_pickle=True); EO=pd.DataFrame(e['observed'],index=e['patient_id'].astype(str)).reindex(PI.index)
EMB={'GlioScope-O':EO.values,'GlioScope-I':pat(z['image_embedding'][:,:512]).values,'GlioScope-F':pat(z['fusion_embedding']).values}
L=pd.read_csv(U+'glioscope/WHO2021_rule_based_labels_all_TCGA_glioma.csv').set_index('patient_id').reindex(PI.index); grade=L.grade_used.map({'G2':0,'G3':1,'G4':2}).values
hr=pd.read_csv('work/base2/holdout_risk_scores_all_models.csv').set_index('patient_id').reindex(PI.index)
out={}; rows=[]; boot=[rng.integers(0,len(y),len(y)) for _ in range(2000)]
for nm,X in EMB.items():
    Xs=StandardScaler().fit_transform(X); Uc=umap.UMAP(n_neighbors=20,min_dist=0.3,random_state=7).fit_transform(Xs)
    pr=cross_val_predict(KNeighborsClassifier(15),Xs,y,cv=LeaveOneOut()); idm=np.isin(y,[0,1,4,5]); gy=(np.isin(y,[1,5])).astype(int)   # grade 3 against grade 2 within IDH-mutant grade 2-3
    pg=cross_val_predict(KNeighborsClassifier(15),Xs[idm],gy[idm],cv=LeaveOneOut())
    for task,c in (('Six-class',pr==y),('Subtype',SUB[pr]==SUB[y])):
        b=[c[i].mean() for i in boot]; rows.append(dict(model=nm,task=task,n=len(c),accuracy=c.mean(),lo=np.percentile(b,2.5),hi=np.percentile(b,97.5)))
    c=pg==gy[idm]; b=[c[rng.integers(0,len(c),len(c))].mean() for _ in range(2000)]; rows.append(dict(model=nm,task='Grade 2 or 3, IDH-mutant',n=len(c),accuracy=c.mean(),lo=np.percentile(b,2.5),hi=np.percentile(b,97.5)))
    out[nm]=Uc
K=pd.DataFrame(rows); print(K.round(3).to_string(index=False))
T=pd.DataFrame({'patient_id':PI.index,'y6':y,'grade':grade,'risk_O':hr.risk_omics_model.values,'risk_I':hr.risk_image_model.values,'risk_F':hr.risk_cross_attention_fusion.values})
for nm in out: T[nm+' u1'],T[nm+' u2']=out[nm][:,0],out[nm][:,1]
os.makedirs('work/results/embedding',exist_ok=True); T.to_csv('work/results/embedding/holdout_three_models_umap.csv',index=False); K.to_csv('work/results/embedding/holdout_latent_nearest_neighbour_accuracy.csv',index=False)
print(T.risk_O.notna().sum(), T.groupby('y6').size().to_dict(), pd.Series(grade).value_counts().to_dict())

# %% ---------------------------------------------------------------
import sys, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'work/results/style_v7'); from gs_style import *
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
T=pd.read_csv('work/results/embedding/holdout_three_models_umap.csv'); K=pd.read_csv('work/results/embedding/holdout_latent_nearest_neighbour_accuracy.csv'); S=pd.read_csv('work/results/perturbation/omics_in_silico_perturbation_summary.csv')
OUT='work/results/new_figs/'; os.makedirs(OUT,exist_ok=True); FR=tint(INK,0.35); GR=['#DCE4EA','#9FB3C2','#5E7C91']; MK={'GlioScope-O':'O','GlioScope-I':'I','GlioScope-F':'F'}
def draw6(out):
    FW,FH=7.2,5.0; fig=plt.figure(figsize=(FW,FH)); XS=[0.045,0.265,0.485]; W=0.19; Hh=W*FW/FH; YS=[0.655,0.215]; KS=dict(s=6,linewidths=0)
    for j,(nm,k) in enumerate(MK.items()):
        for r in range(2):
            a=fig.add_axes([XS[j],YS[r],W,Hh]); u1,u2=T[nm+' u1'],T[nm+' u2']
            if r==0:
                for c in range(6): q=T.y6==c; a.scatter(u1[q],u2[q],color=CLS[c],label=f'{SHORT[c]} (n = {int(q.sum())})',**KS)
            else:
                for g in range(3): q=T.grade==g; a.scatter(u1[q],u2[q],color=GR[g],label=f'Grade {g+2} (n = {int(q.sum())})',**KS)
            a.set_xticks([]); a.set_yticks([]); [(s.set_edgecolor(FR),s.set_linewidth(0.4)) for s in a.spines.values()]; a.set_xlabel('UMAP 1'); a.set_ylabel('UMAP 2'); a.set_title(nm,fontsize=7,loc='left',pad=3,color=shade(MODEL[k],0.8),fontweight='bold')
            a.set_xlim(u1.min()-1,u1.max()+1); a.set_ylim(u2.min()-1,u2.max()+1); letter(fig,a,'abc'[j] if r==0 else 'efg'[j],0.03,0.012)
            if j==0: a.legend(loc='upper left',bbox_to_anchor=(-0.03,-0.11),ncol=6 if r==0 else 3,fontsize=6.0,handletextpad=0.1,columnspacing=0.8,markerscale=1.5,title='WHO 2021 class' if r==0 else 'Histological grade',title_fontsize=6.3,alignment='left')
    for r,(tasks,ttl,lt) in enumerate(((['Six-class','Subtype'],'Class of the nearest neighbours','d'),(['Grade 2 or 3, IDH-mutant'],'Grade of the nearest neighbours','h'))):
        a=fig.add_axes([0.765,YS[r],0.22,Hh])
        for j,(nm,k) in enumerate(MK.items()):
            g=K[K.model==nm].set_index('task').reindex(tasks); bars(a,np.arange(len(tasks))+(j-1)*0.26,g.accuracy,g.lo,g.hi,0.24,MODEL[k],label=nm)
        a.set_xticks(range(len(tasks))); a.set_xticklabels([f'{t}\n(n = {int(K[K.task==t].n.iloc[0])})' if r==0 else f'Grade 2 against 3,\nIDH-mutant (n = {int(K[K.task==t].n.iloc[0])})' for t in tasks],fontsize=6.0,linespacing=0.95); a.set_xlim(-0.6,len(tasks)-0.4); a.set_ylim(0,1); a.set_yticks(np.arange(0,1.01,0.2)); a.set_ylabel('Accuracy, 15 nearest neighbours'); a.set_xlabel('Task'); open_axes(a); a.set_title(ttl,fontsize=7,loc='left',pad=3); letter(fig,a,lt,0.06,0.012)
        if r==0: a.legend(loc='upper left',bbox_to_anchor=(-0.05,-0.30),ncol=3,title='Representation',title_fontsize=6.3,alignment='left',fontsize=6.0,handlelength=0.9,handleheight=0.9,columnspacing=0.7,handletextpad=0.4)
    fig.savefig(out,dpi=400); plt.close(fig)
def draw7(out):
    fig=plt.figure(figsize=(7.2,3.9)); order=list(dict.fromkeys(S.perturbation)); cols=[('dA','Astro'),('dO','Oligo'),('dG','GBM'),('dG4','Grade 4\n(astro)')]; DV=LinearSegmentedColormap.from_list('d',['#3F6F8E','#FFFFFF','#A63D33']); x0=0.295
    for b,ctx in enumerate(('All data types','Mutation and copy number only')):
        a=fig.add_axes([x0+b*0.175,0.14,0.16,0.76]); g=S[S.setting==ctx].set_index('perturbation').reindex(order); M=g[[c for c,_ in cols]].values; im=a.imshow(M,cmap=DV,vmin=-0.8,vmax=0.8,aspect='auto')
        for i in range(M.shape[0]):
            for j in range(4): a.text(j,i,f'{M[i,j]:+.2f}'.replace('-','−'),ha='center',va='center',fontsize=5.6,color='white' if abs(M[i,j])>0.5 else INK)
        a.axhline(9.5,color=INK,lw=0.5); a.set_xticks(range(4)); a.set_xticklabels([c for _,c in cols],fontsize=5.8,linespacing=0.95); a.tick_params(length=0); a.set_title(ctx,fontsize=6.6,loc='left',pad=3); a.set_xlabel('Predicted probability'); [s.set_linewidth(0.4) for s in a.spines.values()]
        if b==0: a.set_yticks(range(len(order))); a.set_yticklabels([f'{o}  (n = {int(g.patients[o])})' for o in order],fontsize=6.0); a.set_ylabel('Change made to the input'); letter(fig,a,'a',0.285,0.03)
        else: a.set_yticks([])
    cax=fig.add_axes([0.640,0.14,0.009,0.24]); cb=fig.colorbar(im,cax=cax,ticks=[-0.8,0,0.8]); cb.ax.set_yticklabels(['−0.8','0','0.8']); cb.ax.tick_params(labelsize=6,length=1.5,width=0.4); cb.outline.set_linewidth(0.4); cb.set_label('Mean change',fontsize=6,labelpad=1)
    a=fig.add_axes([0.765,0.42,0.22,0.48]); comb=order[10:]; SH=['Astro\nto oligo','Oligo\nto astro','IDH-mutant\nto GBM','GBM\nto astro']; CX={'All data types':MODEL['O'],'Mutation and copy number only':DTYPE['SNV']}
    for b,ctx in enumerate(CX):
        g=S[S.setting==ctx].set_index('perturbation').reindex(comb); x=np.arange(4)+(b-0.5)*0.42; bars(a,x-0.1,g.subtype_changed,g.sw_lo,g.sw_hi,0.19,CX[ctx]); bars(a,x+0.1,g.control_subtype_changed,g.csw_lo,g.csw_hi,0.19,tint(CX[ctx],0.4))
    a.set_xticks(range(4)); a.set_xticklabels(SH,fontsize=5.8,linespacing=0.95); a.set_ylim(0,1); a.set_yticks(np.arange(0,1.01,0.2)); a.set_ylabel('Patients with a changed subtype (share)'); a.set_xlabel('Profile swap'); open_axes(a); a.set_title('Predicted subtype after a swap',fontsize=6.6,loc='left',pad=3); letter(fig,a,'b',0.06,0.03)
    a.legend([Patch(fc=CX[c],lw=0) for c in CX]+[Patch(fc=tint(MODEL['O'],0.4),lw=0)],['All data types','Mutation and copy number only','Light shade, same change in\nrandom features'],loc='upper left',bbox_to_anchor=(-0.05,-0.27),labelspacing=0.3,**KW)
    fig.savefig(out,dpi=400); plt.close(fig)
# Methods: Fig6_latent_spaces.png
# 1. Hold-out patients with slides (n = 244), representations from the models of the first cross-validation round, which did not see these patients: 128-dimensional omics latent (GlioScope-O), attention-pooled patch representation (GlioScope-I, 512 values, mean over the slides of a patient) and the fused vector entering the classification heads (GlioScope-F, 1,024 values).
# 2. Each representation standardized and projected with UMAP (20 neighbours, minimum distance 0.3); coloured by WHO 2021 class and by histological grade.
# 3. Panels d, h: leave-one-out classification by the 15 nearest neighbours in the standardized representation, for the six classes, the subtype, and grade 2 against grade 3 among IDH-mutant tumours of grade 2 or 3; 95% bootstrap confidence intervals.
# Methods: Fig7_in_silico_perturbation.png
# 1. Out-of-fold development patients; the listed input features of GlioScope-O set to the stated value in the patients who did not carry it; mean change of the predicted probabilities with all data types supplied or with expression and methylation masked. Rows below the line are combined swaps.
# 2. Panel b: share of patients whose predicted subtype changes after the four combined swaps, and after the same change applied to equally many randomly chosen features of the same data type (20 draws); error bars, 95% bootstrap confidence intervals.
draw6(OUT+'Fig6_latent_spaces.png'); draw7(OUT+'Fig7_in_silico_perturbation.png')

# %% ---------------------------------------------------------------
import inspect
src=inspect.getsource(draw6)
for a,b in (("FW,FH=7.2,5.0","FW,FH=7.2,5.3"),("YS=[0.655,0.215]","YS=[0.655,0.185]"),("a=fig.add_axes([0.765,YS[r],0.22,Hh])","a=fig.add_axes([0.775,YS[r]+0.045,0.21,Hh-0.045])"),
            ("f'{t}\\n(n = {int(K[K.task==t].n.iloc[0])})' if r==0 else f'Grade 2 against 3,\\nIDH-mutant (n = {int(K[K.task==t].n.iloc[0])})'","f'{t} (n = {int(K[K.task==t].n.iloc[0])})' if r==0 else f'Grade 2 against 3, IDH-mutant (n = {int(K[K.task==t].n.iloc[0])})'"),
            ("if r==0: a.legend(loc='upper left',bbox_to_anchor=(-0.05,-0.30),ncol=3,","if r==1: a.legend(loc='upper left',bbox_to_anchor=(-0.05,-0.33),ncol=3,"),
            ("fontsize=6.0,handlelength=0.9,handleheight=0.9,columnspacing=0.7,handletextpad=0.4)","fontsize=5.8,handlelength=0.8,handleheight=0.8,columnspacing=0.6,handletextpad=0.3)"),
            ("fontsize=6.0,linespacing=0.95); a.set_xlim(-0.6,len(tasks)-0.4)","fontsize=5.8,linespacing=0.95); a.set_xlim(-0.6,len(tasks)-0.4)")):
    assert src.count(a)==1,a; src=src.replace(a,b)
exec(src)
# Methods: Fig6_latent_spaces.png
# 1. Hold-out patients with slides (n = 244), representations from the models of the first cross-validation round, which did not see these patients: 128-dimensional omics latent (GlioScope-O), attention-pooled patch representation (GlioScope-I, 512 values, mean over the slides of a patient) and the fused vector entering the classification heads (GlioScope-F, 1,024 values).
# 2. Each representation standardized and projected with UMAP (20 neighbours, minimum distance 0.3); coloured by WHO 2021 class and by histological grade.
# 3. Panels d, h: leave-one-out classification by the 15 nearest neighbours in the standardized representation, for the six classes, the subtype, and grade 2 against grade 3 among IDH-mutant tumours of grade 2 or 3; 95% bootstrap confidence intervals.
draw6(OUT+'Fig6_latent_spaces.png')

# %% ---------------------------------------------------------------
src2=src
for a,b in (("bbox_to_anchor=(-0.05,-0.33),ncol=3,","bbox_to_anchor=(-0.05,-0.36),ncol=1,"),("f'{t} (n = {int(K[K.task==t].n.iloc[0])})' if r==0","f'{t}\\n(n = {int(K[K.task==t].n.iloc[0])})' if r==0"),("YS=[0.655,0.185]","YS=[0.655,0.20]")):
    assert src2.count(a)==1,a; src2=src2.replace(a,b)
exec(src2)
# Methods: Fig6_latent_spaces.png
# 1. Hold-out patients with slides (n = 244), representations from the models of the first cross-validation round, which did not see these patients: 128-dimensional omics latent (GlioScope-O), attention-pooled patch representation (GlioScope-I, 512 values, mean over the slides of a patient) and the fused vector entering the classification heads (GlioScope-F, 1,024 values).
# 2. Each representation standardized and projected with UMAP (20 neighbours, minimum distance 0.3); coloured by WHO 2021 class and by histological grade.
# 3. Panels d, h: leave-one-out classification by the 15 nearest neighbours in the standardized representation, for the six classes, the subtype, and grade 2 against grade 3 among IDH-mutant tumours of grade 2 or 3; 95% bootstrap confidence intervals.
draw6(OUT+'Fig6_latent_spaces.png')