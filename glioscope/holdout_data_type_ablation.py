# Omics model on the hold-out cohort when only some of the four data types are supplied (stored five cross-validation models)
import os, sys, itertools, numpy as np, pandas as pd, torch
sys.path.insert(0,'work/hold'); import holdout_omics_predict as H
RUNS='./glioscope/runs'; SIX=H.SIX; SUB=H.SUB
hp=pd.read_csv('work/hold/out/holdout_omics_predictions.csv',index_col=0); y=hp.true_class.map(SIX.index).values
MOD={'Expression':'EXP_','SNV':'SNV_','CNV':'CNV_','Methylation':'METH_'}; names=list(MOD)
combos=[c for r in (4,3,2,1) for c in itertools.combinations(names,r)]
P={c:[] for c in combos}
for k in range(5):
    z=np.load(f'work/hold/out/holdout_features_round{k}.npz',allow_pickle=True); X=z['X']; feats=z['feats']
    vae=H.UnsupervisedVAE(1350,128); vae.load_state_dict(torch.load(f'{RUNS}/fold{k}/omics/vae_model.pth',map_location='cpu')); vae.eval()
    cas=H.UnifiedCascadeModel(); cas.load_state_dict(torch.load(f'{RUNS}/fold{k}/omics/best_cascade.pth',map_location='cpu')); cas.eval()
    for c in combos:
        keep=np.array([any(f.startswith(MOD[m]) for m in c) for f in feats]); Xc=np.where(keep[None,:],X,0.0)
        with torch.no_grad(): P[c].append(cas(vae(torch.tensor(Xc,dtype=torch.float32))).numpy())
rng=np.random.default_rng(2026); rows=[]
for c in combos:
    p=np.mean(P[c],0); pr=p.argmax(1); b=np.array([[(pr[i]==y[i]).mean(),(SUB[pr[i]]==SUB[y[i]]).mean()] for i in (rng.integers(0,len(y),len(y)) for _ in range(2000))])
    st=SUB[y]; ag,og=st==0,st==2
    rows.append(dict(data_types=' + '.join(c),n_types=len(c),**{m:int(m in c) for m in names},accuracy=(pr==y).mean(),acc_lo=np.percentile(b[:,0],2.5),acc_hi=np.percentile(b[:,0],97.5),
        subtype_accuracy=(SUB[pr]==st).mean(),sub_lo=np.percentile(b[:,1],2.5),sub_hi=np.percentile(b[:,1],97.5),astro_grade_accuracy=(p[ag][:,:3].argmax(1)==y[ag]).mean(),oligo_grade_accuracy=(p[og][:,4:].argmax(1)+4==y[og]).mean()))
R=pd.DataFrame(rows); R.to_csv('work/figs2/holdout_data_type_ablation.csv',index=False); pd.set_option('display.width',250); print(R.drop(columns=names).round(3).to_string(index=False))
