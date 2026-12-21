import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
t=open('work/cgga/cgga.py').read(); t=t[:t.index("L['risk']")]
exec(t)       # P,y: TCGA development out-of-fold (expression classifier); L,Pm,yv: CGGA labelled; SIX, SUB
Pdev,ydev=P.copy(),y.copy()
hp=pd.read_csv('work/hold/out/holdout_omics_predictions.csv',index_col=0); Ph=pd.read_csv('work/hold/out/holdout_expression_classifier_predictions.csv',index_col=0).loc[hp.index].values; yh=hp.true_class.map(SIX.index).values
w=pd.read_csv('work/cgga/out/cgga_omics_model_predictions.csv',index_col=0); sub=w.index[w.has_exome&w.cls.notna()]
ys=w.loc[sub,'cls'].map(SIX.index).values; Pe=w.loc[sub,['p_expr_'+c for c in SIX]].values; Pmu=w.loc[sub,['p_expr_mut_'+c for c in SIX]].values; Plr=L.loc[sub,['p_'+c for c in SIX]].values
rng=np.random.default_rng(2026)
def four(y,P):
    pr=P.argmax(1); st=SUB[y]; ag,og=st==0,st==2
    return np.array([(pr==y).mean(),(SUB[pr]==st).mean(),(P[ag][:,:3].argmax(1)==y[ag]).mean() if ag.any() else np.nan,(P[og][:,4:].argmax(1)+4==y[og]).mean() if og.any() else np.nan])
def ci(y,P,n=2000):
    b=np.array([four(y[i],P[i]) for i in (rng.integers(0,len(y),len(y)) for _ in range(n))]); return four(y,P),np.nanpercentile(b,2.5,0),np.nanpercentile(b,97.5,0)
TASK=['Six-class','Subtype','Astrocytoma\ngrade','Oligodendroglioma\ngrade']
A=[('TCGA development, cross-validation',ydev,Pdev,'#A9CCE3'),('TCGA hold-out',yh,Ph,'#F9D8A6'),('CGGA',yv,Pm,'#CDB7E9')]
B=[('Omics model, expression',ys,Pe,'#BFDDF2'),('Omics model, expression and mutation',ys,Pmu,'#A8D5A2'),('Expression classifier',ys,Plr,'#F4B6B0')]
rows=[]
# Methods:
# 1. Expression classifier: logistic regression on 1,000 genes, trained on TCGA development patients; out-of-fold predictions in the development cohort, direct application to the TCGA hold-out cohort and to CGGA primary tumours.
# 2. Omics model: the five cross-validation models applied to CGGA patients with expression and exome data, class probabilities averaged; copy number and methylation masked.
# 3. Accuracy is at the patient level; grade accuracy is computed among patients of the subtype. Error bars are 95% confidence intervals from 2,000 bootstrap resamples of patients.
plt.rcParams.update({'font.family':'Liberation Sans','font.size':8,'axes.linewidth':0.8,'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black','axes.edgecolor':'black'})
fig,axs=plt.subplots(1,2,figsize=(7.2,3.5),gridspec_kw={'width_ratios':[2.1,1],'wspace':0.26})
for ax,G,nt,letter,title in ((axs[0],A,4,'a','Expression classifier across cohorts'),(axs[1],B,2,'b','CGGA patients with exome data')):
    bw=0.8/len(G)
    for j,(name,yy,PP,col) in enumerate(G):
        V,LO,HI=ci(yy,PP); v,lo,hi=V[:nt],LO[:nt],HI[:nt]; x=np.arange(nt)+(j-(len(G)-1)/2)*bw
        ax.bar(x,v,bw*0.92,color=col,edgecolor='black',linewidth=0.6,label=f'{name} (n = {len(yy)})',yerr=[v-lo,hi-v],error_kw=dict(ecolor='black',elinewidth=0.8,capsize=2,capthick=0.8))
        for k in range(4): rows.append(dict(panel=letter,group=name,n=len(yy),task=TASK[k].replace('\n',' '),accuracy=round(V[k],3),CI_low=round(LO[k],3),CI_high=round(HI[k],3)))
    ax.set_xticks(np.arange(nt)); ax.set_xticklabels(TASK[:nt],fontsize=7); ax.set_ylim(0,1); ax.set_yticks(np.arange(0,1.01,0.2)); ax.set_ylabel('Accuracy'); ax.set_xlabel('Task')
    ax.spines[['top','right']].set_visible(False); ax.set_title(title,fontsize=8.5,loc='left')
    ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.26),ncol=1,frameon=False,fontsize=7.5,handlelength=1.2)
    ax.text(-0.16 if letter=='a' else -0.26,1.06,letter,transform=ax.transAxes,fontsize=10,fontweight='bold')
fig.savefig('out/FigS10_CGGA_external_classification.png',dpi=400,bbox_inches='tight',pad_inches=0.03); plt.close(fig)
T=pd.DataFrame(rows); T.to_csv('out/TableS_external_classification_accuracy.csv',index=False); print(T.to_string(index=False))
