# Figure 3 (data requirements and external validation), dense layout with the class composition of the three cohorts as pies.
import sys; sys.path.insert(0,'work/results/style_v7'); from gs_style import *
import pickle, pandas as pd
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve, roc_auc_score
OUT=globals().get('OUT','Fig3_data_requirements_and_external_validation')
D=pickle.load(open('work/.cache/fig3_inputs.pkl','rb')); GA,GB,CIA,CIB,ys,Pmu=[D[k] for k in ('GA','GB','CIA','CIB','ys','Pmu')]
AB=pd.read_csv('work/figs2/holdout_data_type_ablation.csv'); LC=pd.read_csv('work/figs2/lc/learning_curve_runs.csv'); IL=pd.read_csv('work/results/image_model_learning_curve.csv')
T3=pd.read_excel('work/ms6/Supplementary_Tables.xlsx',sheet_name='Table 3',header=None).iloc[3:9,1:4].astype(int).values   # patients of each class: development, hold-out, CGGA
FW,FH,OFF=7.2,6.47,0.42; fig=plt.figure(figsize=(FW,FH)); X=lambda v:v/FW; Y=lambda v:(v+OFF)/FH
def LET(s,x,y): fig.text(X(x),Y(y),s,fontsize=9,fontweight='bold',ha='left',va='bottom')
names=['Expression','SNV','CNV','Methylation']; n=len(AB); bw=0.38
# ---- A data types supplied to GlioScope-O
ax=fig.add_axes([X(0.55),Y(4.72),X(3.75),1.05/FH]); ax2=fig.add_axes([X(0.55),Y(4.12),X(3.75),0.55/FH],sharex=ax)
for j,(v,lo,hi,c,nm) in enumerate(((AB.accuracy,AB.acc_lo,AB.acc_hi,MODEL['O'],'Six-class accuracy'),(AB.subtype_accuracy,AB.sub_lo,AB.sub_hi,tint(MODEL['O'],0.45),'Subtype accuracy'))):
    bars(ax,np.arange(n)+(j-0.5)*bw,v,lo,hi,bw*0.92,c,label=nm)
ax.set_ylim(0,1); ax.set_yticks(np.arange(0,1.01,0.2)); ax.set_ylabel('Accuracy, hold-out cohort'); open_axes(ax); ax.tick_params(axis='x',labelbottom=False,length=0)
ax.legend(loc='upper left',bbox_to_anchor=(1.01,1.04),title='Measure',title_fontsize=6.5,alignment='left',borderpad=0,**KW); ax.set_title('Data types supplied to GlioScope-O (n = 246)',fontsize=7,loc='left',pad=3); LET('A',0.06,5.80)
for i in range(n):
    for r,m in enumerate(names): ax2.add_patch(Rectangle((i-0.38,3-r+0.1),0.76,0.8,fc=DTYPE[m] if AB[m][i] else 'white',ec=tint(DTYPE[m],0.6),lw=0.3))
ax2.set_xlim(-0.7,n-0.3); ax2.set_ylim(0,4); ax2.set_yticks(np.arange(4)+0.5); ax2.set_yticklabels(names[::-1],fontsize=6.3); ax2.set_xticks(range(n)); ax2.set_xticklabels([str(k) for k in AB.n_types],fontsize=6.3)
ax2.set_xlabel('Number of data types supplied'); ax2.tick_params(length=0); [s.set_visible(False) for s in ax2.spines.values()]
ax2.legend([Patch(fc=DTYPE[m],lw=0) for m in names]+[Patch(fc='white',ec=tint(DTYPE['Expression'],0.6),lw=0.3)],names+['Masked'],loc='upper left',bbox_to_anchor=(1.01,2.25),title='Data type',title_fontsize=6.5,alignment='left',borderpad=0,labelspacing=0.3,**KW)
# ---- B class composition of the cohorts
LET('B',5.38,5.80); fig.text(X(5.62),Y(5.83),'Class composition',fontsize=7,ha='left',va='bottom')
for r,(nm,key) in enumerate((('Development','dev'),('Hold-out','hold'),('CGGA','cgga'))):
    a=fig.add_axes([X(5.93),Y(4.84-r*1.0),X(0.66),0.66/FH]); v=T3[:,r]; w,_=a.pie(v,colors=CLS,startangle=90,counterclock=False,wedgeprops=dict(lw=0.6,ec='white'))
    for k,wd in enumerate(w):
        th=np.deg2rad((wd.theta1+wd.theta2)/2); p=100*v[k]/v.sum(); rr=1.36 if p>=8 else 1.44
        a.annotate(f'{p:.0f}%',(0.82*np.cos(th),0.82*np.sin(th)),xytext=(rr*np.cos(th),rr*np.sin(th)),ha='center',va='center',fontsize=5.6,color=INK,bbox=dict(boxstyle='round,pad=0.18',fc=tint(CLS[k],0.45),ec=shade(CLS[k],0.85),lw=0.4),arrowprops=dict(arrowstyle='-',lw=0.4,color=shade(CLS[k],0.85),shrinkA=0,shrinkB=0),annotation_clip=False)
    a.set_xlim(-1.05,1.05); a.set_ylim(-1.05,1.05); fig.text(X(5.50),Y(4.84-r*1.0+0.33),f'{nm}\n(n = {v.sum()})',fontsize=6.3,ha='left',va='center',rotation=90,linespacing=1.3,multialignment='center',color=shade(COHORT[key],0.9))
fig.legend([Patch(fc=c,lw=0) for c in CLS],SHORT,title='WHO 2021 class',loc='upper left',bbox_to_anchor=(X(5.45),Y(2.62)),ncol=2,title_fontsize=6.5,alignment='left',borderpad=0,labelspacing=0.3,**KW)
# ---- C omics input by training set size
a=fig.add_axes([X(0.55),Y(2.42),X(1.95),1.05/FH])
for model,c,mk in (('omics_model',MODEL['O'],'o'),('logistic_regression',shade(MODEL['LR'],0.8),'s')):
    for col,ls in (('accuracy','-'),('subtype_accuracy',(0,(4,2)))):
        g=LC[LC.model==model].groupby('n_patients')[col].agg(['mean','std']); a.errorbar(g.index,g['mean'],yerr=g['std'],color=c,marker=mk,ms=2.8,lw=0.9,ls=ls,capsize=1.5,elinewidth=0.6,ecolor=c,mec=c,mew=0.4)
a.set_xlim(40,430); a.set_xticks(sorted(LC.n_patients.unique())); a.set_ylim(0,1); a.set_yticks(np.arange(0,1.01,0.2)); a.set_xlabel('Development patients used for training'); a.set_ylabel('Accuracy, hold-out cohort'); open_axes(a)
a.set_title('Omics input by training set size',fontsize=7,loc='left',pad=3); LET('C',0.06,3.50)
a.legend([Line2D([],[],color=MODEL['O'],marker='o',ms=2.8,lw=0.9),Line2D([],[],color=shade(MODEL['LR'],0.8),marker='s',ms=2.8,lw=0.9),Line2D([],[],color=INK,lw=0.9),Line2D([],[],color=INK,lw=0.9,ls=(0,(4,2)))],['GlioScope-O','Logistic regression','Six-class','Subtype'],loc='upper left',bbox_to_anchor=(-0.03,-0.27),ncol=2,fontsize=6.3,handlelength=1.8,columnspacing=1.0,handletextpad=0.5,labelspacing=0.25,borderpad=0)
# ---- D image input by training set size
a=fig.add_axes([X(3.18),Y(2.42),X(1.95),1.05/FH]); x=IL.fraction*100
for col,lo,hi,ls in (('accuracy','acc_lo','acc_hi','-'),('subtype','sub_lo','sub_hi',(0,(4,2)))):
    a.errorbar(x,IL[col],yerr=[IL[col]-IL[lo],IL[hi]-IL[col]],color=MODEL['I'],marker='o',ms=2.8,lw=0.9,ls=ls,capsize=1.5,elinewidth=0.6,ecolor=MODEL['I'],mec=MODEL['I'],mew=0.4)
a.set_xlim(15,110); a.set_xticks([25,50,75,100]); a.set_ylim(0,1); a.set_yticks(np.arange(0,1.01,0.2)); a.set_xlabel('Training patients used (%)'); a.set_ylabel('Accuracy, cross-validation'); open_axes(a)
a.set_title('Image input by training set size',fontsize=7,loc='left',pad=3); LET('D',2.70,3.50)
a.legend([Line2D([],[],color=MODEL['I'],marker='o',ms=2.8,lw=0.9),Line2D([],[],color=MODEL['I'],marker='o',ms=2.8,lw=0.9,ls=(0,(4,2)))],['GlioScope-I, six-class','GlioScope-I, subtype'],loc='upper left',bbox_to_anchor=(-0.03,-0.27),ncol=1,fontsize=6.3,handlelength=1.8,handletextpad=0.5,labelspacing=0.25,borderpad=0)
# ---- E, F external cohort
TASK=['Six-class','Subtype','Astrocytoma\ngrade','Oligodendro-\nglioma grade']
CA=[COHORT['dev'],COHORT['hold'],COHORT['cgga']]; CB=[tint(MODEL['O'],0.45),MODEL['O'],MODEL['EC']]
for (pos,G,CIS,nt,lt,lx,title,CO) in (([X(0.55),Y(0.68),X(2.25),1.05/FH],GA,CIA,4,'E',0.06,'Expression classifier across cohorts',CA),([X(3.38),Y(0.68),X(1.25),1.05/FH],GB,CIB,2,'F',2.90,'CGGA, exome subset (n = 98)',CB)):
    a=fig.add_axes(pos); bw_=0.8/len(G)
    for j,((name,yy,PP,fc,ec),(V,LO,HI)) in enumerate(zip(G,CIS)):
        bars(a,np.arange(nt)+(j-(len(G)-1)/2)*bw_,V[:nt],LO[:nt],HI[:nt],bw_*0.92,CO[j],label=f'{name} (n = {len(yy)})' if lt=='E' else name)
    a.set_xticks(np.arange(nt)); a.set_xticklabels(TASK[:nt],fontsize=6.3,linespacing=0.95); a.set_ylim(0,1); a.set_yticks(np.arange(0,1.01,0.2)); a.set_ylabel('Accuracy'); a.set_xlabel('Task'); open_axes(a)
    a.set_title(title,fontsize=7,loc='left',pad=3); a.legend(loc='upper left',bbox_to_anchor=(-0.03 if lt=='E' else -0.22,-0.36),ncol=1,labelspacing=0.25,borderpad=0,**KW); LET(lt,lx,1.76)
# ---- G ROC, GlioScope-O with expression and mutation in CGGA
a=fig.add_axes([X(5.45),Y(0.68),X(1.05),1.05/FH])
for c in range(6):
    f_,t_,_=roc_curve(ys==c,Pmu[:,c]); a.plot(f_,t_,color=shade(CLS[c],0.92),lw=1.0,label=f'{SHORT[c]} ({roc_auc_score(ys==c,Pmu[:,c]):.2f})')
a.plot([0,1],[0,1],color=tint(MODEL['O'],0.5),lw=0.5,ls=(0,(4,3)),label='Chance'); a.set_xlim(0,1); a.set_ylim(0,1.01); a.set_xticks([0,0.5,1]); a.set_yticks([0,0.5,1]); a.set_xlabel('1 − specificity'); a.set_ylabel('Sensitivity'); open_axes(a)
a.set_title('GlioScope-O, CGGA',fontsize=7,loc='left',pad=3); a.legend(loc='upper left',bbox_to_anchor=(-0.42,-0.36),ncol=2,fontsize=6.1,handlelength=1.2,columnspacing=0.8,labelspacing=0.25,handletextpad=0.4,title='Class (AUC)',title_fontsize=6.3,alignment='left',borderpad=0); LET('G',4.98,1.76)
fig.savefig(OUT+'.png',dpi=400); fig.savefig(OUT+'.pdf'); plt.close(fig)
print('class shares (%), development / hold-out / CGGA:',np.round(100*T3/T3.sum(0),1).T.tolist())
# Methods: Fig3_data_requirements_and_external_validation.png, Fig3_data_requirements_and_external_validation.pdf
# 1. Panel A: GlioScope-O tested in the hold-out cohort with every combination of the four data types supplied and the others masked; bars are accuracy with 95% bootstrap confidence intervals.
# 2. Panel B: share of patients of each WHO 2021 class in the development, hold-out and CGGA cohorts.
# 3. Panels C and D: models retrained on subsets of the development patients; mean and standard deviation over repeated draws (C), and accuracy with 95% confidence intervals in cross-validation (D).
# 4. Panels E to G: expression classifier and GlioScope-O in the CGGA cohort, accuracy with 95% bootstrap confidence intervals, and one-versus-rest receiver operating characteristic curves of GlioScope-O with expression and mutation data.
