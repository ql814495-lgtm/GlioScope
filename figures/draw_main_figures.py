# Cells that drew Fig. 1 to 5 in the shared style, in the order they were run (later cells refine earlier ones).
# Input paths are those of the analysis workspace; gs_style.py holds the palette.

import os, textwrap
os.makedirs('work/results/style_v7',exist_ok=True)
open('work/results/style_v7/gs_style.py','w').write(textwrap.dedent('''
    # Shared style of the GlioScope figures: one palette for models, classes, cohorts and data types.
    import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.font_manager as fm
    import os, glob
    for _f in glob.glob(os.path.join(os.environ.get('GS_FONTS','fonts'),'arial*.ttf')): fm.fontManager.addfont(_f)   # Arial is read from the user's own copy; it is not distributed with the code
    from matplotlib.colors import to_rgb, LinearSegmentedColormap
    FONT='Arial' if any(f.name=='Arial' for f in fm.fontManager.ttflist) else 'Liberation Sans'   # Arial when installed
    plt.rcParams.update({'font.family':FONT,'font.size':6.5,'axes.linewidth':0.5,'xtick.major.width':0.5,'ytick.major.width':0.5,'xtick.major.size':2,'ytick.major.size':2,'legend.frameon':False,'pdf.fonttype':42,'axes.labelpad':2,'mathtext.fontset':'custom','mathtext.rm':FONT,'mathtext.it':FONT+':italic'})
    MODEL={'O':'#3F6F8E','I':'#8FA65C','F':'#E2A03A','H':'#A63D33','LR':'#CDB98A','EC':'#7C6A9C'}
    MNAME={'O':'GlioScope-O','I':'GlioScope-I','F':'GlioScope-F','H':'GlioScope-H','LR':'Logistic regression','EC':'Expression classifier'}
    CLS=['#F2CF9A','#E59A45','#C4641E','#8C2A2A','#9CC7B4','#3E8073']; SHORT=['Astro G2','Astro G3','Astro G4','GBM G4','Oligo G2','Oligo G3']
    COHORT={'dev':'#4E7F86','hold':'#D9B36A','cgga':'#8E5A7B'}
    DTYPE={'Expression':'#7A9CC6','SNV':'#C06C84','CNV':'#E6B655','Methylation':'#7FB8A4'}
    RISK={'high':'#A63D33','low':'#3F6F8E'}
    TEAL=LinearSegmentedColormap.from_list('t',['#FFFFFF','#CFE5DF','#5FA79B','#2F6F68'])
    INK='#2B3A42'
    def tint(c,a): r=np.array(to_rgb(c)); return tuple(1-(1-r)*a)
    def shade(c,a): return tuple(np.array(to_rgb(c))*a)
    KW=dict(fontsize=6.3,handlelength=0.9,handleheight=0.9,columnspacing=1.3,handletextpad=0.5)
    def letter(fig,ax,s,off=0.06,dy=0.012): p=ax.get_position(); fig.text(p.x0-off,p.y1+dy,s.upper(),fontsize=9,fontweight='bold',ha='left',va='bottom')
    def bars(ax,x,v,lo,hi,w,c,**k):
        ax.bar(x,v,w,color=c,linewidth=0,zorder=2,**k); ax.errorbar(x,v,yerr=[np.asarray(v)-np.asarray(lo),np.asarray(hi)-np.asarray(v)],fmt='none',ecolor=shade(c,0.55),elinewidth=0.6,capsize=1.2,capthick=0.6,zorder=3)
    def open_axes(ax): ax.spines[['top','right']].set_visible(False)
'''))
import sys; sys.path.insert(0,'work/results/style_v7'); import importlib, gs_style; importlib.reload(gs_style); from gs_style import *
import pickle, pandas as pd
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve, roc_auc_score
D=pickle.load(open('work/.cache/fig3_inputs.pkl','rb')); GA,GB,CIA,CIB,ys,Pmu=[D[k] for k in ('GA','GB','CIA','CIB','ys','Pmu')]
AB=pd.read_csv('work/figs2/holdout_data_type_ablation.csv'); LC=pd.read_csv('work/figs2/lc/learning_curve_runs.csv'); IL=pd.read_csv('work/results/image_model_learning_curve.csv')
print([g[0] for g in GA],[g[0] for g in GB],len(AB))
def draw_fig3(out):
    fig=plt.figure(figsize=(7.2,6.3)); names=['Expression','SNV','CNV','Methylation']; n=len(AB); bw=0.38
    # a : data types supplied to GlioScope-O
    ax=fig.add_axes([0.085,0.775,0.72,0.175]); ax2=fig.add_axes([0.085,0.675,0.72,0.085],sharex=ax)
    for j,(v,lo,hi,c,nm) in enumerate(((AB.accuracy,AB.acc_lo,AB.acc_hi,MODEL['O'],'Six-class accuracy'),(AB.subtype_accuracy,AB.sub_lo,AB.sub_hi,tint(MODEL['O'],0.45),'Subtype accuracy'))):
        bars(ax,np.arange(n)+(j-0.5)*bw,v,lo,hi,bw*0.92,c,label=nm)
    ax.set_ylim(0,1); ax.set_yticks(np.arange(0,1.01,0.2)); ax.set_ylabel('Accuracy, hold-out cohort'); open_axes(ax); ax.tick_params(axis='x',labelbottom=False,length=0)
    ax.legend(loc='upper left',bbox_to_anchor=(1.01,1.0),title='Measure',title_fontsize=6.5,alignment='left',**KW); ax.set_title('Data types supplied to GlioScope-O (n = 246)',fontsize=7,loc='left',pad=3); letter(fig,ax,'a')
    for i in range(n):
        for r,m in enumerate(names): ax2.add_patch(Rectangle((i-0.38,3-r+0.1),0.76,0.8,fc=DTYPE[m] if AB[m][i] else 'white',ec=tint(INK,0.35),lw=0.3))
    ax2.set_xlim(-0.7,n-0.3); ax2.set_ylim(0,4); ax2.set_yticks(np.arange(4)+0.5); ax2.set_yticklabels(names[::-1],fontsize=6.3); ax2.set_xticks(range(n)); ax2.set_xticklabels([str(k) for k in AB.n_types],fontsize=6.3)
    ax2.set_xlabel('Number of data types supplied'); ax2.tick_params(length=0); [s.set_visible(False) for s in ax2.spines.values()]
    ax2.legend([Patch(fc=DTYPE[m],lw=0) for m in names]+[Patch(fc='white',ec=tint(INK,0.35),lw=0.3)],names+['Masked'],loc='center left',bbox_to_anchor=(1.01,0.75),title='Data type',title_fontsize=6.5,alignment='left',**KW)
    # b : omics input by training set size
    a=fig.add_axes([0.085,0.395,0.37,0.165])
    for model,c,mk in (('omics_model',MODEL['O'],'o'),('logistic_regression',shade(MODEL['LR'],0.8),'s')):
        for col,ls in (('accuracy','-'),('subtype_accuracy',(0,(4,2)))):
            g=LC[LC.model==model].groupby('n_patients')[col].agg(['mean','std']); a.errorbar(g.index,g['mean'],yerr=g['std'],color=c,marker=mk,ms=2.8,lw=0.9,ls=ls,capsize=1.5,elinewidth=0.6,ecolor=c,mec=c,mew=0.4)
    a.set_xlim(40,430); a.set_xticks(sorted(LC.n_patients.unique())); a.set_ylim(0,1); a.set_yticks(np.arange(0,1.01,0.2)); a.set_xlabel('Development patients used for training'); a.set_ylabel('Accuracy, hold-out cohort'); open_axes(a)
    a.set_title('Omics input by training set size',fontsize=7,loc='left',pad=3); letter(fig,a,'b')
    a.legend([Line2D([],[],color=MODEL['O'],marker='o',ms=2.8,lw=0.9),Line2D([],[],color=shade(MODEL['LR'],0.8),marker='s',ms=2.8,lw=0.9),Line2D([],[],color=INK,lw=0.9),Line2D([],[],color=INK,lw=0.9,ls=(0,(4,2)))],['GlioScope-O','Logistic regression','Six-class','Subtype'],loc='upper left',bbox_to_anchor=(-0.02,-0.27),ncol=4,fontsize=6.3,handlelength=1.8,columnspacing=1.0,handletextpad=0.5)
    # c : image input by training set size
    a=fig.add_axes([0.585,0.395,0.37,0.165]); x=IL.fraction*100
    for col,lo,hi,ls in (('accuracy','acc_lo','acc_hi','-'),('subtype','sub_lo','sub_hi',(0,(4,2)))):
        a.errorbar(x,IL[col],yerr=[IL[col]-IL[lo],IL[hi]-IL[col]],color=MODEL['I'],marker='o',ms=2.8,lw=0.9,ls=ls,capsize=1.5,elinewidth=0.6,ecolor=MODEL['I'],mec=MODEL['I'],mew=0.4)
    a.set_xlim(15,110); a.set_xticks([25,50,75,100]); a.set_ylim(0,1); a.set_yticks(np.arange(0,1.01,0.2)); a.set_xlabel('Training patients used (%)'); a.set_ylabel('Accuracy, cross-validation'); open_axes(a)
    a.set_title('Image input by training set size',fontsize=7,loc='left',pad=3); letter(fig,a,'c')
    a.legend([Line2D([],[],color=MODEL['I'],marker='o',ms=2.8,lw=0.9),Line2D([],[],color=MODEL['I'],marker='o',ms=2.8,lw=0.9,ls=(0,(4,2)))],['GlioScope-I, six-class','GlioScope-I, subtype'],loc='upper left',bbox_to_anchor=(-0.02,-0.27),ncol=2,fontsize=6.3,handlelength=1.8,columnspacing=1.2,handletextpad=0.5)
    # d, e : external cohort
    TASK=['Six-class','Subtype','Astrocytoma\ngrade','Oligodendro-\nglioma grade']
    CA=[COHORT['dev'],COHORT['hold'],COHORT['cgga']]; CB=[tint(MODEL['O'],0.45),MODEL['O'],MODEL['EC']]
    for (pos,G,CIS,nt,lt,title,CO) in (([0.085,0.125,0.31,0.165],GA,CIA,4,'d','Expression classifier across cohorts',CA),([0.50,0.125,0.165,0.165],GB,CIB,2,'e','CGGA, exome subset (n = 98)',CB)):
        a=fig.add_axes(pos); bw_=0.8/len(G)
        for j,((name,yy,PP,fc,ec),(V,LO,HI)) in enumerate(zip(G,CIS)):
            bars(a,np.arange(nt)+(j-(len(G)-1)/2)*bw_,V[:nt],LO[:nt],HI[:nt],bw_*0.92,CO[j],label=f'{name} (n = {len(yy)})' if lt=='d' else name)
        a.set_xticks(np.arange(nt)); a.set_xticklabels(TASK[:nt],fontsize=6.3,linespacing=0.95); a.set_ylim(0,1); a.set_yticks(np.arange(0,1.01,0.2)); a.set_ylabel('Accuracy'); a.set_xlabel('Task'); open_axes(a)
        a.set_title(title,fontsize=7,loc='left',pad=3); a.legend(loc='upper left',bbox_to_anchor=(-0.05 if lt=='d' else -0.30,-0.33),ncol=1,labelspacing=0.25,**KW); letter(fig,a,lt)
    # f : ROC, GlioScope-O with expression and mutation in CGGA
    a=fig.add_axes([0.775,0.125,0.165*6.3/7.2*1.14,0.165*1.0])
    for c in range(6):
        f_,t_,_=roc_curve(ys==c,Pmu[:,c]); a.plot(f_,t_,color=shade(CLS[c],0.92),lw=1.0,label=f'{SHORT[c]} ({roc_auc_score(ys==c,Pmu[:,c]):.2f})')
    a.plot([0,1],[0,1],color=tint(INK,0.4),lw=0.5,ls=(0,(4,3)),label='Chance'); a.set_xlim(0,1); a.set_ylim(0,1.01); a.set_xticks([0,0.5,1]); a.set_yticks([0,0.5,1]); a.set_xlabel('1 − specificity'); a.set_ylabel('Sensitivity'); open_axes(a)
    a.set_title('GlioScope-O, CGGA',fontsize=7,loc='left',pad=3); a.legend(loc='upper left',bbox_to_anchor=(-0.33,-0.33),ncol=2,fontsize=6.1,handlelength=1.2,columnspacing=0.8,labelspacing=0.25,handletextpad=0.4,title='Class (AUC)',title_fontsize=6.3,alignment='left'); letter(fig,a,'f',0.062)
    fig.savefig(out,dpi=400); plt.close(fig)
# Methods:
# 1. Panel a: the five cross-validation GlioScope-O models applied to the 246 hold-out patients with the features of the data types that are not supplied masked; mean class probability; 95% confidence intervals from 2,000 bootstrap resamples.
# 2. Panel b: class-stratified random subsets of the development cohort (20% to 100%, five repeats) used to repeat feature selection, scaling and training of GlioScope-O and the logistic regression; tested on the hold-out cohort; means and standard deviations over repeats.
# 3. Panel c: GlioScope-I retrained in each cross-validation fold on a class-stratified 25%, 50% or 75% of the training patients, validation and test sets unchanged; pooled out-of-fold accuracy of 394 patients with 95% bootstrap confidence intervals.
# 4. Panel d: expression classifier (logistic regression on 1,000 genes trained in the development cohort) in the development cohort (out-of-fold), the hold-out cohort and CGGA.
# 5. Panels e, f: the 98 CGGA patients with expression and exome data; GlioScope-O with expression only or expression and mutation features, copy number and methylation masked; one-vs-rest ROC curves with areas under the curve.
draw_fig3('work/results/style_v7/Fig3_data_requirements_and_external_validation.png')

# %% ---------------------------------------------------------------
import sys; sys.path.insert(0,'work/results/style_v7'); from gs_style import *
import pickle, pandas as pd, warnings, inspect; warnings.filterwarnings('ignore')
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from scipy import stats
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
OUT='work/results/style_v7/'
# ---------- Fig 3 : same drawing, rows moved up so that the keys of the last row fit
if 'draw_fig3' in globals():
    src=inspect.getsource(draw_fig3)
    for a,b in (("figsize=(7.2,6.3)","figsize=(7.2,6.6)"),("[0.085,0.775,0.72,0.175]","[0.085,0.795,0.72,0.165]"),("[0.085,0.675,0.72,0.085]","[0.085,0.700,0.72,0.082]"),("[0.085,0.395,0.37,0.165]","[0.085,0.440,0.37,0.155]"),("[0.585,0.395,0.37,0.165]","[0.585,0.440,0.37,0.155]"),
                ("[0.085,0.125,0.31,0.165]","[0.085,0.185,0.31,0.155]"),("[0.50,0.125,0.165,0.165]","[0.50,0.185,0.165,0.155]"),("[0.775,0.125,0.165*6.3/7.2*1.14,0.165*1.0]","[0.775,0.185,0.17,0.155]"),("bbox_to_anchor=(-0.33,-0.33),ncol=2","bbox_to_anchor=(-0.36,-0.36),ncol=2")):
        assert src.count(a)==1,a; src=src.replace(a,b)
    exec(src); draw_fig3(OUT+'Fig3_data_requirements_and_external_validation.png')
# ---------- Fig 5
C='work/.cache/'; DATA=pickle.load(open(C+'prognosis_data_cdr.pkl','rb')); PF=pickle.load(open(C+'prognosis_pfi.pkl','rb')); dd=pickle.load(open(C+'prognosis_correlates.pkl','rb')); dd['MKI67']=pd.to_numeric(dd['MKI67'],errors='coerce')
RR=pd.read_csv('work/results/prognosis_TCGA_CDR_follow_up.csv')
def std(d): d=d.copy(); d['r']=(d.risk-d.risk.mean())/d.risk.std(); d['hi']=(d.risk>d.risk.median()).astype(int); return d
def tcga(sc): dv,ho=std(DATA[('TCGA development',sc)]),std(DATA[('TCGA hold-out',sc)]); dv['coh']=0; ho['coh']=1; return pd.concat([dv,ho])
TC=tcga('Omics model'); CG=std(DATA[('CGGA','Omics model')]); SC=[('Omics model','O'),('Image model','I'),('Cross-attention fusion','F'),('Expression classifier','EC')]
def ahr(d,t,e): s=CoxPHFitter().fit(d[[t,e,'age','g3','oligo','r','coh']],t,e,strata=['coh']).summary.loc['r']; return s['exp(coef)'],s['exp(coef) lower 95%'],s['exp(coef) upper 95%']
BY=[ahr(tcga(sc),'yr','e') for sc,_ in SC]; BYP=[ahr(PF[sc],'pfi_yr','pfi') for sc,_ in SC]
def mci(x): x=x.dropna(); return x.mean(),stats.t.ppf(0.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
GRP=[('All\npatients',dd),('WHO\ngrade 2',dd[dd.g3==0]),('WHO\ngrade 3',dd[dd.g3==1])]
def km(ax,d,title):
    h=d.hi==1; p=logrank_test(d.yr[h],d.yr[~h],d.e[h],d.e[~h]).p_value
    for flag,nm,col in ((True,'High risk score',RISK['high']),(False,'Low risk score',RISK['low'])):
        q=d[h==flag]; k=KaplanMeierFitter().fit(q.yr,q.e); sf=k.survival_function_.iloc[:,0]
        ax.step(sf.index,sf.values,where='post',color=col,lw=1.0,label=f'{nm} (n = {len(q)}, {int(q.e.sum())} deaths)'); cz=q.yr[q.e==0]; ax.plot(cz,[k.predict(x) for x in cz],'|',color=col,ms=3,mew=0.5)
    ax.set_ylim(0,1.02); ax.set_xlim(0,16); ax.set_xticks(range(0,17,4)); ax.set_xlabel('Time since diagnosis (years)'); ax.set_ylabel('Overall survival probability'); open_axes(ax)
    ax.set_title(title,fontsize=7,loc='left',pad=3); ax.legend(loc='upper left',bbox_to_anchor=(-0.03,-0.25),fontsize=6.3,title=f'Log-rank P = {p:.3f}' if p>=0.001 else 'Log-rank P < 0.001',title_fontsize=6.3,handlelength=1.2,labelspacing=0.25,alignment='left')
    print(title,len(d),int(d.e.sum()),'P=%.5f'%p)
def draw_fig5(out):
    fig=plt.figure(figsize=(7.2,5.3)); XS=[0.075,0.405,0.735]; W=0.25; ax=[fig.add_axes([x,0.665,W,0.265]) for x in XS]+[fig.add_axes([x,0.20,W,0.265]) for x in XS]
    km(ax[0],TC,'GlioScope-O, TCGA'); km(ax[1],CG,'GlioScope-O, CGGA'); km(ax[2],TC[TC.g3==0],'GlioScope-O, TCGA, WHO grade 2')
    a=ax[3]
    for j,(sc,k) in enumerate((('Omics model','O'),('Expression classifier','EC'))):
        q=RR[RR.score==sc].reset_index(drop=True); bars(a,np.arange(4)+(j-0.5)*0.38,q.aHR.values,q.aHR_lo.values,q.aHR_hi.values,0.35,MODEL[k],label=MNAME[k])
    a.set_xticks(range(4)); a.set_xticklabels(['Develop-\nment','Hold-out','CGGA','Pooled'],fontsize=6.3,linespacing=0.95); a.set_xlabel('Cohort'); a.set_title('Overall survival, by cohort',fontsize=7,loc='left',pad=3)
    a.legend(loc='upper left',bbox_to_anchor=(-0.03,-0.30),labelspacing=0.25,title='Risk score',title_fontsize=6.3,alignment='left',**KW)
    a=ax[4]
    for i,(sc,k) in enumerate(SC):
        bars(a,[i-0.19],[BY[i][0]],[BY[i][1]],[BY[i][2]],0.35,MODEL[k]); bars(a,[i+0.19],[BYP[i][0]],[BYP[i][1]],[BYP[i][2]],0.35,tint(MODEL[k],0.45))
        a.add_patch(Rectangle((i-0.42,-0.075),0.84,0.04,color=MODEL[k],clip_on=False,transform=a.get_xaxis_transform(),lw=0))
    a.set_xticks(range(4)); a.set_xticklabels(['GlioScope\n-O','GlioScope\n-I','GlioScope\n-F','Expression\nclassifier'],fontsize=6.0,linespacing=0.95); a.tick_params(axis='x',length=0,pad=8); a.set_xlabel('Risk score'); a.set_title('TCGA, two endpoints',fontsize=7,loc='left',pad=3)
    a.legend([Patch(fc=MODEL['O'],lw=0),Patch(fc=tint(MODEL['O'],0.45),lw=0)],['Dark shade, overall survival','Light shade, progression-free interval'],loc='upper left',bbox_to_anchor=(-0.03,-0.36),labelspacing=0.25,title='Endpoint',title_fontsize=6.3,alignment='left',**KW)
    for a in ax[3:5]: a.axhline(1,color=tint(INK,0.55),lw=0.5,ls=(0,(4,3)),zorder=1); a.set_ylim(0,3.6); a.set_yticks([0,1,2,3]); a.set_ylabel('Adjusted hazard ratio per SD'); open_axes(a)
    a=ax[5]
    for j,(flag,nm,col) in enumerate(((1,'High risk score',RISK['high']),(0,'Low risk score',RISK['low']))):
        st=[mci(q[q.hi==flag].MKI67) for _,q in GRP]; m=np.array([s[0] for s in st]); h=np.array([s[1] for s in st]); bars(a,np.arange(3)+(j-0.5)*0.38,m,m-h,m+h,0.35,col,label=nm)
    a.set_xticks(range(3)); a.set_xticklabels([g[0] for g in GRP],fontsize=6.3,linespacing=0.95); a.set_ylim(0,6); a.set_yticks(range(0,7,2)); a.set_ylabel(r'$\mathit{MKI67}$ expression (log2)'); a.set_xlabel('Patients, TCGA'); open_axes(a)
    a.set_title('Proliferation marker',fontsize=7,loc='left',pad=3); a.legend(loc='upper left',bbox_to_anchor=(-0.03,-0.30),labelspacing=0.25,title='GlioScope-O',title_fontsize=6.3,alignment='left',**KW)
    for a,s in zip(ax,'abcdef'): letter(fig,a,s,0.055)
    fig.savefig(out,dpi=400); plt.close(fig)
# Methods:
# 1. Patients with IDH-mutant glioma of WHO grade 2 or 3. Risk score: one minus the summed predicted probability of the two grade 2 classes. TCGA: development cohort (out-of-fold predictions) and hold-out cohort combined, follow-up from TCGA-CDR; the median split of the score is made within each cohort.
# 2. Panels a to c: Kaplan-Meier estimates of overall survival above and below the median risk score, in TCGA, in CGGA and within WHO grade 2 in TCGA; ticks mark censored patients; log-rank P values.
# 3. Panels d, e: hazard ratio per standard deviation of the score from Cox regression adjusted for age, WHO grade and subtype; d, overall survival in each cohort and the fixed-effect pooled estimate; e, overall survival and progression-free interval in the combined TCGA cohorts (stratified by cohort) for four scores. Error bars, 95% confidence intervals; dashed line, hazard ratio of 1.
# 4. Panel f: mean MKI67 expression with 95% confidence interval in patients above and below the median risk score, for all patients and within each WHO grade.
draw_fig5(OUT+'Fig5_prognosis.png'); print(np.round(BY,2).tolist(),np.round(BYP,2).tolist())

# %% ---------------------------------------------------------------
import sys; sys.path.insert(0,'work/results/style_v7'); from gs_style import *
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from PIL import Image
A=pd.read_csv('work/attr/out/omics_attribution_by_feature.csv'); A=A[(A['class']=='All classes')&(A.n_folds>=4)]; sh=pd.read_csv('work/attr/out/omics_attribution_modality_share.csv')
AM='./external/TCGA_holdout/analysis/attention_maps/'
order=[('Subtype','Astrocytoma'),('Subtype','Glioblastoma'),('Subtype','Oligodendroglioma'),('Astrocytoma grade','Grade 2'),('Astrocytoma grade','Grade 3'),('Astrocytoma grade','Grade 4'),('Oligodendroglioma grade','Grade 2'),('Oligodendroglioma grade','Grade 3')]
labs=['Input\nfeatures','Astro-\ncytoma','Glio-\nblastoma','Oligodendro-\nglioma','Grade 2','Grade 3','Grade 4','Grade 2','Grade 3']; xs=np.array([0,1.5,2.5,3.5,5,6,7,8.5,9.5])
STRIP=[None,tint(CLS[1],0.9),CLS[3],CLS[5],CLS[0],CLS[1],CLS[2],CLS[4],CLS[5]]
CMAP=LinearSegmentedColormap.from_list('att',['#FFF6E5','#F9D08B','#EE8A4A','#A63D33']); EDGE=tint(INK,0.3)
FH=8.3
def att_row(fig,y0,folder,title,lt):
    z=np.load(AM+folder+'/attention.npz'); th=Image.open(AM+folder+'/thumbnail.jpg').convert('RGB'); Wd,Ht=int(z['slide_width']),int(z['slide_height']); co=z['coords']; at=z['attention']
    rank=np.argsort(np.argsort(at))/max(1,len(at)-1)*100; sx,sy=th.size[0]/Wd,th.size[1]/Ht; M=np.full((th.size[1],th.size[0]),np.nan)
    for (px,py),r in zip(co,rank): M[int(py*sy):int((py+256)*sy)+1,int(px*sx):int((px+256)*sx)+1]=r
    h=0.165; ty=y0+h+0.005
    def frame(a): a.set_xticks([]); a.set_yticks([]); [(s.set_edgecolor(EDGE),s.set_linewidth(0.4)) for s in a.spines.values()]
    a1=fig.add_axes([0.065,y0,0.235,h]); a1.imshow(th); a1.set_anchor('W'); frame(a1)
    a2=fig.add_axes([0.315,y0,0.235,h]); im=a2.imshow(M,cmap=CMAP,vmin=0,vmax=100,interpolation='nearest'); a2.set_anchor('W'); frame(a2)
    fig.text(0.065,ty,title,fontsize=7,ha='left',va='bottom'); fig.text(0.315,ty,'Attention of GlioScope-I',fontsize=7,ha='left',va='bottom'); fig.text(0.020,ty+0.004,lt,fontsize=8.5,fontweight='bold',ha='left',va='bottom')
    cax=fig.add_axes([0.558,y0+0.03,0.008,h-0.06]); cb=fig.colorbar(im,cax=cax,ticks=[0,50,100]); cb.set_label('Attention percentile',fontsize=6.3,labelpad=2); cb.ax.tick_params(labelsize=6,length=1.5,width=0.5); cb.outline.set_linewidth(0.4)
    tw=0.082; thh=tw*7.2/FH
    for x0,f,ttl,col in ((0.635,'top_patches.jpg','Highest attention','#A63D33'),(0.823,'low_patches.jpg','Lowest attention','#F9D08B')):
        t=Image.open(AM+folder+'/'+f)
        for j in range(4):
            a=fig.add_axes([x0+(j%2)*(tw+0.004),y0+h-thh-(j//2)*(thh+0.003),tw,thh]); a.imshow(t.crop((j*232,0,j*232+224,224))); frame(a)
        fig.text(x0+0.014,ty,ttl,fontsize=7,ha='left',va='bottom'); fig.patches.append(Rectangle((x0,ty+0.002),0.009,0.009*7.2/FH,transform=fig.transFigure,color=col,lw=0))
def draw_fig4(out):
    fig=plt.figure(figsize=(7.2,FH))
    for x0,task,lt in ((0.105,'Subtype','a'),(0.435,'Astrocytoma grade','b'),(0.765,'Oligodendroglioma grade','c')):
        ax=fig.add_axes([x0,0.715,0.205,0.245]); a=A[A.task==task].sort_values('mean_score',ascending=False).head(15).iloc[::-1]
        ax.barh(range(15),a.mean_score,0.74,color=[DTYPE[m] for m in a.modality],linewidth=0)
        ax.set_yticks(range(15)); ax.set_yticklabels(a.name,fontsize=6.3); ax.set_ylim(-0.7,14.7); ax.tick_params(axis='y',length=0)
        for tl,m in zip(ax.get_yticklabels(),a.modality): tl.set_style('normal' if m=='Methylation' else 'italic')
        ax.set_xlabel('Mean attribution'); ax.set_ylabel('Feature'); open_axes(ax); ax.set_title(task,fontsize=7,loc='left',pad=3); ax.locator_params(axis='x',nbins=3); letter(fig,ax,lt,0.085)
    fig.legend([Patch(fc=DTYPE[m],lw=0) for m in DTYPE],list(DTYPE),title='Data type',loc='center',bbox_to_anchor=(0.54,0.655),ncol=4,title_fontsize=6.5,**KW)
    ax=fig.add_axes([0.105,0.455,0.875,0.145]); bot=np.zeros(9)
    for m in DTYPE:
        v=[sh[sh.modality==m].share_of_features.iloc[0]]+[sh[(sh.task==t)&(sh['class']==c)&(sh.modality==m)].share_of_attribution.iloc[0] for t,c in order]
        ax.bar(xs,v,0.78,bottom=bot,color=DTYPE[m],linewidth=0); bot+=np.array(v)
    tr=ax.get_xaxis_transform()
    for x,c in zip(xs,STRIP):
        if c is not None: ax.add_patch(Rectangle((x-0.39,-0.075),0.78,0.045,color=c,transform=tr,clip_on=False,lw=0))
    ax.set_xticks(xs); ax.set_xticklabels(labs,fontsize=6.3,linespacing=0.95); ax.tick_params(axis='x',length=0,pad=9); ax.set_ylim(0,1); ax.set_yticks(np.arange(0,1.01,0.2)); ax.set_ylabel('Share of total attribution'); open_axes(ax); ax.set_xlim(-0.7,10.2)
    for x0,x1,t in ((1.1,3.9,'Subtype'),(4.6,7.4,'Astrocytoma grade'),(8.1,9.9,'Oligodendroglioma grade')):
        ax.plot([x0,x1],[-0.36,-0.36],color=INK,lw=0.5,transform=tr,clip_on=False); ax.text((x0+x1)/2,-0.40,t,ha='center',va='top',fontsize=6.5,transform=tr)
    ax.set_xlabel('Task and class',labelpad=28); ax.set_title('Share of attribution by data type',fontsize=7,loc='left',pad=3); letter(fig,ax,'d',0.085)
    att_row(fig,0.205,'GBM_G4_TCGA-06-0190-01Z-00-DX1','Glioblastoma','e'); att_row(fig,0.012,'Oligo_G2_TCGA-R8-A6MK-01Z-00-DX3','Oligodendroglioma grade 2','f')
    fig.savefig(out,dpi=300); plt.close(fig)
# Methods:
# 1. Panels a to c: Gradient x Input attribution of GlioScope-O for the correctly predicted test patients of the five cross-validation rounds; mean absolute attribution with all classes of the task pooled; features selected in at least four rounds; the 15 highest are shown.
# 2. Panel d: per patient, absolute attributions summed within each data type and divided by the total; mean over the patients of the class; first bar, share of each data type among the 1,350 input features.
# 3. Panels e, f: two hold-out slides classified correctly by GlioScope-I; attention-pooling weights averaged over the five cross-validation image models and shown as percentile rank within the slide; the four patches with the highest and the four with the lowest weight (256 pixels at full resolution).
draw_fig4('work/results/style_v7/Fig4_molecular_features_and_attention.png')

# %% ---------------------------------------------------------------
import inspect
src=inspect.getsource(draw_fig4)
for a,b in (("[x0,0.715,0.205,0.245]","[x0,0.752,0.205,0.215]"),("bbox_to_anchor=(0.54,0.655)","bbox_to_anchor=(0.54,0.695)"),("[0.105,0.455,0.875,0.145]","[0.105,0.515,0.875,0.125]"),("att_row(fig,0.205,","att_row(fig,0.200,")):
    assert src.count(a)==1,a; src=src.replace(a,b)
exec(src)
# Methods:
# 1. Panels a to c: Gradient x Input attribution of GlioScope-O for the correctly predicted test patients of the five cross-validation rounds; mean absolute attribution with all classes of the task pooled; features selected in at least four rounds; the 15 highest are shown.
# 2. Panel d: per patient, absolute attributions summed within each data type and divided by the total; mean over the patients of the class; first bar, share of each data type among the 1,350 input features.
# 3. Panels e, f: two hold-out slides classified correctly by GlioScope-I; attention-pooling weights averaged over the five cross-validation image models and shown as percentile rank within the slide; the four patches with the highest and the four with the lowest weight (256 pixels at full resolution).
draw_fig4('work/results/style_v7/Fig4_molecular_features_and_attention.png')

# %% ---------------------------------------------------------------
import os, re, runpy, shutil, sys
sys.path.insert(0,'work/results/style_v7'); from gs_style import *
from matplotlib.colors import to_hex
s=open('work/fig1/fig1_overview.py').read()
def rep(a,b,n=1):
    global s; assert s.count(a)==n,(a,s.count(a)); s=s.replace(a,b)
hx=lambda c:to_hex(c).upper()
rep("CL={'Astro G2':'#C6DBF2','Astro G3':'#86B3E0','Astro G4':'#3F7CC0','GBM G4':'#E7836D','Oligo G2':'#BFE3C0','Oligo G3':'#5FAE6B'}","CL=dict(zip(['Astro G2','Astro G3','Astro G4','GBM G4','Oligo G2','Oligo G3'],%r))"%CLS)
rep("SUB={'Astro':'#86B3E0','GBM':'#E7836D','Oligo':'#8CC98F'}","SUB={'Astro':'%s','GBM':'%s','Oligo':'%s'}"%(hx(tint(CLS[1],0.75)),hx(tint(CLS[3],0.55)),hx(tint(CLS[5],0.6))))
rep("cm('#EAF2FB','#3F7CC0')","cm('%s','%s')"%(hx(tint(DTYPE['Expression'],0.12)),hx(shade(DTYPE['Expression'],0.85))))
rep("cm('#FDF1D6','#DE9A2B')","cm('%s','%s')"%(hx(tint(DTYPE['SNV'],0.12)),hx(shade(DTYPE['SNV'],0.9))))
rep("cm('#EAF6EA','#4F9E5B')","cm('%s','%s')"%(hx(tint(DTYPE['CNV'],0.15)),hx(shade(DTYPE['CNV'],0.9))))
rep("cm('#F1EAF8','#7E5BB5')","cm('%s','%s')"%(hx(tint(DTYPE['Methylation'],0.12)),hx(shade(DTYPE['Methylation'],0.8))))
rep("DEV=('#CFE6C1',INK); HOL=('#FCE9C7',INK); EXT=('#E8DDF5',INK)","DEV=('%s',INK); HOL=('%s',INK); EXT=('%s',INK)"%(hx(tint(COHORT['dev'],0.45)),hx(tint(COHORT['hold'],0.6)),hx(tint(COHORT['cgga'],0.4))))
rep("CC=['#CFE6C1','#FCE9C7']; CK=['#C6DBF2','#86B3E0','#3F7CC0','#E7836D','#BFE3C0','#5FAE6B']; CG=['#FBE5B0','#F5B971','#E08A4F']; CF=['#DCE9F7','#E58C8A']","CC=['%s','%s']; CK=%r; CG=['#DCE4EA','#9FB3C2','#5E7C91']; CF=['#EDF1F3','#B5524A']"%(hx(tint(COHORT['dev'],0.8)),hx(tint(COHORT['hold'],0.9)),CLS))
rep("tc='white' if g=='Astro G4' else INK","tc='white' if g in ('Astro G4','GBM G4','Oligo G3') else INK")
rep("INK='#000000'; ARW='#1A1A1A'","INK='#22303A'; ARW='#22303A'")
MAP={'#3F7CC0':'#3F6F8E','#86B3E0':'#8FAFC4','#C6DBF2':'#CFDBE3','#DCE9F7':'#E2EAEF','#EAF2FB':'#EEF3F6','#F29E38':'#E2A03A','#DE9A2B':'#E2A03A','#C97F12':'#B97F22','#F5B971':'#EDC37F','#FDE7B8':'#F7E3BC','#FDF1D6':'#FBEFD8','#FCE9C7':'#F4E3BF','#FBE5B0':'#F7E3BC','#E08A4F':'#C4641E',
     '#4F9E5B':'#6E8A45','#5FAE6B':'#3E8073','#8CC98F':'#9CC7B4','#BFE3C0':'#CFE3DA','#CFE6C1':'#CBDCDD','#E3F1DA':'#E6ECD9','#EAF6EA':'#EEF3E6','#7E5BB5':'#7C6A9C','#E6DCF4':'#E2DDEB','#EEE8F7':'#ECE8F1','#F1EAF8':'#EFEBF3','#F5F1FA':'#F5F3F8','#E8DDF5':'#E0D2DB',
     '#E7836D':'#A63D33','#E58C8A':'#B5524A','#D9577E':'#A63D33','#FBE3EA':'#F3E1DF','#FCEEF2':'#F8ECEB','#FBE3E0':'#F0DAD7','#8E9BB5':'#9AA7AD','#D5DCEA':'#DADFE2','#3D4F73':'#22303A'}
s=re.sub(r"#[0-9A-Fa-f]{6}",lambda m:MAP.get(m.group(0).upper(),m.group(0)),s)
OUT='work/results/style_v7/'; open(OUT+'fig1_overview.py','w').write(s)
# Methods:
# 1. Panel a: flow of TCGA and CGGA patients to the development, hold-out and external cohorts, with the number of patients per WHO 2021 class.
# 2. Panel b: one column per patient of the development and hold-out cohorts (n = 640), with cohort, class, histological grade and six molecular features from the rule-based label table.
# 3. Panels c to f: schematic of the GlioScope framework as implemented in the training code.
os.environ['CS_WORKDIR']=OUT; cwd=os.getcwd(); runpy.run_path(OUT+'fig1_overview.py'); os.chdir(cwd)
shutil.move(OUT+'Fig1_study_overview_draft.png',OUT+'Fig1_study_overview.png')

# %% ---------------------------------------------------------------
import os, runpy, shutil, sys, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'work/results/style_v7'); from gs_style import *
from matplotlib.patches import Patch, Rectangle
OUT='work/results/style_v7/'
s=open(OUT+'fig1_overview.py').read(); a="MCOL={'Expression':'#3F6F8E','SNV':'#E2A03A','CNV':'#6E8A45','DNA methylation':'#7C6A9C'}"; assert s.count(a)==1
s=s.replace(a,"MCOL={'Expression':'%s','SNV':'%s','CNV':'%s','DNA methylation':'%s'}"%(DTYPE['Expression'],DTYPE['SNV'],DTYPE['CNV'],DTYPE['Methylation'])); open(OUT+'fig1_overview.py','w').write(s)
os.environ['CS_WORKDIR']=OUT; runpy.run_path(OUT+'fig1_overview.py'); shutil.move(OUT+'Fig1_study_overview_draft.png',OUT+'Fig1_study_overview.png')
SIX=["Astro_G2","Astro_G3","Astro_G4","GBM_G4","Oligo_G2","Oligo_G3"]; PC=['p_'+c for c in SIX]; SUB=np.array([0,0,0,1,2,2]); rng=np.random.default_rng(2026)
oof=pd.read_csv('work/cv/oof_predictions_all_models.csv'); hp=pd.read_csv('./external/TCGA_holdout/analysis/holdout_all_models_predictions.csv',index_col=0); yh=hp.true_class.map(SIX.index).values
MOD=[('O','Omics model','omics_model'),('I','Image model','image_model'),('F','Cross-attention fusion','cross_attention_fusion'),('H','Subtype omics + grade image','hierarchical_combination'),('LR','Logistic regression','logistic_regression')]
DEV={m[0]:(oof[oof.model==m[1]].y.values,oof[oof.model==m[1]][PC].values) for m in MOD}; HO={m[0]:(yh,hp[[f'p_{m[2]}_{c}' for c in SIX]].values) for m in MOD}
def four(y,p):
    pr=p.argmax(1); st=SUB[y]; ag,og=st==0,st==2
    return np.array([(pr==y).mean(),(SUB[pr]==st).mean(),(p[ag][:,:3].argmax(1)==y[ag]).mean(),(p[og][:,4:].argmax(1)+4==y[og]).mean()])
def ci(y,p,n=2000):
    b=np.array([four(y[i],p[i]) for i in (rng.integers(0,len(y),len(y)) for _ in range(n))]); return four(y,p),np.percentile(b,2.5,0),np.percentile(b,97.5,0)
R={k:(ci(*DEV[k]),ci(*HO[k])) for k in DEV}; T=pd.read_csv('work/results/image_baselines_five_fold.csv').set_index('model')
y,P=HO['F']; Mx=np.zeros((6,6),int)
for a_,b_ in zip(y,P.argmax(1)): Mx[a_,b_]+=1
Fr=Mx/Mx.sum(1,keepdims=True); TASK=['Six-class diagnosis','Subtype','Astrocytoma grade','Oligodendroglioma grade']
def draw_fig2(out):
    fig=plt.figure(figsize=(7.2,5.0)); X0,W,G,Y0,H=0.062,0.205,0.028,0.615,0.245
    for t in range(4):
        ax=fig.add_axes([X0+t*(W+G),Y0,W,H])
        for k,m in enumerate(MOD):
            c=MODEL[m[0]]
            for j in range(2):
                v,lo,hi=(R[m[0]][j][q][t] for q in range(3)); bars(ax,[k+(j-0.5)*0.4],[v],[lo],[hi],0.36,c if j==0 else tint(c,0.45))
            ax.add_patch(Rectangle((k-0.42,-0.075),0.84,0.04,color=c,clip_on=False,transform=ax.get_xaxis_transform(),lw=0))
        ax.set_xticks(range(5)); ax.set_xticklabels([m[0] for m in MOD],fontsize=6.3); ax.tick_params(axis='x',length=0,pad=8); ax.set_xlim(-0.6,4.6); ax.set_ylim(0,1); ax.set_yticks(np.arange(0,1.01,0.2))
        if t==0: ax.set_ylabel('Accuracy')
        else: ax.set_yticklabels([])
        open_axes(ax); ax.set_title(TASK[t],fontsize=7,loc='left',pad=3); ax.set_xlabel('Model',labelpad=3); ax.text(-0.02 if t else -0.29,1.10,'abcd'[t],transform=ax.transAxes,fontsize=8.5,fontweight='bold',va='bottom')
    fig.legend([Patch(fc=MODEL[m[0]],lw=0) for m in MOD],[f'{m[0]}, {MNAME[m[0]]}' for m in MOD],loc='upper left',bbox_to_anchor=(0.055,1.0),ncol=5,**KW)
    fig.legend([Patch(fc=MODEL['O'],lw=0),Patch(fc=tint(MODEL['O'],0.45),lw=0)],['Dark shade, cross-validation (n = 394)','Light shade, hold-out cohort (n = 244)'],loc='upper left',bbox_to_anchor=(0.055,0.962),ncol=2,**KW)
    S=0.235; axe=fig.add_axes([0.115,0.105,S,S*7.2/5.0]); im=axe.imshow(Fr,cmap=TEAL,vmin=0,vmax=1)
    for i in range(6):
        for j in range(6): axe.text(j,i,str(Mx[i,j]),ha='center',va='center',fontsize=6.3,color='white' if Fr[i,j]>0.6 else INK)
        axe.add_patch(Rectangle((i-0.5,1.02),1,0.05,color=CLS[i],transform=axe.get_xaxis_transform(),clip_on=False,lw=0)); axe.add_patch(Rectangle((-0.07,i-0.5),0.05,1,color=CLS[i],transform=axe.get_yaxis_transform(),clip_on=False,lw=0))
    axe.set_xticks(range(6)); axe.set_yticks(range(6)); axe.set_xticklabels(SHORT,rotation=40,ha='right',rotation_mode='anchor',fontsize=6.3); axe.set_yticklabels(SHORT,fontsize=6.3); axe.tick_params(axis='y',pad=11,length=0); axe.tick_params(axis='x',length=0)
    axe.set_xlabel('Predicted class'); axe.set_ylabel('True class'); axe.set_title('GlioScope-F, hold-out cohort',fontsize=7,loc='left',pad=13); [s_.set_linewidth(0.5) for s_ in axe.spines.values()]
    axe.text(-0.47,1.2,'e',transform=axe.transAxes,fontsize=8.5,fontweight='bold',va='bottom')
    cax=fig.add_axes([0.365,0.105,0.011,0.15]); cb=fig.colorbar(im,cax=cax); cb.set_label('Proportion of true class',fontsize=6.3); cb.ax.tick_params(labelsize=6,length=1.5,width=0.5); cb.outline.set_linewidth(0.5); cb.set_ticks([0,0.5,1])
    axf=fig.add_axes([0.53,0.185,0.455,0.27]); MB=[('Image model','GlioScope-I',MODEL['I']),('TransMIL','TransMIL','#6C8FB3'),('ABMIL','ABMIL','#B9A6CF'),('CLAM','CLAM','#D9A9A0')]
    K=[('Six-class','accuracy','acc_lo','acc_hi'),('Subtype','subtype','sub_lo','sub_hi'),('Astrocytoma\ngrade','astro_grade','ag_lo','ag_hi'),('Oligodendroglioma\ngrade','oligo_grade','og_lo','og_hi')]
    for j,(m,lab,fc) in enumerate(MB): bars(axf,np.arange(4)+(j-1.5)*0.2,[T.loc[m,k[1]] for k in K],[T.loc[m,k[2]] for k in K],[T.loc[m,k[3]] for k in K],0.18,fc,label=lab)
    axf.set_xticks(range(4)); axf.set_xticklabels([k[0] for k in K],fontsize=6.3,linespacing=0.95); axf.set_ylim(0,1); axf.set_yticks(np.arange(0,1.01,0.2)); axf.set_ylabel('Accuracy'); axf.set_xlabel('Task'); axf.set_xlim(-0.55,3.55)
    open_axes(axf); axf.set_title('Image models, cross-validation (n = 394)',fontsize=7,loc='left',pad=3); axf.text(-0.13,1.055,'f',transform=axf.transAxes,fontsize=8.5,fontweight='bold',va='bottom'); axf.legend(loc='upper left',bbox_to_anchor=(0.0,-0.33),ncol=4,**KW)
    fig.savefig(out,dpi=400); plt.close(fig)
# Methods:
# 1. Panels a to d: patient-level accuracy of the four GlioScope models and a logistic regression; cross-validation, pooled out-of-fold predictions of five folds; hold-out cohort, mean probability of the five cross-validation models.
# 2. Grade accuracy is computed among patients of the subtype. Error bars are 95% confidence intervals from 2,000 bootstrap resamples of patients.
# 3. Panel e: confusion matrix of GlioScope-F in the hold-out cohort; numbers are patients, colour is the proportion of the true class.
# 4. Panel f: GlioScope-I, TransMIL, ABMIL and CLAM trained on the same patch features, folds, cascade heads and training stages; pooled out-of-fold predictions.
draw_fig2(OUT+'Fig2_diagnostic_accuracy.png'); print(np.diag(Mx).sum(),Mx.sum(),sorted(os.listdir(OUT)))