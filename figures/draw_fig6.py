import sys, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'work/results/style_v7'); from gs_style import *
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
T=pd.read_csv('work/results/embedding/holdout_three_models_umap.csv'); K=pd.read_csv('work/results/embedding/holdout_latent_nearest_neighbour_accuracy.csv'); S=pd.read_csv('work/results/perturbation/omics_in_silico_perturbation_summary.csv')
OUT='work/results/new_figs/'; FR=tint(INK,0.35); GR=['#E6DFF0','#B7A3D4','#7A5BA8']; DC='#6E8A45'; MK={'GlioScope-O':'O','GlioScope-I':'I','GlioScope-F':'F'}
print('majority class share: six-class %.2f, subtype %.2f'%(T.y6.value_counts(normalize=True).max(),pd.Series(np.array([0,0,0,1,2,2])[T.y6]).value_counts(normalize=True).max()))
def draw(out):
    FW,FH=7.2,8.6; fig=plt.figure(figsize=(FW,FH)); XS=[0.045,0.265,0.485]; W=0.19; Hh=W*FW/FH; YS=[0.795,0.585]; KS=dict(s=6,linewidths=0)
    for j,(nm,k) in enumerate(MK.items()):
        for r in range(2):
            a=fig.add_axes([XS[j],YS[r],W,Hh]); u1,u2=T[nm+' u1'],T[nm+' u2']
            if r==0:
                for c in range(6): q=T.y6==c; a.scatter(u1[q],u2[q],color=CLS[c],**KS)
            else:
                for g in range(3): q=T.grade==g; a.scatter(u1[q],u2[q],color=GR[g],**KS)
            a.set_xticks([]); a.set_yticks([]); [(s.set_edgecolor(FR),s.set_linewidth(0.4)) for s in a.spines.values()]; a.set_xlabel('UMAP 1'); a.set_ylabel('UMAP 2'); a.set_title(nm+(', by class' if r==0 else ', by grade'),fontsize=7,loc='left',pad=3)
            a.set_xlim(u1.min()-1,u1.max()+1); a.set_ylim(u2.min()-1,u2.max()+1); letter(fig,a,'abc'[j] if r==0 else 'efg'[j],0.03,0.008)
    # d : class of the nearest neighbours, one group of bars per model
    a=fig.add_axes([0.775,YS[0]+0.012,0.21,Hh-0.012])
    for j,(nm,k) in enumerate(MK.items()):
        g=K[K.model==nm].set_index('task'); bars(a,[j-0.2],[g.accuracy['Six-class']],[g.lo['Six-class']],[g.hi['Six-class']],0.38,DC); bars(a,[j+0.2],[g.accuracy['Subtype']],[g.lo['Subtype']],[g.hi['Subtype']],0.38,tint(DC,0.45))
    a.set_xticks(range(3)); a.set_xticklabels(list(MK),fontsize=6.0); a.set_xlim(-0.6,2.6); a.set_ylim(0,1); a.set_yticks(np.arange(0,1.01,0.2)); a.set_ylabel('Patients whose 15 nearest\nneighbours share their class (share)'); a.set_xlabel('Representation'); open_axes(a); a.set_title('Agreement with neighbours',fontsize=7,loc='left',pad=3); letter(fig,a,'d',0.075,0.008)
    # keys of the UMAP panels, in the free space right of the second row
    kx=0.745; fig.legend([Line2D([],[],marker='o',ls='',ms=3.2,color=CLS[c]) for c in range(6)],[f'{SHORT[c]} (n = {int((T.y6==c).sum())})' for c in range(6)],loc='upper left',bbox_to_anchor=(kx,YS[1]+Hh+0.005),ncol=2,fontsize=6.0,handletextpad=0.1,columnspacing=0.6,labelspacing=0.3,title='WHO 2021 class (A–C)',title_fontsize=6.3,alignment='left')
    fig.legend([Line2D([],[],marker='o',ls='',ms=3.2,color=GR[g]) for g in range(3)],[f'Grade {g+2} (n = {int((T.grade==g).sum())})' for g in range(3)],loc='upper left',bbox_to_anchor=(kx,YS[1]+Hh-0.062),ncol=1,fontsize=6.0,handletextpad=0.1,labelspacing=0.3,title='Histological grade (E–G)',title_fontsize=6.3,alignment='left')
    fig.legend([Patch(fc=DC,lw=0),Patch(fc=tint(DC,0.45),lw=0)],['Six classes','Subtype'],loc='upper left',bbox_to_anchor=(kx,YS[1]+Hh-0.125),labelspacing=0.3,title='Agreement with neighbours (D)',title_fontsize=6.3,alignment='left',**KW)
    # h : change in predicted probability
    order=list(dict.fromkeys(S.perturbation)); cols=[('dA','Astro'),('dO','Oligo'),('dG','GBM'),('dG4','Grade 4\n(astro)')]; DV=LinearSegmentedColormap.from_list('d',['#3F6F8E','#FFFFFF','#A63D33']); x0=0.295; Y3,H3=0.065,0.385
    for b,ctx in enumerate(('All data types','Mutation and copy number only')):
        a=fig.add_axes([x0+b*0.175,Y3,0.16,H3]); g=S[S.setting==ctx].set_index('perturbation').reindex(order); M=g[[c for c,_ in cols]].values; im=a.imshow(M,cmap=DV,vmin=-0.8,vmax=0.8,aspect='auto')
        for i in range(M.shape[0]):
            for j in range(4): a.text(j,i,f'{M[i,j]:+.2f}'.replace('-','−'),ha='center',va='center',fontsize=5.6,color='white' if abs(M[i,j])>0.5 else INK)
        a.axhline(9.5,color=INK,lw=0.5); a.set_xticks(range(4)); a.set_xticklabels([c for _,c in cols],fontsize=5.8,linespacing=0.95); a.tick_params(length=0); a.set_title(ctx,fontsize=6.6,loc='left',pad=3); a.set_xlabel('Predicted probability'); [s.set_linewidth(0.4) for s in a.spines.values()]
        if b==0: a.set_yticks(range(len(order))); a.set_yticklabels([f'{o}  (n = {int(g.patients[o])})' for o in order],fontsize=6.0); a.set_ylabel('Change made to the input of GlioScope-O'); letter(fig,a,'h',0.285,0.012)
        else: a.set_yticks([])
    cax=fig.add_axes([0.640,Y3,0.009,0.11]); cb=fig.colorbar(im,cax=cax,ticks=[-0.8,0,0.8]); cb.ax.set_yticklabels(['−0.8','0','0.8']); cb.ax.tick_params(labelsize=6,length=1.5,width=0.4); cb.outline.set_linewidth(0.4); cb.set_label('Mean change',fontsize=6,labelpad=1)
    a=fig.add_axes([0.775,Y3+0.17,0.21,H3-0.17]); comb=order[10:]; SH=['Astro\nto oligo','Oligo\nto astro','IDH-mutant\nto GBM','GBM\nto astro']; CX={'All data types':MODEL['O'],'Mutation and copy number only':DTYPE['SNV']}
    for b,ctx in enumerate(CX):
        g=S[S.setting==ctx].set_index('perturbation').reindex(comb); x=np.arange(4)+(b-0.5)*0.42; bars(a,x-0.1,g.subtype_changed,g.sw_lo,g.sw_hi,0.19,CX[ctx]); bars(a,x+0.1,g.control_subtype_changed,g.csw_lo,g.csw_hi,0.19,tint(CX[ctx],0.4))
    a.set_xticks(range(4)); a.set_xticklabels(SH,fontsize=5.8,linespacing=0.95); a.set_ylim(0,1); a.set_yticks(np.arange(0,1.01,0.2)); a.set_ylabel('Patients with a changed\npredicted subtype (share)'); a.set_xlabel('Profile swap'); open_axes(a); a.set_title('Predicted subtype after a swap',fontsize=7,loc='left',pad=3); letter(fig,a,'i',0.075,0.012)
    a.legend([Patch(fc=CX[c],lw=0) for c in CX]+[Patch(fc=tint(MODEL['O'],0.4),lw=0)],['All data types','Mutation and copy number only','Light shade, same change in\nrandom features'],loc='upper left',bbox_to_anchor=(-0.05,-0.36),labelspacing=0.3,**KW)
    fig.savefig(out,dpi=400); fig.savefig(out[:-4]+'.pdf'); plt.close(fig)
# Methods:
# 1. Panels a to g: hold-out patients with slides (n = 244); representations from the models of the first cross-validation round, which did not see these patients: 128-dimensional omics latent (GlioScope-O), attention-pooled patch representation (GlioScope-I, mean over the slides of a patient) and the fused vector entering the classification heads (GlioScope-F). Each standardized and projected with UMAP (20 neighbours, minimum distance 0.3).
# 2. Panel d: share of patients whose class, or subtype, equals the majority class of their 15 nearest neighbours in the standardized representation (leave-one-out); 95% bootstrap confidence intervals.
# 3. Panel h: out-of-fold development patients; the listed input features of GlioScope-O set to the stated value in the patients who did not carry it; mean change of the predicted probabilities with all data types supplied or with expression and methylation masked. Rows below the line are combined swaps.
# 4. Panel i: share of patients whose predicted subtype changes after the four combined swaps, and after the same change applied to equally many randomly chosen features of the same data type (20 draws); 95% bootstrap confidence intervals.
draw(OUT+'Fig6_latent_spaces_and_perturbation.png'); print(FONT)

import inspect
src=inspect.getsource(draw); a="a.set_xticklabels(list(MK),fontsize=6.0)"; assert src.count(a)==1; exec(src.replace(a,"a.set_xticklabels([m.replace('-','\\n-') for m in MK],fontsize=6.0,linespacing=0.95)"))
# Methods:
# 1. Panels a to g: hold-out patients with slides (n = 244); representations from the models of the first cross-validation round, which did not see these patients: 128-dimensional omics latent (GlioScope-O), attention-pooled patch representation (GlioScope-I, mean over the slides of a patient) and the fused vector entering the classification heads (GlioScope-F). Each standardized and projected with UMAP (20 neighbours, minimum distance 0.3).
# 2. Panel d: share of patients whose class, or subtype, equals the majority class of their 15 nearest neighbours in the standardized representation (leave-one-out); 95% bootstrap confidence intervals.
# 3. Panel h: out-of-fold development patients; the listed input features of GlioScope-O set to the stated value in the patients who did not carry it; mean change of the predicted probabilities with all data types supplied or with expression and methylation masked. Rows below the line are combined swaps.
# 4. Panel i: share of patients whose predicted subtype changes after the four combined swaps, and after the same change applied to equally many randomly chosen features of the same data type (20 draws); 95% bootstrap confidence intervals.
draw(OUT+'Fig6_latent_spaces_and_perturbation.png')
import shutil; os.makedirs('work/outputs/new6',exist_ok=True); shutil.copy(OUT+'Fig6_latent_spaces_and_perturbation.png','work/outputs/new6/')