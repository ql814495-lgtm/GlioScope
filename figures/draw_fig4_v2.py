# Figure 4 (interpretability), dense layout: A class-resolved attribution dot plot, B share of attribution by data type, C attention array with one slide per class.
import sys; sys.path.insert(0,'work/results/style_v7'); from gs_style import *
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from PIL import Image
OUT=globals().get('OUT','Fig4_interpretability')
A0=pd.read_csv('work/attr/out/omics_attribution_by_feature.csv'); sh=pd.read_csv('work/attr/out/omics_attribution_modality_share.csv')
AM='./external/TCGA_holdout/analysis/attention_maps/'
ROWS=[('Subtype','Astrocytoma'),('Subtype','Glioblastoma'),('Subtype','Oligodendroglioma'),('Astrocytoma grade','Grade 2'),('Astrocytoma grade','Grade 3'),('Astrocytoma grade','Grade 4'),('Oligodendroglioma grade','Grade 2'),('Oligodendroglioma grade','Grade 3')]
RLAB=['Astrocytoma','Glioblastoma','Oligodendroglioma','Grade 2','Grade 3','Grade 4','Grade 2','Grade 3']
STRIP=[tint(CLS[1],0.9),CLS[3],CLS[5],CLS[0],CLS[1],CLS[2],CLS[4],CLS[5]]
YPOS=np.array([0,1,2,3.6,4.6,5.6,7.2,8.2]); NTOP=8
# share of the class's total attribution carried by each feature (%)
B=A0[A0['class']!='All classes'].copy(); B['share']=B.mean_score/B.groupby(['task','class']).mean_score.transform('sum')*100
sel=[]
for t,c in ROWS:
    g=B[(B.task==t)&(B['class']==c)&(B.n_folds>=4)].sort_values('share',ascending=False).head(NTOP)
    sel+=[f for f in g.feature if f not in sel]
S=pd.DataFrame([[B[(B.task==t)&(B['class']==c)&(B.feature==f)].share.sum() for f in sel] for t,c in ROWS],columns=sel)
own=S.values.argmax(0); order=sorted(range(len(sel)),key=lambda j:(own[j],-S.values[own[j],j])); S=S.iloc[:,order]; sel=list(S.columns)
meta=A0.drop_duplicates('feature').set_index('feature'); names=[meta.loc[f,'name'] for f in sel]; mods=[meta.loc[f,'modality'] for f in sel]
SUF={'SNV':'mut','CNV':'CN','Expression':'expr','Methylation':'meth'}
labs=[n+(' ('+SUF[m]+')' if names.count(n)>1 else '') for n,m in zip(names,mods)]
Z=S.values/S.values.max(0)      # scaled per feature across the classes, 0 to 1
print('dot plot: %d features; largest share %.2f%% (%s in %s)'%(len(sel),S.values.max(),labs[int(S.values.max(0).argmax())],RLAB[int(S.values.max(1).argmax())]))
DOT=LinearSegmentedColormap.from_list('dot',['#3F6F8E','#A9C3D1','#F6EFE3','#E3A58C','#A63D33'])
ATT=LinearSegmentedColormap.from_list('att',['#FFF6E5','#F9D08B','#EE8A4A','#A63D33']); EDGE=tint(INK,0.3)
FW,FH=7.2,9.45
fig=plt.figure(figsize=(FW,FH)); X=lambda v:v/FW; Y=lambda v:v/FH
def LET(s,x,y): fig.text(X(x),Y(y),s,fontsize=9,fontweight='bold',ha='left',va='bottom')
# ---- A dot plot
n=len(sel); CW=min(0.172,4.15/len(sel)); aw=CW*n; ax=fig.add_axes([X(1.75),Y(7.55),X(aw),Y(1.55)])
k=52.0      # marker area per percentage point
for i in range(8): ax.scatter(range(n),[YPOS[i]]*n,s=np.maximum(S.values[i],0.02)*k,c=Z[i],cmap=DOT,vmin=0,vmax=1,linewidths=0.25,edgecolors=tint(INK,0.55),zorder=3)
ax.set_xlim(-0.7,n-0.3); ax.set_ylim(8.9,-0.7); ax.set_yticks(YPOS); ax.set_yticklabels(RLAB,fontsize=6.5); ax.set_xticks(range(n)); ax.set_xticklabels(labs,rotation=45,ha='right',rotation_mode='anchor',fontsize=6.3)
for tl,m in zip(ax.get_xticklabels(),mods): tl.set_style('normal' if m=='Methylation' else 'italic')
ax.tick_params(axis='y',length=0,pad=9); open_axes(ax); ax.set_xlabel('Molecular feature');
tr=ax.get_yaxis_transform()
for y,c in zip(YPOS,STRIP): ax.add_patch(Rectangle((-0.075/aw,y-0.36),0.04/aw,0.72,color=c,transform=tr,clip_on=False,lw=0))
for y0,y1,t in ((-0.4,2.4,'Subtype'),(3.2,6.0,'Astrocytoma\ngrade'),(6.8,8.6,'Oligodendro-\nglioma grade')):
    ax.plot([-0.98/aw]*2,[y0,y1],color=INK,lw=0.5,transform=tr,clip_on=False); ax.text(-1.02/aw,(y0+y1)/2,t,ha='right',va='center',fontsize=6.5,transform=tr,linespacing=0.95)
ax.text(-1.63/aw,4.1,'Task and class',rotation=90,ha='center',va='center',fontsize=6.5,transform=tr)
trx=ax.get_xaxis_transform()
for j,m in enumerate(mods): ax.add_patch(Rectangle((j-0.5,1.035),1,0.05,color=DTYPE[m],transform=trx,clip_on=False,lw=0))
ax.text(-0.8,1.06,'Data type',ha='right',va='center',fontsize=6.3,transform=trx)
LET('A',0.08,9.17)
lx=X(1.75+aw+0.2)
cax=fig.add_axes([lx,Y(8.43),X(0.75),Y(0.07)]); cb=fig.colorbar(plt.cm.ScalarMappable(cmap=DOT,norm=plt.Normalize(0,1)),cax=cax,orientation='horizontal',ticks=[0,0.5,1]); cb.ax.tick_params(labelsize=6,length=1.5,width=0.5); cb.outline.set_linewidth(0.4); cax.set_title('Scaled attribution',fontsize=6.5,pad=3,loc='left')
fig.legend([Line2D([],[],marker='o',ls='',ms=np.sqrt(v*k),mfc=tint('#3F6F8E',0.35),mec=tint(INK,0.55),mew=0.25) for v in (0.25,0.5,1.0,1.5)],['0.25','0.5','1.0','1.5'],title='Share of\nattribution (%)',loc='upper left',bbox_to_anchor=(lx,Y(8.17)),title_fontsize=6.5,fontsize=6.3,labelspacing=0.75,handletextpad=0.6,borderpad=0,alignment='left')
fig.legend([Patch(fc=DTYPE[m],lw=0) for m in DTYPE],list(DTYPE),title='Data type',loc='upper left',bbox_to_anchor=(lx,Y(9.3)),title_fontsize=6.5,borderpad=0,alignment='left',labelspacing=0.3,**KW)
# ---- B share by data type
order8=ROWS; xs=np.array([0,1.5,2.5,3.5,5,6,7,8.5,9.5]); blab=['Input\nfeatures','Astro-\ncytoma','Glio-\nblastoma','Oligodendro-\nglioma','Grade 2','Grade 3','Grade 4','Grade 2','Grade 3']
ax=fig.add_axes([X(0.75),Y(5.72),X(5.0),Y(1.02)]); bot=np.zeros(9)
for m in DTYPE:
    v=[sh[sh.modality==m].share_of_features.iloc[0]]+[sh[(sh.task==t)&(sh['class']==c)&(sh.modality==m)].share_of_attribution.iloc[0] for t,c in order8]
    ax.bar(xs,v,0.78,bottom=bot,color=DTYPE[m],linewidth=0); bot+=np.array(v)
trb=ax.get_xaxis_transform()
for x,c in zip(xs[1:],STRIP): ax.add_patch(Rectangle((x-0.39,-0.095),0.78,0.055,color=c,transform=trb,clip_on=False,lw=0))
ax.set_xticks(xs); ax.set_xticklabels(blab,fontsize=6.3,linespacing=0.95); ax.tick_params(axis='x',length=0,pad=8); ax.set_ylim(0,1); ax.set_yticks(np.arange(0,1.01,0.25)); ax.set_ylabel('Share of total attribution'); open_axes(ax); ax.set_xlim(-0.7,10.2)
for x0,x1,t in ((1.1,3.9,'Subtype'),(4.6,7.4,'Astrocytoma grade'),(8.1,9.9,'Oligodendroglioma grade')):
    ax.plot([x0,x1],[-0.47,-0.47],color=INK,lw=0.5,transform=trb,clip_on=False); ax.text((x0+x1)/2,-0.52,t,ha='center',va='top',fontsize=6.5,transform=trb)
ax.set_xlabel('Task and class',labelpad=27); LET('B',0.08,6.82)
fig.legend([Patch(fc=DTYPE[m],lw=0) for m in DTYPE],list(DTYPE),title='Data type',loc='upper left',bbox_to_anchor=(X(5.95),Y(6.72)),title_fontsize=6.5,borderpad=0,alignment='left',labelspacing=0.3,**KW)
# ---- C attention array
SL=[('Astro_G2_TCGA-HT-7610-01Z-00-DX1','Astrocytoma\ngrade 2',0),('Astro_G3_TCGA-HT-7686-01Z-00-DX1','Astrocytoma\ngrade 3',1),('Astro_G4_TCGA-14-1821-01Z-00-DX2','Astrocytoma\ngrade 4',2),('GBM_G4_TCGA-06-0190-01Z-00-DX1','Glioblastoma',3),('Oligo_G2_TCGA-R8-A6MK-01Z-00-DX3','Oligodendro-\nglioma grade 2',4),('Oligo_G3_TCGA-S9-A7IY-01Z-00-DX1','Oligodendro-\nglioma grade 3',5)]
SL=globals().get('SL_OVERRIDE',SL)
RH,GAP,TOP=0.665,0.045,4.55; XH,XA,WT=0.98,2.50,1.44; XP1,XP2,PW=4.22,5.74,0.665
def frame(a): a.set_xticks([]); a.set_yticks([]); [(s.set_edgecolor(EDGE),s.set_linewidth(0.4)) for s in a.spines.values()]
for r,(folder,name,ci) in enumerate(SL):
    y0=TOP-(r+1)*RH-r*GAP
    z=np.load(AM+folder+'/attention.npz'); th=Image.open(AM+folder+'/thumbnail.jpg').convert('RGB'); _a=np.asarray(th).copy(); _bg=(_a.min(2)>205)&((_a.max(2).astype(int)-_a.min(2))<18); _a[_bg]=255; th=Image.fromarray(_a); Wd,Ht=int(z['slide_width']),int(z['slide_height']); co=z['coords']; at=z['attention']
    rank=np.argsort(np.argsort(at))/max(1,len(at)-1)*100; sx,sy=th.size[0]/Wd,th.size[1]/Ht; M=np.full((th.size[1],th.size[0]),np.nan)
    for (px,py),q in zip(co,rank): M[int(py*sy):int((py+256)*sy)+1,int(px*sx):int((px+256)*sx)+1]=q
    a1=fig.add_axes([X(XH),Y(y0),X(WT),Y(RH)]); a1.imshow(th); a1.axis('off')
    a2=fig.add_axes([X(XA),Y(y0),X(WT),Y(RH)]); im=a2.imshow(M,cmap=ATT,vmin=0,vmax=100,interpolation='nearest'); a2.axis('off')
    fig.patches.append(Rectangle((X(0.10),Y(y0+0.04)),X(0.05),Y(RH-0.08),transform=fig.transFigure,color=CLS[ci],lw=0)); fig.text(X(0.20),Y(y0+RH/2),name,fontsize=6.5,ha='left',va='center',linespacing=1.1)
    for x0,f in ((XP1,'top_patches.jpg'),(XP2,'low_patches.jpg')):
        t=Image.open(AM+folder+'/'+f)
        for j in range(2):
            a=fig.add_axes([X(x0+j*(PW+0.03)),Y(y0),X(PW),Y(RH)]); a.imshow(t.crop((j*232,0,j*232+224,224))); frame(a)
for x,t in ((XH,'H&E section'),(XA,'Attention of GlioScope-I'),(XP1,'Highest attention'),(XP2,'Lowest attention')): fig.text(X(x),Y(TOP+0.05),t,fontsize=7,ha='left',va='bottom')
fig.text(X(0.20),Y(TOP+0.05),'Diagnosis',fontsize=7,ha='left',va='bottom')
yb=TOP-6*RH-5*GAP
cax=fig.add_axes([X(XA+0.72),Y(yb-0.13),X(0.72),Y(0.055)]); cb=fig.colorbar(plt.cm.ScalarMappable(cmap=ATT,norm=plt.Normalize(0,100)),cax=cax,orientation='horizontal',ticks=[0,50,100]); cb.ax.tick_params(labelsize=5.8,length=1.5,width=0.5,pad=1.5); cb.outline.set_linewidth(0.4)
fig.text(X(XA+0.66),Y(yb-0.105),'Attention percentile',fontsize=6.3,ha='right',va='center')
LET('C',0.08,TOP+0.2)
fig.savefig(OUT+'.png',dpi=400); fig.savefig(OUT+'.pdf'); plt.close(fig)
# Methods: Fig4_interpretability.png, Fig4_interpretability.pdf
# 1. Panel A: Gradient x Input attribution of GlioScope-O in the correctly predicted test patients of the five cross-validation rounds; for each task and class, the share of the total absolute attribution carried by each feature; the five highest features of each class that were selected in at least four rounds are shown (astrocytoma grade 4 contributes no column because its features were selected in at most three rounds).
# 2. Panel A: dot area is the share of attribution; colour is that share divided by the feature's highest share across the eight classes.
# 3. Panel B: share of the total attribution by data type for each task and class, beside the share of input features of each data type.
# 4. Panel C: one hold-out slide per diagnosis; attention of GlioScope-I over all tissue patches shown as a percentile rank; the two patches with the highest and the two with the lowest attention.
