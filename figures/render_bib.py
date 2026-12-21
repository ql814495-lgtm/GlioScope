# Figures for the Briefings in Bioinformatics version: lower-case panel letters; Fig. 1 of the general version split
# into Fig. 1 (cohorts and reference standard) and Fig. 2 (framework); interpretability figure with four slides.
import os, re, sys, glob, runpy, shutil, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.figure import Figure
from matplotlib.axes import Axes
HERE='work/results/style_v7/'; OUT='work/results/bib/'; os.makedirs(OUT,exist_ok=True)
os.environ['GS_FONTS']='fonts'
for f in glob.glob(os.environ['GS_FONTS']+'/*.ttf'): fm.fontManager.addfont(f)
def lower(fn):
    def g(self,x,y,s,*a,**k):
        if isinstance(s,str) and len(s)==1 and s in 'ABCDEFGHI' and 'bold' in (k.get('fontweight'),k.get('weight')): s=s.lower()
        return fn(self,x,y,s,*a,**k)
    return g
Figure.text=lower(Figure.text); Axes.text=lower(Axes.text)
WHICH=os.environ.get('BIB_FIGS','1,3,4,5,6,7,9').split(',')
if '1' in WHICH:      # Fig. 1 and Fig. 2
    s=open(HERE+'fig1_overview.py').read()
    for a,b in (("'A   Assemble","'a   Assemble"),("'B   Assign","'b   Assign"),("'C   Tile","'a   Tile"),("'D   Compress","'b   Compress"),("'E   Fuse","'c   Fuse"),("'F   Classify","'d   Classify")): assert s.count(a)==1,a; s=s.replace(a,b)
    fr="ax.add_patch(FancyBboxPatch((0.3,0.3),143.4,HT-0.6,boxstyle='round,pad=0,rounding_size=2.0',fc='none',ec=FRAME,lw=0.9,zorder=0.5))"; assert s.count(fr)==1; s=s.replace(fr,"pass")
    sv="out3=os.path.join(W,'Fig1_study_overview_draft.png'); fig.savefig(out3,dpi=400); fig.savefig(out3[:-4]+'.pdf'); plt.close(fig)"; assert s.count(sv)==1
    s=s.replace(sv,"for nm,y0,y1 in (('Fig1',99.0,HT),('Fig2',0.0,98.4)):\n    ax.set_ylim(y0,y1); fig.set_size_inches(7.2,7.2*(y1-y0)/144); fig.savefig(BIB_OUT+nm+'.png',dpi=400); fig.savefig(BIB_OUT+nm+'.pdf')\nplt.close(fig)")
    exec(compile(s,'fig1_bib','exec'),{'BIB_OUT':OUT,'__name__':'__main__'})
if '3' in WHICH: os.environ['FIG2_OUT']=OUT+'Fig3.png'; runpy.run_path(HERE+'draw_fig2_v2.py')
if '4' in WHICH: runpy.run_path(HERE+'draw_fig3_v2.py',init_globals={'OUT':OUT+'Fig4'})
if '5' in WHICH:
    s=open(HERE+'draw_fig4_v2.py').read()
    for a,b in (("yb=TOP-6*RH-5*GAP","yb=TOP-len(SL)*RH-(len(SL)-1)*GAP"),("fig.savefig(OUT+'.png',dpi=400); fig.savefig(OUT+'.pdf')","from matplotlib.transforms import Bbox; BB=Bbox([[0,1.43],[FW,FH]]); fig.savefig(OUT+'.png',dpi=400,bbox_inches=BB); fig.savefig(OUT+'.pdf',bbox_inches=BB)")): assert s.count(a)==1,a; s=s.replace(a,b)
    SL4=[('Astro_G2_TCGA-HT-7610-01Z-00-DX1','Astrocytoma\ngrade 2',0),('Astro_G4_TCGA-14-1821-01Z-00-DX2','Astrocytoma\ngrade 4',2),('GBM_G4_TCGA-06-0190-01Z-00-DX1','Glioblastoma',3),('Oligo_G3_TCGA-S9-A7IY-01Z-00-DX1','Oligodendro-\nglioma grade 3',5)]
    exec(compile(s,'fig4_bib','exec'),{'OUT':OUT+'Fig5','SL_OVERRIDE':SL4,'__name__':'__main__','__file__':HERE+'draw_fig4_v2.py'})
if '6' in WHICH:
    s=open(HERE+'draw_fig6.py').read(); a="OUT='work/results/new_figs/'"; assert s.count(a)==1; s=s.replace(a,"OUT='%s'"%OUT)
    for a_,b_ in (("(A–C)","(a–c)"),("(E–G)","(e–g)"),("(D)","(d)")): assert s.count(a_)==1,a_; s=s.replace(a_,b_)
    s='\n'.join(l for l in s.split('\n') if not l.startswith('import shutil'))
    os.makedirs(OUT+'tmp',exist_ok=True); open(OUT+'tmp/draw_fig6_bib.py','w').write(s); runpy.run_path(OUT+'tmp/draw_fig6_bib.py')
    for e in ('.png','.pdf'): shutil.move(OUT+'Fig6_latent_spaces_and_perturbation'+e,OUT+'Fig6'+e)
if '7' in WHICH:
    os.environ['SPLIT_OUT']=OUT+'tmp'; os.makedirs(OUT+'tmp',exist_ok=True); runpy.run_path(HERE+'draw_fig6_split.py')
    for e in ('.png','.pdf'): shutil.move(OUT+'tmp/Fig6_prognosis'+e,OUT+'Fig7'+e); shutil.move(OUT+'tmp/Fig7_risk_group_biology'+e,OUT+'Fig8'+e)
if '9' in WHICH: os.environ['FIG8_OUT']=OUT+'Fig9.png'; runpy.run_path(HERE+'draw_fig8_v2.py')
os.environ['CS_WORKDIR']='work'
print(sorted(os.listdir(OUT)))
