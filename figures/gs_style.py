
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
