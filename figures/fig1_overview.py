import os, io, zipfile, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon, Circle
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageFilter
W=os.environ.get('CS_WORKDIR','.')
src=np.asarray(Image.open(io.BytesIO(zipfile.ZipFile('data/9478059e-___-__-__.docx').read('word/media/image15.png'))).convert('RGB'))
def up(a,f=4):
    im=Image.fromarray(a); im=im.resize((im.width*f,im.height*f),Image.LANCZOS).filter(ImageFilter.UnsharpMask(radius=2,percent=70,threshold=2)); return np.asarray(im)
thumb=src[722:879,150:362]; thumbU=up(thumb)
tilesU=[up(t) for t in (src[725:798,993:1067],src[725:798,1071:1146],src[53:147,962:1055],src[927:998,996:1068])]
names={f.name for f in fm.fontManager.ttflist}
FONT='Arial' if 'Arial' in names else ('Liberation Sans' if 'Liberation Sans' in names else 'DejaVu Sans'); print('font:',FONT)
plt.rcParams.update({'font.family':FONT,'font.size':7,'pdf.fonttype':42})
INK='#22303A'; ARW='#22303A'; FRAME='#9AA7AD'; CARD=('#FAFBFD','#DADFE2')
ROSE=('#F3E1DF','#A63D33'); AMB=('#FBEFD8','#E2A03A'); VIO=('#ECE8F1','#7C6A9C')
CL=dict(zip(['Astro G2','Astro G3','Astro G4','GBM G4','Oligo G2','Oligo G3'],['#F2CF9A', '#E59A45', '#C4641E', '#8C2A2A', '#9CC7B4', '#3E8073']))
SUB={'Astro':'#ECB373','GBM':'#C08A8A','Oligo':'#8BB3AB'}
cm=lambda lo,hi: LinearSegmentedColormap.from_list('c',[lo,hi])
MODS=[('Expression','1,000 genes',cm('#EFF3F8','#6885A8')),('SNV','50 genes',cm('#F7EDF0','#AD6177')),('CNV','100 genes',cm('#FBF4E6','#CFA44C')),('DNA methylation','200 loci',cm('#F0F6F4','#669383'))]
rng=np.random.default_rng(7)
HT=196; fig=plt.figure(figsize=(7.2,7.2*HT/144)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,144); ax.set_ylim(0,HT); ax.set_aspect('equal'); ax.axis('off')
def note(x,y,t,ha='center',fs=6.3,**k): ax.text(x,y,t,ha=ha,va='center',fontsize=fs,color=k.pop('color',INK),linespacing=1.25,**k)
def card(x0,y0,x1,y1,text):
    ax.add_patch(FancyBboxPatch((x0,y0),x1-x0,y1-y0,boxstyle='round,pad=0,rounding_size=1.6',fc=CARD[0],ec=CARD[1],lw=0.7,zorder=0))
    note(x0+2.4,y1-3.6,text,ha='left',fs=8.4,fontweight='bold')
def sbox(x0,y0,w,h,c,text=None,sub=None,fs=7,r=1.0,lw=0.9,tc=INK):
    ax.add_patch(FancyBboxPatch((x0+0.35,y0-0.4),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=INK,ec='none',alpha=0.13,zorder=1.5))
    ax.add_patch(FancyBboxPatch((x0,y0),w,h,boxstyle=f'round,pad=0,rounding_size={r}',fc=c[0],ec=c[1],lw=lw,zorder=2))
    if text and sub is None: ax.text(x0+w/2,y0+h/2,text,ha='center',va='center',fontsize=fs,fontweight='bold',color=tc,zorder=3)
    if text and sub is not None:
        ax.text(x0+w/2,y0+h/2+1.35,text,ha='center',va='center',fontsize=fs,fontweight='bold',color=tc,zorder=3)
        ax.text(x0+w/2,y0+h/2-1.55,sub,ha='center',va='center',fontsize=6.0,color=tc,zorder=3)
def head(q,u,L=2.0,hw=0.95,z=4.2):
    # solid filled triangular arrowhead with its tip at q, pointing along unit vector u
    q=np.asarray(q,float); u=np.asarray(u,float); n=np.array([-u[1],u[0]]); b=q-L*u
    ax.add_patch(Polygon([q,b+hw*n,b-hw*n],closed=True,fc=ARW,ec=ARW,lw=0.3,joinstyle='miter',zorder=z))
def flow(p,q,lw=1.2):
    # main data flow: dotted shaft that stops at the base of a solid arrowhead
    p=np.asarray(p,float); q=np.asarray(q,float); u=(q-p)/np.linalg.norm(q-p); e=q-2.0*u
    ax.plot([p[0],e[0]],[p[1],e[1]],color=ARW,lw=lw,ls=(0,(1.0,1.6)),dash_capstyle='round',zorder=4)
    head(q,u)
def elbow(pts,lw=0.9,arrow=True,halo=False):
    pts=[np.asarray(p,float) for p in pts]; q=pts[-1]; u=(q-pts[-2])/np.linalg.norm(q-pts[-2])
    end=q-1.4*u if arrow else q
    xs=[p[0] for p in pts[:-1]]+[end[0]]; ys=[p[1] for p in pts[:-1]]+[end[1]]
    if halo: ax.plot(xs,ys,color=CARD[0],lw=lw+2.2,solid_joinstyle='round',zorder=3.4)
    ax.plot(xs,ys,color=ARW,lw=lw,solid_joinstyle='round',solid_capstyle='butt',zorder=3.6)
    if arrow: head(q,u,L=1.5,hw=0.7,z=3.7)
def line(xs,ys): ax.plot(xs,ys,color=ARW,lw=0.9,zorder=3.6,solid_capstyle='round')
def dot(p): ax.add_patch(Circle(p,0.55,fc=ARW,ec='none',zorder=5))
def cells(x0,y0,w,h,nr,nc,cmap,lw=0.35):
    v=rng.random((nr,nc)); cw,ch=w/nc,h/nr
    for i in range(nr):
        for j in range(nc): ax.add_patch(Rectangle((x0+j*cw,y0+i*ch),cw,ch,fc=cmap(v[i,j]),ec='white',lw=lw,zorder=3))
def sheets(x0,y0,w,h,nr,nc,cmap,n=3,off=1.1):
    for k in range(n-1,-1,-1):
        xx,yy=x0+k*off,y0+k*off
        ax.add_patch(Rectangle((xx-0.22,yy-0.22),w+0.44,h+0.44,fc=CARD[0],ec='none',zorder=2.5)); cells(xx,yy,w,h,nr,nc,cmap,lw=0.3)
def picture(a,x,y,w,h,ec=INK,lw=0.5):
    ax.add_patch(Rectangle((x+0.35,y-0.4),w,h,fc=INK,ec='none',alpha=0.15,zorder=0.9))
    ax.imshow(a,extent=(x,x+w,y,y+h),zorder=1,interpolation='lanczos'); ax.add_patch(Rectangle((x,y),w,h,fc='none',ec=ec,lw=lw,zorder=3))
def tokens(x0,y,n,c,w=2.6,h=4.2,gap=0.9,dots_after=None):
    x=x0
    for i in range(n):
        if dots_after is not None and i==dots_after: note(x+1.3,y+h/2,'···',fs=8); x+=3.4
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=0.7',fc=c[1],ec=INK,lw=0.5,zorder=3)); x+=w+gap
    return x-gap
ax.add_patch(FancyBboxPatch((0.3,0.3),143.4,HT-0.6,boxstyle='round,pad=0,rounding_size=2.0',fc='none',ec=FRAME,lw=0.9,zorder=0.5))
card(1,48.2,75.5,91,'C   Tile whole-slide images and encode patches'); card(77.5,48.2,143,91,'D   Compress multi-omics profiles')
card(1,1,86.5,46.2,'E   Fuse the two streams by bidirectional cross-attention'); card(88.5,1,143,46.2,'F   Classify subtype, then grade')
for p_,q_ in (((20,49.6),(20,45.0)),((82,49.6),(82,45.0))): ax.add_patch(FancyArrowPatch(p_,q_,arrowstyle='simple,head_length=5,head_width=7,tail_width=3',fc=FRAME,ec='none',zorder=7,shrinkA=0,shrinkB=0))
# ---- tiling and encoding
YA=69.0; c1,c2=54.4,51.6
tx,tw=3.4,21.5; th=tw*thumb.shape[0]/thumb.shape[1]; ty=YA-th/2
picture(thumbU,tx,ty,tw,th,ec=ROSE[1],lw=1.4)
for a in np.arange(tx+2.5,tx+tw-1e-6,2.5): ax.plot([a,a],[ty,ty+th],color='white',lw=0.3,alpha=0.75,zorder=2)
for b in np.arange(ty+2.5,ty+th-1e-6,2.5): ax.plot([tx,tx+tw],[b,b],color='white',lw=0.3,alpha=0.75,zorder=2)
hx,hy=tx+15.0,ty+5.0; ax.add_patch(Rectangle((hx,hy),2.5,2.5,fc='none',ec='#E2A03A',lw=1.1,zorder=4))
ps,pg=6.4,0.8; px=28.4; py=YA-(2*ps+pg)/2
ax.plot([hx+2.5,px],[hy+2.5,py+2*ps+pg],color='#E2A03A',lw=0.6,zorder=3.5); ax.plot([hx+2.5,px],[hy,py],color='#E2A03A',lw=0.6,zorder=3.5)
for k,t in enumerate(tilesU): picture(t,px+(k%2)*(ps+pg),py+(1-k//2)*(ps+pg),ps,ps)
pr=px+2*ps+pg
flow((pr+0.9,YA),(pr+4.8,YA)); sbox(pr+5.3,YA-5.5,12.2,11,ROSE,'CONCH','frozen encoder',fs=7.4)
flow((pr+18.3,YA),(pr+21.4,YA)); sheets(pr+21.9,YA-4.9,7.4,7.4,6,8,cm('#F8ECEB',ROSE[1]))
for xc,l1,l2 in [(tx+tw/2,'H&E whole-slide image','tissue mask and tile grid'),(px+ps+pg/2,'Patches','256 × 256 px'),(pr+11.4,'Image encoder','512-d output'),(pr+26.7,'Patch features','N × 512')]:
    note(xc,c1,l1,fs=6.6,fontweight='bold'); note(xc,c2,l2,fs=6.0)
# ---- omics compression
MCOL={'Expression':'#7A9CC6','SNV':'#C06C84','CNV':'#E6B655','DNA methylation':'#7FB8A4'}
def masked(x,y,w,h):   # hatched cell marking a missing value that the VAE masks out
    ax.add_patch(Rectangle((x,y),w,h,fc='white',ec='#9AA7AD',lw=0.4,hatch='//////',zorder=3.3))
gx,gw,gh=81.0,9.4,4.2; rows=[78.0,71.1,64.2,57.3]
for (nm,sub,cmap_),y0 in zip(MODS,rows): sheets(gx,y0,8.6,3.6,3,7,cmap_,n=2,off=0.8)
for (nm,sub,_),y0 in zip(MODS,rows):
    note(gx+gw+1.6,y0+3.1,nm,ha='left',fs=6.6,fontweight='bold'); note(gx+gw+1.6,y0+0.9,sub,ha='left',fs=6.0)
YB=69.2; H2=12.6
ax.plot([108.4,109.7,109.7,108.4],[82.4,82.4,56.6,56.6],color=ARW,lw=0.9,zorder=3,solid_joinstyle='round')
# concatenated input vector, segment heights proportional to feature counts
ix,iw=111.6,2.6; tot=1350; ytop=YB+9.2
ax.add_patch(Rectangle((ix+0.35,YB-9.2-0.4),iw,18.4,fc=INK,ec='none',alpha=0.13,zorder=1.5))
for nm_,n_ in [('Expression',1000),('SNV',50),('CNV',100),('DNA methylation',200)]:
    hh=18.4/4; ax.add_patch(Rectangle((ix,ytop-hh),iw,hh,fc=MCOL[nm_],ec='white',lw=0.5,zorder=3)); ytop-=hh
note(ix+iw/2,YB+11.4,'Input',fs=6.6,fontweight='bold'); note(ix+iw/2+0.6,YB-11.6,'1,350-d',fs=6.0)
e0,e1,l0,l1,d0,d1=119.6,128.4,129.3,131.7,132.6,141.2
flow((ix+iw+0.8,YB),(e0-0.5,YB))
ax.add_patch(Polygon([(e0+0.35,YB-9.6),(e0+0.35,YB+8.8),(e1+0.35,YB+4.4),(e1+0.35,YB-5.2)],closed=True,fc=INK,ec='none',alpha=0.13,zorder=1.5))
ax.add_patch(Polygon([(e0,YB-9.2),(e0,YB+9.2),(e1,YB+4.8),(e1,YB-4.8)],closed=True,fc=AMB[0],ec=AMB[1],lw=0.9,zorder=2,joinstyle='round'))
ax.add_patch(Polygon([(d0,YB-4.8),(d0,YB+4.8),(d1,YB+9.2),(d1,YB-9.2)],closed=True,fc='white',ec=AMB[1],lw=0.9,ls=(0,(2.5,1.8)),zorder=2,joinstyle='round'))
cells(l0,YB-4.8,l1-l0,9.6,8,1,cm('#F7E3BC','#B97F22'),lw=0.5)
note((e0+e1)/2,YB+1.3,'Encoder',fs=6.6,fontweight='bold'); note((e0+e1)/2,YB-1.5,'512, 256',fs=6.0)
note((d0+d1)/2,YB+1.3,'Decoder',fs=6.6); note((d0+d1)/2,YB-1.5,'training',fs=6.0)
note((e0+d1)/2,YB+12.4,'Masked VAE',fs=7,fontweight='bold')
lc=(l0+l1)/2; elbow([(lc,YB-5.2),(lc,c1+1.7)],lw=0.7)
note(lc,c1,'128-d latent',fs=6.6,fontweight='bold'); note(lc,c2,'used as the omics embedding',fs=6.0)
# ---- fusion
YI,YO,BH=29.0,11.0,8.2
xe=tokens(4.2,YI,6,ROSE,dots_after=4); xm=(4.2+xe)/2
note(xm,YI+7.0,'Patch features',fs=6.6,fontweight='bold'); note(xm,YI-2.4,'N × 512',fs=6.0)
ax.add_patch(FancyBboxPatch((xm-1.3,YO),2.6,4.2,boxstyle='round,pad=0,rounding_size=0.7',fc=AMB[1],ec=INK,lw=0.5,zorder=3))
note(xm,YO+7.0,'Omics embedding',fs=6.6,fontweight='bold'); note(xm,YO-2.4,'projected to 1 × 512',fs=6.0)
ax.add_patch(FancyBboxPatch((34.6,4.0),33.6,36.0,boxstyle='round,pad=0,rounding_size=1.6',fc='#F5F3F8',ec=VIO[1],lw=0.9,ls=(0,(1.2,1.6)),zorder=1))
note(66.8,37.6,'× 2 layers',ha='right',fs=6.6,fontweight='bold',color=VIO[1])
bi,bo=YI+2.1-BH/2,YO+2.1-BH/2
sbox(37.0,bi,29.0,BH,VIO,'Image-to-omics attention','Query, patches   Key/Value, omics'); sbox(37.0,bo,29.0,BH,VIO,'Omics-to-image attention','Query, omics   Key/Value, patches')
flow((xe+1.3,YI+2.1),(36.5,YI+2.1)); flow((xm+2.6,YO+2.1),(36.5,YO+2.1))
elbow([(29.4,YI+2.1),(29.4,19.0),(44.0,19.0),(44.0,bo+BH+0.3)]); dot((29.4,YI+2.1))
elbow([(32.2,YO+2.1),(32.2,22.6),(59.0,22.6),(59.0,bi-0.3)],halo=True); dot((32.2,YO+2.1)); note(51.5,20.8,'Key/Value inputs',fs=6.0)
sbox(70.8,YI+2.1-4.6,14.8,9.2,ROSE,'Attention pooling','temperature 0.5',fs=6.0); flow((66.6,YI+2.1),(70.3,YI+2.1))
cx,cy=78.3,YO+2.1
ax.add_patch(Circle((cx,cy),2.5,fc='white',ec=ARW,lw=1.0,zorder=5)); ax.plot([cx-1.5,cx+1.5],[cy,cy],color=ARW,lw=1.0,zorder=6); ax.plot([cx,cx],[cy-1.5,cy+1.5],color=ARW,lw=1.0,zorder=6)
flow((66.6,cy),(cx-2.8,cy)); elbow([(cx,YI+2.1-4.6),(cx,cy+2.8)]); note(cx,cy-4.9,'Concatenate',fs=6.3); flow((cx+2.8,cy),(90.5,cy))
# ---- classification
m=6
def crop(y0,y1,x0,x1): return up(src[y0+m:y1-m,x0+m:x1-m])
CLS_TILES={'Astro G2':[crop(53,147,962,1055),crop(53,147,1062,1155)],'Astro G3':[crop(299,383,977,1061),crop(299,383,1066,1150)],
           'Astro G4':[crop(523,597,994,1067),crop(523,597,1072,1146)],'GBM G4':[crop(725,798,993,1067),crop(725,798,1071,1146)],
           'Oligo G2':[crop(927,998,996,1068),crop(927,998,1073,1146)],'Oligo G3':[crop(1127,1187,1016,1075),crop(1127,1187,1079,1138)]}
HALL={'Astro':'IDH-mutant','GBM':'IDH-wildtype','Oligo':'1p/19q-codeleted'}
PROB={'Astro G2':0.20,'Astro G3':0.40,'Astro G4':0.13,'GBM G4':0.08,'Oligo G2':0.11,'Oligo G3':0.08}   # schematic example output
sy={'Astro':30.6,'GBM':20.6,'Oligo':11.4}; gyd={'Astro G2':35.1,'Astro G3':30.6,'Astro G4':26.1,'GBM G4':20.6,'Oligo G2':13.65,'Oligo G3':9.15}
fx,fw,fy0,fy1=91.0,3.6,sy['Oligo']-3.2,sy['Astro']+3.2
ax.add_patch(Rectangle((fx+0.35,fy0-0.4),fw,fy1-fy0,fc=INK,ec='none',alpha=0.13,zorder=1.5)); cells(fx,fy0,fw,fy1-fy0,13,1,cm('#E2DDEB',VIO[1]),lw=0.6)
HY=39.0
note(fx+fw/2,HY,'Fused',fs=6.6,fontweight='bold'); note(fx+fw/2,fy0-2.2,'1,024-d',fs=6.0)
note(104.9,HY,'Subtype',fs=6.6,fontweight='bold'); note(119.35,HY,'Tiles',fs=6.6,fontweight='bold'); note(127.3,HY,'Grade',fs=6.6,fontweight='bold'); note(136.5,HY,'P(class)',fs=6.6,fontweight='bold')
bus=96.2; line([fx+fw,bus],[sy['GBM'],sy['GBM']]); line([bus,bus],[sy['Oligo'],sy['Astro']])
px0=132.2; pmax=8.6
ax.plot([px0,px0],[gyd['Oligo G3']-2.4,gyd['Astro G2']+2.4],color=ARW,lw=0.7,zorder=3.6)
for s_,y in sy.items():
    elbow([(bus,y),(97.7,y)]); sbox(97.8,y-3.2,14.2,6.4,(SUB[s_],INK),s_,HALL[s_],fs=6.8,lw=0.5,r=0.9)
    gs=[g for g in gyd if g.startswith(s_)]
    if len(gs)>1: line([113.6,113.6],[gyd[gs[-1]],gyd[gs[0]]])
    line([112.0,113.6],[y,y])
    for g in gs:
        gy_=gyd[g]; elbow([(113.6,gy_),(115.1,gy_)])
        for k_,t_ in enumerate(CLS_TILES[g]): picture(t_,115.2+k_*4.4,gy_-1.95,3.9,3.9)
        sbox(124.4,gy_-1.8,5.8,3.6,(CL[g],INK),g.split()[1],fs=6.6,lw=0.5,r=0.8,tc='white' if g in ('Astro G4','GBM G4','Oligo G3') else INK)
        ax.add_patch(Rectangle((px0,gy_-1.25),PROB[g]/0.40*pmax,2.5,fc=CL[g],ec=INK,lw=0.4,zorder=3))
note(116.0,3.6,'P(class) = P(subtype) × P(grade | subtype)',fs=6.3)

# =====================================================================  a : cohorts
import pandas as pd
from matplotlib.colors import ListedColormap
A0=139.0; card(1,A0,143,HT-1,'A   Assemble a development, a hold-out and an external cohort')
SRC=('#E2EAEF',INK); KEEP=('#E6ECD9',INK); EXC=('#F0DAD7',INK); DEV=('#AFC5C9',INK); HOL=('#E8D1A6',INK); EXT=('#D2BDCA',INK)
def b2(x0,y0,w,h,c,t,sub,fs=6.4): sbox(x0,A0+y0,w,h,c,t,sub,fs=fs,lw=0.6,r=0.9)
def el(pts,arrow=True): elbow([(x,A0+y) for x,y in pts],lw=0.8,arrow=arrow)
# TCGA
b2(2.5,36,20.5,10,SRC,'TCGA-LGG and GBM','1,122 patients'); b2(27,36,20,10,KEEP,'WHO 2021 class','958 patients'); b2(51,36,20,10,KEEP,'Diagnostic H&E slide','772 patients')
el([(23.2,41),(26.8,41)]); el([(47.2,41),(50.8,41)])
b2(16,25,18,6.6,EXC,'Excluded','164 patients',fs=6.0); b2(39.5,25,19,6.6,EXC,'No diagnostic slide','186 patients',fs=6.0); b2(61,25,18,6.6,EXC,'Incomplete omics','132 patients',fs=6.0)
el([(25,41),(25,31.8)]); el([(49,41),(49,31.8)]); el([(68,35.8),(68,31.8)])
b2(76.5,42.2,17,7.2,DEV,'Development','394 patients',fs=6.2); b2(76.5,33.2,17,7.2,HOL,'Hold-out','246 patients',fs=6.2)
el([(71.2,41),(73.8,41),(73.8,45.8),(76.3,45.8)]); el([(73.8,41),(73.8,36.8),(76.3,36.8)])
# CGGA
b2(2.5,4,20.5,10,SRC,'CGGA mRNAseq','1,018 samples'); b2(27,4,20,10,KEEP,'Primary tumours','651 patients'); b2(51,4,20,10,KEEP,'WHO 2021 class','476 patients')
el([(23.2,9),(26.8,9)]); el([(47.2,9),(50.8,9)])
b2(14.5,16.2,21,6.6,EXC,'Recurrent or secondary','367 samples',fs=6.0); b2(38,16.2,22,6.6,EXC,'Molecular data or grade','insufficient, 175',fs=6.0)
el([(25,9),(25,16.0)]); el([(49,9),(49,16.0)])
b2(76.5,5.4,17,7.2,EXT,'External','476 patients',fs=6.2); el([(71.2,9),(76.3,9)])
# patients per class
CN=['Astro G2','Astro G3','Astro G4','GBM G4','Oligo G2','Oligo G3']; cx0,cw=98.2,7.4
for yh in (51.3,14.6):
    for i,nm in enumerate(CN): note(cx0+cw*i+cw/2-0.3,A0+yh,nm,fs=5.8)
for y0,c,vals in ((43.2,DEV,[74,74,17,136,49,44]),(34.2,HOL,[46,26,10,97,40,27]),(6.4,EXT,[87,61,27,183,79,39])):
    el([(93.7,y0+2.6),(97.8,y0+2.6)])
    for i,v in enumerate(vals):
        sbox(cx0+cw*i,A0+y0,cw-0.7,5.2,c,lw=0.5,r=0.7); note(cx0+cw*i+(cw-0.7)/2,A0+y0+2.6,str(v),fs=6.4,fontweight='bold',zorder=3)
# =====================================================================  b : molecular evidence behind the labels
B0=100.0; card(1,B0,143,A0-2,'B   Assign WHO 2021 classes from molecular features')
SIX=["Astro_G2","Astro_G3","Astro_G4","GBM_G4","Oligo_G2","Oligo_G3"]; NAME=['Astrocytoma G2','Astrocytoma G3','Astro. G4','Glioblastoma G4','Oligo. G2','Oligo. G3']
BB='./'
l=pd.read_csv(BB+'glioscope/WHO2021_rule_based_labels_all_TCGA_glioma.csv').set_index('patient_id'); hold=set(pd.read_csv(BB+'external/TCGA_holdout/TCGA_holdout_246_patients.csv').patient_id)
l['cohort']=np.where(l.features_extracted==True,0,np.where(l.index.isin(hold),1,-1)); l=l[l.WHO2021_class.isin(SIX)&(l.cohort>=0)].copy(); print('patients in panel b',len(l),l.cohort.value_counts().to_dict())
def tri(pos,neg): return np.where(pos,1.0,np.where(neg,0.0,np.nan))
F=pd.DataFrame(index=l.index)
F['IDH mutation']=tri(l['IDH status']=='Mutant',l['IDH status']=='WT')
F['1p/19q codeletion']=tri(l['1p/19q codeletion']=='codel',l['1p/19q codeletion']=='non-codel')
F['CDKN2A/B homozygous deletion']=tri((l.CDKN2A==-2)|(l.CDKN2B==-2),l.CDKN2A.notna()&l.CDKN2B.notna())
F['TERT promoter mutation']=tri(l['TERT promoter status']=='Mutant',l['TERT promoter status']=='WT')
F['EGFR amplification']=tri(l.EGFR==2,l.EGFR.notna())
F['Chromosome 7 gain and 10 loss']=tri(l['Chr 7 gain/Chr 10 loss']=='Gain chr 7 & loss chr 10',l['Chr 7 gain/Chr 10 loss']=='No combined CNA')
l['k']=l.WHO2021_class.map(SIX.index); l['g']=l.grade_used.map({'G2':0,'G3':1,'G4':2})
o=pd.concat([l[['k','cohort','g']],F],axis=1).sort_values(['k','cohort','g']+list(F.columns)[::-1],ascending=[True,True,True]+[False]*6,na_position='last').index
gap=8; pos=[]; x=0; starts=[]
for c in range(6):
    n=int((l.loc[o,'k']==c).sum()); starts.append((x,n)); pos+=list(range(x,x+n)); x+=n+gap
Wd=x-gap; rows=['Cohort','WHO 2021 class','Histological grade']+list(F.columns)
CC=['#71999E','#DDBB79']; CK=['#F2CF9A', '#E59A45', '#C4641E', '#8C2A2A', '#9CC7B4', '#3E8073']; CG=['#DCE4EA','#9FB3C2','#5E7C91']; CF=['#EDF1F3','#B5524A']
hx0,hx1,rh=33.0,141.0,2.25; ytop=B0+31.6; sc=(hx1-hx0)/Wd
def strip(r,vals,cols):
    M=np.full((1,Wd),np.nan); M[0,pos]=vals; y1=ytop-r*rh
    ax.imshow(M,extent=(hx0,hx1,y1-rh+0.22,y1-0.22),aspect='auto',cmap=ListedColormap(cols),vmin=-0.5,vmax=len(cols)-0.5,interpolation='nearest',zorder=2)
    note(hx0-1.2,y1-rh/2,rows[r],ha='right',fs=6.0)
strip(0,l.loc[o,'cohort'].values,CC); strip(1,l.loc[o,'k'].values,CK); strip(2,l.loc[o,'g'].values,CG)
for i,c in enumerate(F.columns): strip(3+i,F.loc[o,c].values,CF)
ax.set_aspect('equal'); ax.set_xlim(0,144); ax.set_ylim(0,HT)
yb=ytop-len(rows)*rh
for nm,(s0,n) in zip(NAME,starts):
    xc=hx0+(s0+n/2)*sc; note(xc,yb-1.5,nm,fs=5.8); note(xc,yb-3.8,f'n = {n}',fs=5.8)
def keyrow(x,y,title,items):
    note(x,y,title,ha='left',fs=6.0,fontweight='bold'); x+=len(title)*0.86+1.6
    for lab,c in items:
        ax.add_patch(Rectangle((x,y-1.0),2.0,2.0,fc=c,ec=INK,lw=0.4,zorder=3)); note(x+2.7,y,lab,ha='left',fs=6.0); x+=2.7+len(lab)*0.80+2.2
    return x
xk=keyrow(4.0,B0+2.6,'Cohort',[('Development',CC[0]),('Hold-out',CC[1])]); xk=keyrow(xk+1.5,B0+2.6,'Histological grade',[('2',CG[0]),('3',CG[1]),('4',CG[2])]); keyrow(xk+1.5,B0+2.6,'Molecular feature',[('Present',CF[1]),('Absent',CF[0]),('Not available','white')])

# ---- name of the framework above the four model panels
note(72,95.9,'GlioScope',fs=9.5,fontweight='bold',color='#22303A')
for xa,xb in ((3,60.5),(83.5,141)): ax.plot([xa,xb],[95.9,95.9],color=FRAME,lw=0.9,zorder=3,solid_capstyle='round')
out3=os.path.join(W,'Fig1_study_overview_draft.png'); fig.savefig(out3,dpi=400); fig.savefig(out3[:-4]+'.pdf'); plt.close(fig)
