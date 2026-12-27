import math, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyArrowPatch
R=4
CASES=[('GPT-2  n_mlp 8192  (5 qubits)',50257,768,8192,'EQPA 1.5664 vs QPA 1.5702  OK'),
       ('Gemma  n_mlp 8192  (7 qubits)',256000,2048,8192,'EQPA 1.4302 vs QPA 1.4332  OK'),
       ('Gemma  n_mlp 16258 (6 qubits)',256000,2048,16258,'EQPA 1.4285 vs QPA 1.4292  OK'),
       ('Gemma  n_mlp 32768 (5 qubits)',256000,2048,32768,'EQPA 1.4475 vs QPA 1.4286  FAIL'),
       ('Gemma  n_mlp 65536 (4 qubits)',256000,2048,65536,'EQPA 1.4640 vs QPA 1.4287  FAIL')]
# status codes
FREE,TOB,TOA,BREG,PAD=0,1,2,3,4
COL={FREE:'#4caf50',TOB:'#8bc3e6',TOA:'#e8590c',BREG:'#7b4fb5',PAD:'#bdbdbd'}
def status(V,H,nm):
    A=V*R; m=A+R*H; c=math.ceil(m/nm); N=2**math.ceil(math.log2(c)); L=c*nm
    g=np.arange(L); i,j=g//nm,g%nm; ip=N-1-i; gp=ip*nm+j
    s=np.full(L,FREE)
    tied=(ip<c)&(gp<m)&(gp!=g)
    s[tied&(gp>=A)]=TOB; s[tied&(gp<A)]=TOA
    s[(g>=A)&(g<m)]=BREG; s[g>=m]=PAD
    return s,A,m,c,N,L
def bar(ax,s,x0,x1,y,h,scale):
    seg=s[x0:x1]; idx=np.flatnonzero(np.diff(seg))+1; st=np.r_[0,idx]; en=np.r_[idx,len(seg)]
    for a,b in zip(st,en): ax.add_patch(plt.Rectangle(((x0+a)/scale,y),(b-a)/scale,h,color=COL[seg[a]],lw=0))
fig,axes=plt.subplots(len(CASES),2,figsize=(15,2.1*len(CASES)),gridspec_kw={'width_ratios':[1.5,1]})
for k,(title,V,H,nm,res) in enumerate(CASES):
    s,A,m,c,N,L=status(V,H,nm); ax=axes[k,0]
    bar(ax,s,0,L,0,1,R)  # x in token units
    ax.set_xlim(0,L/R); ax.set_ylim(-0.1,3.4); ax.set_yticks([])
    for b in range(1,c): 
        if c<=70: ax.axvline(b*nm/R,ymin=0.04,ymax=0.47,color='white',lw=0.4)
    # arc chunk0 <-> partner
    p=N-1
    if p<c:
        x0=(0.5*nm)/R; x1=((p+0.5)*nm if p<c-1 else (p*nm+L)/2)/R
        x1=min(x1,L/R-1)
        ax.add_patch(FancyArrowPatch((x0,1.05),(x1,1.05),connectionstyle='arc3,rad=-0.12',arrowstyle='<->',color='k',lw=1.2,mutation_scale=10))
        ax.text((x0+x1)/2,2.95,'chunk 0 tied to chunk %d'%p,ha='center',fontsize=8)
    else:
        ax.text(L/R*0.25,1.6,'chunk 0 has no partner (mirror %d is not kept)'%p,fontsize=8)
    ax.set_title(title+'   |   '+res,loc='left',fontsize=10,color='#b00020' if 'FAIL' in res else 'k')
    ax.set_xlabel('token id (A rows) → then B, padding' if k==len(CASES)-1 else '')
    # zoom
    az=axes[k,1]; Z=min(16384,V)*R
    bar(az,s,0,Z,0,1,R); az.set_xlim(0,Z/R); az.set_ylim(-0.1,1.6); az.set_yticks([])
    first=np.flatnonzero(s[:A]==TOA); f=first[0]//R if len(first) else None
    az.axvline(1,color='k',lw=0.8,ls=':') if V==256000 else None
    az.text(Z/R*0.99,1.25,'first token tied to another token: id %s'%f,ha='right',fontsize=8)
    az.set_title('zoom: token ids 0–16,384 (low ids = special + most frequent)',fontsize=9,loc='left')
    if k==len(CASES)-1: az.set_xlabel('token id')
handles=[Patch(color=COL[FREE],label='own row (no partner)'),Patch(color=COL[TOB],label='tied to B entries or padding'),
         Patch(color=COL[TOA],label="tied to ANOTHER token's row"),Patch(color=COL[BREG],label='B (r × H)'),Patch(color=COL[PAD],label='padding (discarded)')]
fig.legend(handles=handles,loc='lower center',ncol=5,fontsize=9,frameon=False)
fig.suptitle('|+⟩ⁿ mirror tie: chunk i and chunk 2ⁿ−1−i get identical weights. Where do the lowest token ids land?',fontsize=12)
fig.tight_layout(rect=(0,0.04,1,0.96))
fig.savefig('figures/mirror_tie_map.png',dpi=150)
