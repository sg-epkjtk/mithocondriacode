from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

root=Path(__file__).resolve().parents[1]
out=root/'manuscript'/'graphical_abstract.png'
orange='#D97706'
blue='#2563A6'
grey='#6B7280'
light='#F3F4F6'
dark='#111827'
green='#2D8A57'

fig,ax=plt.subplots(figsize=(14,7.4))
ax.set_xlim(0,14)
ax.set_ylim(0,7.4)
ax.axis('off')
ax.text(7,7.02,'Mitochondrial protein-import transcripts encode a downstream translatome',ha='center',va='center',fontsize=19,fontweight='bold',color=dark)

left=FancyBboxPatch((0.35,1.25),3.7,4.95,boxstyle='round,pad=0.04,rounding_size=0.08',facecolor='white',edgecolor='#D1D5DB',linewidth=1.5)
ax.add_patch(left)
ax.text(2.2,5.78,'Two translated outputs',ha='center',fontsize=14,fontweight='bold',color=dark)
ax.plot([0.80,3.58],[4.85,4.85],color=grey,lw=2,zorder=1)
ax.add_patch(Rectangle((1.02,4.45),1.45,0.80,facecolor=blue,edgecolor='white',linewidth=1.2,zorder=2))
ax.add_patch(Rectangle((2.83,4.53),0.52,0.64,facecolor=orange,edgecolor='white',linewidth=1.2,zorder=2))
ax.text(1.745,4.85,'canonical CDS',ha='center',va='center',fontsize=10.5,color='white',fontweight='bold',zorder=3)
ax.text(3.09,4.85,'dORF',ha='center',va='center',fontsize=10,color='white',fontweight='bold',zorder=3)
ax.text(2.20,4.02,'same protein-import transcript',ha='center',fontsize=11,color=dark)
ax.add_patch(FancyArrowPatch((1.72,3.70),(1.72,2.90),arrowstyle='-|>',mutation_scale=16,color=blue,lw=2))
ax.add_patch(FancyArrowPatch((3.09,3.70),(3.09,2.90),arrowstyle='-|>',mutation_scale=16,color=orange,lw=2))
ax.text(1.60,2.58,'import\nprotein',ha='center',va='center',fontsize=10.5,fontweight='bold',color=blue,linespacing=1.0)
ax.text(3.20,2.58,'downstream\npeptide',ha='center',va='center',fontsize=10.0,fontweight='bold',color=orange,linespacing=1.0)
ax.text(2.20,1.80,'Canonical machinery and recurrent\ndownstream translation arise from\nthe same transcript set',ha='center',va='center',fontsize=10.5,color=dark,linespacing=1.25)

center=FancyBboxPatch((4.35,1.25),5.25,4.95,boxstyle='round,pad=0.04,rounding_size=0.08',facecolor='white',edgecolor='#D1D5DB',linewidth=1.5)
ax.add_patch(center)
ax.text(6.975,5.78,'The complete precursor-import route',ha='center',fontsize=14,fontweight='bold',color=dark)
modules=[('TOM','9/9'),('small TIM','5/6'),('TIM22','3/3'),('TIM23','6/6'),('Import motor','6/6'),('MIA40','3/3'),('SAM','2/3'),('Cleavage','5/8')]
for i,(name,val) in enumerate(modules):
    col=i%2
    row=i//2
    x=4.75+col*2.35
    y=5.00-row*0.82
    box=FancyBboxPatch((x,y-0.31),1.92,0.58,boxstyle='round,pad=0.03,rounding_size=0.05',facecolor=light,edgecolor='#CBD5E1',linewidth=1)
    ax.add_patch(box)
    ax.text(x+0.13,y,name,ha='left',va='center',fontsize=10.2,color=dark)
    ax.text(x+1.78,y,val,ha='right',va='center',fontsize=10.5,fontweight='bold',color=orange)
ax.text(6.975,1.68,'41 of 48 import genes carry a dORF ≥20 aa',ha='center',fontsize=12.5,fontweight='bold',color=dark)

right=FancyBboxPatch((9.90,1.25),3.75,4.95,boxstyle='round,pad=0.04,rounding_size=0.08',facecolor='white',edgecolor='#D1D5DB',linewidth=1.5)
ax.add_patch(right)
ax.text(11.775,5.78,'Convergent evidence',ha='center',fontsize=14,fontweight='bold',color=dark)
items=[('#1','pathway in all six\ncatalog-threshold tests',blue),('8.31×','adjusted enrichment\nfor peptide detection',orange),('9/15','core genes supported\nin all three catalogs',green)]
for i,(num,label,color) in enumerate(items):
    y=4.78-i*1.35
    ax.text(10.32,y,num,ha='left',va='center',fontsize=19,fontweight='bold',color=color)
    ax.text(11.52,y,label,ha='left',va='center',fontsize=10.0,color=dark,linespacing=1.15)

ax.text(7,0.62,'Mitochondrial protein import is the dominant pathway-scale downstream translatome',ha='center',fontsize=15.5,fontweight='bold',color=dark)
fig.savefig(out,dpi=400,bbox_inches='tight',facecolor='white')
plt.close(fig)
