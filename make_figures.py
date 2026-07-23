from pathlib import Path
import math
import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/'results'
FIG=ROOT/'manuscript'

plt.rcParams.update({
    'font.family':'DejaVu Sans',
    'font.size':10,
    'axes.titlesize':11,
    'axes.labelsize':10,
    'xtick.labelsize':9,
    'ytick.labelsize':9,
    'legend.fontsize':9,
    'figure.dpi':180,
    'savefig.dpi':500,
    'axes.spines.top':False,
    'axes.spines.right':False,
})
orange='#D97706'
blue='#2563A6'
grey='#737B8C'
light='#E8ECF2'
dark='#111827'

rank=pd.read_csv(RES/'global_cross_catalog_pathway_ranking.csv').head(10).copy()
def short_label(x):
    rep={
        'Protein import, sorting and homeostasis > Protein import and sorting':'Protein import and sorting',
        'Protein import, sorting and homeostasis > Protein import and sorting > TOM':'TOM complex',
        'Protein import, sorting and homeostasis':'Protein import and homeostasis',
        'Protein import, sorting and homeostasis > Protein homeostasis > Chaperones':'Protein homeostasis > Chaperones',
        'Protein import, sorting and homeostasis > Protein homeostasis':'Protein homeostasis',
        'Protein import, sorting and homeostasis > Protein import and sorting > TIM23 presequence pathway':'TIM23 presequence pathway',
        'Metabolism > Metals and cofactors > Fe-S cluster biosynthesis':'Fe-S cluster biosynthesis',
        'OXPHOS > OXPHOS assembly factors':'OXPHOS assembly factors',
        'OXPHOS > Complex IV':'Complex IV',
    }
    return rep.get(x,x.split(' > ')[-1])
rank['label']=rank.pathway.map(short_label).map(lambda x:'\n'.join(textwrap.wrap(x,30)))
rank=rank.iloc[::-1]
null=pd.read_csv(RES/'global_cross_catalog_test_summary.csv').iloc[0]
mods=pd.read_csv(RES/'import_module_saturation.csv')
mod_order=['TOM','small TIM','TIM22 carrier pathway','TIM23 presequence pathway','Import motor','MIA40','SAM','Preprotein cleavage']
mods=mods[(mods.threshold_aa==20)&mods.module.isin(mod_order)].copy()
mods['module']=pd.Categorical(mods.module,categories=mod_order,ordered=True)
piv=mods.pivot(index='module',columns='layer',values='fraction').loc[mod_order]
num=mods.pivot(index='module',columns='layer',values='positive_genes').loc[mod_order]
den=mods.pivot(index='module',columns='layer',values='module_n').loc[mod_order]
fig=plt.figure(figsize=(7.4,9.2),constrained_layout=True)
gs=fig.add_gridspec(2,1,height_ratios=[1.18,1.0])
ax=fig.add_subplot(gs[0,0])
colors=[orange if x.replace('\n',' ')=='Protein import and sorting' else grey for x in rank.label]
ax.barh(rank.label,rank.combined_score,color=colors,height=.62)
ax.axvline(null.null_max_99,color=dark,ls='--',lw=1.1)
ax.set_ylim(-0.5,9.75)
ax.text(null.null_max_99+0.25,9.38,'99th percentile of global null',fontsize=8,va='center')
ax.set_xlabel(r'Cross-catalog recurrence score, $\sum -\log_{10}P$')
ax.set_title('Cross-catalog pathway recurrence',fontweight='bold',pad=8)
for y,v in enumerate(rank.combined_score):
    ax.text(v+.28,y,f'{v:.1f}',va='center',fontsize=8)
ax.set_xlim(0,rank.combined_score.max()*1.14)
ax.text(-.16,1.03,'A',transform=ax.transAxes,fontweight='bold',fontsize=14)
ax=fig.add_subplot(gs[1,0])
data=piv[['TransCODE_Phase2_Comprehensive','nuORFdb_strict']].to_numpy()
cmap=LinearSegmentedColormap.from_list('sat',[light,orange])
ax.imshow(data,aspect='auto',vmin=0,vmax=1,cmap=cmap)
ax.set_xticks([0,1],['TransCODE Phase 2','nuORFdb v1.2'])
module_labels=['TOM','small TIM','TIM22 carrier','TIM23 presequence','Import motor','MIA40','SAM','Preprotein cleavage']
ax.set_yticks(np.arange(len(mod_order)),module_labels)
for i,m in enumerate(mod_order):
    for j,l in enumerate(['TransCODE_Phase2_Comprehensive','nuORFdb_strict']):
        val=data[i,j]
        ax.text(j,i,f'{int(num.loc[m,l])}/{int(den.loc[m,l])}',ha='center',va='center',color='white' if val>.62 else dark,fontweight='bold',fontsize=10)
ax.set_title('Import branches with dORFs of at least 20 aa',fontweight='bold',pad=8)
ax.text(-.16,1.03,'B',transform=ax.transAxes,fontweight='bold',fontsize=14)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.savefig(FIG/'Figure_1_global_recurrence.png',bbox_inches='tight',facecolor='white')
plt.close(fig)

pep=pd.read_csv(RES/'conditional_peptide_detection.csv')
pep_global=pd.read_csv(RES/'conditional_peptide_pathway_global_test.csv').iloc[0]
imp=pep[pep.group=='import_sort'].iloc[0]
pepd=pd.read_csv(RES/'mitochondrial_peptide_supported_dorfs.csv')
gm=pd.read_csv(RES/'gene_feature_matrix.csv').set_index('gene')
pepd=pepd[pepd.gene_name.map(gm.import_sort).fillna(0).astype(int)==1].copy().sort_values('n_psms')
fig=plt.figure(figsize=(7.4,8.6),constrained_layout=True)
gs=fig.add_gridspec(2,1,height_ratios=[.9,1.35])
ax=fig.add_subplot(gs[0,0])
vals=[imp.group_peptide_supported/imp.group_dorf_hosts*100,imp.background_peptide_supported/imp.background_dorf_hosts*100]
bars=ax.bar([0,1],vals,color=[orange,grey],width=.55)
ax.set_xticks([0,1],['Protein import','Other mitochondrial'])
ax.set_ylabel('dORF hosts with peptide evidence (%)')
ax.set_ylim(0,86)
for b,v,n,d in zip(bars,vals,[imp.group_peptide_supported,imp.background_peptide_supported],[imp.group_dorf_hosts,imp.background_dorf_hosts]):
    ax.text(b.get_x()+b.get_width()/2,v+2.2,f'{int(n)}/{int(d)}',ha='center',fontweight='bold',fontsize=10)
summary=(f'Rank 1 of {int(pep_global.eligible_pathways)} pathways\n'
         f'Global P = {pep_global.global_maxT_empirical_p:.3g}\n'
         f'Adjusted OR = {imp.adjusted_odds_ratio:.2f}\n'
         f'95% CI = {imp.adjusted_ci95_low:.2f}-{imp.adjusted_ci95_high:.2f}')
ax.text(1.48,79,summary,va='top',ha='left',fontsize=9,bbox=dict(facecolor='white',edgecolor=grey,linewidth=.8,pad=5))
ax.set_xlim(-.5,2.55)
ax.set_title('Peptide detection among mitochondrial dORF hosts',fontweight='bold',pad=8)
ax.text(-.10,1.04,'A',transform=ax.transAxes,fontweight='bold',fontsize=14)
ax=fig.add_subplot(gs[1,0])
y=np.arange(len(pepd))
vals=np.log10(pepd.n_psms+1)
ax.barh(y,vals,color=orange,height=.58)
ax.set_yticks(y,pepd.gene_name)
ax.set_xlabel(r'$\log_{10}$(peptide-spectrum matches + 1)')
ax.set_title('Direct peptide evidence by import locus',fontweight='bold',pad=8)
for i,r in enumerate(pepd.itertuples()):
    ax.text(np.log10(r.n_psms+1)+.035,i,f'{int(r.n_psms)} PSM',va='center',fontsize=9)
ax.set_xlim(0,vals.max()*1.27)
ax.text(-.10,1.04,'B',transform=ax.transAxes,fontweight='bold',fontsize=14)
fig.savefig(FIG/'Figure_2_peptide_detection.png',bbox_inches='tight',facecolor='white')
plt.close(fig)

bur=pd.read_csv(RES/'adjusted_dorf_burden_models.csv')
fig,axes=plt.subplots(2,2,figsize=(7.4,6.8),sharex=True,constrained_layout=True)
panels=[
    ('TransCODE_Phase2_Comprehensive','core','TransCODE: TOM + small TIM',blue,'o'),
    ('TransCODE_Phase2_Comprehensive','import_sort','TransCODE: protein import',blue,'s'),
    ('nuORFdb_strict','core','nuORFdb: TOM + small TIM',orange,'o'),
    ('nuORFdb_strict','import_sort','nuORFdb: protein import',orange,'s'),
]
for ax,(layer,group,title,color,marker) in zip(axes.flat,panels):
    d=bur[(bur.layer==layer)&(bur.group==group)].sort_values('threshold_aa')
    y=np.arange(3)
    ax.errorbar(d.rate_ratio,y,xerr=[d.rate_ratio-d.ci95_low,d.ci95_high-d.rate_ratio],fmt=marker,color=color,ecolor=color,capsize=3,ms=6,lw=1.5)
    ax.axvline(1,color=dark,ls='--',lw=1)
    ax.set_xscale('log')
    ax.set_yticks(y,[f'>={int(v)} aa' for v in d.threshold_aa])
    ax.invert_yaxis()
    ax.set_title(title,fontweight='bold',pad=6)
    for yi,(_,r) in enumerate(d.iterrows()):
        ax.text(r.ci95_high*1.04,yi,f'{r.rate_ratio:.2f}',va='center',fontsize=8)
    ax.set_xlim(.75,bur.ci95_high.max()*1.28)
for ax in axes[1,:]:
    ax.set_xlabel('Adjusted count-rate ratio (95% CI)')
for idx,ax in enumerate(axes.flat):
    ax.text(-.18,1.04,chr(65+idx),transform=ax.transAxes,fontweight='bold',fontsize=13)
fig.savefig(FIG/'Figure_3_dorf_burden.png',bbox_inches='tight',facecolor='white')
plt.close(fig)

rec=pd.read_csv(RES/'multicatalog_recurrence_enrichment.csv')
fig,axes=plt.subplots(2,1,figsize=(7.4,8.4),constrained_layout=True)
ax=axes[0]
sub=rec[rec.group.isin(['core','import_sort'])]
for g,label,color in [('core','TOM + small TIM',blue),('import_sort','Protein import',orange)]:
    x=sub[sub.group==g].sort_values('minimum_catalogs')
    ax.plot(x.minimum_catalogs,x.odds_ratio,marker='o',label=label,color=color,lw=2,ms=7)
    for _,r in x.iterrows():
        ax.annotate(f'{int(r.group_positive)}/{int(r.group_n)}',(r.minimum_catalogs,r.odds_ratio),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
ax.set_yscale('log')
ax.set_xticks([1,2,3],['At least 1','At least 2','All 3'])
ax.set_xlabel('Translated-ORF catalogs supporting a gene-level dORF')
ax.set_ylabel('Enrichment odds ratio')
ax.set_title('Enrichment increases with catalog recurrence',fontweight='bold',pad=8)
ax.legend(frameon=False,loc='upper left')
ax.margins(y=.16)
ax.text(-.10,1.04,'A',transform=ax.transAxes,fontweight='bold',fontsize=14)
ax=axes[1]
names=['Exact amino-acid\nidentity','Bidirectional sequence\ncontainment','Any nuORFdb\ndORF']
corev=[40,90,100]
bgv=[12/112*100,49/112*100,90/112*100]
x=np.arange(3)
w=.34
ax.bar(x-w/2,corev,width=w,color=blue,label='TOM + small TIM')
ax.bar(x+w/2,bgv,width=w,color=grey,label='Other mitochondrial hosts')
ax.set_xticks(x,names)
ax.set_ylabel('Phase 2 dORF-host genes (%)')
ax.set_ylim(0,112)
ax.set_title('Sequence-level recurrence across catalogs',fontweight='bold',pad=8)
ax.legend(frameon=False,loc='upper left')
for i,(a,b) in enumerate(zip(corev,bgv)):
    ax.text(i-w/2,a+2,f'{[4,9,10][i]}/10',ha='center',fontsize=9,fontweight='bold')
    ax.text(i+w/2,b+2,f'{[12,49,90][i]}/112',ha='center',fontsize=9)
ax.text(-.10,1.04,'B',transform=ax.transAxes,fontweight='bold',fontsize=14)
fig.savefig(FIG/'Figure_4_catalog_recurrence.png',bbox_inches='tight',facecolor='white')
plt.close(fig)
