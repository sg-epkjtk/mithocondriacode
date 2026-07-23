from pathlib import Path
from collections import defaultdict
import math
import sys
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import fisher_exact, hypergeom, mannwhitneyu

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT
OUT=ROOT/'results'
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(SOURCE/'code'))
from feature_matrix import read_fasta, firth_logistic

gm=pd.read_csv(SOURCE/'results'/'gene_feature_matrix.csv')
meta=gm.set_index('gene')
universe=set(gm['gene'])


def pathway_terms(x):
    if pd.isna(x) or not str(x).strip():
        return set()
    out=set()
    for full in str(x).split('|'):
        parts=[z.strip() for z in full.strip().split('>')]
        for k in range(1,len(parts)+1):
            out.add(' > '.join(parts[:k]))
    return out

pathway_to_genes=defaultdict(set)
for _,r in gm.iterrows():
    for t in pathway_terms(r['MitoCarta3.0_MitoPathways']):
        pathway_to_genes[t].add(r['gene'])
pathway_to_genes={k:v for k,v in pathway_to_genes.items() if len(v)>=5}

layers=['TransCODE_Phase2_Comprehensive','nuORFdb_strict']
thresholds=[10,20,30]
cols=[f'{layer}_has_dorf{aa}' for layer in layers for aa in thresholds]
paths=sorted(pathway_to_genes)
genes=gm['gene'].tolist()
gene_index={g:i for i,g in enumerate(genes)}
M=np.zeros((len(paths),len(genes)),dtype=np.int16)
for i,p in enumerate(paths):
    for g in pathway_to_genes[p]:
        M[i,gene_index[g]]=1
Y=gm[cols].to_numpy(dtype=np.int16)
N=len(gm)
K=Y.sum(axis=0).astype(int)
ns=M.sum(axis=1).astype(int)
lookups=[]
for j in range(len(cols)):
    arr=np.zeros((len(paths),int(ns.max())+1),dtype=float)
    for i,n in enumerate(ns):
        x=np.arange(n+1)
        arr[i,:n+1]=-np.log10(np.clip(hypergeom.sf(x-1,N,K[j],n),1e-300,1))
    lookups.append(arr)

def combined_scores(counts):
    score=np.zeros(len(paths))
    for j in range(len(cols)):
        score += lookups[j][np.arange(len(paths)),counts[:,j]]
    return score

observed_counts=M@Y
observed_score=combined_scores(observed_counts)
rank=pd.Series(observed_score).rank(method='min',ascending=False).astype(int).to_numpy()
global_table=pd.DataFrame({'pathway':paths,'pathway_n':ns,'combined_score':observed_score,'combined_rank':rank})
for j,c in enumerate(cols):
    global_table[c+'_positive']=observed_counts[:,j]
    global_table[c+'_p']=[10**(-lookups[j][i,observed_counts[i,j]]) for i in range(len(paths))]
global_table=global_table.sort_values(['combined_rank','pathway'])

target='Protein import, sorting and homeostasis > Protein import and sorting'
target_i=paths.index(target)
rng=np.random.default_rng(20260723)
n_iter=50000
max_scores=np.empty(n_iter)
target_scores=np.empty(n_iter)
any_pathway_top_all_six=0
target_top_all_six=0
for b in range(n_iter):
    perm_counts=M@Y[rng.permutation(N)]
    endpoint_scores=np.column_stack([
        lookups[j][np.arange(len(paths)),perm_counts[:,j]] for j in range(len(cols))
    ])
    scores=endpoint_scores.sum(axis=1)
    max_scores[b]=scores.max()
    target_scores[b]=scores[target_i]
    top_all=np.ones(len(paths),dtype=bool)
    for j in range(len(cols)):
        top_all &= endpoint_scores[:,j] >= endpoint_scores[:,j].max()-1e-12
    any_pathway_top_all_six += int(top_all.any())
    target_top_all_six += int(top_all[target_i])
global_p=(1+int(np.sum(max_scores>=observed_score[target_i])))/(n_iter+1)
path_specific_p=(1+int(np.sum(target_scores>=observed_score[target_i])))/(n_iter+1)
any_pathway_top_all_six_p=(1+any_pathway_top_all_six)/(n_iter+1)
target_top_all_six_p=(1+target_top_all_six)/(n_iter+1)
global_table.to_csv(OUT/'global_cross_catalog_pathway_ranking.csv',index=False)
pd.DataFrame({'max_pathway_score':max_scores,'protein_import_score':target_scores}).to_csv(OUT/'global_cross_catalog_permutation_null.csv',index=False)
pd.DataFrame([{
    'pathway':target,
    'combined_score':observed_score[target_i],
    'combined_rank':rank[target_i],
    'iterations':n_iter,
    'global_maxT_empirical_p':global_p,
    'path_specific_empirical_p':path_specific_p,
    'null_max_median':float(np.median(max_scores)),
    'null_max_95':float(np.quantile(max_scores,.95)),
    'null_max_99':float(np.quantile(max_scores,.99)),
    'any_pathway_top_all_six_count':any_pathway_top_all_six,
    'any_pathway_top_all_six_global_p':any_pathway_top_all_six_p,
    'protein_import_top_all_six_count':target_top_all_six,
    'protein_import_top_all_six_empirical_p':target_top_all_six_p,
}]).to_csv(OUT/'global_cross_catalog_test_summary.csv',index=False)

count_rows=[]
for layer in layers:
    for aa in thresholds:
        outcome=f'{layer}_dorf{aa}'
        covs=['log_protein_length','log_ms_spectra',f'{layer}_log_non_dorf_count']
        if layer=='nuORFdb_strict':
            covs.append('nuorfdb_log_transcript_count')
        for group in ['core','import_sort']:
            use=gm[[outcome,group]+covs].replace([np.inf,-np.inf],np.nan).dropna().copy()
            X=use[[group]+covs].copy()
            for c in covs:
                sd=X[c].std(ddof=0)
                if sd>0:
                    X[c]=(X[c]-X[c].mean())/sd
            X=sm.add_constant(X,has_constant='add')
            fit=sm.GLM(use[outcome],X,family=sm.families.Poisson()).fit(cov_type='HC0')
            coef=float(fit.params[group]); se=float(fit.bse[group])
            x=use.loc[use[group]==1,outcome]; y=use.loc[use[group]==0,outcome]
            count_rows.append({
                'layer':layer,'threshold_aa':aa,'group':group,
                'group_n':int((use[group]==1).sum()),'background_n':int((use[group]==0).sum()),
                'group_total_dorfs':int(x.sum()),'background_total_dorfs':int(y.sum()),
                'group_mean_dorfs':float(x.mean()),'background_mean_dorfs':float(y.mean()),
                'group_median_dorfs':float(x.median()),'background_median_dorfs':float(y.median()),
                'rate_ratio':math.exp(coef),'ci95_low':math.exp(coef-1.96*se),'ci95_high':math.exp(coef+1.96*se),
                'robust_p':float(fit.pvalues[group]),'dispersion':float(fit.pearson_chi2/fit.df_resid),
                'mann_whitney_p_one_sided':float(mannwhitneyu(x,y,alternative='greater').pvalue),
            })
pd.DataFrame(count_rows).to_csv(OUT/'adjusted_dorf_burden_models.csv',index=False)

phase1=read_fasta(SOURCE/'raw'/'Ribo-seq_ORFs.all.faa',1)
phase1_d=phase1[(phase1['orf_type']=='dORF') & phase1['gene'].isin(universe)].copy()
peptides=pd.read_excel(SOURCE/'raw'/'TransCODE_Table_S7.xlsx',sheet_name='Table S7')
peptide_d=peptides[(peptides['orf_biotype']=='dORF') & peptides['gene_name'].isin(universe)].copy()
peptide_ids=set(peptide_d['Ribo-Seq_ORF'].astype(str))
phase1_d['peptide_supported']=phase1_d['orf_id'].astype(str).isin(peptide_ids).astype(int)
pg=phase1_d.groupby('gene').agg(
    peptide_supported=('peptide_supported','max'),
    phase1_dorf_count=('orf_id','nunique'),
    max_dorf_length=('aa_len','max'),
    total_dorf_aa=('aa_len','sum')
).reset_index()
pg=pg.merge(gm[['gene','core','import_sort','log_ms_spectra','TransCODE_Phase1_log_non_dorf_count']],on='gene',how='left')
pg['log_max_dorf_length']=np.log1p(pg['max_dorf_length'])
pg['log_total_dorf_aa']=np.log1p(pg['total_dorf_aa'])
pep_rows=[]
for group in ['core','import_sort']:
    g=pg[group]==1
    a=int((g & (pg.peptide_supported==1)).sum()); b=int((g & (pg.peptide_supported==0)).sum())
    c=int((~g & (pg.peptide_supported==1)).sum()); d=int((~g & (pg.peptide_supported==0)).sum())
    odds,p=fisher_exact([[a,b],[c,d]],alternative='greater')
    fit=firth_logistic(pg,'peptide_supported',[group,'log_max_dorf_length','log_ms_spectra','TransCODE_Phase1_log_non_dorf_count'])
    row=fit[fit.term==group].iloc[0]
    pep_rows.append({
        'group':group,'group_dorf_hosts':a+b,'group_peptide_supported':a,
        'background_dorf_hosts':c+d,'background_peptide_supported':c,
        'fisher_odds_ratio':odds,'fisher_p_one_sided':p,
        'adjusted_odds_ratio':row.odds_ratio,'adjusted_ci95_low':row.ci95_low,'adjusted_ci95_high':row.ci95_high,
        'adjusted_p_two_sided':row.p_two_sided,
    })
pd.DataFrame(pep_rows).to_csv(OUT/'conditional_peptide_detection.csv',index=False)

host_genes=set(pg['gene'])
peptide_positive=set(pg.loc[pg['peptide_supported']==1,'gene'])
peptide_paths=[]
peptide_sets=[]
for path,geneset in pathway_to_genes.items():
    host_set=geneset & host_genes
    if len(host_set)>=5:
        peptide_paths.append(path)
        peptide_sets.append(host_set)
peptide_host_list=sorted(host_genes)
peptide_host_index={g:i for i,g in enumerate(peptide_host_list)}
PM=np.zeros((len(peptide_paths),len(peptide_host_list)),dtype=np.int16)
for i,geneset in enumerate(peptide_sets):
    for g in geneset:
        PM[i,peptide_host_index[g]]=1
PY=np.array([int(g in peptide_positive) for g in peptide_host_list],dtype=np.int16)
PN=len(peptide_host_list)
PK=int(PY.sum())
PNS=PM.sum(axis=1).astype(int)
Pcounts=PM@PY
Pscores=-np.log10(np.clip(hypergeom.sf(Pcounts-1,PN,PK,PNS),1e-300,1))
peptide_target_i=peptide_paths.index(target)
peptide_ranks=pd.Series(Pscores).rank(method='min',ascending=False).astype(int).to_numpy()
peptide_ranking=pd.DataFrame({
    'pathway':peptide_paths,
    'phase1_dorf_hosts':PNS,
    'peptide_supported_hosts':Pcounts,
    'one_sided_p':10**(-Pscores),
    'minus_log10_p':Pscores,
    'rank':peptide_ranks,
}).sort_values(['rank','pathway'])
peptide_ranking.to_csv(OUT/'conditional_peptide_pathway_ranking.csv',index=False)
peptide_rng=np.random.default_rng(20260723)
peptide_iterations=50000
peptide_max_scores=np.empty(peptide_iterations)
peptide_target_scores=np.empty(peptide_iterations)
for b in range(peptide_iterations):
    pc=PM@PY[peptide_rng.permutation(PN)]
    ps=-np.log10(np.clip(hypergeom.sf(pc-1,PN,PK,PNS),1e-300,1))
    peptide_max_scores[b]=ps.max()
    peptide_target_scores[b]=ps[peptide_target_i]
peptide_global_p=(1+int(np.sum(peptide_max_scores>=Pscores[peptide_target_i])))/(peptide_iterations+1)
peptide_specific_p=(1+int(np.sum(peptide_target_scores>=Pscores[peptide_target_i])))/(peptide_iterations+1)
pd.DataFrame([{
    'pathway':target,
    'eligible_pathways':len(peptide_paths),
    'phase1_dorf_hosts':int(PNS[peptide_target_i]),
    'peptide_supported_hosts':int(Pcounts[peptide_target_i]),
    'rank':int(peptide_ranks[peptide_target_i]),
    'one_sided_p':float(10**(-Pscores[peptide_target_i])),
    'global_maxT_empirical_p':peptide_global_p,
    'path_specific_empirical_p':peptide_specific_p,
    'iterations':peptide_iterations,
}]).to_csv(OUT/'conditional_peptide_pathway_global_test.csv',index=False)

loo_rows=[]
for removed_gene in sorted(pg.loc[pg['import_sort']==1,'gene']):
    loo=pg.loc[pg['gene']!=removed_gene].copy()
    g=loo['import_sort']==1
    a=int((g & (loo['peptide_supported']==1)).sum())
    b=int((g & (loo['peptide_supported']==0)).sum())
    c=int((~g & (loo['peptide_supported']==1)).sum())
    d=int((~g & (loo['peptide_supported']==0)).sum())
    odds,p=fisher_exact([[a,b],[c,d]],alternative='greater')
    fit=firth_logistic(loo,'peptide_supported',['import_sort','log_max_dorf_length','log_ms_spectra','TransCODE_Phase1_log_non_dorf_count'])
    row=fit.loc[fit['term']=='import_sort'].iloc[0]
    loo_rows.append({
        'removed_gene':removed_gene,
        'remaining_import_supported':a,
        'remaining_import_hosts':a+b,
        'fisher_odds_ratio':odds,
        'fisher_p_one_sided':p,
        'adjusted_odds_ratio':row.odds_ratio,
        'adjusted_ci95_low':row.ci95_low,
        'adjusted_ci95_high':row.ci95_high,
        'adjusted_p_two_sided':row.p_two_sided,
    })
pd.DataFrame(loo_rows).to_csv(OUT/'conditional_peptide_leave_one_out.csv',index=False)

residual_rows=[]
for layer in layers:
    for aa in thresholds:
        y=gm[f'{layer}_has_dorf{aa}']==1
        residual=(gm['import_sort']==1)&(gm['core']==0)
        background=(gm['import_sort']==0)&(gm['core']==0)
        a=int((residual&y).sum())
        b=int((residual&~y).sum())
        c=int((background&y).sum())
        d=int((background&~y).sum())
        odds,p=fisher_exact([[a,b],[c,d]],alternative='greater')
        residual_rows.append({
            'layer':layer,
            'threshold_aa':aa,
            'residual_import_positive':a,
            'residual_import_n':a+b,
            'background_positive':c,
            'background_n':c+d,
            'odds_ratio':odds,
            'p_one_sided':p,
        })
pd.DataFrame(residual_rows).to_csv(OUT/'import_enrichment_excluding_tom_small_tim.csv',index=False)

pg.to_csv(OUT/'phase1_dorf_host_peptide_features.csv',index=False)
peptide_d.to_csv(OUT/'mitochondrial_peptide_supported_dorfs.csv',index=False)

support=pd.DataFrame({'gene':gm.gene,'core':gm.core,'import_sort':gm.import_sort})
support['phase1']=gm['TransCODE_Phase1_has_dorf10']
support['phase2']=gm['TransCODE_Phase2_Comprehensive_has_dorf10']
support['nuorfdb']=gm['nuORFdb_strict_has_dorf10']
support['catalog_support_count']=support[['phase1','phase2','nuorfdb']].sum(axis=1)
rec_rows=[]
for group in ['core','import_sort']:
    for cutoff in [1,2,3]:
        pos=set(support.loc[support.catalog_support_count>=cutoff,'gene'])
        groupgenes=set(support.loc[support[group]==1,'gene'])
        rest=universe-groupgenes
        a=len(groupgenes&pos);b=len(groupgenes-pos);c=len(rest&pos);d=len(rest-pos)
        odds,p=fisher_exact([[a,b],[c,d]],alternative='greater')
        rec_rows.append({'group':group,'minimum_catalogs':cutoff,'group_positive':a,'group_n':len(groupgenes),'background_positive':c,'background_n':len(rest),'odds_ratio':odds,'p_one_sided':p})
support.to_csv(OUT/'multicatalog_gene_support.csv',index=False)
pd.DataFrame(rec_rows).to_csv(OUT/'multicatalog_recurrence_enrichment.csv',index=False)

base='Protein import, sorting and homeostasis > Protein import and sorting'
module_sets={
    'TOM':set(meta.index[meta['tom']==1]),
    'small TIM':set(meta.index[meta['small_tim']==1]),
}
for terminal in ['Import motor','MIA40','OXA','Preprotein cleavage','SAM','TIM22 carrier pathway','TIM23 presequence pathway']:
    s=set()
    key=base+' > '+terminal
    for _,r in gm.iterrows():
        if key in str(r['MitoCarta3.0_MitoPathways']):
            s.add(r['gene'])
    module_sets[terminal]=s
module_rows=[]
for module,geneset in module_sets.items():
    for layer in layers:
        for aa in thresholds:
            c=f'{layer}_has_dorf{aa}'
            n=len(geneset); pos=int(gm.loc[gm.gene.isin(geneset),c].sum())
            count=int(gm.loc[gm.gene.isin(geneset),f'{layer}_dorf{aa}'].sum())
            module_rows.append({'module':module,'module_n':n,'layer':layer,'threshold_aa':aa,'positive_genes':pos,'fraction':pos/n if n else np.nan,'dorf_count':count})
pd.DataFrame(module_rows).to_csv(OUT/'import_module_saturation.csv',index=False)

summary={
    'global_pathway':global_table.iloc[0].to_dict(),
    'global_empirical_p':global_p,
    'peptide_import':pd.DataFrame(pep_rows).query("group=='import_sort'").iloc[0].to_dict(),
}
pd.Series(summary).to_json(OUT/'downstream_translatome_findings.json',indent=2)
