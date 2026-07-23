                      
from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import fisher_exact, norm, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.numdiff import approx_hess
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'raw'
OUT = ROOT / 'results'
OUT.mkdir(parents=True, exist_ok=True)
META_PATH = RAW / 'MitoCarta3.0_gene_metadata.csv'

TOM = ['TOMM5','TOMM6','TOMM7','TOMM20','TOMM22','TOMM34','TOMM40','TOMM40L','TOMM70']
SMALL_TIM = ['TIMM8A','TIMM8B','TIMM9','TIMM10','TIMM10B','TIMM13']
CORE = TOM + SMALL_TIM


def read_fasta(path: Path, phase: int) -> pd.DataFrame:
    rows = []
    header = None
    seq_parts: list[str] = []

    def flush() -> None:
        nonlocal header, seq_parts
        if header is None:
            return
        seq = ''.join(seq_parts).strip().upper().replace('*', '')
        first = header.split()[0]
        parts = first.split(':')
        if phase == 1:
            orf_id, gene = parts[0], parts[1]
            type_match = re.search(r'orf_biotype=([^ ]+)', header)
            pep_match = re.search(r'peptide_support=([^ ]+)', header)
            orf_type = type_match.group(1) if type_match else (parts[2] if len(parts) > 2 else '')
            pep = pep_match.group(1) if pep_match else None
        else:
            if len(parts) < 3:
                raise ValueError(f'Unexpected Phase 2 FASTA header: {header}')
            orf_id, gene, orf_type = parts[:3]
            pep = None
        rows.append({
            'orf_id': orf_id,
            'gene': gene,
            'orf_type': orf_type,
            'aa_len': len(seq),
            'sequence': seq,
            'peptide_support': pep,
        })

    with path.open() as handle:
        for line in handle:
            line = line.rstrip('\n')
            if line.startswith('>'):
                flush()
                header = line[1:]
                seq_parts = []
            else:
                seq_parts.append(line.strip())
        flush()
    return pd.DataFrame(rows)


def read_nuorfdb_fasta(path: Path, ann: pd.DataFrame) -> pd.DataFrame:
    id_to_gene = dict(zip(ann['ORF_ID_hg38'].astype(str), ann['geneName'].astype(str)))
    id_to_plot = dict(zip(ann['ORF_ID_hg38'].astype(str), ann['plotType'].astype(str)))
    id_to_refined = dict(zip(ann['ORF_ID_hg38'].astype(str), ann['refinedType'].astype(str)))
    rows = []
    header = None
    seq_parts: list[str] = []

    def flush() -> None:
        nonlocal header, seq_parts
        if header is None:
            return
        orf_id = header.split('|')[0].strip()
        gene = id_to_gene.get(orf_id)
        if gene is None:
            return
        seq = ''.join(seq_parts).strip().upper().replace('*', '')
        rows.append({
            'orf_id': orf_id,
            'gene': gene,
            'plot_type': id_to_plot.get(orf_id),
            'refined_type': id_to_refined.get(orf_id),
            'aa_len': len(seq),
            'sequence': seq,
        })

    with path.open() as handle:
        for line in handle:
            line = line.rstrip('\n')
            if line.startswith('>'):
                flush()
                header = line[1:]
                seq_parts = []
            else:
                seq_parts.append(line.strip())
        flush()
    return pd.DataFrame(rows)


def contingency_stats(group: set[str], positives: set[str], universe: set[str]) -> dict:
    group = set(group) & universe
    rest = universe - group
    a = len(group & positives)
    b = len(group - positives)
    c = len(rest & positives)
    d = len(rest - positives)
    odds, p = fisher_exact([[a, b], [c, d]], alternative='greater')
                                                                                 
    aa, bb, cc, dd = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    log_or = math.log((aa * dd) / (bb * cc))
    se = math.sqrt(1/aa + 1/bb + 1/cc + 1/dd)
    lo, hi = math.exp(log_or - 1.96*se), math.exp(log_or + 1.96*se)
    return {
        'group_n': len(group), 'group_positive': a, 'group_negative': b,
        'background_n': len(rest), 'background_positive': c, 'background_negative': d,
        'odds_ratio': odds, 'ci95_low_ha': lo, 'ci95_high_ha': hi,
        'fisher_p_one_sided': p,
        'group_fraction': a / len(group) if group else np.nan,
        'background_fraction': c / len(rest) if rest else np.nan,
    }


def firth_logistic(df: pd.DataFrame, outcome: str, predictors: list[str], max_iter: int = 500) -> pd.DataFrame:
    use = df[[outcome] + predictors].replace([np.inf, -np.inf], np.nan).dropna().copy()
    y = use[outcome].astype(float).to_numpy()
    X0 = use[predictors].astype(float)
    Xs = X0.copy()
    for col in predictors:
        vals = Xs[col].to_numpy(dtype=float)
        unique = np.unique(vals)
        if len(unique) > 2 or not np.all(np.isin(unique, [0.0, 1.0])):
            sd = np.std(vals, ddof=0)
            if sd > 0:
                Xs[col] = (vals - np.mean(vals)) / sd
    X = np.column_stack([np.ones(len(Xs)), Xs.to_numpy(dtype=float)])
    names = ['Intercept'] + predictors

    def pen_ll(beta: np.ndarray) -> float:
        eta = X @ beta
        p = np.clip(expit(eta), 1e-12, 1 - 1e-12)
        ll = np.sum(y * np.log(p) + (1-y) * np.log(1-p))
        w = p * (1-p)
        info = X.T @ (X * w[:, None])
        sign, logdet = np.linalg.slogdet(info + np.eye(info.shape[0]) * 1e-12)
        return ll + 0.5 * logdet if sign > 0 else -np.inf

    beta = np.zeros(X.shape[1])
    converged = False
    message = 'maximum iterations reached'
    for iteration in range(1, max_iter + 1):
        eta = X @ beta
        p = np.clip(expit(eta), 1e-10, 1 - 1e-10)
        w = p * (1-p)
        info = X.T @ (X * w[:, None])
        info_inv = np.linalg.pinv(info)
                                              
        h = w * np.sum((X @ info_inv) * X, axis=1)
        modified_score = X.T @ (y - p + h * (0.5 - p))
        step = info_inv @ modified_score
        max_step = np.max(np.abs(step))
        if max_step > 5:
            step *= 5 / max_step
        old_ll = pen_ll(beta)
        scale = 1.0
        candidate = beta + step
        while pen_ll(candidate) < old_ll and scale > 1e-8:
            scale *= 0.5
            candidate = beta + scale * step
        delta = candidate - beta
        beta = candidate
        if np.max(np.abs(delta)) < 1e-8:
            converged = True
            message = f'converged in {iteration} iterations'
            break

                                                                
    hess = -approx_hess(beta, lambda b: pen_ll(b))
    try:
        cov = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(hess)
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    z = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    pvals = 2 * norm.sf(np.abs(z))
    rows = []
    for name, coef, serr, zz, pp in zip(names, beta, se, z, pvals):
        rows.append({
            'term': name, 'coef': coef, 'se': serr, 'z': zz, 'p_two_sided': pp,
            'odds_ratio': math.exp(coef),
            'ci95_low': math.exp(coef - 1.96*serr),
            'ci95_high': math.exp(coef + 1.96*serr),
            'n': len(use), 'events': int(y.sum()), 'converged': converged,
            'optimizer_message': message,
        })
    return pd.DataFrame(rows)


def standard_logistic(df: pd.DataFrame, outcome: str, predictors: list[str]) -> pd.DataFrame:
    use = df[[outcome] + predictors].replace([np.inf, -np.inf], np.nan).dropna().copy()
    y = use[outcome].astype(float)
    X = use[predictors].astype(float).copy()
    for col in predictors:
        values = X[col].to_numpy(dtype=float)
        unique = np.unique(values)
        if len(unique) > 2 or not np.all(np.isin(unique, [0.0, 1.0])):
            sd = np.std(values, ddof=0)
            if sd > 0:
                X[col] = (values - np.mean(values)) / sd
    X = sm.add_constant(X, has_constant='add')
    try:
        fit = sm.Logit(y, X).fit(disp=False, maxiter=500)
        conf = fit.conf_int()
        rows = []
        for term in fit.params.index:
            coef = float(fit.params[term])
            rows.append({
                'term': term, 'coef': coef, 'se': float(fit.bse[term]),
                'p_two_sided': float(fit.pvalues[term]), 'odds_ratio': math.exp(coef),
                'ci95_low': math.exp(float(conf.loc[term, 0])),
                'ci95_high': math.exp(float(conf.loc[term, 1])),
                'n': int(fit.nobs), 'events': int(y.sum()), 'converged': bool(fit.mle_retvals.get('converged', False)),
                'error': '',
            })
        return pd.DataFrame(rows)
    except Exception as exc:
        return pd.DataFrame([{'term': term, 'error': str(exc), 'n': len(use), 'events': int(y.sum()), 'converged': False} for term in ['const'] + predictors])


def matched_permutation(df: pd.DataFrame, outcome: str, core_col: str, covariates: list[str],
                        n_iter: int = 200_000, pool_size: int = 80, seed: int = 20260722) -> dict:
    use = df[[outcome, core_col] + covariates].replace([np.inf, -np.inf], np.nan).dropna().copy()
    core_df = use[use[core_col] == 1].copy()
    controls = use[use[core_col] == 0].copy()
    all_cov = use[covariates].astype(float)
    means = all_cov.mean()
    sds = all_cov.std(ddof=0).replace(0, 1)
    core_z = (core_df[covariates].astype(float) - means) / sds
    ctrl_z = (controls[covariates].astype(float) - means) / sds
    ctrl_mat = ctrl_z.to_numpy()
    ctrl_y = controls[outcome].to_numpy(dtype=np.int8)
    pool_outcomes = []
    for _, row in core_z.iterrows():
        dist = np.sum((ctrl_mat - row.to_numpy())**2, axis=1)
        near_pos = np.argsort(dist)[:min(pool_size, len(ctrl_y))]
        pool_outcomes.append(ctrl_y[near_pos])

    rng = np.random.default_rng(seed)
    counts = np.zeros(n_iter, dtype=np.int16)
                                                                               
                                                                      
    for pool_y in pool_outcomes:
        counts += pool_y[rng.integers(0, len(pool_y), size=n_iter)]
    observed = int(core_df[outcome].sum())
    p = (1 + int(np.sum(counts >= observed))) / (n_iter + 1)
    return {
        'observed_core_positive': observed,
        'core_n': len(core_df),
        'null_mean': float(np.mean(counts)),
        'null_sd': float(np.std(counts, ddof=1)),
        'null_95_low': float(np.quantile(counts, 0.025)),
        'null_95_high': float(np.quantile(counts, 0.975)),
        'empirical_p_one_sided': p,
        'iterations': n_iter,
        'pool_size': pool_size,
        'sampling': 'nearest-neighbour pools with replacement',
        'covariates': ','.join(covariates),
    }


def pathway_terms(pathway_string: object) -> set[str]:
    if pd.isna(pathway_string) or str(pathway_string).strip() in {'', '0', 'nan'}:
        return set()
    out: set[str] = set()
    for full in str(pathway_string).split('|'):
        full = full.strip()
        if not full:
            continue
        parts = [p.strip() for p in full.split('>')]
        for k in range(1, len(parts)+1):
            out.add(' > '.join(parts[:k]))
    return out


def main() -> None:
    meta = pd.read_csv(META_PATH)
    meta = meta[['gene','protein_length','ms_spectra','MitoCarta3.0_MitoPathways']].drop_duplicates('gene').copy()
    meta['core'] = meta['gene'].isin(CORE).astype(int)
    meta['tom'] = meta['gene'].isin(TOM).astype(int)
    meta['small_tim'] = meta['gene'].isin(SMALL_TIM).astype(int)
    meta['import_sort'] = meta['MitoCarta3.0_MitoPathways'].fillna('').str.contains('Protein import and sorting', regex=False).astype(int)
    meta['log_protein_length'] = np.log1p(meta['protein_length'].fillna(meta['protein_length'].median()))
    meta['log_ms_spectra'] = np.log1p(meta['ms_spectra'].fillna(0))
    universe = set(meta['gene'])

    p1 = read_fasta(RAW / 'Ribo-seq_ORFs.all.faa', 1)
    p2c = read_fasta(RAW / 'Ribo-seq_ORFs.comprehensive.faa', 2)
    p2p = read_fasta(RAW / 'Ribo-seq_ORFs.primary.faa', 2)
    for df in (p1, p2c, p2p):
        df['in_mitocarta'] = df['gene'].isin(universe)

    nu = pd.read_excel(RAW / 'nuORFdb_v1.2_annotations.xlsx')
    nu['geneName'] = nu['geneName'].astype(str)
    nu['aa_len_annot'] = nu['ORF_length'] / 3.0
    nu_mito = nu[nu['geneName'].isin(universe)].copy()

                                                   
    layer_defs = {
        'TransCODE_Phase1': (p1, 'orf_type', {'dORF'}),
        'TransCODE_Phase2_Comprehensive': (p2c, 'orf_type', {'dORF'}),
        'TransCODE_Phase2_Primary': (p2p, 'orf_type', {'dORF'}),
    }
    gene_matrix = meta.copy()
    for layer, (df, type_col, dorf_types) in layer_defs.items():
        mito = df[df['gene'].isin(universe)].copy()
        for aa in (10,20,30):
            d = mito[mito[type_col].isin(dorf_types) & (mito['aa_len'] >= aa)]
            counts = d.groupby('gene').size()
            gene_matrix[f'{layer}_dorf{aa}'] = gene_matrix['gene'].map(counts).fillna(0).astype(int)
            gene_matrix[f'{layer}_has_dorf{aa}'] = (gene_matrix[f'{layer}_dorf{aa}'] > 0).astype(int)
        non = mito[~mito[type_col].isin(dorf_types)]
        nc = non.groupby('gene').size()
        gene_matrix[f'{layer}_non_dorf_count'] = gene_matrix['gene'].map(nc).fillna(0).astype(int)
        gene_matrix[f'{layer}_log_non_dorf_count'] = np.log1p(gene_matrix[f'{layer}_non_dorf_count'])

                                                                        
    for label, types in {
        'nuORFdb_strict': {"3' dORF"},
        'nuORFdb_with_overlap': {"3' dORF", "3' Overlap dORF"},
    }.items():
        for aa in (10,20,30):
            d = nu_mito[nu_mito['plotType'].isin(types) & (nu_mito['ORF_length'] >= aa*3)]
            counts = d.groupby('geneName').size()
            gene_matrix[f'{label}_dorf{aa}'] = gene_matrix['gene'].map(counts).fillna(0).astype(int)
            gene_matrix[f'{label}_has_dorf{aa}'] = (gene_matrix[f'{label}_dorf{aa}'] > 0).astype(int)
        non = nu_mito[~nu_mito['plotType'].isin(types)]
        nc = non.groupby('geneName').size()
        gene_matrix[f'{label}_non_dorf_count'] = gene_matrix['gene'].map(nc).fillna(0).astype(int)
        gene_matrix[f'{label}_log_non_dorf_count'] = np.log1p(gene_matrix[f'{label}_non_dorf_count'])

                                                                             
                                                                           
    tx_counts = nu_mito.groupby('geneName')['transId'].nunique()
    gene_matrix['nuorfdb_transcript_count'] = gene_matrix['gene'].map(tx_counts).fillna(0).astype(int)
    gene_matrix['nuorfdb_log_transcript_count'] = np.log1p(gene_matrix['nuorfdb_transcript_count'])

    gene_matrix.to_csv(OUT / 'gene_feature_matrix.csv', index=False)

                                                        
    modules = {
        'TOM_plus_small_TIM': set(CORE),
        'TOM': set(TOM),
        'small_TIM': set(SMALL_TIM),
    }
    import_genes = set(meta.loc[meta['MitoCarta3.0_MitoPathways'].fillna('').str.contains('Protein import and sorting', regex=False), 'gene'])
    modules['Protein_import_and_sorting'] = import_genes
    enrich_rows = []
    outcome_cols = [c for c in gene_matrix.columns if '_has_dorf' in c]
    for col in outcome_cols:
        positives = set(gene_matrix.loc[gene_matrix[col] == 1, 'gene'])
        for module, genes in modules.items():
            row = {'layer_outcome': col, 'module': module}
            row.update(contingency_stats(genes, positives, universe))
            enrich_rows.append(row)
    enrichment = pd.DataFrame(enrich_rows)
    enrichment['fdr_bh_all'] = multipletests(enrichment['fisher_p_one_sided'], method='fdr_bh')[1]
    enrichment.to_csv(OUT / 'layer_enrichment.csv', index=False)

                                                                                              
    model_rows = []
    model_specs = [
        ('TransCODE_Phase2_Comprehensive_core', 'TransCODE_Phase2_Comprehensive_has_dorf10',
         ['core','log_protein_length','log_ms_spectra','TransCODE_Phase2_Comprehensive_log_non_dorf_count']),
        ('TransCODE_Phase2_Comprehensive_import', 'TransCODE_Phase2_Comprehensive_has_dorf10',
         ['import_sort','log_protein_length','log_ms_spectra','TransCODE_Phase2_Comprehensive_log_non_dorf_count']),
        ('nuORFdb_strict_core', 'nuORFdb_strict_has_dorf10',
         ['core','log_protein_length','log_ms_spectra','nuORFdb_strict_log_non_dorf_count',
          'nuorfdb_log_transcript_count']),
        ('nuORFdb_strict_import', 'nuORFdb_strict_has_dorf10',
         ['import_sort','log_protein_length','log_ms_spectra','nuORFdb_strict_log_non_dorf_count',
          'nuorfdb_log_transcript_count']),
        ('nuORFdb_with_overlap_core', 'nuORFdb_with_overlap_has_dorf10',
         ['core','log_protein_length','log_ms_spectra','nuORFdb_with_overlap_log_non_dorf_count',
          'nuorfdb_log_transcript_count']),
        ('TransCODE_Phase2_Primary_core', 'TransCODE_Phase2_Primary_has_dorf10',
         ['core','log_protein_length','log_ms_spectra','TransCODE_Phase2_Primary_log_non_dorf_count']),
    ]
    for spec_name, outcome, predictors in model_specs:
        fit = firth_logistic(gene_matrix[[outcome] + predictors], outcome, predictors)
        fit.insert(0, 'model', spec_name)
        fit.insert(1, 'outcome', outcome)
        model_rows.append(fit)
    models = pd.concat(model_rows, ignore_index=True)
    models.to_csv(OUT / 'opportunity_adjusted_firth_models.csv', index=False)

                                                                                      
    perm_specs = [
        ('TransCODE_Phase2_Comprehensive_core','TransCODE_Phase2_Comprehensive_has_dorf10','core',
         ['log_protein_length','log_ms_spectra','TransCODE_Phase2_Comprehensive_log_non_dorf_count']),
        ('TransCODE_Phase2_Comprehensive_import','TransCODE_Phase2_Comprehensive_has_dorf10','import_sort',
         ['log_protein_length','log_ms_spectra','TransCODE_Phase2_Comprehensive_log_non_dorf_count']),
        ('nuORFdb_strict_core','nuORFdb_strict_has_dorf10','core',
         ['log_protein_length','log_ms_spectra','nuORFdb_strict_log_non_dorf_count','nuorfdb_log_transcript_count']),
        ('nuORFdb_strict_import','nuORFdb_strict_has_dorf10','import_sort',
         ['log_protein_length','log_ms_spectra','nuORFdb_strict_log_non_dorf_count','nuorfdb_log_transcript_count']),
    ]
    perm_rows = []
    for spec_name, outcome, group_col, covs in perm_specs:
        res = matched_permutation(gene_matrix[[outcome,group_col]+covs], outcome, group_col, covs,
                                  n_iter=200_000, pool_size=80)
        res['model'] = spec_name
        res['group_indicator'] = group_col
        perm_rows.append(res)
    pd.DataFrame(perm_rows).to_csv(OUT / 'matched_permutation.csv', index=False)

                                                                   
    threshold_model_rows = []
    threshold_perm_rows = []
    threshold_layers = [
        ('TransCODE_Phase2_Comprehensive',
         ['log_protein_length','log_ms_spectra','TransCODE_Phase2_Comprehensive_log_non_dorf_count']),
        ('nuORFdb_strict',
         ['log_protein_length','log_ms_spectra','nuORFdb_strict_log_non_dorf_count','nuorfdb_log_transcript_count']),
    ]
    for layer, covs in threshold_layers:
        for aa in (10, 20, 30):
            outcome = f'{layer}_has_dorf{aa}'
            for group_col in ('core','import_sort','tom','small_tim'):
                predictors = [group_col] + covs
                fit = firth_logistic(gene_matrix[[outcome] + predictors], outcome, predictors)
                focus = fit[fit['term'] == group_col].copy()
                focus['layer'] = layer
                focus['threshold_aa'] = aa
                focus['group'] = group_col
                focus['covariates'] = ','.join(covs)
                threshold_model_rows.append(focus)
            for group_col in ('core','import_sort'):
                res = matched_permutation(gene_matrix[[outcome, group_col] + covs], outcome, group_col, covs,
                                          n_iter=200_000, pool_size=80)
                res.update({'layer': layer, 'threshold_aa': aa, 'group': group_col})
                threshold_perm_rows.append(res)
    threshold_models = pd.concat(threshold_model_rows, ignore_index=True)
    threshold_models.to_csv(OUT / 'threshold_adjusted_models.csv', index=False)
    pd.DataFrame(threshold_perm_rows).to_csv(OUT / 'threshold_matched_permutation.csv', index=False)

                                                                                                     
    standard_rows = []
    for layer, covs in threshold_layers:
        for aa in (10, 20, 30):
            outcome = f'{layer}_has_dorf{aa}'
            for group_col in ('core', 'import_sort'):
                predictors = [group_col] + covs
                fit = standard_logistic(gene_matrix[[outcome] + predictors], outcome, predictors)
                focus = fit[fit['term'] == group_col].copy()
                focus['layer'] = layer
                focus['threshold_aa'] = aa
                focus['group'] = group_col
                focus['covariates'] = ','.join(covs)
                standard_rows.append(focus)
    pd.concat(standard_rows, ignore_index=True).to_csv(OUT / 'standard_logistic_crosscheck.csv', index=False)

                           
    type_rows = []
    for layer, df, type_col, length_col, gene_col in [
        ('TransCODE_Phase2_Comprehensive', p2c[p2c['gene'].isin(universe)], 'orf_type', 'aa_len', 'gene'),
        ('nuORFdb', nu_mito, 'plotType', 'aa_len_annot', 'geneName'),
    ]:
        for typ, sub in df[df[length_col] >= 10].groupby(type_col):
            positives = set(sub[gene_col])
            row = {'layer': layer, 'orf_type': typ}
            row.update(contingency_stats(set(CORE), positives, universe))
            type_rows.append(row)
    specificity = pd.DataFrame(type_rows)
    specificity['fdr_bh_within_layer'] = specificity.groupby('layer')['fisher_p_one_sided'].transform(
        lambda x: multipletests(x, method='fdr_bh')[1]
    )
    specificity.to_csv(OUT / 'orf_type_specificity.csv', index=False)

                                                                            
    pathway_to_genes: dict[str, set[str]] = defaultdict(set)
    for row in meta.itertuples(index=False):
        for term in pathway_terms(row.MitoCarta3_0_MitoPathways if hasattr(row, 'MitoCarta3_0_MitoPathways') else getattr(row, '_3')):
            pathway_to_genes[term].add(row.gene)
                                                              
    if not pathway_to_genes:
        for _, row in meta.iterrows():
            for term in pathway_terms(row['MitoCarta3.0_MitoPathways']):
                pathway_to_genes[term].add(row['gene'])
    pathway_to_genes['CUSTOM: TOM plus small TIM'] = set(CORE)
    pathway_to_genes['CUSTOM: small TIM'] = set(SMALL_TIM)
    path_rows = []
    for layer, outcome in [
        ('TransCODE_Phase2_Comprehensive','TransCODE_Phase2_Comprehensive_has_dorf10'),
        ('nuORFdb_strict','nuORFdb_strict_has_dorf10'),
        ('nuORFdb_with_overlap','nuORFdb_with_overlap_has_dorf10')]:
        positives = set(gene_matrix.loc[gene_matrix[outcome] == 1, 'gene'])
        local = []
        for term, genes in pathway_to_genes.items():
            if len(genes) < 5:
                continue
            st = contingency_stats(genes, positives, universe)
            local.append({'layer': layer, 'pathway': term, **st})
        local_df = pd.DataFrame(local).sort_values(['fisher_p_one_sided','odds_ratio'], ascending=[True,False])
        local_df['rank'] = np.arange(1, len(local_df)+1)
        local_df['fdr_bh'] = multipletests(local_df['fisher_p_one_sided'], method='fdr_bh')[1]
        path_rows.append(local_df)
    pathways = pd.concat(path_rows, ignore_index=True)
    pathways.to_csv(OUT / 'pathway_ranks.csv', index=False)

    path_all_rows = []
    for layer in ('TransCODE_Phase2_Comprehensive', 'nuORFdb_strict'):
        for aa in (10, 20, 30):
            outcome = f'{layer}_has_dorf{aa}'
            positives = set(gene_matrix.loc[gene_matrix[outcome] == 1, 'gene'])
            local = []
            for term, genes in pathway_to_genes.items():
                if len(genes) < 5:
                    continue
                st = contingency_stats(genes, positives, universe)
                local.append({'layer': layer, 'threshold_aa': aa, 'pathway': term, **st})
            local_df = pd.DataFrame(local).sort_values(['fisher_p_one_sided','odds_ratio'], ascending=[True,False])
            local_df['rank'] = np.arange(1, len(local_df)+1)
            local_df['fdr_bh'] = multipletests(local_df['fisher_p_one_sided'], method='fdr_bh')[1]
            path_all_rows.append(local_df)
    pd.concat(path_all_rows, ignore_index=True).to_csv(OUT / 'pathway_ranks_all_thresholds.csv', index=False)

                                                      
    comp = p2c.copy()
    prim_ids = set(p2p['orf_id'])
    comp['retained_primary'] = comp['orf_id'].isin(prim_ids)
    comp['is_core'] = comp['gene'].isin(CORE)
    retention_rows = []
    for scope_name, scope in {
        'all_ORFs': comp,
        'all_dORFs': comp[comp['orf_type'] == 'dORF'],
        'MitoCarta_dORFs': comp[(comp['orf_type'] == 'dORF') & comp['gene'].isin(universe)],
        'core_dORFs': comp[(comp['orf_type'] == 'dORF') & comp['is_core']],
        'noncore_MitoCarta_dORFs': comp[(comp['orf_type'] == 'dORF') & comp['gene'].isin(universe) & ~comp['is_core']],
    }.items():
        retention_rows.append({
            'scope': scope_name, 'n_comprehensive': len(scope),
            'n_retained_primary': int(scope['retained_primary'].sum()),
            'retention_fraction': float(scope['retained_primary'].mean()) if len(scope) else np.nan,
        })
                                                            
    core_d = comp[(comp['orf_type']=='dORF') & comp['gene'].isin(CORE)]
    other_d = comp[(comp['orf_type']=='dORF') & comp['gene'].isin(universe - set(CORE))]
    a = int(core_d['retained_primary'].sum()); b = len(core_d)-a
    c = int(other_d['retained_primary'].sum()); d = len(other_d)-c
    odds, p2 = fisher_exact([[a,b],[c,d]], alternative='two-sided')
    retention_rows.append({'scope':'core_vs_noncore_MitoCarta_dORFs_comparison','n_comprehensive':len(core_d)+len(other_d),
                           'n_retained_primary':a+c,'retention_fraction':np.nan,'odds_ratio':odds,'fisher_p_two_sided':p2,
                           'core_retained':a,'core_total':len(core_d),'other_retained':c,'other_total':len(other_d)})
    pd.DataFrame(retention_rows).to_csv(OUT / 'primary_retention.csv', index=False)
    mw = mannwhitneyu(core_d['aa_len'], other_d['aa_len'], alternative='two-sided')
    retention_orfs = pd.concat([core_d, other_d], ignore_index=True).copy()
    retention_orfs['core'] = retention_orfs['is_core'].astype(int)
    retention_orfs['log_aa_len'] = np.log1p(retention_orfs['aa_len'])
    retention_orfs['retained'] = retention_orfs['retained_primary'].astype(int)
    ret_fit = firth_logistic(retention_orfs[['retained','core','log_aa_len']], 'retained', ['core','log_aa_len'])
    ret_fit['core_median_aa'] = float(core_d['aa_len'].median())
    ret_fit['other_median_aa'] = float(other_d['aa_len'].median())
    ret_fit['mannwhitney_p_two_sided'] = float(mw.pvalue)
    ret_fit.to_csv(OUT / 'primary_retention_length_model.csv', index=False)

                                                                                
    s7 = pd.read_excel(RAW / 'TransCODE_Table_S7.xlsx', sheet_name='Table S7')
    mito_s7 = s7[s7['gene_name'].isin(universe)].copy()
    host_universe = set(mito_s7['gene_name'])
    dorf_hosts = set(mito_s7.loc[mito_s7['orf_biotype'] == 'dORF', 'gene_name'])
    peptide_rows = []
    for module, genes in modules.items():
        row = {'module': module, 'host_universe_n': len(host_universe)}
        row.update(contingency_stats(set(genes), dorf_hosts, host_universe))
        peptide_rows.append(row)
    pd.DataFrame(peptide_rows).to_csv(OUT / 'peptide_supported_enrichment.csv', index=False)

                                                                    
    nu_fa = read_nuorfdb_fasta(RAW / 'PA_nuORFdb_v1.2_protein.fasta', nu)
    nu_d = nu_fa[nu_fa['plot_type'].isin(["3' dORF", "3' Overlap dORF"])].copy()
    nu_seq_by_gene = nu_d.groupby('gene')['sequence'].apply(set).to_dict()
    seq_rows = []
    for source, df in [('Phase1', p1), ('Phase2_Comprehensive', p2c), ('Phase2_Primary', p2p)]:
        for row in df[(df['orf_type']=='dORF') & df['gene'].isin(CORE)].itertuples(index=False):
            nu_seqs = nu_seq_by_gene.get(row.gene, set())
            exact = row.sequence in nu_seqs
                                                                                      
            contained = any(row.sequence in s or s in row.sequence for s in nu_seqs)
            seq_rows.append({
                'source': source, 'gene': row.gene, 'orf_id': row.orf_id,
                'aa_len': row.aa_len, 'sequence': row.sequence,
                'nuorfdb_exact_match': exact, 'nuorfdb_containment_match': contained,
                'nuorfdb_gene_dorf_count': len(nu_seqs),
            })
    seq_df = pd.DataFrame(seq_rows)
    seq_df.to_csv(OUT / 'sequence_concordance.csv', index=False)

                                                                               
    all_gene_rows = []
    phase2_mito_d = p2c[(p2c['orf_type'] == 'dORF') & p2c['gene'].isin(universe)].copy()
    for gene, sub in phase2_mito_d.groupby('gene'):
        source_seqs = set(sub['sequence'])
        target_seqs = nu_seq_by_gene.get(gene, set())
        exact = any(seq in target_seqs for seq in source_seqs)
        contained = any(a in b or b in a for a in source_seqs for b in target_seqs)
        all_gene_rows.append({
            'gene': gene,
            'core': int(gene in CORE),
            'phase2_dorf_count': len(sub),
            'nuorfdb_dorf_count': len(target_seqs),
            'nuorfdb_gene_dorf': int(bool(target_seqs)),
            'exact_sequence_match': int(exact),
            'containment_sequence_match': int(contained),
        })
    cross_gene = pd.DataFrame(all_gene_rows)
    cross_gene.to_csv(OUT / 'cross_catalog_gene_concordance.csv', index=False)

    cross_stats = []
    phase2_hosts = set(cross_gene['gene'])
    for outcome in ('nuorfdb_gene_dorf', 'exact_sequence_match', 'containment_sequence_match'):
        positives = set(cross_gene.loc[cross_gene[outcome] == 1, 'gene'])
        row = {'outcome': outcome}
        row.update(contingency_stats(set(CORE), positives, phase2_hosts))
        cross_stats.append(row)
    pd.DataFrame(cross_stats).to_csv(OUT / 'cross_catalog_concordance_enrichment.csv', index=False)

                           
    core_rows = []
    s7_d = s7[(s7['orf_biotype']=='dORF') & s7['gene_name'].isin(CORE)]
    s7_by_gene = s7_d.groupby('gene_name').agg(
        peptide_dorf_count=('Ribo-Seq_ORF','nunique'),
        peptide_psm=('n_psms','sum'),
        peptide_best_tier=('Final.tier.for.level.of.evidence', lambda x: '; '.join(sorted(set(map(str,x))))),
        peptide_riboseq_sources=('Riboseq_data_source', lambda x: '; '.join(sorted(set(map(str,x.dropna()))))),
    )
    for gene in CORE:
        r = gene_matrix.loc[gene_matrix['gene']==gene].iloc[0]
        nsub = nu_mito[(nu_mito['geneName']==gene) & nu_mito['plotType'].isin(["3' dORF"])]
        core_rows.append({
            'gene': gene, 'module': 'TOM' if gene in TOM else 'small_TIM',
            'phase1_dorf10': int(r['TransCODE_Phase1_has_dorf10']),
            'phase2_comprehensive_dorf10': int(r['TransCODE_Phase2_Comprehensive_has_dorf10']),
            'phase2_primary_dorf10': int(r['TransCODE_Phase2_Primary_has_dorf10']),
            'nuorfdb_strict_dorf10': int(r['nuORFdb_strict_has_dorf10']),
            'nuorfdb_strict_max_aa': float(nsub['aa_len_annot'].max()) if len(nsub) else 0,
            'nuorfdb_strict_count': int(len(nsub)),
            'peptide_supported_dorf': int(gene in set(s7_d['gene_name'])),
            'peptide_dorf_count': int(s7_by_gene.loc[gene,'peptide_dorf_count']) if gene in s7_by_gene.index else 0,
            'peptide_psm': float(s7_by_gene.loc[gene,'peptide_psm']) if gene in s7_by_gene.index else 0,
            'peptide_best_tier': s7_by_gene.loc[gene,'peptide_best_tier'] if gene in s7_by_gene.index else '',
            'exact_sequence_match_nuorfdb': int(seq_df[(seq_df['gene']==gene) & seq_df['nuorfdb_exact_match']].shape[0] > 0),
            'containment_sequence_match_nuorfdb': int(seq_df[(seq_df['gene']==gene) & seq_df['nuorfdb_containment_match']].shape[0] > 0),
        })
    evidence = pd.DataFrame(core_rows)
    evidence['translated_in_any_riboseq_catalog'] = evidence[['phase1_dorf10','phase2_comprehensive_dorf10','nuorfdb_strict_dorf10']].max(axis=1)
    evidence['catalog_support_count'] = evidence[['phase1_dorf10','phase2_comprehensive_dorf10','nuorfdb_strict_dorf10']].sum(axis=1)
    evidence.to_csv(OUT / 'core_gene_evidence_matrix.csv', index=False)

                                            
    def enr(layer_outcome: str, module: str='TOM_plus_small_TIM') -> pd.Series:
        return enrichment[(enrichment.layer_outcome==layer_outcome)&(enrichment.module==module)].iloc[0]
    core_model = models[(models['model']=='nuORFdb_strict_core') & (models['term']=='core')].iloc[0]
    import_model = models[(models['model']=='nuORFdb_strict_import') & (models['term']=='import_sort')].iloc[0]
    comp_model = models[(models['model']=='TransCODE_Phase2_Comprehensive_core') & (models['term']=='core')].iloc[0]
    path_focus = pathways[pathways['pathway'].isin(['CUSTOM: TOM plus small TIM','Protein import, sorting and homeostasis > Protein import and sorting','Protein import, sorting and homeostasis > Protein import and sorting > TOM'])]
    key = {
        'core_genes': CORE,
        'phase2_comprehensive_core_positive_10aa': int(evidence['phase2_comprehensive_dorf10'].sum()),
        'nuorfdb_strict_core_positive_10aa': int(evidence['nuorfdb_strict_dorf10'].sum()),
        'riboseq_union_core_positive_10aa': int(evidence['translated_in_any_riboseq_catalog'].sum()),
        'only_core_gene_without_downstream_ORF_in_nuorfdb': evidence.loc[evidence['nuorfdb_strict_dorf10']==0,'gene'].tolist(),
        'peptide_supported_core_genes': int(evidence['peptide_supported_dorf'].sum()),
        'phase2_comprehensive_enrichment': enr('TransCODE_Phase2_Comprehensive_has_dorf10').to_dict(),
        'nuorfdb_strict_enrichment': enr('nuORFdb_strict_has_dorf10').to_dict(),
        'nuorfdb_strict_firth_core': core_model.to_dict(),
        'phase2_comprehensive_firth_core': comp_model.to_dict(),
        'nuorfdb_strict_firth_import': import_model.to_dict(),
        'sequence_exact_match_genes': sorted(seq_df.loc[seq_df['nuorfdb_exact_match'],'gene'].unique().tolist()),
        'sequence_containment_match_genes': sorted(seq_df.loc[seq_df['nuorfdb_containment_match'],'gene'].unique().tolist()),
        'pathway_focus': path_focus[['layer','pathway','rank','group_positive','group_n','odds_ratio','fisher_p_one_sided','fdr_bh']].to_dict(orient='records'),
    }
    with (OUT / 'key_findings.json').open('w') as handle:
        json.dump(key, handle, indent=2, default=lambda x: float(x) if isinstance(x, (np.floating, np.integer)) else str(x))

    print(json.dumps(key, indent=2, default=str))


if __name__ == '__main__':
    main()
