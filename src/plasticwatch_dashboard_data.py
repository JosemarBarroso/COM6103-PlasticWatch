"""Validated data loading and pure analytical helpers for the Phase 6 dashboard.
No Streamlit/Plotly imports: the calculations can be unit tested independently.
"""
from pathlib import Path
import numpy as np
import pandas as pd

TOTAL = "pollution_t"
PC = "pollution_kg_per_capita"
WASTE = "waste_generated_t"
WASTE_PC = "waste_generated_kg_per_capita"
SOURCE = "uncollected_waste_pollution_t"
GDP = "gdp_per_capita_usd_2015"
INTENSITY = "pollution_as_pct_of_waste"
SHARE = "uncollected_share_of_pollution_pct"
REGIONS = ["Africa", "Americas", "Asia", "Europe", "Oceania", "Unclassified"]
METRICS = {
    TOTAL: ("Plastic pollution", "tonnes/year"),
    PC: ("Pollution per person", "kg/person/year"),
    WASTE: ("Plastic waste generated", "tonnes/year"),
    WASTE_PC: ("Waste generated per person", "kg/person/year"),
    SOURCE: ("Pollution from uncollected waste", "tonnes/year"),
    GDP: ("GDP per capita", "constant 2015 US$/person"),
    INTENSITY: ("Pollution / waste generated", "%"),
    SHARE: ("Uncollected source / pollution", "%"),
}
# Every table used by the dashboard is tied to a preceding notebook.
FILES = {
    "full": "plastic_pollution_eda_2020.csv",
    "gdp": "plastic_pollution_gdp_eda_2020.csv",
    "kpis": "eda/included_area_kpis.csv",
    "regional_test": "statistics/regional_omnibus_test.csv",
    "pairwise": "statistics/regional_pairwise_tests.csv",
    "spearman": "statistics/spearman_hypotheses.csv",
    "models": "statistics/regression_model_comparison.csv",
    "coef": "statistics/regression_coefficients.csv",
    "elasticities": "statistics/primary_elasticities.csv",
    "diag": "statistics/regression_diagnostics.csv",
    "vif": "statistics/multicollinearity_vif.csv",
    "sensitivity_coef": "statistics/coefficient_sensitivity.csv",
    "holdout": "statistics/leave_region_out_validation.csv",
    "coverage": "statistics/statistical_coverage_by_region.csv",
    "missingness": "statistics/statistical_gdp_missingness.csv",
    "stats_validation": "statistics/statistical_validation.csv",
    "eda_validation": "eda/eda_validation.csv",
    "assumptions": "simulation/scenario_assumptions.csv",
    "sim_baseline": "simulation/simulation_baseline.csv",
    "scenario": "simulation/monte_carlo_scenario_summary.csv",
    "draws": "simulation/monte_carlo_draws.csv",
    "sim_sensitivity": "simulation/simulation_sensitivity.csv",
    "sim_validation": "simulation/simulation_validation.csv",
}
REQUIRED = {
    "full": ["entity","code","year","region","has_valid_gdp",TOTAL,PC,WASTE,WASTE_PC,SOURCE,GDP,INTENSITY,SHARE],
    "gdp": ["entity","code","year","region","has_valid_gdp",TOTAL,PC,WASTE,WASTE_PC,SOURCE,GDP,INTENSITY,SHARE],
    "kpis": ["reference_year","included_countries_and_territories","total_pollution_t_included_areas","total_uncollected_pollution_t_included_areas"],
    "regional_test": ["n","H","df","p_value","rank_effect_estimate","reject_at_0_05"],
    "pairwise": ["region_a","region_b","p_holm","rank_biserial_a_vs_b","reject_at_0_05"],
    "spearman": ["relationship","n","spearman_rho","ci95_low_pointwise","ci95_high_pointwise","p_holm","reject_at_0_05"],
    "models": ["model","n","adj_r2_log","aic_log","r2_log","rmse_log_in_sample","sample"],
    "coef": ["model","term","coefficient","ci95_low","ci95_high","p_nominal"],
    "elasticities": ["term","pct_change_for_10pct_higher","pct_change_ci_low","pct_change_ci_high"],
    "diag": ["breusch_pagan_p_nominal","flagged_cook_n","max_vif"],
    "vif": ["term","vif"],
    "sensitivity_coef": ["analysis","term","coefficient","ci95_low","ci95_high"],
    "holdout": ["held_out_region","n_test","model_rmse_log","baseline_rmse_log"],
    "coverage": ["region","environmental_n","matched_gdp_n","gdp_coverage_pct"],
    "missingness": ["has_valid_gdp","n","median_pollution_kg_pc","share_of_included_pollution_pct"],
    "stats_validation": ["check","passed"],
    "eda_validation": ["check","passed"],
    "assumptions": ["scenario","minimum_rate","mode_rate","maximum_rate"],
    "sim_baseline": ["included_areas","total_pollution_t","uncollected_pollution_t","reference_year"],
    "scenario": ["scenario","n_draws","avoided_mean_t","avoided_p025_t","avoided_p975_t","remaining_mean_t","mean_total_reduction_pct","prob_avoided_ge_10m_conditional"],
    "draws": ["scenario","draw_id","effectiveness_rate","avoided_pollution_t","remaining_pollution_t"],
    "sim_sensitivity": ["assumption","mean_avoided_t","p025_avoided_t","p975_avoided_t","prob_avoided_ge_10m_conditional"],
    "sim_validation": ["check","passed"],
}

def file_signature(root):
    """File modification times and sizes ensure cache invalidates after a notebook rerun."""
    base = Path(root)/"data"/"processed"
    missing = [str(base/rel) for rel in FILES.values() if not (base/rel).is_file()]
    if missing:
        raise FileNotFoundError("Missing notebook exports. Run Phases 3–5 first:\n" + "\n".join(missing))
    return tuple((key, (base/rel).stat().st_mtime_ns, (base/rel).stat().st_size)
                 for key,rel in FILES.items())

def validate_tables(t):
    """Reject incomplete/inconsistent exports rather than silently substitute values."""
    for k, required in REQUIRED.items():
        if k not in t or not set(required).issubset(t[k].columns):
            raise ValueError(f"Invalid or missing table: {k}. Rerun the relevant notebook.")
        if t[k].empty and k != "pairwise":
            raise ValueError(f"Empty table: {k}")
    full,gdp = t["full"],t["gdp"]
    for f in (full,gdp):
        if f.code.duplicated().any() or not f.year.eq(2020).all():
            raise ValueError("Duplicate area codes or unexpected reference year.")
        cols=[TOTAL,PC,WASTE,WASTE_PC,SOURCE]
        if not np.isfinite(f[cols].to_numpy(float)).all() or f[cols].lt(0).any().any():
            raise ValueError("Invalid primary data values.")
        if f[["entity","code","region"]].isna().any().any() or not f.region.isin(REGIONS).all():
            raise ValueError("Invalid area identifiers or regions.")
        if f[SOURCE].gt(f[TOTAL]).any():
            raise ValueError("Uncollected source exceeds total pollution.")
        if not f.has_valid_gdp.isin([True,False]).all() or not f.has_valid_gdp.eq(f[GDP].notna()).all():
            raise ValueError("Inconsistent GDP availability flags.")
    exp=full.loc[full.has_valid_gdp].sort_values("code").reset_index(drop=True)
    act=gdp.sort_values("code").reset_index(drop=True)
    pd.testing.assert_frame_equal(exp[REQUIRED["gdp"]],act[REQUIRED["gdp"]],check_dtype=False,check_exact=False)
    if not np.isfinite(gdp[GDP].to_numpy(float)).all() or not gdp[GDP].gt(0).all():
        raise ValueError("GDP-matched sample contains invalid GDP.")
    for k in ["eda_validation","stats_validation","sim_validation"]:
        if not t[k].passed.astype(str).str.lower().eq("true").all():
            raise ValueError(f"Prior validation failed: {k}. Review notebook before presenting.")
    for k, tc, uc, nc in [
        ("kpis","total_pollution_t_included_areas","total_uncollected_pollution_t_included_areas","included_countries_and_territories"),
        ("sim_baseline","total_pollution_t","uncollected_pollution_t","included_areas")]:
        if len(t[k]) != 1 or not (
            int(t[k][nc].iloc[0])==len(full) and int(t[k].reference_year.iloc[0])==2020
            and np.isclose(t[k][tc].iloc[0],full[TOTAL].sum())
            and np.isclose(t[k][uc].iloc[0],full[SOURCE].sum())):
            raise ValueError(f"Baseline mismatch: {k}. Exports may come from different runs.")
    rates=t["assumptions"]
    if rates.scenario.duplicated().any() or not ((rates.minimum_rate>=0)&(rates.minimum_rate<rates.mode_rate)&
        (rates.mode_rate<rates.maximum_rate)&(rates.maximum_rate<=1)).all():
        raise ValueError("Invalid scenario assumptions.")
    d=t["draws"]; p=float(full[TOTAL].sum()); u=float(full[SOURCE].sum())
    if d.duplicated(["scenario","draw_id"]).any() or set(d.scenario)!=set(rates.scenario):
        raise ValueError("Invalid scenario draw identifiers.")
    if not np.isfinite(d[["effectiveness_rate","avoided_pollution_t","remaining_pollution_t"]].to_numpy(float)).all():
        raise ValueError("Nonfinite simulations.")
    if not d.effectiveness_rate.between(0,1).all() or not np.allclose(d.avoided_pollution_t,d.effectiveness_rate*u) or not np.allclose(d.remaining_pollution_t,p-d.avoided_pollution_t):
        raise ValueError("Simulation totals do not reconcile to baseline.")
    s=t["scenario"]
    if s.scenario.duplicated().any() or set(s.scenario)!=set(rates.scenario):
        raise ValueError("Scenario summary mismatch.")
    for row in s.itertuples():
        sub=d.loc[d.scenario.eq(row.scenario)]
        a=rates.loc[rates.scenario.eq(row.scenario)].iloc[0]
        if (len(sub)!=row.n_draws or not sub.effectiveness_rate.between(a.minimum_rate,a.maximum_rate).all()
            or not np.isclose(sub.avoided_pollution_t.mean(),row.avoided_mean_t)
            or not np.allclose(sub.avoided_pollution_t.quantile([.025,.975]).to_numpy(),[row.avoided_p025_t,row.avoided_p975_t])):
            raise ValueError(f"Scenario summary does not match draws: {row.scenario}")
    if not t["spearman"].p_holm.between(0,1).all() or not t["spearman"].n.eq(len(gdp)).all():
        raise ValueError("Statistical sample or p-value mismatch.")
    if int(t["coverage"].environmental_n.sum()) != len(full) or int(t["coverage"].matched_gdp_n.sum()) != len(gdp):
        raise ValueError("Coverage count mismatch.")
    if not np.isclose(t["holdout"].n_test.sum(),len(gdp.loc[gdp.region.ne("Unclassified") & gdp[[GDP,WASTE_PC,PC]].gt(0).all(axis=1)])):
        raise ValueError("Holdout sample mismatch.")
    return t

def load_tables(root):
    file_signature(root)
    base=Path(root)/"data"/"processed"
    return validate_tables({key:pd.read_csv(base/rel) for key,rel in FILES.items()})

def ratio(a,b):
    return 100*a/b if b>0 else np.nan

def select_regions(df, regions):
    return df.loc[df.region.isin(regions)].copy()

def kpis(df):
    if df.empty: raise ValueError("No areas selected.")
    p=float(df[TOTAL].sum()); w=float(df[WASTE].sum()); u=float(df[SOURCE].sum())
    return dict(n=len(df), total=p, waste=w, source=u, other=p-u, median_pc=float(df[PC].median()),
                source_share=ratio(u,p), intensity=ratio(p,w), gdp_matches=int(df.has_valid_gdp.sum()))

def regions_summary(df):
    out=df.groupby("region",as_index=False).agg(
        area_count=("code","size"),pollution_t=(TOTAL,"sum"),
        waste_generated_t=(WASTE,"sum"),uncollected_waste_pollution_t=(SOURCE,"sum"),
        pollution_kg_per_capita=(PC,"median"),waste_generated_kg_per_capita=(WASTE_PC,"median"))
    out[INTENSITY]=100*out[TOTAL].div(out[WASTE].replace(0,np.nan))
    out[SHARE]=100*out[SOURCE].div(out[TOTAL].replace(0,np.nan))
    return out

def simulate_fixed(df, rate):
    if not np.isfinite(rate) or not 0<=rate<=1: raise ValueError("Rate must be 0–1.")
    out=df[["entity","code","region",TOTAL,SOURCE]].copy()
    out["avoided_t"]=out[SOURCE]*rate
    out["remaining_t"]=out[TOTAL]-out.avoided_t
    out["reduction_pct"]=100*out.avoided_t.div(out[TOTAL].replace(0,np.nan))
    return out

def scenario_for_scope(df, draws, threshold_t):
    """Re-use the common effectiveness rates; rescale on the *selected* source baseline."""
    if not np.isfinite(threshold_t) or threshold_t<0: raise ValueError("Invalid target.")
    base=kpis(df); out=draws[["scenario","draw_id","effectiveness_rate"]].copy()
    out["avoided_t"]=out.effectiveness_rate*base["source"]
    out["remaining_t"]=base["total"]-out.avoided_t
    rows=[]
    for name,s in out.groupby("scenario",sort=False):
        x=s.avoided_t; lo,hi=x.quantile([.025,.975])
        rows.append(dict(scenario=name,n_draws=len(s),mean_avoided_t=x.mean(),
            p025_t=lo,p975_t=hi,mean_remaining_t=s.remaining_t.mean(),
            overall_reduction_pct=ratio(x.mean(),base["total"]),
            probability_pct=100*float(x.ge(threshold_t).mean())))
    return pd.DataFrame(rows),out

def csv_bytes(df):
    """Protect spreadsheet users from formulas in text fields; maintain numeric values."""
    copy=df.copy()
    for col in copy.select_dtypes(include=["object","string"]).columns:
        copy[col]=copy[col].map(lambda x: "'"+x if isinstance(x,str) and x.startswith(("=","+","-","@","\t","\r")) else x)
    return copy.to_csv(index=False).encode("utf-8")

def nonlinear_check(df):
    """Supplementary exploratory comparison, using same positive classified complete cases.
    Center quadratic GDP using training mean per fold. No holdout information used in fitting.
    OLS via least squares; no inferential intervals from this supplementary comparison.
    """
    reg=df.loc[df.region.isin(REGIONS[:-1]) & df[[GDP,WASTE_PC,PC]].gt(0).all(axis=1)].copy()
    if len(reg)<15 or reg.region.nunique()!=5: raise ValueError("Not enough classified positive GDP cases.")
    reg["x"]=np.log(reg[GDP]); reg["z"]=np.log(reg[WASTE_PC]); reg["y"]=np.log(reg[PC])
    names=["GDP linear","GDP + waste linear","GDP quadratic","GDP quadratic + waste"]
    def design(frame,model,center):
        x=frame.x.to_numpy()-center
        columns=[np.ones(len(frame)),x]
        if "quadratic" in model: columns.append(x*x)
        if "waste" in model: columns.append(frame.z.to_numpy())
        return np.column_stack(columns)
    fitted_rows=[]; hold=[]
    for name in names:
        center=reg.x.mean(); X=design(reg,name,center); y=reg.y.to_numpy()
        if np.linalg.matrix_rank(X)!=X.shape[1]:raise ValueError("Rank-deficient nonlinear model.")
        beta=np.linalg.lstsq(X,y,rcond=None)[0]; resid=y-X@beta
        rss=float(resid@resid); tss=float(((y-y.mean())**2).sum()); n=len(y); k=X.shape[1]
        if rss<=0 or tss<=0: raise ValueError("Degenerate regression.")
        r2=1-rss/tss
        fitted_rows.append(dict(model=name,n=n,r2_log=r2,adjusted_r2_log=1-(1-r2)*(n-1)/(n-k),
            aic_log=n*(np.log(2*np.pi)+1+np.log(rss/n))+2*k,rmse_log=np.sqrt(rss/n)))
        for region in REGIONS[:-1]:
            train=reg.loc[reg.region.ne(region)]; test=reg.loc[reg.region.eq(region)]
            center=train.x.mean()
            X=design(train,name,center)
            if np.linalg.matrix_rank(X)!=X.shape[1]:raise ValueError("Rank-deficient holdout training fold.")
            beta=np.linalg.lstsq(X,train.y.to_numpy(),rcond=None)[0]
            pred=design(test,name,center)@beta
            error=test.y.to_numpy()-pred
            base=test.y.to_numpy()-train.y.mean()
            hold.append(dict(model=name,region=region,n_test=len(test),rmse_log=np.sqrt(np.mean(error**2)),
                             baseline_rmse_log=np.sqrt(np.mean(base**2))))
    hold=pd.DataFrame(hold)
    pooled=[]
    for name, f in hold.groupby("model",sort=False):
        pooled.append(dict(model=name,pooled_holdout_rmse_log=np.sqrt(np.average(f.rmse_log**2,weights=f.n_test)),
                           pooled_mean_baseline_rmse_log=np.sqrt(np.average(f.baseline_rmse_log**2,weights=f.n_test))))
    return pd.DataFrame(fitted_rows).merge(pd.DataFrame(pooled),on="model"),hold
