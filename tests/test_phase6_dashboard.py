"""Synthetic unit/integration tests for Phase 6; never use these values in the dashboard."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from src.plasticwatch_dashboard_data import (
    FILES, REQUIRED, REGIONS, TOTAL, PC, WASTE, WASTE_PC, SOURCE, GDP, INTENSITY, SHARE,
    kpis, regions_summary, select_regions, simulate_fixed, scenario_for_scope, csv_bytes,
    nonlinear_check, validate_tables, load_tables, file_signature
)

def fixture():
    rng=np.random.default_rng(6103)
    n=31; regions=np.repeat(REGIONS[:-1],6).tolist()+["Unclassified"]
    gdp=np.exp(rng.uniform(6,10,n)); gdp[-1]=np.nan
    waste_pc=rng.uniform(15,75,n)
    pc=np.exp(5-.5*np.log(np.nan_to_num(gdp,nan=1500))+.03*waste_pc+rng.normal(0,.2,n))
    population=rng.integers(100_000,4_000_000,n)
    total=pc*population/1000
    source=total*rng.uniform(.2,.9,n);source[-1]=0
    waste=waste_pc*population/1000
    full=pd.DataFrame(dict(entity=[f"Test area {i}" for i in range(n)],
        code=[f"X{i:02d}" for i in range(n)],year=2020,region=regions,has_valid_gdp=~np.isnan(gdp)))
    for col,value in [(GDP,gdp),(WASTE_PC,waste_pc),(PC,pc),(TOTAL,total),(SOURCE,source),(WASTE,waste),
                      (INTENSITY,100*total/waste),(SHARE,100*source/total)]:full[col]=value
    # Minimal schema-correct test tables are only used for testing the loader.
    t={k:pd.DataFrame([{col:1 for col in cols}]) for k,cols in REQUIRED.items()}
    t["full"]=full;t["gdp"]=full.loc[full.has_valid_gdp].copy()
    P,U=total.sum(),source.sum()
    t["kpis"]=pd.DataFrame([{"reference_year":2020,"included_countries_and_territories":n,
                             "total_pollution_t_included_areas":P,"total_uncollected_pollution_t_included_areas":U}])
    t["sim_baseline"]=pd.DataFrame([{"reference_year":2020,"included_areas":n,
                                    "total_pollution_t":P,"uncollected_pollution_t":U}])
    for key in ["eda_validation","stats_validation","sim_validation"]:
        t[key]=pd.DataFrame({"check":["test only"],"passed":[True]})
    t["assumptions"]=pd.DataFrame([dict(scenario="Moderate",minimum_rate=.1,mode_rate=.25,maximum_rate=.4)])
    rates=np.array([.1,.2,.25,.3,.4])
    t["draws"]=pd.DataFrame(dict(scenario="Moderate",draw_id=np.arange(1,6),
                                 effectiveness_rate=rates,avoided_pollution_t=U*rates,remaining_pollution_t=P-U*rates))
    s,_=scenario_for_scope(full,t["draws"],10)
    row=s.iloc[0]
    t["scenario"]=pd.DataFrame([dict(scenario="Moderate",n_draws=5,avoided_mean_t=row.mean_avoided_t,
          avoided_p025_t=row.p025_t,avoided_p975_t=row.p975_t,remaining_mean_t=row.mean_remaining_t,
          mean_total_reduction_pct=row.overall_reduction_pct,prob_avoided_ge_10m_conditional=0.)])
    t["spearman"]=pd.DataFrame([dict(relationship="Synthetic",n=n-1,spearman_rho=.5,
                                    ci95_low_pointwise=.1,ci95_high_pointwise=.8,p_holm=.01,reject_at_0_05=True)])
    t["coverage"]=full.groupby("region",as_index=False).agg(environmental_n=("code","size"),matched_gdp_n=("has_valid_gdp","sum"))
    t["coverage"]["gdp_coverage_pct"]=100*t["coverage"].matched_gdp_n/t["coverage"].environmental_n
    t["holdout"]=pd.DataFrame(dict(held_out_region=REGIONS[:-1],n_test=[6]*5,model_rmse_log=[1.]*5,baseline_rmse_log=[2.]*5))
    return t

class DashboardTests(unittest.TestCase):
    def setUp(self): self.t=fixture();self.full=self.t["full"]
    def test_kpis_reconcile(self):
        k=kpis(self.full)
        self.assertEqual(k["n"],31);self.assertEqual(k["gdp_matches"],30)
        self.assertAlmostEqual(k["source"]+k["other"],k["total"])
    def test_regions_and_empty_selection(self):
        subset=select_regions(self.full,["Africa","Asia"])
        self.assertEqual(len(subset),12)
        self.assertAlmostEqual(regions_summary(subset)[TOTAL].sum(),subset[TOTAL].sum())
        with self.assertRaises(ValueError):kpis(select_regions(self.full,[]))
    def test_zero_and_full_rate(self):
        for rate in [0,0.25,1]:
            d=simulate_fixed(self.full,rate)
            np.testing.assert_allclose(d.avoided_t,self.full[SOURCE]*rate)
            np.testing.assert_allclose(d.avoided_t+d.remaining_t,self.full[TOTAL])
        self.assertEqual(simulate_fixed(self.full,1).avoided_t.iloc[-1],0)
    def test_invalid_rate(self):
        for r in [-.01,1.1,np.nan]:
            with self.assertRaises(ValueError):simulate_fixed(self.full,r)
    def test_scope_scenario(self):
        subset=select_regions(self.full,["Asia"])
        s,d=scenario_for_scope(subset,self.t["draws"],0)
        self.assertAlmostEqual(s.mean_avoided_t.iloc[0],subset[SOURCE].sum()*.25)
        self.assertEqual(s.probability_pct.iloc[0],100)
        np.testing.assert_allclose(d.avoided_t+d.remaining_t,subset[TOTAL].sum())
    def test_zero_source(self):
        subset=select_regions(self.full,["Unclassified"])
        s,_=scenario_for_scope(subset,self.t["draws"],1)
        self.assertEqual(s.mean_avoided_t.iloc[0],0)
        self.assertEqual(s.probability_pct.iloc[0],0)
    def test_csv_formula_escape(self):
        csv=csv_bytes(pd.DataFrame({"name":["=SUM(A1)","ordinary"],"amount":[-3,2]})).decode()
        self.assertIn("'=SUM(A1)",csv);self.assertIn(",-3",csv)
    def test_nonlinear_models_and_folds(self):
        models,folds=nonlinear_check(self.t["gdp"])
        self.assertEqual(len(models),4);self.assertEqual(len(folds),20)
        self.assertTrue(np.isfinite(models.select_dtypes("number").to_numpy()).all())
        self.assertTrue(folds.groupby("model").n_test.sum().eq(30).all())
        self.assertTrue((models.pooled_holdout_rmse_log>=0).all())
    def test_valid_tables(self):
        self.assertIs(validate_tables(self.t),self.t)
    def test_stale_baseline_rejected(self):
        self.t["sim_baseline"].loc[0,"total_pollution_t"]*=2
        with self.assertRaises(ValueError):validate_tables(self.t)
    def test_invalid_draws_rejected(self):
        self.t["draws"].loc[0,"avoided_pollution_t"]*=2
        with self.assertRaises(ValueError):validate_tables(self.t)
    def test_previous_check_failure(self):
        self.t["stats_validation"].loc[0,"passed"]=False
        with self.assertRaises(ValueError):validate_tables(self.t)
    def test_csv_round_trip_and_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"data"/"processed"
            for key,rel in FILES.items():
                path=root/rel;path.parent.mkdir(parents=True,exist_ok=True)
                self.t[key].to_csv(path,index=False)
            self.assertEqual(len(load_tables(tmp)["full"]),31)
            (root/FILES["draws"]).unlink()
            with self.assertRaises(FileNotFoundError):file_signature(tmp)

if __name__=="__main__":unittest.main()
