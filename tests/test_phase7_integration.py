"""Integration tests against the real 2020 PlasticWatch snapshot.

The expected reference figures are from the executed Phase 3–6 outputs.
They are regression-test expectations, not synthetic replacement data.
Run only against the original study snapshot; a revised dataset requires
a deliberate review of these expectations.
"""
from pathlib import Path
import hashlib
import unittest
import numpy as np
import pandas as pd
from scipy import stats

from src.plasticwatch_dashboard_data import (
    TOTAL, PC, WASTE, WASTE_PC, SOURCE, GDP, REGIONS, load_tables,
    kpis, select_regions, regions_summary, simulate_fixed,
    scenario_for_scope, nonlinear_check, csv_bytes,
)

ROOT = Path(__file__).resolve().parents[1]


class RealDataIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = load_tables(ROOT)
        cls.full = cls.t["full"]
        cls.gdp = cls.t["gdp"]

    def test_01_raw_files_match_phase1_manifest(self):
        """Check exact original bytes, not just CSV row counts."""
        manifest = pd.read_csv(ROOT / "data" / "metadata" / "raw_data_manifest.csv")
        self.assertEqual(len(manifest), 7)
        self.assertFalse(manifest["Filename"].duplicated().any())
        for row in manifest.to_dict("records"):
            with self.subTest(file=row["Filename"]):
                path = ROOT / "data" / "raw" / row["Filename"]
                self.assertTrue(path.is_file(), f"Missing raw file: {path.name}")
                actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                self.assertEqual(actual_hash, str(row["SHA256"]),
                                 "Raw hash changed. Investigate (including Git line-ending conversion); do not silently reset the manifest.")
                self.assertEqual(path.stat().st_size, int(row["Size Bytes"]))

    def test_02_observation_scope(self):
        self.assertEqual(len(self.full), 241)
        self.assertEqual(len(self.gdp), 206)
        self.assertEqual(self.full.code.nunique(), 241)
        self.assertTrue(self.full.year.eq(2020).all())
        self.assertEqual(int(self.full[GDP].isna().sum()), 35)

    def test_03_headline_reference_values(self):
        k = kpis(self.full)
        self.assertAlmostEqual(k["total"], 52_085_216, delta=1)
        self.assertAlmostEqual(k["source"], 35_579_174, delta=1)
        self.assertEqual(round(k["waste"] / 1e6, 2), 259.41)
        self.assertEqual(round(k["median_pc"], 2), 6.76)
        self.assertAlmostEqual(k["source_share"], 68.30955, delta=.001)
        self.assertAlmostEqual(k["source"] + k["other"], k["total"], places=6)

    def test_04_regional_counts_and_totals(self):
        r = regions_summary(self.full).set_index("region")
        expected = {"Africa": 58, "Americas": 55, "Asia": 50,
                    "Europe": 51, "Oceania": 26, "Unclassified": 1}
        self.assertEqual(r.area_count.to_dict(), expected)
        self.assertAlmostEqual(r[TOTAL].sum(), self.full[TOTAL].sum(), places=5)
        self.assertAlmostEqual(r[SOURCE].sum(), self.full[SOURCE].sum(), places=5)
        self.assertEqual(r[TOTAL].idxmax(), "Asia")
        self.assertEqual(r[PC].idxmax(), "Africa")

    def test_05_gdp_coverage_and_no_imputation(self):
        actual = self.full.groupby("region").has_valid_gdp.sum().to_dict()
        self.assertEqual(actual, {"Africa": 52, "Americas": 44, "Asia": 48,
                                 "Europe": 44, "Oceania": 18, "Unclassified": 0})
        self.assertTrue(self.full.has_valid_gdp.eq(self.full[GDP].notna()).all())
        covered = self.gdp[TOTAL].sum() / self.full[TOTAL].sum() * 100
        self.assertEqual(round(covered, 2), 98.19)

    def test_06_spearman_recomputed_independently(self):
        # Pandas rank-correlation results independently cross-check Phase 4.
        saved = self.t["spearman"]
        pairs = [(GDP, WASTE_PC), (GDP, PC), (WASTE_PC, PC)]
        expected = [.861089, -.803082, -.674994]
        self.assertEqual(len(saved), 3)
        for (x,y), ref in zip(pairs, expected):
            with self.subTest(x=x, y=y):
                rho = self.gdp[x].corr(self.gdp[y], method="spearman")
                self.assertAlmostEqual(rho, ref, places=5)
                row = saved.loc[saved.x.eq(x) & saved.y.eq(y)]
                self.assertEqual(len(row), 1)
                self.assertAlmostEqual(rho, float(row.spearman_rho.iloc[0]), places=8)
                self.assertAlmostEqual(float(row.p_holm.iloc[0]), .00015, places=8)

    def test_07_regional_rank_tests_recomputed(self):
        groups = [self.full.loc[self.full.region.eq(r), PC] for r in REGIONS[:-1]]
        H, p = stats.kruskal(*groups)
        saved = self.t["regional_test"].iloc[0]
        self.assertAlmostEqual(H, saved.H, places=8)
        np.testing.assert_allclose(p, saved.p_value, rtol=1e-8, atol=0)
        self.assertAlmostEqual(H, 75.241367, places=5)
        # Independently calculate the family of post-hoc p-values.
        from itertools import combinations
        pairs = self.t["pairwise"]
        raw, saved_adjusted = [], []
        for a, b in combinations(REGIONS[:-1], 2):
            x = self.full.loc[self.full.region.eq(a), PC]
            y = self.full.loc[self.full.region.eq(b), PC]
            _, p_pair = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
            raw.append(p_pair)
            saved_adjusted.append(pairs.loc[pairs.region_a.eq(a) & pairs.region_b.eq(b), "p_holm"].iloc[0])
        raw = np.asarray(raw)
        order = np.argsort(raw)
        adjusted = np.empty(len(raw))
        adjusted[order] = np.minimum(1, np.maximum.accumulate(raw[order] * np.arange(len(raw), 0, -1)))
        np.testing.assert_allclose(adjusted, saved_adjusted, rtol=1e-8, atol=1e-15)
        self.assertEqual(int((adjusted < .05).sum()), 6)

    def test_08_fixed_intervention_full_and_filtered(self):
        for regions in [REGIONS, ["Asia"], ["Africa"], ["Unclassified"]]:
            scope = select_regions(self.full, regions)
            for rate in [0, .25, .5, 1]:
                with self.subTest(regions=regions, rate=rate):
                    d = simulate_fixed(scope, rate)
                    np.testing.assert_allclose(d.avoided_t, scope[SOURCE] * rate)
                    np.testing.assert_allclose(d.avoided_t + d.remaining_t, scope[TOTAL])
                    self.assertTrue(d.remaining_t.ge(0).all())
        actual = simulate_fixed(self.full, .25).avoided_t.sum()
        self.assertAlmostEqual(actual, 8_894_793.5, delta=1)

    def test_09_monte_carlo_snapshot_reconciliation(self):
        d = self.t["draws"]
        self.assertEqual(len(d), 60_000)
        self.assertTrue(d.groupby("scenario").size().eq(20_000).all())
        s, draws = scenario_for_scope(self.full, d, 10_000_000)
        s = s.set_index("scenario")
        expected = self.t["scenario"].set_index("scenario")
        for col, target in [("mean_avoided_t", "avoided_mean_t"),
                            ("p025_t", "avoided_p025_t"), ("p975_t", "avoided_p975_t"),
                            ("mean_remaining_t", "remaining_mean_t")]:
            np.testing.assert_allclose(s[col].sort_index(), expected[target].sort_index())
        np.testing.assert_allclose(s.probability_pct.sort_index(),
                                   100*expected.prob_avoided_ge_10m_conditional.sort_index())
        np.testing.assert_allclose(draws.avoided_t + draws.remaining_t, self.full[TOTAL].sum())

    def test_10_threshold_monotonicity_and_zero_source(self):
        scope = select_regions(self.full, ["Asia"])
        draws = self.t["draws"]
        s0,_ = scenario_for_scope(scope,draws,0)
        sm,_ = scenario_for_scope(scope,draws,5e6)
        sh,_ = scenario_for_scope(scope,draws,1e9)
        self.assertTrue(s0.probability_pct.eq(100).all())
        self.assertTrue(sh.probability_pct.eq(0).all())
        self.assertTrue((sm.probability_pct <= s0.probability_pct).all())
        np.testing.assert_allclose(s0.mean_avoided_t, sm.mean_avoided_t)
        zero = select_regions(self.full, ["Unclassified"])
        if zero[SOURCE].sum() == 0:
            z,_ = scenario_for_scope(zero,draws,1)
            self.assertTrue(z.mean_avoided_t.eq(0).all())
            self.assertTrue(z.probability_pct.eq(0).all())

    def test_11_nonlinear_holdouts_and_original_model(self):
        models, folds = nonlinear_check(self.gdp)
        self.assertEqual(len(models), 4)
        self.assertEqual(len(folds), 20)
        self.assertTrue(folds.groupby("model").n_test.sum().eq(206).all())
        for row in models.itertuples():
            f = folds.loc[folds.model.eq(row.model)]
            pooled = np.sqrt(np.average(f.rmse_log ** 2, weights=f.n_test))
            self.assertAlmostEqual(pooled, row.pooled_holdout_rmse_log)
        m = models.set_index("model")
        self.assertAlmostEqual(m.loc["GDP + waste linear","pooled_holdout_rmse_log"],1.4453,delta=.0001)
        self.assertAlmostEqual(m.loc["GDP quadratic","pooled_holdout_rmse_log"],1.0590,delta=.0001)
        self.assertEqual(m.pooled_holdout_rmse_log.idxmin(),"GDP quadratic")
        self.assertAlmostEqual(m.loc["GDP quadratic","adjusted_r2_log"],.7904,delta=.0001)

    def test_12_validation_reports_and_csv_round_trip(self):
        for key, count in [("eda_validation",8),("stats_validation",13),("sim_validation",24)]:
            self.assertEqual(len(self.t[key]),count)
            self.assertTrue(self.t[key].passed.astype(str).str.lower().eq("true").all())
        import io
        subset = select_regions(self.full, ["Asia"])
        exported = pd.read_csv(io.BytesIO(csv_bytes(subset)))
        self.assertEqual(len(exported),len(subset))
        self.assertEqual(set(exported.code),set(subset.code))
        np.testing.assert_allclose(exported[TOTAL],subset[TOTAL])


if __name__ == "__main__":
    unittest.main()
