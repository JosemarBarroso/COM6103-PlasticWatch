"""Headless Streamlit widget and output tests against real dashboard exports.

AppTest exercises app execution and widget state, not browser layout,
Plotly rendering, file download delivery or screen-reader behaviour.
Those receive separate manual checks.
"""
from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest
from src.plasticwatch_dashboard_data import load_tables, select_regions, kpis, TOTAL, PC

ROOT = Path(__file__).resolve().parents[1]


def formatted_tonnes(value):
    return f"{value/1e6:,.2f}M t" if abs(value)>=1e6 else f"{value:,.0f} t"


class StreamlitInteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = load_tables(ROOT)["full"]

    def app(self, page="Overview"):
        at = AppTest.from_file(str(ROOT/"app.py"), default_timeout=60).run()
        self.check_no_errors(at)
        if page != "Overview":
            nav = next(w for w in at.radio if w.label == "Explore the investigation")
            nav.set_value(page).run()
            self.check_no_errors(at)
        return at

    def check_no_errors(self, at):
        self.assertEqual(len(at.exception), 0, [e.message for e in at.exception])
        self.assertEqual(len(at.error), 0, [e.value for e in at.error])

    def metric(self, at, label):
        matches = [m.value for m in at.metric if m.label == label]
        self.assertEqual(len(matches), 1, f"Missing/duplicate metric: {label}")
        return matches[0]

    def test_01_overview_actual_kpis(self):
        at = self.app()
        self.assertEqual(self.metric(at,"Estimated pollution"),"52.09M t")
        self.assertEqual(self.metric(at,"Plastic waste generated"),"259.41M t")
        self.assertEqual(self.metric(at,"Uncollected-source pollution"),"35.58M t")
        self.assertEqual(self.metric(at,"Median pollution per person"),"6.76 kg")

    def test_02_region_filter_updates_overview(self):
        at = self.app()
        at.multiselect(key="region_scope").set_value(["Asia"]).run()
        self.check_no_errors(at)
        expected = kpis(select_regions(self.full,["Asia"]))
        self.assertEqual(self.metric(at,"Estimated pollution"),formatted_tonnes(expected["total"]))
        self.assertEqual(self.metric(at,"Uncollected-source pollution"),formatted_tonnes(expected["source"]))

    def test_03_empty_region_filter_is_handled(self):
        at = self.app()
        at.multiselect(key="region_scope").set_value([]).run()
        self.check_no_errors(at)
        self.assertTrue(any("Select at least one region" in w.value for w in at.warning))

    def test_04_geographic_controls_and_literal_search(self):
        at = self.app("Geographical analysis")
        at.selectbox(key="geo_metric").set_value(PC).run()
        self.check_no_errors(at)
        at.slider(key="rank_n").set_value(5).run()
        self.check_no_errors(at)
        at.text_input(key="area_search").set_value("IND").run()
        self.check_no_errors(at)
        frames = [d.value for d in at.dataframe]
        # The searchable area table includes ID, name and original metrics.
        matches = [df for df in frames if {"entity","code",TOTAL}.issubset(df.columns)]
        self.assertTrue(matches, "Filtered area table not found")
        result = matches[-1]
        self.assertIn("IND",set(result.code))
        self.assertTrue((result.entity.str.contains("IND",case=False,regex=False) |
                         result.code.str.contains("IND",case=False,regex=False)).all())

    def test_05_statistics_and_nonlinear_models(self):
        at = self.app("Statistical analysis")
        self.assertEqual(self.metric(at,"Kruskal–Wallis H"),"75.241")
        seen = [d.value for d in at.dataframe if "pooled_holdout_rmse_log" in d.value.columns]
        self.assertTrue(seen,"Supplementary model table not shown")
        self.assertEqual(seen[0].loc[seen[0].pooled_holdout_rmse_log.idxmin(),"model"],"GDP quadratic")

    def test_06_intervention_slider_boundaries_and_quarter(self):
        at = self.app("Intervention simulator")
        for r, avoided, remaining in [(0,"0 t","52.09M t"),(25,"8.89M t","43.19M t"),(100,"35.58M t","16.51M t")]:
            with self.subTest(rate=r):
                at.slider(key="fixed_rate").set_value(r).run()
                self.check_no_errors(at)
                self.assertEqual(self.metric(at,"Potential pollution avoided"),avoided)
                self.assertEqual(self.metric(at,"Remaining pollution"),remaining)

    def test_07_target_recomputes_probabilities(self):
        at = self.app("Intervention simulator")
        for target, ref in [(0,100),(1000,0)]:
            with self.subTest(target=target):
                at.number_input(key="target_t").set_value(float(target)).run()
                self.check_no_errors(at)
                values = [d.value for d in at.dataframe if "probability_pct" in d.value.columns]
                self.assertTrue(values, "Scenario probability table not shown")
                self.assertTrue(values[0].probability_pct.eq(ref).all())

    def test_08_responsible_data_page(self):
        at = self.app("Responsible data")
        self.assertEqual(self.metric(at,"Environmental areas"),"241")
        self.assertEqual(self.metric(at,"GDP-matched areas"),"206")
        self.assertEqual(self.metric(at,"Missing GDP"),"35 (14.5%)")

    def test_09_methodology_after_reference_removal(self):
        at = self.app("Methodology")
        self.assertTrue(any(t.value == "Methodology" for t in at.title))
        self.assertFalse(any("Extract docs/phase6_references.md" in str(i.value) for i in at.info))
        self.assertFalse(any(h.value == "References" for h in at.subheader))

if __name__ == "__main__":
    unittest.main()
