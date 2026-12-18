# PlasticWatch — Global Plastic Pollution

An interactive data science investigation of estimated global land-based macroplastic pollution in 2020. PlasticWatch combines reproducible Python analysis, statistical testing, Monte Carlo simulation and a Streamlit dashboard to communicate evidence and uncertainty to environmental policy and waste-management decision-makers.

**Module:** COM6103 — Data Science  
**Assessment:** 1 — Data Science Presentation  
**Institution:** Leeds Trinity University  

---

## Research Questions

1. How do plastic waste generation and environmental plastic pollution vary across countries, territories and regions?
2. What relationships exist between GDP per capita, plastic waste generation per capita and plastic pollution per capita?
3. How much pollution could potentially be avoided under hypothetical reductions in emissions attributable to uncollected waste?

---

## Dashboard Features

The application provides six interactive sections:

| Section | Functionality |
|---|---|
| Overview | Headline indicators, interactive world map and pollution-source breakdown. |
| Geographical Analysis | Region filters, total and per-capita comparisons, rankings and downloadable tables. |
| Statistical Analysis | Hypothesis testing, correlation, regression, model diagnostics and geographical holdout validation. |
| Intervention Simulator | Adjustable source-reduction rate, Monte Carlo scenarios and uncertainty analysis. |
| Responsible Data | Data coverage, missingness, legal, ethical, equality, diversity and accessibility considerations. |
| Methodology | Research design, analytical methods, validation evidence and dataset provenance. |

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Data processing and analytical development |
| Pandas | Data cleaning, transformation and aggregation |
| NumPy | Numerical computations and simulation |
| SciPy | Statistical hypothesis testing |
| Statsmodels | Regression analysis and diagnostics |
| Matplotlib | Statistical visualisations |
| Seaborn | Exploratory data visualisations |
| Plotly | Interactive charts and geographical maps |
| Streamlit | Interactive dashboard development |
| Jupyter Notebook | Reproducible analytical workflow |
| Unittest | Automated testing |
| Git and GitHub | Version control and project management |

---

## Project Structure

```text
COM6103-PlasticWatch/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── raw/
│   ├── metadata/
│   └── processed/
│       ├── eda/
│       ├── statistics/
│       └── simulation/
│
├── notebooks/
│   ├── 01_data_inspection.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_statistical_analysis.ipynb
│   └── 05_monte_carlo_simulation.ipynb
│
├── assets/
│
├── src/
│   └── plasticwatch_dashboard_data.py
│
├── scripts/
│   └── run_phase7_checks.py
│
├── tests/
│   ├── test_phase6_dashboard.py
│   ├── test_phase7_integration.py
│   └── test_phase7_streamlit.py
│
└── docs/
    ├── testing/
    ├── phase7_manual_evaluation.md
    ├── phase8_data_licences.md
    ├── phase8_references.md
    ├── phase8_presentation_plan.md
    ├── phase8_submission_checklist.md
    └── SUBMISSION_LINKS.txt
```

The structure presents the principal project files and directories. Additional generated analytical outputs and supporting documentation are retained within their respective folders.

---

## Installation and Setup

### Prerequisites

- Python 3.10
- Git
- A supported web browser
- The datasets and processed analytical outputs included in the project

The application was developed and tested using Python 3.10.11 on Windows.

### 1. Create a Virtual Environment

```powershell
py -3.10 -m venv .venv
```

### 2. Activate the Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Launch the Dashboard

```powershell
python -m streamlit run app.py
```

Open the following address in your browser:

http://localhost:8501

Press `Ctrl+C` in the terminal to stop the application.

---

## Analytical Workflow

### Phase 1 — Data Acquisition and Inspection

- Acquired seven datasets from recognised sources.
- Inspected dataset schemas and geographical coverage.
- Identified missing values and duplicate records.
- Generated SHA-256 fingerprints to preserve raw dataset integrity.

### Phase 2 — Data Preparation

- Standardised dataset columns and geographical codes.
- Filtered observations to the 2020 reference year.
- Removed regional aggregates from individual-area analyses.
- Integrated datasets using country codes and reference years.
- Retained unmatched GDP observations for environmental analyses.
- Generated validated analytical datasets.

### Phase 3 — Exploratory Data Analysis

- Calculated descriptive statistics.
- Examined pollution distributions and geographical concentration.
- Compared total and per-capita pollution.
- Investigated economic associations and regional differences.
- Evaluated data coverage and missingness.

### Phase 4 — Statistical Analysis

The statistical investigation included:

- Kruskal–Wallis hypothesis testing.
- Pairwise Mann–Whitney U tests.
- Holm correction for multiple comparisons.
- Spearman rank correlation.
- Permutation testing.
- Bootstrap confidence intervals.
- Log-scale regression with HC3 robust standard errors.
- Multicollinearity and influence diagnostics.
- Geographical holdout validation.
- Supplementary nonlinear regression comparison.

### Phase 5 — Monte Carlo Simulation

The simulation evaluated hypothetical reductions in pollution attributable to uncollected waste.

Three scenarios were developed:

| Scenario | Assumed Mean Source Reduction |
|---|---:|
| Conservative | 10% |
| Moderate | 25% |
| Ambitious | 50% |

Each scenario used 20,000 draws from bounded triangular distributions. Sensitivity analysis examined the influence of alternative probability distributions and geographical dependence assumptions.

### Phase 6 — Interactive Dashboard

The analytical outputs were integrated into a Streamlit application containing interactive Plotly visualisations, geographical filters, statistical results, downloadable tables and intervention simulations.

### Phase 7 — Testing and Validation

Calculation unit tests, real-data integration tests, headless Streamlit interaction tests, file integrity checks and local performance measurements were conducted.

### Phase 8 — Documentation and Responsible Data Review

The investigation was documented alongside its legal, ethical, equality and diversity considerations, methodological limitations, references and generative AI usage record.

---

## Reproducing the Investigation

Run the Jupyter notebooks sequentially using the project's Python environment.

| Notebook | Purpose |
|---|---|
| `01_data_inspection.ipynb` | Data inspection and integrity verification |
| `02_data_preparation.ipynb` | Data cleaning, transformation and integration |
| `03_exploratory_data_analysis.ipynb` | Descriptive statistics and exploratory visualisation |
| `04_statistical_analysis.ipynb` | Hypothesis testing and regression analysis |
| `05_monte_carlo_simulation.ipynb` | Intervention modelling and uncertainty analysis |

The dashboard uses the validated outputs generated by these notebooks.

If processed datasets are missing, regenerate them by executing the notebooks in order. Original raw datasets should remain unchanged.

---

## Data Sources

| Dataset | Source |
|---|---|
| Plastic pollution | Cottom, Cook and Velis (2024), processed by Our World in Data |
| Plastic pollution per capita | Our World in Data |
| Plastic waste generation | Our World in Data |
| Plastic waste generation per capita | Our World in Data |
| Pollution attributable to uncollected waste | Our World in Data |
| GDP per capita | World Bank World Development Indicators |
| Municipal waste collection | UN-Habitat and United Nations Statistics Division |

### Source Links

- [Our World in Data — Plastic Pollution](https://ourworldindata.org/plastic-pollution)
- [Our World in Data — Plastic Waste Generation](https://ourworldindata.org/grapher/plastic-waste-generation)
- [World Bank](https://data.worldbank.org/)
- [GDP per Capita Dataset](https://ourworldindata.org/grapher/gdp-per-capita-worldbank-constant-usd)
- [Municipal Waste Collection Dataset](https://ourworldindata.org/grapher/proportion-of-population-served-by-municipal-waste-collection)
- [United Nations M49 Geographical Classification](https://unstats.un.org/unsd/methodology/m49/overview/)
- [Original Research Paper — Nature](https://doi.org/10.1038/s41586-024-07758-6)
- [Original Research Data — Dryad](https://doi.org/10.5061/dryad.8cz8w9gxb)

Data attribution and reuse conditions are documented in `docs/phase8_data_licences.md`. Original provider licences and any outstanding redistribution restrictions must be respected.

---

## Key Findings

### Global Plastic Pollution

| Indicator | Result |
|---|---:|
| Included countries and territories | 241 |
| GDP-matched geographical areas | 206 |
| Estimated annual plastic pollution | 52.09 million tonnes |
| Estimated plastic waste generated | 259.41 million tonnes |
| Pollution attributable to uncollected waste | 35.58 million tonnes |
| Uncollected-source share of pollution | 68.31% |
| Median area-level pollution per capita | 6.76 kg |

### Economic and Statistical Findings

Spearman correlation identified a strong negative association between GDP per capita and plastic pollution per capita, with a correlation coefficient of approximately -0.803.

The supplementary quadratic GDP model achieved the lowest pooled geographical holdout error among the four exploratory regression models.

| Regression Model | Adjusted R² | Holdout RMSE |
|---|---:|---:|
| GDP Linear | 0.6850 | 1.3910 |
| GDP + Waste Linear | 0.6885 | 1.4453 |
| GDP Quadratic | 0.7904 | 1.0590 |
| GDP Quadratic + Waste | 0.7930 | 1.0853 |

The GDP quadratic model reduced pooled holdout error by approximately 26.7% compared with the combined linear model.

These associations do not establish causation or demonstrate reliable future forecasting.

### Intervention Simulation Results

| Scenario | Mean Potential Pollution Avoided |
|---|---:|
| Conservative | 3.56 million tonnes |
| Moderate | 8.90 million tonnes |
| Ambitious | 17.82 million tonnes |

Under a fixed hypothetical 25% reduction in emissions attributable to uncollected waste, approximately 8.89 million tonnes of plastic pollution could potentially be avoided, representing a 17.08% reduction in total included pollution.

These scenarios are conditional model estimates rather than empirically established intervention outcomes.

---

## Testing and Validation

Run the complete automated testing suite:

```powershell
python scripts/run_phase7_checks.py
```

### Automated Testing Results

The recorded testing session on 18 December 2026 achieved the following:

| Testing Category | Passed |
|---|---:|
| Calculation unit tests | 13/13 |
| Real-data integration tests | 12/12 |
| Headless Streamlit interaction tests | 9/9 |
| **Total automated tests** | **34/34** |
| File integrity checks | 87/87 unchanged |
| Performance targets | 7/7 achieved |

No automated test failures, errors or skipped tests were recorded.

### Performance Results

| Operation | Median Execution Time |
|---|---:|
| Read and validate CSV exports | 207.6 ms |
| Compute all-area KPIs | 0.3 ms |
| Regional filtering and KPI calculation | 1.2 ms |
| Fixed intervention calculation | 3.9 ms |
| Rescale 60,000 Monte Carlo draws | 33.0 ms |
| Recalculate regression models and holdouts | 78.9 ms |
| Generate downloadable CSV | 5.2 ms |

Performance results represent local server-side measurements on the recorded development environment.

Testing evidence is available in `docs/testing/`.

Manual browser, usability and accessibility verification must be recorded separately. Automated testing does not constitute accessibility certification.

---

## Legal, Ethical, Equality and Diversity Considerations

The investigation uses publicly accessible, aggregated geographical datasets rather than identifiable individual-level information.

The responsible data review considers:

- Data licensing and appropriate source attribution.
- UK GDPR and data privacy considerations.
- Research ethics requirements.
- Geographical representation and missing data.
- Equality, diversity and environmental justice.
- Accessible and transparent data visualisation.
- Responsible communication of model uncertainty.

GDP observations were unavailable for 35 of the 241 included countries and territories. This missingness may affect the representativeness of economic analyses, particularly for smaller islands and territories.

The investigation retains eligible geographical observations in descriptive and intervention analyses without imputing unavailable GDP values.

No formal research ethics approval is claimed. Applicable institutional requirements and source-specific data reuse conditions must be confirmed.

---

## Limitations

- The investigation uses a single reference year, limiting longitudinal analysis.
- Plastic pollution values are modelled estimates rather than direct measurements.
- Missing economic data may introduce geographical representation bias.
- Country-level aggregates conceal within-country inequality and individual exposure.
- Statistical associations do not demonstrate causal relationships.
- Intervention simulations depend on hypothetical effectiveness assumptions.
- Intervention costs, implementation feasibility and economic displacement are not modelled.
- Automated testing does not establish complete browser accessibility or production performance.

---

## Conclusion

PlasticWatch demonstrates how data science techniques can support the investigation of global plastic pollution through geographical analysis, statistical modelling and uncertainty-aware intervention simulation.

The findings highlight the importance of pollution attributable to uncollected waste, while demonstrating the limitations of interpreting country-level associations and hypothetical policy scenarios.

The interactive dashboard enables users to explore analytical evidence, compare geographical patterns, assess potential reductions and understand the limitations of the underlying data.



