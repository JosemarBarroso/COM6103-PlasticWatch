"""PlasticWatch — COM6103 interactive dashboard.
Run from repository root: python -m streamlit run app.py
Calculations and validated data loading live in src/plasticwatch_dashboard_data.py.
"""
from pathlib import Path
import inspect
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.plasticwatch_dashboard_data import (
    TOTAL, PC, WASTE, WASTE_PC, SOURCE, GDP, INTENSITY, SHARE, REGIONS, METRICS,
    file_signature, load_tables, select_regions, kpis, regions_summary, simulate_fixed,
    scenario_for_scope, csv_bytes, nonlinear_check, ratio
)

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="PlasticWatch | COM6103", page_icon="🌍",
                   layout="wide", initial_sidebar_state="expanded")
TEAL, INK, ORANGE, GREY = "#087F8C", "#18363D", "#B96822", "#70838B"
REGION_COLORS = dict(zip(REGIONS, ["#1B827C","#CF8036","#2465A0","#8569A8","#AA5065","#69777E"]))
SCENARIO_COLORS = {"Conservative": "#087F8C", "Moderate": "#B96822", "Ambitious": "#7562A7"}
st.markdown("""
<style>
.block-container {max-width: 1420px; padding-top: 2rem; padding-bottom: 3rem;}
[data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #D7E5E5;
 border-radius: 12px; padding: 15px 18px;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
h1,h2,h3 {letter-spacing:-0.025em;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:3px 0;}
</style>
""", unsafe_allow_html=True)

# Current Streamlit uses width="stretch"; support older installed 1.x releases too.
def stretch(fn):
    return {"width":"stretch"} if "width" in inspect.signature(fn).parameters else {"use_container_width":True}

def chart(fig, key, height=400):
    fig.update_layout(template="plotly_white",height=height,font=dict(color=INK,size=13),
                      margin=dict(l=18,r=18,t=25,b=25),
                      paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h",yanchor="bottom",y=1.02,x=0))
    fig.update_xaxes(automargin=True,gridcolor="#E2E9E9",zerolinecolor="#C0CDCD")
    fig.update_yaxes(automargin=True,gridcolor="#E2E9E9",zerolinecolor="#C0CDCD")
    st.plotly_chart(fig,key=key,config={"displaylogo":False,"responsive":True},**stretch(st.plotly_chart))

def table(df, key, filename, *, download=True, height=None):
    opts = {"hide_index":True, **stretch(st.dataframe)}
    if height is not None: opts["height"]=height
    st.dataframe(df, **opts)
    if download:
        st.download_button("Download table (CSV)",csv_bytes(df),filename,
                           "text/csv",key=key)

def heading(title, description):
    st.title(title)
    st.caption(description)

def million(n):
    if not np.isfinite(n): return "N/A"
    return f"{n/1e6:,.2f}M t" if abs(n)>=1e6 else f"{n:,.0f} t"

def percent(n):
    return f"{n:.2f}%" if np.isfinite(n) else "N/A"

def scope_label(df):
    return f"{len(df)} included countries and territories · 2020"

def display_metric(code):
    name,unit=METRICS[code]
    return f"{name} ({unit})"

def format_p(x):
    return f"{x:.3g}"

@st.cache_data(show_spinner=False)
def read_snapshot(root, signature):
    # Signature is included in cache key to refresh after notebook output changes.
    return load_tables(root)

@st.cache_data(show_spinner=False)
def cached_nonlinear(df):
    return nonlinear_check(df)

st.sidebar.title("PlasticWatch")
st.sidebar.caption("COM6103 · Data Science · 2020")
page=st.sidebar.radio("Explore the investigation",[
    "Overview","Geographical analysis","Statistical analysis",
    "Intervention simulator","Responsible data","Methodology"
])
try:
    signature=file_signature(ROOT)
    T=read_snapshot(str(ROOT),signature)
except (FileNotFoundError, ValueError, AssertionError, OSError, pd.errors.ParserError) as exc:
    st.error("Dashboard data could not be loaded or validated.")
    st.code(str(exc))
    st.info("Run notebooks 03, 04 and 05 in order using Python (PlasticWatch), then rerun the dashboard.")
    st.stop()

full=T["full"]; gdp=T["gdp"]
st.sidebar.divider()
if page in {"Overview","Geographical analysis","Intervention simulator"}:
    available=[r for r in REGIONS if r in set(full.region)]
    selected=st.sidebar.multiselect("Region filter",available,default=available,key="region_scope",
                                  help="Applies to the overview, geography and intervention pages.")
    scope=select_regions(full, selected)
    if scope.empty:
        st.warning("Select at least one region from the sidebar.")
        st.stop()
    st.sidebar.caption(scope_label(scope))
else:
    scope=full
    st.sidebar.caption("Statistical inference and data review use the full validated samples.")
st.sidebar.caption("Cottom et al. (2024) · OWID · World Bank · UN M49")
st.sidebar.caption("Model estimates, not direct measurements. Scenario results are illustrative.")

def map_chart(df, metric, key):
    data=df.loc[df[metric].notna()].copy()
    if data.empty:
        st.info("No recorded values for this metric in the selected areas."); return
    # An optional log colour scale improves differentiation of highly skewed totals.
    log=st.toggle("Logarithmic colour scale (log₁₀(1 + value))",value=metric==TOTAL,key=key+"_log")
    color=metric
    if log:
        data["map_colour"]=np.log10(1+data[metric]); color="map_colour"
    fig=px.choropleth(data,locations="code",locationmode="ISO-3",color=color,
        hover_name="entity",hover_data={"region":True,"code":True,metric:":,.3g",
                                       **({"map_colour":False} if log else {})},
        color_continuous_scale="Viridis",
        labels={metric:display_metric(metric),"map_colour":"log₁₀(1 + value)"})
    fig.update_geos(projection_type="natural earth",showframe=False,showcoastlines=True,
                    showland=True,landcolor="#DCE5E5",bgcolor="rgba(0,0,0,0)")
    chart(fig,key,470)
    st.caption("Hover for values in original units. Some small territories may not appear in the map geometry; grey/blank does not mean zero. The table includes them. Geographic boundaries do not imply a political position; map assets may need Internet access.")

def ranking(df,metric,n,key):
    valid=df.loc[df[metric].notna()]
    if valid.empty: st.info("No valid observations."); return
    ordered=valid.sort_values([metric,"code"],ascending=[False,True]).head(n).iloc[::-1]
    fig=px.bar(ordered,x=metric,y="entity",orientation="h",color="region",
        color_discrete_map=REGION_COLORS,labels={metric:display_metric(metric),"entity":"Area","region":"Region"},
        hover_data={"code":True})
    # Explicit category order keeps the rank independent of trace grouping.
    fig.update_yaxes(categoryorder="array",categoryarray=ordered.entity.tolist())
    chart(fig,key,max(330,27*len(ordered)+100))

def source_caption():
    st.caption("Source: 2020 model estimates from Cottom et al. (2024), processed by Our World in Data. Totals are sums across included areas, not an independently established world aggregate.")

def overview():
    heading("Global plastic pollution", "Where pollution occurs, how it relates to economic conditions, and how uncertain source-reduction scenarios could change the 2020 baseline.")
    st.caption(scope_label(scope))
    k=kpis(scope)
    cols=st.columns(4)
    for c,label,value,help_text in zip(cols,
        ["Estimated pollution","Plastic waste generated","Uncollected-source pollution","Median pollution per person"],
        [million(k["total"]),million(k["waste"]),million(k["source"]),f'{k["median_pc"]:.2f} kg'],
        ["Annual estimated pollution across selected areas.","Annual plastic waste generated across selected areas.",
        "Part of total pollution attributed to uncollected waste.","Unweighted median of country and territory rates; not a population average."]):
        c.metric(label,value,help=help_text)
    a,b=st.columns([2,1])
    with a:
        st.subheader("Distribution of pollution")
        map_chart(scope,PC,"overview_map")
    with b:
        st.subheader("Pollution by source")
        if k["total"]>0:
            fig=go.Figure(go.Pie(labels=["Uncollected waste","Other sources"],values=[k["source"],k["other"]],
                hole=.68,marker=dict(colors=[TEAL,"#AAB9C0"]),textinfo="percent",sort=False))
            fig.add_annotation(text=percent(k["source_share"]),showarrow=False,font=dict(size=22,color=INK))
            chart(fig,"source_donut",330)
        else: st.info("Total pollution is zero; source share is undefined.")
        st.metric("Pollution as a share of generated waste",percent(k["intensity"]),
                  help="Ratio of aggregate pollution tonnes to aggregate waste generation tonnes.")
    st.subheader("Geographical concentration")
    r=regions_summary(scope).sort_values(TOTAL)
    fig=px.bar(r,x=TOTAL,y="region",orientation="h",color_discrete_sequence=[TEAL],
               labels={TOTAL:"Estimated pollution (tonnes/year)","region":"Region"},
               hover_data={"area_count":True})
    chart(fig,"overview_regional",360)
    if k["total"]>0 and not r.empty:
        lead=r.loc[r[TOTAL].idxmax()]
        st.write(f"**Largest absolute regional estimate in this selection:** {lead.region} "
                 f"({million(lead[TOTAL])}, {100*lead[TOTAL]/k['total']:.1f}% of selected pollution). "
                 "Per-person rankings can tell a different story.")
    with st.expander("Regional evidence table"):
        table(r,"overview_region_csv","overview_regional_summary.csv")
    source_caption()
    st.subheader("Research questions")
    st.markdown("""
- **RQ1:** How do plastic waste generation and environmental pollution vary by countries, territories and regions?
- **RQ2:** How are GDP per capita, waste generation per capita and pollution per capita associated?
- **RQ3:** How much pollution could potentially be avoided under hypothetical reductions in emissions attributable to uncollected waste?
""")
    st.info("Use the geographical, statistical and intervention pages to explore the evidence and assumptions for each question.")

def geography():
    heading("Geographical analysis", "RQ1 · Compare areas using total emissions, per-person indicators and ratios of summed quantities.")
    st.caption(scope_label(scope))
    metric=st.selectbox("Indicator",list(METRICS),format_func=display_metric,key="geo_metric")
    map_chart(scope,metric,"country_map")
    left,right=st.columns([1.4,1])
    with left:
        st.subheader("Highest recorded values")
        n=st.slider("Number of areas",1,30,10,key="rank_n")
        ranking(scope,metric,n,"geo_ranking")
        st.caption("Ranks are descriptive and depend on the selected indicator; they are not a judgement of individual responsibility.")
    with right:
        st.subheader("Regional profiles")
        r=regions_summary(scope)
        if metric==GDP:
            r=r.merge(scope.groupby("region")[GDP].median().rename(GDP),on="region",how="left")
        fig=px.bar(r.sort_values(metric),x=metric,y="region",orientation="h",
            color_discrete_sequence=[TEAL],labels={metric:display_metric(metric),"region":"Region"})
        chart(fig,"regional_metric",330)
        st.caption("Totals use sums; per-capita and GDP indicators use unweighted area medians; source and waste ratios use sums, not averages of ratios.")
        area=st.selectbox("Inspect an area",scope.sort_values("entity").code,
            format_func=lambda c:scope.loc[scope.code.eq(c),"entity"].iloc[0],key="area_inspect")
        item=scope.loc[scope.code.eq(area)].iloc[0]
        st.metric("Estimated pollution",million(item[TOTAL]))
        st.metric("Pollution per person",f'{item[PC]:.2f} kg/year')
        st.metric("Uncollected-source share",percent(item[SHARE]))
    st.subheader("Area-level evidence")
    query=st.text_input("Search names or ISO codes",key="area_search")
    valid=scope.loc[scope.entity.str.contains(query,case=False,regex=False)|
                   scope.code.str.contains(query,case=False,regex=False)].copy()
    valid=valid.sort_values(metric,ascending=False,na_position="last")
    table(valid[["entity","code","region",TOTAL,PC,WASTE,WASTE_PC,SOURCE,GDP,INTENSITY,SHARE]].round(3),
          "geo_csv","plasticwatch_areas.csv",height=370)
    source_caption()

def interval_chart(df,y,x,lo,hi,key,title,colors=None,height=380,zero=True):
    # Separate traces allow interval endpoints to be displayed even if the point is off-centre.
    f=go.Figure()
    for i,row in enumerate(df.to_dict("records")):
        label=str(row[y]); c=(colors or {}).get(label,TEAL)
        f.add_trace(go.Scatter(x=[row[lo],row[hi]],y=[label,label],mode="lines",
                               line=dict(color=c,width=4),showlegend=False,hoverinfo="skip"))
        f.add_trace(go.Scatter(x=[row[x]],y=[label],mode="markers",
            marker=dict(color=c,size=10),showlegend=False,
            hovertemplate=f"{label}<br>Estimate: %{{x:.4g}}<br>Interval: {row[lo]:.4g} to {row[hi]:.4g}<extra></extra>"))
    if zero:f.add_vline(x=0,line_dash="dash",line_color=GREY)
    f.update_yaxes(categoryorder="array",categoryarray=df[y].astype(str).tolist()[::-1])
    f.update_xaxes(title=title)
    chart(f,key,height)

def statistics():
    heading("Statistical analysis", "RQ1 & RQ2 · Full classified regional sample and GDP-matched sample. Tests are exploratory and nominal, not causal.")
    st.caption(f"Environmental observations: {len(full)} · GDP matched: {len(gdp)}. Results remain fixed when other pages are filtered.")
    tab1,tab2,tab3,tab4=st.tabs(["Regional tests","Economic associations","Regression models","Robustness"])
    with tab1:
        test=T["regional_test"].iloc[0]
        c=st.columns(3)
        c[0].metric("Kruskal–Wallis H",f"{test.H:.3f}")
        c[1].metric("Nominal p-value",format_p(test.p_value))
        c[2].metric("Rank-based effect",f"{test.rank_effect_estimate:.3f}")
        st.write("Compare pollution-per-person rank distributions across the five classified regions. A significant omnibus test does not establish that all regional medians differ.")
        f=px.box(full.loc[full.region.ne("Unclassified")],x="region",y=PC,color="region",
            color_discrete_map=REGION_COLORS,points="outliers",labels={PC:display_metric(PC),"region":"Region"})
        chart(f,"region_box",390)
        st.subheader("Pairwise tests — Holm-adjusted")
        pair=T["pairwise"]
        if pair.empty:st.info("No post-hoc comparisons were run.")
        else:
            significant=int(pair.reject_at_0_05.astype(str).str.lower().eq("true").sum())
            st.write(f"**{significant}/{len(pair)}** regional pairs differ at the nominal 5% threshold after Holm correction. "
                     "Non-significant pairs are not proven equal.")
            table(pair[["region_a","region_b","rank_biserial_a_vs_b","p_holm","reject_at_0_05"]].copy(),
                  "pairwise_csv","regional_tests.csv")
    with tab2:
        c=T["spearman"]
        st.subheader("Monotonic associations and bootstrap intervals")
        interval_chart(c,"relationship","spearman_rho","ci95_low_pointwise","ci95_high_pointwise",
                       "spearman_intervals","Spearman rho (95% pointwise bootstrap interval)",height=310)
        table(c[["relationship","n","spearman_rho","ci95_low_pointwise","ci95_high_pointwise","p_holm"]],
              "spearman_csv","spearman_tests.csv")
        x=st.selectbox("Economic predictor",[GDP,WASTE_PC],format_func=display_metric,key="scatter_x")
        use_log=st.toggle("Logarithmic axes",True,key="scatter_log")
        d=gdp.loc[(gdp[x]>0)&(gdp[PC]>0)] if use_log else gdp
        f=px.scatter(d,x=x,y=PC,color="region",hover_name="entity",
            color_discrete_map=REGION_COLORS,log_x=use_log,log_y=use_log,
            labels={x:display_metric(x),PC:display_metric(PC),"region":"Region"})
        chart(f,"relationship_scatter",450)
        for row in c.itertuples():
            st.write(f"**{row.relationship}:** rho {row.spearman_rho:+.3f} "
                     f"(Holm-adjusted p = {format_p(row.p_holm)}).")
        st.caption("The reviewed negative unadjusted waste–pollution association changes after adjusting for GDP; do not interpret association as an intervention effect. Tests follow EDA on the same data and assume exchangeable observations.")
    with tab3:
        st.subheader("Log-log regression model comparison")
        models=T["models"].copy()
        f=px.bar(models,x="model",y="adj_r2_log",color_discrete_sequence=[TEAL],
                 labels={"model":"Model","adj_r2_log":"Adjusted R² (log outcome)"})
        f.update_yaxes(range=[0,1])
        chart(f,"model_fit",330)
        table(models[["model","n","r2_log","adj_r2_log","aic_log","rmse_log_in_sample","sample"]].round(4),
              "model_csv","regression_models.csv")
        term=st.radio("Predictor",["log_gdp","log_waste"],horizontal=True,
                      format_func=lambda x:"GDP per capita" if x=="log_gdp" else "Waste generation per capita")
        coef=T["coef"].loc[T["coef"].term.eq(term)]
        interval_chart(coef,"model","coefficient","ci95_low","ci95_high","regression_ci",
                       "Elasticity (nominal 95% HC3 interval)",height=360)
        e=T["elasticities"].copy()
        e["predictor"]=e.term.map({"log_gdp":"GDP per capita","log_waste":"Waste per capita"})
        table(e[["predictor","pct_change_for_10pct_higher","pct_change_ci_low","pct_change_ci_high"]].round(3),
              "elasticity_csv","conditional_elasticities.csv")
        for row in e.itertuples():
            direction="higher" if row.pct_change_for_10pct_higher>=0 else "lower"
            st.write(f"A 10% higher {row.predictor.lower()} is associated with "
                     f"**{abs(row.pct_change_for_10pct_higher):.2f}% {direction}** fitted pollution per capita, "
                     f"holding the other predictor constant (nominal 95% interval "
                     f"{row.pct_change_ci_low:+.2f}% to {row.pct_change_ci_high:+.2f}%).")
        st.caption("Conditional geometric-mean differences, not causal effects. R² refers to log pollution, not tonnes. HC3 protects against unequal variance under independence, not spatial dependence.")
    with tab4:
        diag=T["diag"].iloc[0]
        c=st.columns(3)
        c[0].metric("Maximum VIF",f"{diag.max_vif:.2f}")
        c[1].metric("Cook-screened areas",str(int(diag.flagged_cook_n)))
        c[2].metric("Breusch–Pagan p",format_p(diag.breusch_pagan_p_nominal))
        path=ROOT/"assets"/"statistics"/"05_regression_diagnostic_plots.png"
        if path.is_file():st.image(str(path),caption="Phase 4 primary model residual and influence diagnostics")
        else:st.info("Run Phase 4 to generate the diagnostic figure.")
        st.warning("The reviewed residual-versus-fitted plot shows curvature. Non-significant heteroskedasticity diagnostics do not establish that the functional form is correct.")
        sens=T["sensitivity_coef"]
        sc=st.radio("Sensitivity predictor",["log_gdp","log_waste"],horizontal=True,
                    format_func=lambda x:"GDP" if x=="log_gdp" else "Waste",key="sens_term")
        interval_chart(sens.loc[sens.term.eq(sc)],"analysis","coefficient","ci95_low","ci95_high",
                       "sensitivity_ci","Coefficient (nominal 95% HC3 interval)",height=440)
        st.subheader("Additional nonlinear model check")
        st.caption("Exploratory OLS comparison on the same positive classified sample. Quadratic GDP is centred on the training mean within each held-out fold; no model is automatically selected.")
        try:
            check,folds=cached_nonlinear(gdp)
            table(check.round(4),"nonlinear_csv","supplementary_nonlinear_comparison.csv")
            f=px.bar(check,x="model",y="pooled_holdout_rmse_log",color_discrete_sequence=[TEAL],
                    labels={"model":"Model","pooled_holdout_rmse_log":"Pooled leave-region-out RMSE (log units)"})
            baseline=check.pooled_mean_baseline_rmse_log.iloc[0]
            f.add_hline(y=baseline,line_dash="dash",line_color=ORANGE,
                        annotation_text="Training-mean baseline")
            chart(f,"nonlinear_holdouts",370)
            minrow=check.loc[check.pooled_holdout_rmse_log.idxmin()]
            linear=check.loc[check.model.eq("GDP + waste linear")].iloc[0]
            st.write(f"Lowest pooled holdout error among these exploratory models: **{minrow.model}** "
                     f"({minrow.pooled_holdout_rmse_log:.3f} log units), versus "
                     f"{linear.pooled_holdout_rmse_log:.3f} for the original combined linear specification. "
                     "Check regional errors and model assumptions; this is not a validated future prediction.")
            with st.expander("Fold-level evidence and download"):
                table(folds.round(4),"fold_csv","supplementary_geographic_holdouts.csv")
        except ValueError as exc:
            st.warning(f"Supplementary nonlinear comparison unavailable: {exc}")
        st.caption("The primary regression and its original intervals remain unchanged. This new comparison tests curvature and the incremental predictive value of waste using geographically held-out observations, not causal effects.")

def simulator():
    heading("Intervention simulator","RQ3 · Hypothetical reductions in pollution attributed to uncollected waste, using a fixed 2020 baseline.")
    st.caption(scope_label(scope))
    k=kpis(scope)
    st.warning("Scenario assumptions are illustrative and uncalibrated. Outputs are not policy forecasts, nor changes in municipal collection coverage.")
    a,b=st.tabs(["What-if calculator","Monte Carlo uncertainty"])
    with a:
        rate=st.slider("Assumed reduction in uncollected-source pollution (%)",0,100,25,key="fixed_rate")/100
        result=simulate_fixed(scope,rate)
        avoided=float(result.avoided_t.sum()); remaining=float(result.remaining_t.sum())
        c=st.columns(3)
        c[0].metric("Potential pollution avoided",million(avoided))
        c[1].metric("Remaining pollution",million(remaining))
        c[2].metric("Reduction of total pollution",percent(ratio(avoided,k["total"])))
        f=go.Figure()
        f.add_bar(x=["Baseline","What-if scenario"],y=[k["total"],remaining],name="Remaining pollution",marker_color=GREY)
        f.add_bar(x=["Baseline","What-if scenario"],y=[0,avoided],name="Avoided pollution",marker_color=TEAL)
        f.update_layout(barmode="stack",yaxis_title="Tonnes/year")
        chart(f,"whatif_stack",340)
        grp=result.groupby("region",as_index=False).agg(avoided_t=("avoided_t","sum"),remaining_t=("remaining_t","sum"))
        f=px.bar(grp.sort_values("avoided_t"),x="avoided_t",y="region",orientation="h",
                 labels={"avoided_t":"Avoided tonnes/year","region":"Region"},color_discrete_sequence=[TEAL])
        chart(f,"whatif_region",350)
        st.subheader("Area-level scenario results")
        table(result.sort_values("avoided_t",ascending=False).round(3),"fixed_csv","plasticwatch_what_if.csv",height=300)
        st.caption("Avoided = source-specific pollution × assumed reduction. Other pollution is kept constant. A zero source estimate contributes zero avoided pollution under this model.")
    with b:
        assumptions=T["assumptions"].copy()
        st.subheader("Effectiveness assumptions")
        shown=assumptions[["scenario","minimum_rate","mode_rate","maximum_rate"]].copy()
        for col in ["minimum_rate","mode_rate","maximum_rate"]:shown[col]*=100
        shown=shown.rename(columns={"minimum_rate":"Minimum (%)","mode_rate":"Mode (%)","maximum_rate":"Maximum (%)"})
        table(shown,"assumptions_csv","scenario_assumptions_pct.csv",download=False)
        target=st.number_input("Illustrative avoided-pollution target (million tonnes)",min_value=0.0,
                              value=10.0,step=.5,key="target_t")
        summary,draws=scenario_for_scope(scope,T["draws"],target*1e6)
        c=st.columns(3)
        for col,r in zip(c,summary.itertuples()):
            col.metric(r.scenario,million(r.mean_avoided_t),
                      help="Mean avoided pollution, based on 20,000 common-rate draws.")
            col.caption(f"Central 95% scenario interval: {million(r.p025_t)} – {million(r.p975_t)}")
        interval_chart(summary,"scenario","mean_avoided_t","p025_t","p975_t","scenario_intervals",
                       "Avoided pollution (tonnes/year)",colors=SCENARIO_COLORS,height=300,zero=False)
        f=px.histogram(draws,x="avoided_t",color="scenario",histnorm="probability density",
              barmode="overlay",opacity=.48,nbins=65,color_discrete_map=SCENARIO_COLORS,
              labels={"avoided_t":"Avoided pollution (tonnes/year)","scenario":"Scenario"})
        f.add_vline(x=target*1e6,line_dash="dash",line_color=INK)
        chart(f,"mc_histogram",390)
        st.subheader("Conditional target exceedance")
        f=px.bar(summary,x="scenario",y="probability_pct",color="scenario",color_discrete_map=SCENARIO_COLORS,
                 labels={"probability_pct":"Share of simulated draws (%)","scenario":"Scenario"},text_auto=".1f")
        f.update_yaxes(range=[0,105])
        chart(f,"target_probabilities",300)
        table(summary.round(4),"mc_csv","plasticwatch_selected_scenarios.csv")
        st.caption("Each draw uses one common effectiveness rate for all selected areas. Intervals represent variation under chosen assumptions, not confidence intervals. A target can be guaranteed or impossible by construction if outside a scenario's assumed support.")
        st.subheader("Sensitivity to dependence and distribution")
        st.caption("Full 241-area analysis from Phase 5 (not affected by region filters). Independent geography or alternative rate distributions change the width of the uncertainty interval.")
        sens=T["sim_sensitivity"]
        interval_chart(sens,"assumption","mean_avoided_t","p025_avoided_t","p975_avoided_t",
                       "mc_sensitivity","Avoided pollution (tonnes/year)",height=320,zero=False)
        table(sens[["assumption","mean_avoided_t","p025_avoided_t","p975_avoided_t","prob_avoided_ge_10m_conditional"]].round(4),
              "sim_sens_csv","simulation_sensitivity.csv")
    source_caption()

def responsibility():
    heading("Responsible data","Legal, ethical, equality and diversity considerations — evidence, mitigation and residual limitations.")
    matched=len(gdp); missing=len(full)-matched
    c=st.columns(3)
    c[0].metric("Environmental areas",str(len(full)))
    c[1].metric("GDP-matched areas",str(matched))
    c[2].metric("Missing GDP",f"{missing} ({100*missing/len(full):.1f}%)")
    st.subheader("Representation and missingness")
    coverage=T["coverage"].sort_values("gdp_coverage_pct")
    f=px.bar(coverage,x="gdp_coverage_pct",y="region",orientation="h",color_discrete_sequence=[TEAL],
          hover_data=["environmental_n","matched_gdp_n"],labels={"gdp_coverage_pct":"GDP coverage (%)","region":"Region"})
    f.update_xaxes(range=[0,100]);chart(f,"coverage",330)
    table(T["missingness"].round(3),"missing_csv","gdp_missingness.csv")
    st.markdown("""
**Equality and diversity.** GDP coverage is uneven. Small islands and territories are particularly vulnerable to exclusion; high emissions coverage does not equal representative area coverage. Country averages conceal inequalities by location, income, disability, ethnicity, gender and other characteristics. The data cannot identify which demographic groups face greater exposure or which groups benefit from interventions. We keep all eligible areas for descriptive and simulation analysis, use per-capita comparisons, disclose missingness and do not impute GDP. Absolute tonnage alone must not determine who receives assistance.

**Ethics and scientific validity.** There is no participant-level information in the analytic files as inspected. Estimated macroplastic emissions are not measured ocean pollution. Cross-sectional associations, shared model inputs, geographic dependence and incomplete coverage limit generalisation; the dashboard explicitly distinguishes correlation, fitted association and hypothetical scenario outcomes. A high ranking is not personal or national blame.

**Accessibility.** Charts provide axes, labelled units, tooltips and downloadable equivalent tables. Use text and numbers rather than colour alone. Tables preserve areas not drawn on the map. The dashboard should still be tested with keyboard navigation, zoom and screen-reader workflows; accessibility compliance has not been certified.

**UK data protection.** UK GDPR and the Data Protection Act 2018 regulate information about identifiable individuals. These area-level aggregates do not contain personal records as inspected; if identifiable data were added, reconsider lawful basis, data minimisation, retention and security. See [ICO anonymisation guidance](https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/data-sharing/anonymisation/).

**Data licensing and attribution.** Cottom et al. (2024), as processed by OWID, is the plastic-data provenance; GDP is from the World Bank. OWID's own work is generally CC BY 4.0, but third-party indicators keep their original licences. The World Bank's open data default is CC BY 4.0 with additional terms and exceptions. Check the exact downloaded indicators and archive their source-specific terms and licence evidence before public deployment or redistribution. See [OWID reuse terms](https://ourworldindata.org/termsofuse), [World Bank dataset terms](https://www.worldbank.org/ext/en/legal/terms-conditions/datasets) and the [original Dryad archive](https://doi.org/10.5061/dryad.8cz8w9gxb).

**Research ethics approval.** No approval is claimed. The supplied brief requires approval evidence if sensitive data are used; confirm the applicable Leeds Trinity procedure with the module leader and retain the determination. Do not collect or add sensitive personal data without appropriate review.

**Data governance.** Keep raw files unchanged, document transformations, avoid publishing credentials or student identifiers and use the module-provided GitHub repository. Record AI assistance, verify results independently, and include the required appendix.
""")

def methodology():
    heading("Methodology","Reproducibility, data sources, statistical rationale and limitations.")
    st.subheader("Investigation pipeline")
    st.markdown("""
| Phase | Evidence and method |
|---|---|
| 1–2 | Inspect schemas and missingness; verify raw hashes; filter 2020 and ISO-coded observations; join by area code/year; keep municipal collection separate |
| 3 | Descriptive statistics, distribution shape, area and regional rankings, ratios of sums, raw/rank/log correlations |
| 4 | Kruskal–Wallis, pairwise Mann–Whitney, Holm correction, Spearman permutation tests and bootstrap intervals, HC3 log regression, VIF/influence and geographic holdouts |
| 5 | Deterministic scenarios, 20,000 triangular draws per scenario, analytical benchmarks, distribution/dependence sensitivity |
| 6 | Validated exports, interactive filtering, comparable charts and a supplementary quadratic-GDP model check |
""")
    st.markdown("""
**Success criteria:** RQ1 requires reconciled area and regional totals, clear per-person metrics and evidence of differences; RQ2 requires effect estimates, nominal uncertainty, alternative models and limitations; RQ3 requires bounded conserved outcomes and transparent scenario uncertainty. Success does not require statistical significance or any particular direction of effect.

**Selection of methods:** Rank tests suit skewed distributions and compare ranks rather than assuming means normally distributed. Log-scale OLS makes elasticities interpretable; robust standard errors address heteroskedasticity under independence. Nonlinear models test functional form. Monte Carlo simulation propagates stated rate uncertainty; it cannot recover missing empirical effectiveness evidence.

**Alternatives and limitations:** Unadjusted correlations cannot isolate predictor relationships; ordinary ANOVA and raw-scale regression may be sensitive to distributional assumptions; unconstrained normal rates can exceed physical bounds; independent area draws may understate aggregate uncertainty. Tests are based on the same EDA sample and assume independence/exchangeability. The single-year data are not a longitudinal or causal study. All macroplastic indicators are estimated, not direct environmental measurements. No source-model uncertainty, intervention cost, displacement or implementation evidence is propagated in the scenarios.
""")
    st.subheader("Validation evidence")
    for key,label in [("eda_validation","EDA"),("stats_validation","Statistics"),("sim_validation","Simulation")]:
        v=T[key]; count=int(v.passed.astype(str).str.lower().eq("true").sum())
        with st.expander(f"{label}: {count}/{len(v)} saved checks passed"):
            st.dataframe(v,hide_index=True,**stretch(st.dataframe))
    st.caption("Saved notebook checks plus live dashboard reconciliation verify internal consistency, not source truth or policy effectiveness.")
    source=ROOT/"data"/"metadata"/"data_sources.csv"
    if source.is_file():
        st.subheader("Dataset provenance register")
        table(pd.read_csv(source),"sources_csv","data_sources.csv",height=280)

{"Overview":overview,"Geographical analysis":geography,"Statistical analysis":statistics,
 "Intervention simulator":simulator,"Responsible data":responsibility,
 "Methodology":methodology}[page]()
