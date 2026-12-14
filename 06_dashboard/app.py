"""Mortgage default risk at scale: live demo dashboard.

    streamlit run 06_dashboard/app.py

Reads only our own outputs (no raw Freddie Mac data):
  02_mapreduce/results/mr_rates.tsv, mr_transitions.tsv   (Hadoop Streaming jobs)
  05_model/mllib_results.json                             (Spark MLlib on Dataproc)
  05_model/results/, results_macro/, results_dq/                      (XGBoost + GRU, metrics, saved models)
  04_macro/macro_state_month.csv, 07_hive/results/        (macro table, Hive query outputs)
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from score import contributions, derive, load_models, score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MR = os.path.join(ROOT, "02_mapreduce", "results")
RES = os.path.join(ROOT, "05_model", "results")
RES_MACRO = os.path.join(ROOT, "05_model", "results_macro")
RES_DQ = os.path.join(ROOT, "05_model", "results_dq")
HIVE = os.path.join(ROOT, "07_hive", "results")
MACRO_CSV = os.path.join(ROOT, "04_macro", "macro_state_month.csv")
STATES = ["C", "30", "60", "90+", "PREPAID", "DEFAULT", "OTHER"]
VINTAGES = [2005, 2006, 2007, 2008, 2018, 2019, 2020, 2021, 2022]
MODEL_ORDER = ["Logistic Regression (MLlib)", "GBT (MLlib)", "XGBoost (GPU)", "GRU (GPU)"]

st.set_page_config(page_title="Mortgage Default Risk", layout="wide")

# Colours: validated categorical slots in fixed order, one blue ramp for magnitude,
# a blue/red pair for "lowers / raises risk". Each model keeps its colour on every chart.
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MODEL_COLORS = dict(zip(MODEL_ORDER, SLOT))
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
RAISES, LOWERS = "#ec4647", "#257de0"
INK, MUTED, GRID = "#1b2a41", "#5b6577", "#e6e9ef"


def style(fig, legend=True, height=None):
    """Quiet axes and grid, readable hover, legend in one row above the plot."""
    fig.update_layout(font=dict(color=INK, size=13), plot_bgcolor="white", paper_bgcolor="white",
                      margin=dict(l=10, r=10, b=10,
                                  t=(85 if legend else 50) if fig.layout.title.text else 30),
                      hoverlabel=dict(bgcolor="white", font_color=INK, bordercolor=GRID),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
                      showlegend=legend, title_font=dict(size=15, color=INK))
    if height:
        fig.update_layout(height=height)
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont_color=MUTED, title_font_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont_color=MUTED,
                     title_font_color=MUTED)
    return fig


def us_map(df, color, title, rng=None, hover=None):
    fig = px.choropleth(df, locations="state", locationmode="USA-states", scope="usa", color=color,
                        color_continuous_scale=BLUES, range_color=rng, hover_data=hover, title=title,
                        labels={color: "%"})
    fig.update_traces(marker_line_color="white", marker_line_width=0.8)
    fig.update_geos(bgcolor="white", lakecolor="white", showlakes=False)
    return style(fig, legend=False).update_layout(coloraxis_colorbar=dict(thickness=10, len=0.7, title=""))


PCT = st.column_config.NumberColumn(format="%.1f%%")


@st.cache_data
def rates():
    d = pd.read_csv(f"{MR}/mr_rates.tsv", sep="\t", header=None, names=["key", "v"])
    d[["vintage", "state"]] = d.key.str.split("|", expand=True)
    d[["loans", "defaulted", "prepaid"]] = d.v.str.split(",", expand=True).astype(int)
    d["vintage"] = d.vintage.astype(int)
    return d[d.vintage.isin(VINTAGES)].drop(columns=["key", "v"])


@st.cache_data
def transitions():
    d = pd.read_csv(f"{MR}/mr_transitions.tsv", sep="\t", header=None, names=["key", "n"])
    d[["vintage", "frm", "to"]] = d.key.str.split("|", expand=True)
    d["vintage"] = d.vintage.astype(int)
    return d[d.vintage.isin(VINTAGES) & (d.frm != "end")]


@st.cache_data
def metrics():
    names = {"LogisticRegression": MODEL_ORDER[0], "GBT": MODEL_ORDER[1], "GBTClassifier": MODEL_ORDER[1],
             "XGBoost": MODEL_ORDER[2], "GRU": MODEL_ORDER[3]}
    m = pd.concat([pd.DataFrame(json.load(open(os.path.join(ROOT, "05_model", "mllib_results.json")))),
                   pd.read_csv(f"{RES}/metrics.csv")], ignore_index=True)
    m["model"] = m.model.map(names).fillna(m.model)
    return m


@st.cache_data
def state_drop():
    """2007 vintage lifetime default rate vs state HPI peak (2006-07) to trough (2008-11); same as Hive Q4."""
    m = pd.read_csv(MACRO_CSV)
    hp = m.groupby("state").apply(lambda d: d[d.period.between(200801, 201112)].hpi.min()
                                  / d[d.period.between(200601, 200712)].hpi.max() - 1, include_groups=False)
    r = rates().query("vintage == 2007 and loans >= 1000").assign(default_pct=lambda d: 100 * d.defaulted / d.loans)
    return r.assign(hpi_drop_pct=100 * r.state.map(hp).values).dropna()


@st.cache_resource
def models():
    return load_models(RES, "pre2020")


st.title("Mortgage default risk at scale")
st.markdown("Which US mortgages go 90+ days late in the next 12 months? Freddie Mac loan-level data for "
            "17.9M loans, vintages 2005-2008 and 2018-2022, processed on the NYU Dataproc cluster.")
tab_pipe, tab_mr, tab_hive, tab_models, tab_score = st.tabs(
    ["Pipeline", "MapReduce insights", "Hive + macro", "Model results", "Score a loan"])

# ---------------------------------------------------------------- Pipeline
with tab_pipe:
    c = st.columns(4)
    c[0].metric("Loans", "17.9M", border=True)
    c[1].metric("Monthly records", "946M", border=True)
    c[2].metric("Parquet in HDFS", "6.1 GB", border=True)
    c[3].metric("Loan-year panel", "72.1M rows", border=True)
    st.graphviz_chart("""
    digraph { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#eef4fc", color="#9dc8f7", fontcolor="#1b2a41", fontname="Helvetica"]; edge [color="#8a94a6"];
      fm [label="Freddie Mac\\nSFLLD zips"]; hdfs [label="HDFS Parquet\\n(Snappy, vintage/quarter)"];
      mr [label="Hadoop Streaming\\nMapReduce"]; spark [label="Spark features\\nloan-year panel"];
      mllib [label="Spark MLlib\\nLR + GBT"]; pc [label="GPU PC\\nXGBoost + GRU"]; dash [label="This dashboard"];
      macro [label="Macro data\\nFHFA, BLS, PMMS"]; hive [label="Hive warehouse\\nstar join"];
      fm -> hdfs -> mr -> dash; hdfs -> spark -> mllib -> dash; spark -> pc -> dash;
      macro -> hive; hdfs -> hive; mr -> hive; hive -> dash; macro -> pc }""")
    st.markdown("- **Label:** 90+ days delinquent or a default zero-balance code (02/03/09) "
                "within the next 12 months.\n"
                "- **Out-of-time splits:** train on outcomes known by Dec 2006 (or Dec 2019), "
                "test on later vintages and periods only.\n"
                "- **Cluster:** NYU Dataproc (Hadoop 3.3.6, Spark 3.5.3), 20 GB HDFS quota.")

# ---------------------------------------------------------------- MapReduce
with tab_mr:
    r = rates()
    by_v = r.groupby("vintage")[["loans", "defaulted", "prepaid"]].sum()
    by_v["Default %"] = 100 * by_v.defaulted / by_v.loans
    by_v["Prepay %"] = 100 * by_v.prepaid / by_v.loans
    st.subheader("Lifetime outcome by vintage")
    fig = px.bar(by_v.reset_index().melt("vintage", ["Default %", "Prepay %"]),
                 x="vintage", y="value", color="variable", barmode="group",
                 color_discrete_sequence=SLOT, labels={"value": "% of loans", "vintage": "Vintage"},
                 hover_data={"value": ":.1f"})
    fig.update_traces(marker_line_color="white", marker_line_width=2, marker_cornerradius=4)
    st.plotly_chart(style(fig).update_xaxes(type="category"), width="stretch")

    left, right = st.columns(2)
    with left:
        v = st.select_slider("Vintage (map)", sorted(r.vintage.unique()), value=2007)
        rv = r[r.vintage == v].assign(rate=lambda d: 100 * d.defaulted / d.loans)
        st.plotly_chart(us_map(rv, "rate", f"Share of {v} loans that ever defaulted",
                               hover={"loans": ":,", "defaulted": ":,", "rate": ":.1f"}), width="stretch")
        top = rv[rv.loans >= 1000].nlargest(5, "rate")[["state", "loans", "rate"]]
        st.dataframe(top.rename(columns={"rate": "Default %"}), hide_index=True,
                     column_config={"Default %": PCT, "loans": st.column_config.NumberColumn(format="localized")})
    with right:
        tv = st.select_slider("Vintage (transitions)", sorted(r.vintage.unique()), value=2007)
        t = transitions().query("vintage == @tv").pivot_table(index="frm", columns="to", values="n", aggfunc="sum")
        t = t.reindex(index=[s for s in STATES if s in t.index], columns=[s for s in STATES if s in t.columns])
        t = 100 * t.div(t.sum(axis=1), axis=0)
        fig = px.imshow(t.round(2), text_auto=".1f", color_continuous_scale=BLUES, aspect="auto",
                        labels={"x": "Next month", "y": "This month", "color": "%"},
                        title=f"Month-to-month status changes, {tv} vintage (%)")
        fig.update_traces(xgap=2, ygap=2)
        st.plotly_chart(style(fig, legend=False).update_xaxes(type="category").update_yaxes(type="category")
                        .update_layout(coloraxis_showscale=False), width="stretch")
        st.caption("Monthly transition probabilities, row-normalized.")

# ---------------------------------------------------------------- Hive + macro
with tab_hive:
    st.caption("Hive external tables over the HDFS Parquet, joined with state house prices (FHFA), "
               "unemployment (BLS) and the 30-year mortgage rate (Freddie Mac PMMS). All 72M loan-years.")
    h1, h2 = st.columns(2)
    q2 = pd.read_csv(f"{HIVE}/q2_hpi.csv")
    def hive_bar(df, title):
        fig = px.bar(df, x="bucket", y="default_pct", text="default_pct", title=title,
                     color_discrete_sequence=SLOT, labels={"bucket": "", "default_pct": "Default %"})
        fig.update_traces(texttemplate="%{y:.1f}%", textposition="outside", textfont_color=INK,
                          marker_cornerradius=4, cliponaxis=False)
        return style(fig, legend=False)
    h1.plotly_chart(hive_bar(q2, "12-month default rate by house price change since origination"),
                    width="stretch")
    q3 = pd.read_csv(f"{HIVE}/q3_unemployment.csv")
    h2.plotly_chart(hive_bar(q3, "12-month default rate by state unemployment rate"), width="stretch")
    sd = state_drop()
    corr = np.corrcoef(sd.default_pct, sd.hpi_drop_pct)[0, 1]
    fig = px.scatter(sd, x="hpi_drop_pct", y="default_pct", text="state", size="loans", size_max=28,
                     color_discrete_sequence=SLOT,
                     title=f"2007 vintage by state: lifetime default vs house price drop (correlation {corr:.2f})",
                     labels={"hpi_drop_pct": "House price change, 2006-07 peak to 2008-11 trough (%)",
                             "default_pct": "Ever defaulted (%)"})
    fig.update_traces(textposition="top center", textfont=dict(size=10, color=MUTED),
                      marker=dict(opacity=0.85, line=dict(color="white", width=2)))
    st.plotly_chart(style(fig, legend=False, height=480), width="stretch")

# ---------------------------------------------------------------- Models
with tab_models:
    m = metrics()
    exp = st.radio("Experiment", ["pre2007", "pre2020"], horizontal=True,
                   format_func={"pre2007": "Train to Dec 2006", "pre2020": "Train to Dec 2019"}.get)
    me = m[m.experiment == exp]
    metric = st.radio("Metric", ["roc_auc", "pr_auc"], horizontal=True,
                      format_func={"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}.get)
    best = me.loc[me.groupby("test")[metric].idxmax()]
    k1, k2, k3 = st.columns(3)
    k1.metric("Best model on most slices", best.model.mode().iat[0].split(" (")[0],
              f"top on {best.model.value_counts().iat[0]} of {len(best)} slices", delta_color="off", delta_arrow="off", border=True)
    k2.metric(f"Best {'ROC-AUC' if metric == 'roc_auc' else 'PR-AUC'}", f"{me[metric].max():.3f}",
              me.loc[me[metric].idxmax(), "test"], delta_color="off", delta_arrow="off", border=True)
    k3.metric("Test slices", f"{me.test.nunique()}", "out of time, never random", delta_color="off", delta_arrow="off", border=True)
    # A dot plot, not bars: AUC differences are small, and bars would need a cut-off axis.
    fig = px.scatter(me, x="test", y=metric, color="model", symbol="model",
                     category_orders={"model": MODEL_ORDER}, color_discrete_map=MODEL_COLORS,
                     labels={"test": "Test slice", metric: "ROC-AUC" if metric == "roc_auc" else "PR-AUC"},
                     hover_data={metric: ":.3f"})
    fig.update_traces(marker=dict(size=13, line=dict(color="white", width=2)))
    st.plotly_chart(style(fig, height=420), width="stretch")
    show = me.pivot_table(index="test", columns="model", values=metric, sort=False)[MODEL_ORDER]
    st.dataframe(show, width="stretch",
                 column_config={m_: st.column_config.NumberColumn(format="%.3f") for m_ in MODEL_ORDER})

    runs = [(lbl, f"{d}/metrics.csv") for lbl, d in
            [("base", RES), ("+ macro", RES_MACRO), ("+ macro + state dq", RES_DQ)] if os.path.exists(f"{d}/metrics.csv")]
    if len(runs) > 1:
        st.subheader("Adding macro and state delinquency features (XGBoost and GRU)")
        k = ["experiment", "model", "test"]
        cmp_ = None
        for lbl, f in runs:
            x = pd.read_csv(f)[k + ["default_rate", "mean_pred", "roc_auc", "pr_auc"]].rename(
                columns={c: f"{c} ({lbl})" for c in ["mean_pred", "roc_auc", "pr_auc"]})
            cmp_ = x if cmp_ is None else cmp_.merge(x.drop(columns="default_rate"), on=k)
        cmp_ = cmp_.query("experiment == @exp").drop(columns="experiment")
        for c_ in [c for c in cmp_ if c.startswith(("default_rate", "mean_pred"))]:
            cmp_[c_] = (100 * cmp_[c_]).round(2).astype(str) + "%"
        order = ["model", "test", "default_rate"] + [f"{m} ({lbl})" for m in ["mean_pred", "roc_auc", "pr_auc"]
                                                     for lbl, _ in runs]
        st.dataframe(cmp_[order].round(3).rename(columns=lambda c: c.replace("default_rate", "actual default")
                                                 .replace("mean_pred", "predicted")),
                     hide_index=True, width="stretch")
        st.caption("Macro: house price change since origination, mark-to-market LTV, state unemployment and its "
                   "12-month change, mortgage rate and refinance incentive. State dq (Spark over 954M live "
                   "loan-months): the state's share of live loans 30+ and 90+ days late last month and the 6-month "
                   "change. Only data known by the observation month is used. State dq helps XGBoost on the crisis "
                   "vintages, not the GRU.")

    # Observed vs predicted default rate by state (postprocess.py -> state_preds.csv).
    sp_files = {"base features": f"{RES}/state_preds.csv", "+ macro features": f"{RES_MACRO}/state_preds.csv",
                "+ macro + state dq": f"{RES_DQ}/state_preds.csv"}
    sp_files = {k_: v_ for k_, v_ in sp_files.items() if os.path.exists(v_)}
    if sp_files:
        st.subheader("Observed vs predicted default rate by state")
        s1, s2, s3 = st.columns(3)
        feats = s1.selectbox("Features", list(sp_files), key="sp_feat")
        sp = pd.read_csv(sp_files[feats]).query("experiment == @exp and n >= 500")
        sp_model = s2.selectbox("Model", sorted(sp.model.unique()), key="sp_model")
        sp_test = s3.selectbox("Test slice", list(dict.fromkeys(sp.test)), key="sp_test")
        sv = sp[(sp.model == sp_model) & (sp.test == sp_test)].assign(
            observed=lambda d: 100 * d.observed, predicted=lambda d: 100 * d.predicted)
        hi = float(max(sv.observed.max(), sv.predicted.max()))
        m1, m2 = st.columns(2)
        for col_, what in [(m1, "observed"), (m2, "predicted")]:
            col_.plotly_chart(us_map(sv, what, f"{what.capitalize()} 12-month default rate (%)", (0, hi),
                                     {"n": ":,", "observed": ":.2f", "predicted": ":.2f"}), width="stretch")
        r_ = np.corrcoef(sv.observed, sv.predicted)[0, 1] if len(sv) > 2 else float("nan")
        st.caption(f"{len(sv)} states with at least 500 loan-years. Across states the predicted rate correlates "
                   f"{r_:.2f} with the observed one; average observed {sv.observed.mean():.2f}% vs predicted "
                   f"{sv.predicted.mean():.2f}% (unweighted by state). Same colour scale on both maps.")

    # Recalibration on the most recent fully observed year (postprocess.py -> recalibration.csv).
    rc = [pd.read_csv(f).assign(features=k_) for k_, f in
          [("base", f"{RES}/recalibration.csv"), ("+ macro", f"{RES_MACRO}/recalibration.csv"),
           ("+ macro + state dq", f"{RES_DQ}/recalibration.csv")] if os.path.exists(f)]
    if rc:
        st.subheader("Recalibrating on the latest observed year")
        rc = pd.concat(rc).query("experiment == @exp")
        show_rc = rc[["case", "features", "model", "method", "actual", "mean_pred", "ece", "roc_auc"]].copy()
        for c_ in ["actual", "mean_pred"]:
            show_rc[c_] = (100 * show_rc[c_]).round(2).astype(str) + "%"
        st.dataframe(show_rc.round({"ece": 4, "roc_auc": 3}).rename(
            columns={"mean_pred": "predicted", "ece": "calibration error"}), hide_index=True, width="stretch")
        st.caption("Platt and isotonic recalibration, fitted on the latest year whose outcomes were fully known, then "
                   "applied to later observations only. Both keep the ranking (AUC). They help when the regime "
                   "persists and backfire when it reverses: fitted on the 2020 pandemic peak, they over-predict 2022-23.")

    lf = pd.read_csv(f"{RES}/lift.csv").query("experiment == @exp")
    sl = st.selectbox("Lift by decile: test slice", lf.test.unique())
    fig = px.bar(lf[lf.test == sl], x="decile", y="lift", color="model", barmode="group",
                 color_discrete_map={"XGBoost": MODEL_COLORS[MODEL_ORDER[2]], "GRU": MODEL_COLORS[MODEL_ORDER[3]]},
                 labels={"decile": "Risk decile (1 = riskiest)", "lift": "Lift over average"})
    fig.update_traces(marker_line_color="white", marker_line_width=2, marker_cornerradius=4)
    st.plotly_chart(style(fig).update_xaxes(dtick=1), width="stretch")
    st.image(f"{RES}/{exp}_roc.png")
    st.image(f"{RES}/{exp}_calibration.png")

# ---------------------------------------------------------------- Score a loan
with tab_score:
    xg, net, g = models()
    st.caption("Scores with the models trained on outcomes known by Dec 2019. "
               "Probability of 90+ days delinquency or default in the next 12 months.")
    preset = st.radio("Start from", ["Clean borrower", "Recently delinquent"], horizontal=True)
    bad = preset == "Recently delinquent"
    k = preset  # widget keys per preset so switching resets the inputs

    a, b, c = st.columns(3)
    fico = a.slider("FICO", 300, 850, 640 if bad else 760, key=f"fico{k}")
    ltv = a.slider("Original LTV %", 20, 100, 95 if bad else 75, key=f"ltv{k}")
    dti = a.slider("DTI %", 5, 65, 45 if bad else 30, key=f"dti{k}")
    orig_upb = b.number_input("Original balance $", 20000, 2000000, 250000, 10000, key=f"upb{k}")
    rate = b.number_input("Interest rate %", 1.0, 12.0, 6.5 if bad else 3.0, 0.125, key=f"rate{k}")
    age = b.slider("Loan age (months)", 1, 360, 36 if bad else 12, key=f"age{k}")
    state = c.selectbox("State", [s for s in g["levels"]["state"] if s != "NA"],
                        index=[s for s in g["levels"]["state"] if s != "NA"].index("FL" if bad else "CA"),
                        key=f"st{k}")
    pur = [s for s in g["levels"]["purpose"] if s != "NA"]
    occ = [s for s in g["levels"]["occupancy"] if s != "NA"]
    purpose = c.selectbox("Purpose (P purchase, C cash-out, N refi)", pur,
                          index=pur.index("C" if bad else "P"), key=f"pu{k}")
    occupancy = c.selectbox("Occupancy (P primary, I investor, S second)", occ,
                            index=occ.index("P"), key=f"oc{k}")

    st.markdown("**Last 12 months** (month 0 = now). Delinquency: 0 current, 1 = 30 days, 2 = 60 days, ...")
    hist = pd.DataFrame({"months ago": range(12),
                         "delinquency": [1, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0] if bad else [0] * 12})
    hist = st.data_editor(hist, disabled=["months ago"], hide_index=True, key=f"h{k}",
                          width="stretch", height=460)
    dq = hist.delinquency.clip(0, 99).to_numpy()

    paid = 1 - age / 360 * 0.6  # rough amortization for the demo, not a schedule
    loan = {"fico": fico, "ltv": ltv, "cltv": ltv, "dti": dti, "orig_upb": orig_upb, "orig_rate": rate,
            "orig_term": 360, "mi_pct": 25 if ltv > 80 else 0, "num_units": 1, "num_borrowers": 1,
            "loan_age": age, "current_upb": orig_upb * paid, "current_rate": rate, "eltv": np.nan,
            "ever_mod": 0, "defer_12m": 0, "upb_ratio": paid, **derive(dq),
            "state": state, "purpose": purpose, "occupancy": occupancy, "channel": "R",
            "property_type": "SF", "first_time_buyer": "N", "borrower_assistance": "NA"}
    upbchg = [0.0 if d >= 1 else -0.002 for d in dq]  # missed payment -> balance does not drop
    p_xgb, p_gru = score(loan, dq, upbchg, (xg, net, g))

    base = 100 * metrics().query("experiment == 'pre2020'").default_rate.mean()
    r1, r2, r3 = st.columns(3)
    r1.metric("XGBoost: chance of default", f"{100 * p_xgb:.2f}%", f"{p_xgb * 100 / base:.1f}x average",
              delta_color="off", delta_arrow="off", border=True)
    r2.metric("GRU: chance of default", f"{100 * p_gru:.2f}%", f"{p_gru * 100 / base:.1f}x average",
              delta_color="off", delta_arrow="off", border=True)
    r3.metric("Average test default rate", f"{base:.1f}%", border=True)

    ctr = contributions(loan, (xg, net, g))
    ctr = ctr[ctr.abs().nlargest(10).index].sort_values()
    fig = px.bar(x=ctr.values, y=ctr.index, orientation="h",
                 color=np.where(ctr.values > 0, "Raises risk", "Lowers risk"),
                 color_discrete_map={"Raises risk": RAISES, "Lowers risk": LOWERS},
                 labels={"x": "Push on log-odds of default (XGBoost SHAP)", "y": ""},
                 title="Why: top 10 drivers of the XGBoost score")
    fig.update_traces(marker_cornerradius=4)
    st.plotly_chart(style(fig, height=420).update_xaxes(showgrid=True, gridcolor=GRID, zeroline=True,
                                                        zerolinecolor=MUTED), width="stretch")
