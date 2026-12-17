"""Build thesis appendix exhibits from Script 44 CSV outputs.

Figures: A1 historical clusters; A2 actual international dataset excerpt;
         A3 optional decile coefficients. No research-design diagram.
Tables:  A1 sample flow; A2 codebook; A3 ownership data audit;
         A4 regression output; A5 interaction robustness.

Run in VS Code terminal:
    python scripts/45_build_thesis_appendix.py

Requires: pandas, numpy, matplotlib. Does NOT rerun regressions.
Edit ROOT below if the thesis folder is in a different location.
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("THESIS_ROOT", r"G:\My Drive\Columbia Thesis"))
DATA = ROOT / "data" / "processed" / "stage1_final_pipeline"
OUT = ROOT / "outputs" / "thesis_appendix"
OUT.mkdir(parents=True, exist_ok=True)


def read(filename):
    path = DATA / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run Script 44 first.")
    return pd.read_csv(path, low_memory=False)


def save_table(df, filename):
    path = OUT / filename
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print("Created:", path)


def save_figure(fig, filename):
    path = OUT / filename
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print("Created:", path)


# Remove only two named outputs from the OLD version so the appendix
# directory does not retain mislabeled diagrams or cluster figures.
for obsolete_name in (
    "Figure_A1_research_design.png",
    "Figure_A2_historical_FDI_clusters.png",
    "Optional_Figure_A3_decile_coefficients.png",
):
    old = OUT / obsolete_name
    if old.exists():
        old.unlink()
        print("Removed outdated exhibit:", old)


# FIGURE A1: Plot the observed historical GMM cluster medians.
profiles = read("04_historical_country_classification.csv")
periods = ["1990s", "2000s", "2010s", "2020-23"]
classified = profiles.dropna(subset=["cluster"] + periods).copy()
classified["cluster"] = classified["cluster"].astype(int)
fig, ax = plt.subplots(figsize=(9, 5.3))
for cluster, group in classified.groupby("cluster", sort=True):
    medians = group[periods].median().astype(float).to_numpy()
    suffix = " — highest FDI" if cluster == classified["cluster"].max() else ""
    ax.plot(periods, medians, marker="o", lw=2,
            label=f"Cluster {cluster} (n={len(group)}){suffix}")
ax.set_title("Figure A1. Historical inward FDI dependence by GMM cluster")
ax.set_ylabel("Median inward FDI stock / GDP (%)")
ax.grid(axis="y", alpha=0.3)
ax.legend(frameon=False)
fig.text(0.10, 0.01,
         "Clusters are retrospective and descriptive; FDI stocks may include financial pass-through.",
         fontsize=8)
fig.tight_layout(rect=[0, 0.04, 1, 1])
save_figure(fig, "Figure_A1_historical_FDI_clusters.png")

# FIGURE A2: Real data excerpt from the constructed international estimation panel.
# This is an image generated from the actual CSV, not simulated observations.
sample_source = read("33_STAGE1_FULL_ELIGIBLE_SAMPLE.csv")
sample_cols = {
    "country_code": "Country",
    "start_year": "Start",
    "end_year": "End",
    "welfare_type": "Welfare type",
    "median_growth": "Median\ngrowth (%)",
    "bottom40_growth": "Bottom 40%\ngrowth (%)",
    "prior_fdi_prim_pct_gdp": "Primary FDI\n(% GDP)",
    "prior_fdi_manu_pct_gdp": "Manufacturing FDI\n(% GDP)",
    "prior_fdi_serv_pct_gdp": "Services FDI\n(% GDP)",
}
missing_sample = sorted(set(sample_cols) - set(sample_source.columns))
if missing_sample:
    raise ValueError(
        f"Dataset screenshot needs columns missing from output 33: {missing_sample}"
    )

# Show up to ten countries, rather than ten adjacent intervals of one country.
# Values and dates are otherwise unchanged; only display rounding is applied.
snapshot = (
    sample_source.sort_values(["country_code", "start_year", "end_year"])
    .drop_duplicates(subset=["country_code"])
    .head(10)[list(sample_cols)]
    .rename(columns=sample_cols)
    .copy()
)
if snapshot.empty:
    raise ValueError("Output 33 contains no rows to display.")

for field in snapshot.columns:
    if field in ("Start", "End"):
        snapshot[field] = snapshot[field].map(lambda v: f"{int(v)}" if pd.notna(v) else "—")
    elif pd.api.types.is_numeric_dtype(snapshot[field]):
        snapshot[field] = snapshot[field].map(
            lambda v: f"{v:+.2f}" if pd.notna(v) else "—"
        )
snapshot = snapshot.fillna("—")
fig, ax = plt.subplots(figsize=(15.4, 4.8))
ax.axis("off")
ax.set_title(
    "Figure A2. Excerpt from the constructed international regression dataset",
    fontsize=13, fontweight="bold", loc="left", pad=16
)
table_artist = ax.table(
    cellText=snapshot.astype(str).values.tolist(),
    colLabels=list(snapshot.columns),
    cellLoc="center",
    colLoc="center",
    loc="upper center",
    bbox=[0.0, 0.23, 1.0, 0.68],
    colWidths=[0.075, 0.055, 0.055, 0.125, 0.12, 0.13, 0.12, 0.16, 0.16],
)
table_artist.auto_set_font_size(False)
table_artist.set_fontsize(8.4)
for (r, c), cell in table_artist.get_celld().items():
    cell.set_edgecolor("#d9dee5")
    cell.set_linewidth(0.6)
    if r == 0:
        cell.set_facecolor("#243b55")
        cell.get_text().set_color("white")
        cell.get_text().set_fontweight("bold")
    elif r % 2 == 0:
        cell.set_facecolor("#eff3f7")
    else:
        cell.set_facecolor("white")

fig.text(
    0.02, 0.095,
    "Source: Script 44 output 33_STAGE1_FULL_ELIGIBLE_SAMPLE.csv; "
    "one observed survey interval per country (up to ten countries).",
    fontsize=8.5, color="#46515d"
)
fig.text(
    0.02, 0.050,
    "Growth = annualized percentage change in log welfare; "
    "FDI = mean annual net inflows as a share of GDP over the preceding four years.",
    fontsize=8.5, color="#46515d"
)
save_figure(fig, "Figure_A2_regression_dataset_sample.png")

# TABLE A1: Sample flow (all counts calculated from actual CSVs).
surveys = read("05_comparable_national_pip_surveys.csv")
spells = read("06_all_comparable_welfare_spells.csv")
eligible = read("33_STAGE1_FULL_ELIGIBLE_SAMPLE.csv")
decile_audit = read("39_STAGE1_DECILE_SAMPLE_AUDIT.csv")
robust = read("43_STAGE1_CONDITIONAL_ROBUSTNESS.csv")
primary_decile = decile_audit.loc[
    (decile_audit["specification"] == "PRIMARY_relative_to_D5")
    & (decile_audit["outcome"] == "gap_d1_d5")
]
interaction = robust.loc[
    (robust["outcome"] == "bottom20_minus_uppermiddle20")
    & (robust["specification"] == "baseline")
]
nonoverlap = robust.loc[
    (robust["outcome"] == "bottom20_minus_uppermiddle20")
    & (robust["specification"] == "nonoverlap")
]
if len(primary_decile) != 1 or len(interaction) != 1 or len(nonoverlap) != 1:
    raise ValueError("Unexpected regression-audit labels; inspect CSVs 39 and 43.")
sample_flow = pd.DataFrame([
    ["Valid comparable national PIP surveys", len(surveys), surveys.country_code.nunique()],
    ["Comparable welfare-growth intervals", len(spells), spells.country_code.nunique()],
    ["Intervals with full preceding sectoral FDI", len(eligible), eligible.country_code.nunique()],
    ["Primary relative-decile regressions (+ GDP control)",
     int(primary_decile.iloc[0]["n_intervals"]), int(primary_decile.iloc[0]["n_countries"])],
    ["Manufacturing x industry employment interaction",
     int(interaction.iloc[0]["intervals"]), int(interaction.iloc[0]["countries"])],
    ["Nonoverlapping interaction intervals",
     int(nonoverlap.iloc[0]["intervals"]), int(nonoverlap.iloc[0]["countries"])],
], columns=["Selection stage", "Observations", "Countries"])
save_table(sample_flow, "Table_A1_sample_flow.csv")

# TABLE A2: Codebook of variables actually constructed/used in Script 44.
codebook = [
    ("median_growth", "Annualized log growth of PIP median welfare", "PIP", "Survey t to survey t+k, k>=4"),
    ("bottom40_growth", "Annualized log growth of mean welfare, percentiles 1-40", "PIP", "Survey interval"),
    ("bottom40_minus_median_growth", "Bottom-40 growth minus median growth", "Constructed from PIP", "Survey interval"),
    ("g_d1 ... g_d10", "Annualized log growth of weighted mean welfare by decile", "PIP", "Survey interval"),
    ("gap_d1_d5 ... gap_d10_d5", "Decile growth minus fifth-decile growth (excluding D5)", "Constructed from PIP", "Survey interval"),
    ("bottom20_minus_uppermiddle20", "Growth of mean welfare in D1-D2 minus growth in D8-D9", "Constructed from PIP", "Survey interval"),
    ("x_prior_prim", "asinh(mean primary FDI flow / GDP, in percentage points)", "TEP replication data", "t-4 through t-1"),
    ("x_prior_manu", "asinh(mean manufacturing FDI flow / GDP, in percentage points)", "TEP replication data", "t-4 through t-1"),
    ("x_prior_serv", "asinh(mean services FDI flow / GDP, in percentage points)", "TEP replication data", "t-4 through t-1"),
    ("emp_agriculture_pct", "Agriculture employment share, percent", "WDI/ILO", "t-5"),
    ("emp_industry_pct", "Industry employment share, including manufacturing, mining, construction, utilities", "WDI/ILO", "t-5"),
    ("emp_services_pct", "Services employment share, percent", "WDI/ILO", "t-5"),
    ("log_gdppc_pre_fdi", "Natural log of real GDP per capita", "WDI", "t-5"),
    ("manufacturing_by_industry", "(x_prior_manu / residual SD) x ((industry employment - sample mean)/10)", "Constructed", "FDI window x t-5 employment"),
    ("agriculture_va_growth", "Annualized real agricultural value-added growth", "WDI", "Survey interval"),
    ("manufacturing_va_growth", "Annualized real manufacturing value-added growth", "WDI", "Survey interval"),
    ("services_va_growth", "Annualized real services value-added growth", "WDI", "Survey interval"),
    ("welfare_type", "Whether PIP survey is income-based or consumption-based", "PIP", "Survey interval"),
    ("period_5yr", "Five-year period containing survey end year", "Constructed", "End year"),
    ("stock_pct_gdp", "Inward FDI stock divided by nominal GDP, percentage", "UNCTAD / WDI", "Annually 1990-2023"),
    ("aamne_foreign_gva_share", "Foreign GVA / (foreign + domestic GVA), requiring complete industry pairs", "OECD Analytical AMNE", "Country-year, 2000-2023"),
    ("aamne_foreign_go_share", "Foreign gross output / (foreign + domestic gross output)", "OECD Analytical AMNE", "Country-year, 2000-2023"),
]
save_table(pd.DataFrame(codebook, columns=["Variable", "Definition", "Source", "Timing"]),
           "Table_A2_codebook.csv")

# TABLE A3: Ownership-split coverage and source conflicts.
coverage = read("21_AAMNE_COVERAGE_BY_SELECTED_COUNTRY.csv")
conflicts = read("23_AAMNE_SOURCE_COMPARISON.csv")
a3 = coverage.merge(conflicts, on="country_code", how="left", validate="one_to_one")
a3 = a3.loc[a3["country_years"].fillna(0) > 0].copy()
a3["GVA_disagreement_percent"] = (
    100 * a3["gva_conflicts"] / a3["gva_both"].replace(0, np.nan)
).round(1)
a3_cols = [c for c in ["country_code", "country_name", "first_year", "last_year",
                        "country_years", "complete_gva_years", "complete_go_years",
                        "gva_both", "gva_conflicts", "GVA_disagreement_percent"]
           if c in a3.columns]
save_table(a3[a3_cols], "Table_A3_AMNE_coverage_and_conflicts.csv")

# TABLE A4a: Main fixed-effects models, directly formatted from Script 44.
models = read("34_STAGE1_INTERNATIONAL_REGRESSIONS.csv")
main = models.loc[models["specification"] == "MAIN_joint_sectoral_prior"].copy()
outcomes = [
    ("median_growth", "Median welfare growth"),
    ("bottom40_growth", "Bottom-40% welfare growth"),
    ("bottom40_minus_median_growth", "Bottom-40 minus median growth"),
]
sectors = [("x_prior_prim", "Primary FDI"),
           ("x_prior_manu", "Manufacturing FDI"),
           ("x_prior_serv", "Services FDI")]
results_rows = []
for outcome, outcome_label in outcomes:
    sub = main.loc[main["outcome"] == outcome]
    if sub.empty:
        raise ValueError(f"Missing main regression outcome {outcome}")
    row = {"Outcome": outcome_label,
           "Intervals": int(sub.iloc[0]["n"]),
           "Countries": int(sub.iloc[0]["countries"])}
    for sector, label in sectors:
        r = sub.loc[sub["predictor"] == sector]
        if len(r) != 1:
            raise ValueError(f"Missing/duplicate {outcome}, {sector}")
        v = r.iloc[0]
        row[label + " coefficient (cluster SE)"] = (
            f"{v['effect_per_within_sd_pp']:+.3f} "
            f"({v['cluster_se_per_within_sd_pp']:.3f})"
        )
    results_rows.append(row)
save_table(pd.DataFrame(results_rows), "Table_A4a_main_FDI_regressions.csv")

# TABLE A4b: The 27 primary relative-decile tests and FDR-adjusted q-values.
deciles = read("38_STAGE1_DECILE_REGRESSIONS.csv")
a4b = deciles.loc[deciles["specification"] == "PRIMARY_relative_to_D5", [
    "outcome", "sector", "n_intervals", "n_countries", "effect_pp_per_within_sd",
    "se_pp_per_within_sd", "p_value", "fdr_q"
]].copy()
save_table(a4b, "Table_A4b_primary_deciles_FDR.csv")

# TABLE A5: Exploratory interaction, all reported robustness specifications.
a5 = robust.loc[robust["outcome"] == "bottom20_minus_uppermiddle20", [
    "specification", "intervals", "countries", "interaction_beta", "cluster_se",
    "ci95_lower", "ci95_upper", "p_value"
]].copy()
save_table(a5, "Table_A5a_interaction_robustness.csv")
checks = read("44_STAGE1_FINAL_SPECIFICATION_CHECKS.csv")
save_table(checks, "Table_A5b_interaction_additional_checks.csv")
influence = read("45_STAGE1_COUNTRY_INFLUENCE.csv")
save_table(influence, "Table_A5c_leave_one_country_out.csv")

# OPTIONAL FIGURE A3: All primary relative-decile coefficients with 95% intervals.
fig, ax = plt.subplots(figsize=(10, 5.6))
for i, (sector, label) in enumerate(sectors):
    subset = a4b.loc[a4b["sector"] == sector].copy()
    subset["decile"] = subset["outcome"].str.extract(r"gap_d(\d+)_d5").astype(int)
    subset = subset.sort_values("decile")
    xpos = subset["decile"].to_numpy() + (i - 1) * 0.16
    ax.errorbar(xpos, subset["effect_pp_per_within_sd"],
                yerr=1.96 * subset["se_pp_per_within_sd"],
                marker="o", ls="none", capsize=2.5, label=label)
ax.axhline(0, lw=1, color="black")
ax.set_xticks(range(1, 11))
ax.set_xlabel("Household welfare decile (growth relative to D5; D5 omitted)")
ax.set_ylabel("Association (annual percentage points per within-exposure SD)")
ax.set_title("Optional Figure A3. Sectoral FDI and relative decile welfare growth")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)
fig.text(0.10, 0.01,
         "Error bars are unadjusted 95% normal-approximation CIs; no primary test passes FDR correction.",
         fontsize=8)
fig.tight_layout(rect=[0, 0.04, 1, 1])
save_figure(fig, "Figure_A3_decile_coefficients.png")

print("\nAll exhibits built from existing outputs. No regressions were re-estimated.")
print("Appendix folder:", OUT)
