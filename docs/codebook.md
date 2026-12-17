# Variable Codebook

## Stage 1: International Welfare Analysis

Unit of observation: country-survey interval.
Surveys must be nationally representative, comparable, and at least
four years apart.

### Dependent variables

| Variable | Definition |
|---|---|
| median_growth | Annualized log growth in median household welfare |
| bottom40_growth | Annualized log growth in mean welfare of percentiles 1-40 |
| bottom40_minus_median_growth | Bottom-40 growth minus median growth |
| g_d1 to g_d10 | Annualized log growth in mean welfare within each decile |
| gap_d1_d5 to gap_d10_d5 | Decile growth minus fifth-decile growth |
| bottom20_minus_uppermiddle20 | Bottom-20 growth minus growth of deciles 8-9 |

Welfare comes from PIP income or consumption distributions.
Annualized log growth is multiplied by 100 and divided by the
number of years between surveys.

### Explanatory variables

| Variable | Definition |
|---|---|
| x_prior_prim | asinh of mean annual primary-sector FDI/GDP |
| x_prior_manu | asinh of mean annual manufacturing FDI/GDP |
| x_prior_serv | asinh of mean annual services FDI/GDP |

FDI/GDP is expressed in percentage points before transformation.
The exposure window covers the four years preceding the initial
household survey.

### Employment and controls

| Variable | Definition |
|---|---|
| emp_agriculture_pct | Agricultural employment share (%) |
| emp_industry_pct | Industrial employment share (%) |
| emp_services_pct | Services employment share (%) |
| industry_employment_10pp | Industry employment share, centered and divided by 10 |
| manufacturing_by_industry | Standardized manufacturing FDI exposure interacted with centered industrial employment |
| log_gdppc_pre_fdi | Log real GDP per capita |
| welfare_type | Income or consumption survey |
| period_5yr | Five-year period containing the final survey year |
| country_code | ISO country identifier |

Employment composition and initial GDP per capita are measured
five years before the initial survey.

Industry employment includes manufacturing, mining, construction,
and utilities. It is not a direct measure of manufacturing employment.

### Main specifications

- Country and five-year-period fixed effects.
- Welfare-type controls.
- Country-clustered standard errors.
- Pre-exposure real GDP per capita in the distributional and
  interaction specifications.
- Robustness checks for interpolated FDI, income-only surveys,
  overlapping intervals, equal-country weighting, and country trends.

### Sample construction

| Sample | Intervals | Countries |
|---|---:|---:|
| Comparable welfare-growth intervals | 1,445 | 137 |
| Complete preceding sectoral FDI | 830 | 89 |
| Main relative-decile specification | 829 | 89 |
| Manufacturing-employment interaction | 725 | 88 |

## Stage 2: Preliminary Comparative Variables

| Variable | Definition |
|---|---|
| stock_pct_gdp | UNCTAD inward FDI stock relative to GDP (%) |
| aamne_foreign_gva_share | Foreign GVA divided by total foreign and domestic GVA |
| aamne_foreign_go_share | Foreign gross output divided by total foreign and domestic gross output |

Historical FDI classification uses stock/GDP observations for
1990-2023, summarized into four historical periods.

OECD ownership-disaggregated data cover 2000-2023 where available.
Comparative sample selection and source reconciliation remain
incomplete.

## Interpretation

These are observational measures. Estimated associations should
not be interpreted as causal effects.

See scripts/analysis/44_stage1_selection_pipeline.py for the
implemented transformations and estimation specifications.
