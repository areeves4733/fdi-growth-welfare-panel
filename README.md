# FDI, Growth, and Welfare

Research repository for a Columbia University Political Science
Honors thesis examining the relationship between foreign direct
investment (FDI), domestic productive development, and household
economic welfare.

## Research question

Under what conditions, and over what time horizons, is FDI-led
development associated with sustained domestic productive development
and broadly shared household prosperity?

Ireland serves as the principal historical and institutional case
within a broader comparative research design.

## Research design

### 1. International welfare analysis

Examines the relationship between preceding sectoral FDI flows and
subsequent household welfare growth across the income and consumption
distribution.

Data: sectoral FDI, World Bank PIP, World Development Indicators.

Current baseline sample: 830 comparable survey intervals across
89 countries.

Methods: country and period fixed-effects regressions, distributional
comparisons, employment interactions, and sensitivity analyses.

### 2. Comparative development analysis

Investigates whether foreign-owned production, domestically owned
production, and household welfare develop together in economies with
different histories of FDI reliance.

Data: UNCTAD inward FDI stocks, OECD Analytical AMNE, PIP, and WDI.

Status: preliminary country classification and data harmonization.
Ownership-data discrepancies remain under investigation.

### 3. Ireland case study

Examines domestic productive linkages and differences in access to
multinational employment opportunities across occupations, educational
groups, and regions.

Data: ABSEI, CSO, and proposed household microdata.

Status: enterprise-data preparation completed in part; household-level
analysis under development.

## Repository structure

- `scripts/analysis/` — current integrated analytical pipeline
- `scripts/reporting/` — appendix and table-generation scripts
- `results/international/` — selected international regression results
- `results/comparative/` — preliminary comparative diagnostics
- `archive/ireland_absei/` — earlier Ireland-specific analysis
- `docs/` — data documentation and methodological notes

## Interpretation

The empirical analyses are observational. Reported relationships should
not be interpreted as causal effects of foreign investment.

The repository contains work in progress. Preliminary findings,
specifications, and country samples may change during thesis development.

## Data and reproducibility

Raw and restricted datasets are not distributed through this repository.
The analytical scripts currently require external source files and
additional path configuration.

Full replication instructions and variable documentation are being
prepared.
