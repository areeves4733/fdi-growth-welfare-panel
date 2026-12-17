# Data Sources

This project combines international investment statistics,
household welfare distributions, macroeconomic indicators,
and Irish enterprise data.

## International analysis

### Sectoral FDI
Source: Bénétrix, Pallan, and Panizza (2026), replication data.
Local input: data/external/TEP_replication/Data/
Contains sectoral FDI observations used to construct preceding
investment exposure.

### Household welfare
Source: World Bank Poverty and Inequality Platform (PIP).
Local inputs:
- data/raw/world_bank/world_100bin.csv
- data/raw/world_bank/pip_survey_metadata.csv

Comparable national household surveys are used to construct
growth in median, bottom-40%, and decile-level welfare.

### Macroeconomic indicators
Source: World Bank World Development Indicators.
Local input: data/raw/world_bank/WDI_CSV.zip
Includes GDP, sectoral value added, and employment composition.

## Comparative analysis

### Historical FDI dependence
Source: UNCTAD World Investment Report statistical tables.
Local input: data/raw/unctad/wir26_tab03.xlsx
Inward FDI stocks relative to GDP are used to classify historical
investment trajectories.

### Multinational and domestic production
Source: OECD Analytical AMNE.
Local directory: data/raw/oecd_aamne/
Provides foreign- and domestic-owned productive activity.
Source discrepancies and coverage limitations remain unresolved.

## Ireland case study

Sources include the Annual Business Survey of Economic Impact
(ABSEI) and Central Statistics Office (CSO) datasets.

Individual-level household analysis remains under development.
Restricted microdata will not be redistributed.

## Reproducibility

Raw source datasets are not bundled in the current repository.
To use the analytical pipeline, obtain the relevant source data
and reconstruct the documented directory structure.

Set the THESIS_ROOT environment variable to the directory
containing the data folders.

Outputs are generated under:
data/processed/stage1_final_pipeline/

Data preparation and analysis currently share an integrated
script. Full end-to-end replication has not yet been verified.
