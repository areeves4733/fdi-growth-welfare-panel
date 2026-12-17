
"""
STAGE 1 — RAW DATA TO RESEARCH SAMPLE

Inputs:
    UNCTAD inward FDI stock, 1990–2023
    World Bank WDI
    World Bank PIP 100-bin welfare distributions
    World Bank PIP survey-comparability metadata
    TEP sectoral FDI replication data

Outputs:
    Historical FDI classification
    Selected countries
    Comparable household welfare growth spells
    Prior and concurrent sectoral FDI exposure
    Real sectoral value-added growth
    Regression-ready panels
    Detailed data-gap audit

Country selection never uses household welfare outcomes.
"""

from pathlib import Path
from zipfile import ZipFile
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import re
import unicodedata
import os

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


# ============================================================
# 0. PATHS AND STUDY DEFINITIONS
# ============================================================

ROOT = Path(os.environ.get("THESIS_ROOT", Path(__file__).resolve().parents[2]))

OUT = ROOT / "data/processed/stage1_final_pipeline"
OUT.mkdir(parents=True, exist_ok=True)

UNCTAD = ROOT / "data/raw/unctad/wir26_tab03.xlsx"
WDI_ZIP = ROOT / "data/raw/world_bank/WDI_CSV.zip"
PIP_BINS = ROOT / "data/raw/world_bank/world_100bin.csv"
PIP_META = ROOT / "data/raw/world_bank/pip_survey_metadata.csv"

TEP = (
    ROOT / "data/external/TEP_replication/Data"
    / "sectoral_forreg_iplatedummy.dta"
)

HIST_PERIODS = [
    (1990, 1999, "1990s"),
    (2000, 2009, "2000s"),
    (2010, 2019, "2010s"),
    (2020, 2023, "2020-23")
]

# These define the planned analysis, not the country sample.
WELFARE_MIN_GAP = 4
PRIOR_YEARS = 4


def save(df, filename):
    path = OUT / filename
    df.to_csv(path, index=False)
    print(f"Saved {filename} ({len(df):,} rows)")


def normalize(name):
    name = unicodedata.normalize("NFKD", str(name))
    name = (
        name.encode("ascii", "ignore")
        .decode("ascii")
        .lower()
        .replace("&", " and ")
    )
    return re.sub(r"[^a-z0-9]+", " ", name).strip()


for path in [UNCTAD, WDI_ZIP, PIP_BINS, TEP]:
    if not path.exists():
        raise FileNotFoundError(f"Missing source: {path}")


# ============================================================
# STAGE A — LOAD WDI COUNTRY IDENTIFIERS AND INDICATORS
# ============================================================

print("\n=== A. LOADING WORLD BANK DATA ===")

with ZipFile(WDI_ZIP) as archive:
    with archive.open("WDICountry.csv") as f:
        countries = pd.read_csv(f, low_memory=False)

countries = countries[
    countries["Region"].notna()
    & countries["Region"].ne("Aggregates")
].copy()

valid_codes = set(countries["Country Code"])

# Match UNCTAD country names to World Bank identifiers.
name_candidates = {}

for _, row in countries.iterrows():
    for field in ["Short Name", "Table Name", "Long Name"]:
        if field in countries.columns and pd.notna(row[field]):
            key = normalize(row[field])
            name_candidates.setdefault(key, set()).add(
                row["Country Code"]
            )

lookup = {
    name: next(iter(codes))
    for name, codes in name_candidates.items()
    if len(codes) == 1
}

# Known official naming differences.
# Uncertain matches remain unmatched and are reported.
aliases = {
    "united states of america": "USA",
    "russian federation": "RUS",
    "united kingdom of great britain and northern ireland": "GBR",
    "republic of korea": "KOR",
    "korea republic of": "KOR",
    "democratic peoples republic of korea": "PRK",
    "bolivia plurinational state of": "BOL",
    "venezuela bolivarian republic of": "VEN",
    "iran islamic republic of": "IRN",
    "united republic of tanzania": "TZA",
    "tanzania united republic of": "TZA",
    "republic of moldova": "MDA",
    "viet nam": "VNM",
    "lao peoples democratic republic": "LAO",
    "brunei darussalam": "BRN",
    "syrian arab republic": "SYR",
    "egypt": "EGY",
    "turkiye": "TUR",
    "czechia": "CZE",
    "slovakia": "SVK",
    "the former yugoslav republic of macedonia": "MKD",
    "north macedonia": "MKD",
    "kyrgyzstan": "KGZ",
    "democratic republic of the congo": "COD",
    "congo democratic republic of the": "COD",
    "congo": "COG",
    "bahamas": "BHS",
    "gambia": "GMB",
    "cabo verde": "CPV",
    "cote d ivoire": "CIV",
    "eswatini": "SWZ",
    "myanmar": "MMR",
    "china hong kong sar": "HKG",
    "hong kong china": "HKG",
    "china macao sar": "MAC",
    "macao china": "MAC",
    "taiwan province of china": "TWN",
    "state of palestine": "PSE",
    "kosovo": "XKX"
}

lookup.update({
    name: code
    for name, code in aliases.items()
    if code in valid_codes
})

names = countries[
    ["Country Code", "Short Name"]
].rename(columns={
    "Country Code": "country_code",
    "Short Name": "country_name"
})

# WDI variables required for both country classification
# and subsequent welfare/production analysis.
indicators = {
    "NY.GDP.MKTP.CD": "nominal_gdp",
    "NY.GDP.PCAP.KD": "real_gdppc",
    "NV.AGR.TOTL.KD": "real_agriculture",
    "NV.IND.MANF.KD": "real_manufacturing",
    "NV.SRV.TOTL.KD": "real_services"
}

years = [str(y) for y in range(1970, 2026)]
frames = []

with ZipFile(WDI_ZIP) as archive:
    with archive.open("WDICSV.csv") as f:

        reader = pd.read_csv(
            f,
            usecols=lambda col: col in (
                ["Country Code", "Indicator Code"] + years
            ),
            chunksize=6000,
            low_memory=False
        )

        for chunk in reader:
            subset = chunk[
                chunk["Indicator Code"].isin(indicators)
            ]

            if not subset.empty:
                frames.append(subset.copy())

if not frames:
    raise ValueError("No requested WDI indicators found")

wdi = pd.concat(frames, ignore_index=True)

missing_indicators = set(indicators) - set(
    wdi["Indicator Code"]
)

if missing_indicators:
    raise ValueError(
        f"Missing WDI indicators: {missing_indicators}"
    )

wdi = wdi.melt(
    id_vars=["Country Code", "Indicator Code"],
    value_vars=years,
    var_name="year",
    value_name="value"
)

wdi = wdi.rename(columns={
    "Country Code": "country_code"
})

wdi["year"] = pd.to_numeric(wdi["year"]).astype(int)
wdi["value"] = pd.to_numeric(
    wdi["value"], errors="coerce"
)

wdi["variable"] = (
    wdi["Indicator Code"].map(indicators)
)

if wdi.duplicated(
    ["country_code", "year", "variable"]
).any():
    raise ValueError("Duplicate WDI country-year-indicator")

wdi = wdi.pivot(
    index=["country_code", "year"],
    columns="variable",
    values="value"
).reset_index()

wdi.columns.name = None

print("WDI country codes:", wdi["country_code"].nunique())


# ============================================================
# STAGE B — HISTORICAL FDI STOCK / GDP
# ============================================================

print("\n=== B. CONSTRUCTING HISTORICAL FDI DEPENDENCE ===")

unctad = pd.read_excel(
    UNCTAD,
    sheet_name="Sheet1",
    header=2
)

name_col = unctad.columns[0]
year_map = {}

for col in unctad.columns[1:]:
    try:
        year = float(col)

        if year.is_integer() and 1990 <= int(year) <= 2023:
            year_map[col] = int(year)

    except (ValueError, TypeError):
        continue

if set(year_map.values()) != set(range(1990, 2024)):
    raise ValueError(
        "UNCTAD workbook must contain annual data 1990–2023"
    )

stocks = unctad[
    [name_col] + list(year_map)
].rename(columns={
    name_col: "unctad_name",
    **year_map
})

stocks["unctad_name"] = (
    stocks["unctad_name"].astype("string").str.strip()
)

stocks = stocks.dropna(subset=["unctad_name"])

stocks = stocks.melt(
    id_vars="unctad_name",
    value_vars=list(range(1990, 2024)),
    var_name="year",
    value_name="stock_millions_usd"
)

stocks["year"] = stocks["year"].astype(int)

stocks["stock_millions_usd"] = pd.to_numeric(
    stocks["stock_millions_usd"],
    errors="coerce"
)

stocks["country_code"] = (
    stocks["unctad_name"].map(normalize).map(lookup)
)

unmatched = (
    stocks[stocks["country_code"].isna()]
    [["unctad_name"]]
    .drop_duplicates()
    .sort_values("unctad_name")
)

save(unmatched, "01_unmatched_unctad_names.csv")

# Belgium and Luxembourg were historically also reported
# jointly. Separate zeros during positive joint reporting
# are not treated as reliable zero investment stocks.
joint_years = set(
    stocks.loc[
        stocks["unctad_name"].eq("Belgium / Luxembourg")
        & stocks["stock_millions_usd"].gt(0),
        "year"
    ]
)

joint_reporting_zero = (
    stocks["country_code"].isin(["BEL", "LUX"])
    & stocks["year"].isin(joint_years)
    & stocks["stock_millions_usd"].eq(0)
)

print(
    "Belgium/Luxembourg joint-reporting zeros flagged:",
    joint_reporting_zero.sum()
)

stocks.loc[
    joint_reporting_zero, "stock_millions_usd"
] = np.nan

stocks = stocks.dropna(
    subset=["country_code", "stock_millions_usd"]
)

if stocks.duplicated(
    ["country_code", "year"]
).any():
    raise ValueError("Duplicate UNCTAD country-years")

stocks = stocks.merge(
    wdi[["country_code", "year", "nominal_gdp"]],
    on=["country_code", "year"],
    how="left",
    validate="one_to_one"
)

stocks["stock_pct_gdp"] = (
    100 * stocks["stock_millions_usd"] * 1_000_000
    / stocks["nominal_gdp"].where(
        stocks["nominal_gdp"] > 0
    )
)

stocks = stocks.merge(
    names,
    on="country_code",
    how="left",
    validate="many_to_one"
)

save(stocks, "02_annual_fdi_stock_history.csv")

print(
    "Countries with historical FDI/GDP:",
    stocks.loc[
        stocks["stock_pct_gdp"].notna(),
        "country_code"
    ].nunique()
)


# ============================================================
# STAGE C — COUNTRY CLASSIFICATION USING FDI ALONE
# ============================================================

print("\n=== C. HISTORICAL FDI CLUSTERING ===")

profiles = []

for (code, name), group in stocks.groupby(
    ["country_code", "country_name"]
):

    record = {
        "country_code": code,
        "country_name": name
    }

    for start, end, label in HIST_PERIODS:

        observed = group.loc[
            group["year"].between(start, end),
            "stock_pct_gdp"
        ].dropna()

        # Require a majority of years within the period.
        required = (end - start + 1) // 2 + 1

        record[label] = (
            observed.median()
            if len(observed) >= required
            else np.nan
        )

        record[f"n_{label}"] = len(observed)

    profiles.append(record)

profiles = pd.DataFrame(profiles)

period_columns = [
    label for _, _, label in HIST_PERIODS
]

profiles["complete_history"] = (
    profiles[period_columns].notna().all(axis=1)
)

training = (
    profiles[profiles["complete_history"]]
    .copy()
    .reset_index(drop=True)
)

if len(training) < 30:
    raise ValueError(
        "Insufficient countries with complete FDI histories"
    )

# Same robust historical representation used in our
# earlier exploratory trajectory clustering.
raw = training[period_columns].to_numpy(dtype=float)

transformed = np.arcsinh(raw / 20.0)

lower = np.quantile(transformed, 0.02, axis=0)
upper = np.quantile(transformed, 0.98, axis=0)

X = StandardScaler().fit_transform(
    np.clip(transformed, lower, upper)
)

# Let BIC choose model complexity.
# The six-component ceiling prevents an excessively
# fragmented mixture model in this country universe.
models = {}
diagnostics = []

max_components = min(6, len(training) // 10)

for k in range(1, max_components + 1):

    model = GaussianMixture(
        n_components=k,
        covariance_type="diag",
        n_init=20,
        reg_covar=0.05,
        max_iter=500,
        random_state=42
    )

    labels = model.fit_predict(X)

    diagnostics.append({
        "k": k,
        "bic": model.bic(X),
        "aic": model.aic(X),
        "smallest_cluster": (
            pd.Series(labels).value_counts().min()
        )
    })

    models[k] = model

diagnostics = pd.DataFrame(diagnostics)

best_k = int(
    diagnostics.loc[
        diagnostics["bic"].idxmin(), "k"
    ]
)

best_model = models[best_k]

training["cluster_original"] = (
    best_model.predict(X)
)

training["assignment_probability"] = (
    best_model.predict_proba(X).max(axis=1)
)

# Order clusters by recorded FDI dependence in
# the 2010s and 2020–2023.
training["recent_fdi"] = training[
    ["2010s", "2020-23"]
].median(axis=1)

cluster_intensity = (
    training.groupby("cluster_original")["recent_fdi"]
    .median()
    .sort_values()
)

cluster_mapping = {
    old: i + 1
    for i, old in enumerate(cluster_intensity.index)
}

training["cluster"] = (
    training["cluster_original"].map(cluster_mapping)
)

# Select every country in the most FDI-intensive cluster.
# NO TARGET NUMBER OF COUNTRIES.
highest_cluster = best_k

training["selected_fdi"] = (
    training["cluster"] == highest_cluster
)

profiles = profiles.merge(
    training[
        [
            "country_code",
            "cluster",
            "assignment_probability",
            "selected_fdi"
        ]
    ],
    on="country_code",
    how="left",
    validate="one_to_one"
)

profiles["selected_fdi"] = (
    profiles["selected_fdi"]
    .fillna(False)
    .astype(bool)
)

profiles["selection_status"] = np.select(
    [
        profiles["selected_fdi"],
        ~profiles["complete_history"]
    ],
    [
        "selected_highest_FDI_cluster",
        "unclassified_missing_history"
    ],
    default="other_historical_cluster"
)

save(diagnostics, "03_gmm_diagnostics.csv")
save(profiles, "04_historical_country_classification.csv")

print("\nModel comparison:")
print(diagnostics.round(2).to_string(index=False))

print("\nBIC-selected clusters:", best_k)
print("Selected cluster:", highest_cluster)

print("\nHistorically selected countries:")

print(
    profiles.loc[
        profiles["selected_fdi"],
        ["country_code", "country_name", "cluster"]
        + period_columns
    ]
    .round(2)
    .sort_values("country_name")
    .to_string(index=False)
)

# Country selection is now complete.
# Everything below measures DATA READINESS.
# It does not modify country membership.


# ============================================================
# STAGE D — RECONSTRUCT PIP WELFARE FROM RAW PERCENTILES
# ============================================================

print("\n=== D. PIP HOUSEHOLD WELFARE ===")

# Fetch metadata only when it is absent locally.
if not PIP_META.exists():

    url = (
        "https://api.worldbank.org/pip/v1/pip?"
        + urlencode({
            "country": "all",
            "year": "all",
            "format": "csv",
            "fill_gaps": "false",
            "version": "20260922_2021_01_02_PROD"
        })
    )

    print("Downloading PIP survey comparability metadata")

    request = Request(
        url, headers={"User-Agent": "Mozilla/5.0"}
    )

    with urlopen(request, timeout=120) as response:
        content = response.read()

    PIP_META.parent.mkdir(parents=True, exist_ok=True)
    PIP_META.write_bytes(content)

pip = pd.read_csv(
    PIP_BINS, low_memory=False
)

metadata = pd.read_csv(
    PIP_META, low_memory=False
)

keys = [
    "country_code",
    "year",
    "reporting_level",
    "welfare_type"
]

for df in [pip, metadata]:
    df["country_code"] = (
        df["country_code"]
        .astype("string")
        .str.upper()
        .str.strip()
    )

for col in [
    "year", "percentile",
    "avg_welfare", "pop_share", "quantile"
]:
    pip[col] = pd.to_numeric(
        pip[col], errors="coerce"
    )

metadata = metadata.rename(columns={
    "reporting_year": "year"
})

metadata["year"] = pd.to_numeric(
    metadata["year"], errors="coerce"
)

pip = pip[
    pip["reporting_level"] == "national"
].copy()

metadata = metadata[
    metadata["reporting_level"] == "national"
].copy()

# Validate percentile coverage.
coverage = (
    pip.groupby(keys, dropna=False)
    .agg(
        rows=("percentile", "size"),
        bins=("percentile", "nunique"),
        min_bin=("percentile", "min"),
        max_bin=("percentile", "max"),
        total_weight=("pop_share", "sum")
    )
    .reset_index()
)

coverage["valid_bins"] = (
    coverage["rows"].eq(100)
    & coverage["bins"].eq(100)
    & coverage["min_bin"].eq(1)
    & coverage["max_bin"].eq(100)
    & coverage["total_weight"].between(0.98, 1.02)
)

# Median = quantile at percentile 50.
median = pip[
    pip["percentile"] == 50
][keys + ["quantile"]].rename(columns={
    "quantile": "median_welfare"
})

# Bottom 40% mean, population-weighted.
bottom = pip[
    pip["percentile"].between(1, 40)
].copy()

bottom["weighted_welfare"] = (
    bottom["avg_welfare"] * bottom["pop_share"]
)

bottom40 = (
    bottom.groupby(keys, dropna=False)
    .agg(
        weighted_sum=("weighted_welfare", "sum"),
        weight=("pop_share", "sum"),
        count=("avg_welfare", "count")
    )
    .reset_index()
)

bottom40["bottom40_welfare"] = (
    bottom40["weighted_sum"] / bottom40["weight"]
)

welfare = coverage.merge(
    median, on=keys, validate="one_to_one"
)

welfare = welfare.merge(
    bottom40[
        keys + ["bottom40_welfare", "weight", "count"]
    ],
    on=keys,
    validate="one_to_one"
)

welfare = welfare[
    welfare["valid_bins"]
    & welfare["count"].eq(40)
    & welfare["weight"].between(0.39, 0.41)
    & welfare["median_welfare"].gt(0)
    & welfare["bottom40_welfare"].gt(0)
].copy()

if (
    welfare.duplicated(keys).any()
    or metadata.duplicated(keys).any()
):
    raise ValueError("Duplicate PIP survey keys")

metadata_columns = keys + [
    "survey_comparability",
    "comparable_spell",
    "is_interpolated",
    "survey_acronym"
]

welfare = welfare.merge(
    metadata[metadata_columns],
    on=keys,
    how="left",
    validate="one_to_one",
    indicator=True
)

print("\nPIP metadata matching:")
print(welfare["_merge"].value_counts())

if welfare["_merge"].ne("both").any():
    raise ValueError(
        "PIP percentile and metadata vintages do not match"
    )

welfare = welfare.drop(columns="_merge")

observed = (
    welfare["is_interpolated"]
    .astype(str)
    .str.lower()
    .eq("false")
)

welfare = welfare[
    observed
    & welfare["survey_comparability"].notna()
    & welfare["comparable_spell"].notna()
    & welfare["year"].between(1975, 2023)
].copy()

save(welfare, "05_comparable_national_pip_surveys.csv")


# ============================================================
# STAGE E — CONSTRUCT COMPARABLE WELFARE GROWTH SPELLS
# ============================================================

print("\n=== E. CONSTRUCTING WELFARE GROWTH SPELLS ===")

spell_records = []

group_keys = [
    "country_code",
    "welfare_type",
    "survey_comparability",
    "comparable_spell"
]

for group_id, group in welfare.groupby(group_keys):

    group = group.sort_values("year")

    for _, end in group.iterrows():

        earlier = group[
            group["year"] <= end["year"] - WELFARE_MIN_GAP
        ]

        if earlier.empty:
            continue

        # Nearest earlier comparable survey at least
        # four years before the outcome survey.
        start = earlier.iloc[-1]

        gap = int(end["year"] - start["year"])

        spell_records.append({
            "country_code": group_id[0],
            "welfare_type": group_id[1],
            "survey_comparability": group_id[2],
            "comparable_spell": group_id[3],
            "start_year": int(start["year"]),
            "end_year": int(end["year"]),
            "gap": gap,

            "median_growth": (
                100 * np.log(
                    end["median_welfare"]
                    / start["median_welfare"]
                ) / gap
            ),

            "bottom40_growth": (
                100 * np.log(
                    end["bottom40_welfare"]
                    / start["bottom40_welfare"]
                ) / gap
            )
        })

spells = pd.DataFrame(spell_records)

if spells.empty:
    raise ValueError("No comparable welfare growth spells")

spells.insert(
    0, "spell_id", np.arange(len(spells))
)

spells["period_5yr"] = (
    spells["end_year"] // 5 * 5
)

spells["bottom40_minus_median_growth"] = (
    spells["bottom40_growth"]
    - spells["median_growth"]
)

save(spells, "06_all_comparable_welfare_spells.csv")


# ============================================================
# STAGE F — PROCESS RAW TEP SECTORAL FDI
# ============================================================

print("\n=== F. SECTORAL FDI EXPOSURE ===")

fdi = pd.read_stata(
    TEP,
    columns=[
        "ISO3",
        "year",
        "interpolated",
        "fdi_prim",
        "fdi_manu",
        "fdi_serv",
        "ny_gdp_mktp_cd"
    ],
    convert_categoricals=False
)

fdi = fdi.rename(columns={
    "ISO3": "country_code"
})

fdi["country_code"] = (
    fdi["country_code"]
    .astype("string")
    .str.upper()
    .str.strip()
)

fdi["year"] = pd.to_numeric(
    fdi["year"], errors="coerce"
)

for col in [
    "fdi_prim", "fdi_manu", "fdi_serv",
    "ny_gdp_mktp_cd"
]:
    fdi[col] = pd.to_numeric(
        fdi[col], errors="coerce"
    )

fdi = fdi[
    fdi["year"].between(1970, 2023)
].copy()

if fdi.duplicated(["country_code", "year"]).any():
    raise ValueError("Duplicate TEP country-year")

fdi["year"] = fdi["year"].astype(int)

for sector in ["prim", "manu", "serv"]:

    fdi[f"fdi_{sector}_pct_gdp"] = (
        100 * fdi[f"fdi_{sector}"]
        / fdi["ny_gdp_mktp_cd"].where(
            fdi["ny_gdp_mktp_cd"] > 0
        )
    )

fdi_columns = [
    "fdi_prim_pct_gdp",
    "fdi_manu_pct_gdp",
    "fdi_serv_pct_gdp"
]

fdi["valid_fdi"] = (
    fdi[fdi_columns].notna().all(axis=1)
)

save(
    fdi[
        ["country_code", "year", "interpolated", "valid_fdi"]
        + fdi_columns
    ],
    "07_annual_sectoral_fdi_ratios.csv"
)


# ============================================================
# STAGE G — ATTACH REAL VALUE ADDED AND INITIAL INCOME
# ============================================================

print("\n=== G. WORLD BANK VALUE ADDED ===")

start_wdi = wdi[
    [
        "country_code", "year", "real_gdppc",
        "real_agriculture",
        "real_manufacturing",
        "real_services"
    ]
].rename(columns={
    "year": "start_year",
    "real_gdppc": "gdppc_start",
    "real_agriculture": "agriculture_start",
    "real_manufacturing": "manufacturing_start",
    "real_services": "services_start"
})

end_wdi = wdi[
    [
        "country_code", "year",
        "real_agriculture",
        "real_manufacturing",
        "real_services"
    ]
].rename(columns={
    "year": "end_year",
    "real_agriculture": "agriculture_end",
    "real_manufacturing": "manufacturing_end",
    "real_services": "services_end"
})

spells = spells.merge(
    start_wdi,
    on=["country_code", "start_year"],
    how="left",
    validate="many_to_one"
)

spells = spells.merge(
    end_wdi,
    on=["country_code", "end_year"],
    how="left",
    validate="many_to_one"
)

spells["log_initial_gdppc"] = np.log(
    spells["gdppc_start"].where(
        spells["gdppc_start"] > 0
    )
)

for sector in [
    "agriculture", "manufacturing", "services"
]:

    start = spells[f"{sector}_start"]
    end = spells[f"{sector}_end"]

    spells[f"{sector}_va_growth"] = (
        100 * np.log(
            (end / start).where(
                (start > 0) & (end > 0)
            )
        ) / spells["gap"]
    )


# ============================================================
# STAGE H — MATCH PRECEDING AND CONCURRENT FDI
# ============================================================

print("\n=== H. MATCHING FDI TO WELFARE INTERVALS ===")

fdi_by_country = {
    code: group.set_index("year").sort_index()
    for code, group in fdi.groupby("country_code")
}

window_results = []

for row in spells.itertuples(index=False):

    country_fdi = fdi_by_country.get(row.country_code)

    result = {"spell_id": row.spell_id}

    windows = [
        (
            "prior",
            row.start_year - PRIOR_YEARS,
            row.start_year - 1
        ),
        (
            "during",
            row.start_year,
            row.end_year - 1
        )
    ]

    for label, first, last in windows:

        required_years = int(last - first + 1)

        if country_fdi is None:
            subset = pd.DataFrame(
                columns=fdi_columns + ["interpolated"]
            )
        else:
            subset = country_fdi.loc[
                (country_fdi.index >= first)
                & (country_fdi.index <= last)
            ]

            subset = subset[
                subset["valid_fdi"]
            ]

        observed_years = len(subset)

        result[f"{label}_fdi_years"] = observed_years

        result[f"{label}_fdi_complete"] = (
            observed_years == required_years
        )

        result[f"{label}_interpolated_years"] = int(
            (subset["interpolated"] == 1).sum()
        )

        for col in fdi_columns:

            result[f"{label}_{col}"] = (
                subset[col].mean()
                if observed_years > 0
                else np.nan
            )

    window_results.append(result)

spells = spells.merge(
    pd.DataFrame(window_results),
    on="spell_id",
    validate="one_to_one"
)


# ============================================================
# STAGE I — APPLY FROZEN COUNTRY CLASSIFICATION
# ============================================================

print("\n=== I. FINAL COUNTRY SAMPLE ===")

# This selection is based ONLY on historical FDI.
selected = profiles[
    profiles["selected_fdi"]
].copy()

selected_codes = set(
    selected["country_code"]
)

# Retain every comparable spell belonging to the
# selected countries, even if FDI coverage is incomplete.
selected_spells = spells[
    spells["country_code"].isin(selected_codes)
].copy()

selected_spells["analysis_ready_prior"] = (
    selected_spells["prior_fdi_complete"]
    & selected_spells["log_initial_gdppc"].notna()
)

selected_spells["analysis_ready_during"] = (
    selected_spells["during_fdi_complete"]
    & selected_spells["log_initial_gdppc"].notna()
)

va_columns = [
    "agriculture_va_growth",
    "manufacturing_va_growth",
    "services_va_growth"
]

selected_spells["analysis_ready_production"] = (
    selected_spells["analysis_ready_prior"]
    & selected_spells[va_columns].notna().all(axis=1)
)


# ============================================================
# STAGE J — DATA-GAP AUDIT, WITHOUT EXCLUDING COUNTRIES
# ============================================================

print("\n=== J. AUDITING DATA GAPS ===")

audit_records = []

for row in selected.itertuples(index=False):

    country_spells = selected_spells[
        selected_spells["country_code"] == row.country_code
    ]

    pip_count = int(
        welfare["country_code"].eq(row.country_code).sum()
    )

    tep_country = fdi[
        fdi["country_code"].eq(row.country_code)
        & fdi["valid_fdi"]
    ]

    audit_records.append({
        "country_code": row.country_code,
        "country_name": row.country_name,
        "historical_cluster": row.cluster,

        "national_comparable_PIP_surveys": pip_count,

        "TEP_sectoral_years": (
            tep_country["year"].nunique()
        ),
        "TEP_first_year": tep_country["year"].min(),
        "TEP_last_year": tep_country["year"].max(),

        "all_comparable_spells": len(country_spells),

        "prior_FDI_complete_spells": int(
            country_spells["prior_fdi_complete"].sum()
        ),

        "prior_analysis_ready_spells": int(
            country_spells["analysis_ready_prior"].sum()
        ),

        "production_ready_spells": int(
            country_spells["analysis_ready_production"].sum()
        ),

        "during_FDI_complete_spells": int(
            country_spells["during_fdi_complete"].sum()
        ),

        "needs_PIP_surveys_or_comparability": (
            len(country_spells) == 0
        ),

        "needs_more_TEP_years": (
            len(country_spells) > 0
            and not country_spells[
                "prior_fdi_complete"
            ].any()
        ),

        "needs_initial_WDI_income": (
            len(country_spells) > 0
            and not country_spells[
                "log_initial_gdppc"
            ].notna().any()
        ),

        "needs_further_data": (
            not country_spells[
                "analysis_ready_prior"
            ].any()
        )
    })

audit = (
    pd.DataFrame(audit_records)
    .sort_values("country_name")
)

selected = selected.merge(
    audit.drop(columns="country_name"),
    on="country_code",
    how="left",
    validate="one_to_one"
)

# Different analysis files; country membership is unchanged.
primary = selected_spells[
    selected_spells["analysis_ready_prior"]
].copy()

production = selected_spells[
    selected_spells["analysis_ready_production"]
].copy()


# ============================================================
# STAGE K — SAVE ALL OUTPUTS
# ============================================================

print("\n=== K. SAVING FINAL OUTPUTS ===")

save(
    selected,
    "08_SELECTED_COUNTRIES_ALL.csv"
)

save(
    audit,
    "09_selected_country_data_gaps.csv"
)

save(
    selected_spells,
    "10_SELECTED_ALL_COMPARABLE_SPELLS.csv"
)

save(
    primary,
    "11_READY_WELFARE_REGRESSION_PANEL.csv"
)

save(
    production,
    "12_READY_PRODUCTION_COMPARISON_PANEL.csv"
)


# ============================================================
# STAGE L — FINAL REPORT
# ============================================================

print("\n" + "=" * 60)
print("STAGE 1 — COMPLETE SAMPLE-SELECTION REPORT")
print("=" * 60)

print("\nHistorical economies classified:", len(training))

print(
    "Countries requiring additional historical FDI data:",
    (~profiles["complete_history"]).sum()
)

print("\nNumber of FDI trajectory clusters:", best_k)

print("\nCOUNTRIES SELECTED BY FDI HISTORY:", len(selected))

print(
    "Selected countries with comparable welfare intervals:",
    selected_spells["country_code"].nunique()
)

print(
    "Total comparable welfare intervals:",
    len(selected_spells)
)

print(
    "Prior-FDI welfare estimation:",
    len(primary),
    "intervals across",
    primary["country_code"].nunique(),
    "countries"
)

print(
    "Prior-FDI production comparison:",
    len(production),
    "intervals across",
    production["country_code"].nunique(),
    "countries"
)

print(
    "Selected countries with no current prior-FDI "
    "estimation interval:",
    int(audit["needs_further_data"].sum())
)

print("\n=== SELECTED COUNTRIES AND DATA GAPS ===")

print(audit.to_string(index=False))

print("\n=== WELFARE MEASUREMENT ===")

print(
    primary["welfare_type"].value_counts().to_string()
)

print("\n=== PRIOR FDI DISTRIBUTION ===")

prior_cols = [
    f"prior_{col}" for col in fdi_columns
]

print(
    primary[prior_cols]
    .describe()
    .round(3)
    .to_string()
)

print("\n=== INTERPOLATION ===")

print(
    "Primary intervals containing interpolated FDI:",
    (primary["prior_interpolated_years"] > 0).sum()
)

print("\nOutput directory:")
print(OUT)

print("\nIMPORTANT INTERPRETATION NOTES:")
print(
    "- Historical clusters are retrospective, "
    "not predetermined causal treatments."
)
print(
    "- Recorded FDI stock may include "
    "financial pass-through investment."
)
print(
    "- Primary-sector FDI is not identical "
    "to WDI agricultural value added."
)
print(
    "- Welfare intervals may overlap; "
    "regression inference must account for this."
)

print("\nPIPELINE COMPLETE")


# ============================================================
# STAGE M — BUILD INTEGRATED COUNTRY-YEAR DATASET
# ============================================================

print("\n=== M. INTEGRATING EXISTING DATA ===")

# Keep every selected country for every year.
# No observation is dropped because a variable is missing.

base = pd.MultiIndex.from_product(
    [
        sorted(selected_codes),
        range(1970, 2026)
    ],
    names=["country_code", "year"]
).to_frame(index=False)

base = base.merge(
    selected[["country_code", "country_name"]],
    on="country_code",
    how="left",
    validate="many_to_one"
)

# Historical inward FDI stock: UNCTAD
unctad_vars = stocks[
    [
        "country_code", "year",
        "stock_millions_usd", "stock_pct_gdp"
    ]
].rename(columns={
    "stock_millions_usd": "unctad_fdi_stock_usd_millions",
    "stock_pct_gdp": "unctad_fdi_stock_pct_gdp"
})

# Sectoral inward FDI flows: TEP
tep_vars = fdi[
    [
        "country_code", "year",
        "interpolated", "valid_fdi"
    ] + fdi_columns
].rename(columns={
    "interpolated": "tep_interpolated",
    "valid_fdi": "tep_valid_fdi",
    **{
        col: "tep_" + col
        for col in fdi_columns
    }
})

# Macroeconomic controls and sectoral real value added: WDI
wdi_vars = wdi.copy().rename(columns={
    col: "wdi_" + col
    for col in wdi.columns
    if col not in ["country_code", "year"]
})

for source_name, source in [
    ("UNCTAD", unctad_vars),
    ("TEP", tep_vars),
    ("WDI", wdi_vars)
]:

    if source.duplicated(["country_code", "year"]).any():
        raise ValueError(
            f"{source_name} has duplicate country-years"
        )

    base = base.merge(
        source,
        on=["country_code", "year"],
        how="left",
        validate="one_to_one"
    )

# PIP surveys are retained as separate observations
# because welfare concepts and comparability matter.
selected_surveys = welfare[
    welfare["country_code"].isin(selected_codes)
].copy()

# Attach PIP only if the country-year key is unique.
# Otherwise retain the survey data separately.
if not selected_surveys.duplicated(
    ["country_code", "year"]
).any():

    pip_vars = selected_surveys[
        [
            "country_code", "year",
            "welfare_type",
            "median_welfare",
            "bottom40_welfare",
            "survey_comparability",
            "comparable_spell"
        ]
    ].rename(columns={
        col: "pip_" + col
        for col in [
            "welfare_type", "median_welfare",
            "bottom40_welfare",
            "survey_comparability",
            "comparable_spell"
        ]
    })

    base = base.merge(
        pip_vars,
        on=["country_code", "year"],
        how="left",
        validate="one_to_one"
    )

save(base, "13_INTEGRATED_COUNTRY_YEAR_MASTER.csv")

save(
    selected_surveys,
    "14_SELECTED_HOUSEHOLD_SURVEYS.csv"
)


# ============================================================
# STAGE N — INVENTORY ALL AVAILABLE LOCAL DATA
# ============================================================

print("\n=== N. SCANNING ENTIRE DATA FOLDER ===")

extensions = {
    ".csv", ".tsv", ".dta",
    ".xlsx", ".xls", ".parquet", ".zip"
}

catalog = []

for path in sorted((ROOT / "data").rglob("*")):

    if not path.is_file():
        continue

    if path.suffix.lower() not in extensions:
        continue

    # Exclude the current pipeline's generated outputs.
    if OUT in path.parents:
        continue

    record = {
        "file": str(path.relative_to(ROOT)),
        "extension": path.suffix.lower(),
        "size_mb": round(
            path.stat().st_size / 1_000_000, 2
        ),
        "columns": "",
        "country_columns": "",
        "time_columns": "",
        "measure_columns": "",
        "status": "uninspected"
    }

    try:
        ext = path.suffix.lower()

        if ext == ".csv":
            sample = pd.read_csv(
                path, nrows=3, low_memory=False,
                encoding="utf-8-sig"
            )

        elif ext == ".tsv":
            sample = pd.read_csv(
                path, sep="\t", nrows=3
            )

        elif ext == ".dta":
            sample = pd.read_stata(
                path,
                nrows=3,
                convert_categoricals=False
            )

        elif ext in [".xlsx", ".xls"]:
            sample = pd.read_excel(
                path, nrows=3
            )

        elif ext == ".parquet":
            sample = pd.read_parquet(path).head(3)

        elif ext == ".zip":
            with ZipFile(path) as archive:
                members = [
                    n for n in archive.namelist()
                    if n.lower().endswith(
                        (".csv", ".dta", ".xlsx")
                    )
                ]
                record["columns"] = (
                    "ARCHIVE: " + "; ".join(members[:20])
                )
                record["status"] = "archive_needs_inspection"

            catalog.append(record)
            continue

        columns = [str(c) for c in sample.columns]
        lower = {c: c.lower() for c in columns}

        country_terms = [
            "country", "iso3", "cou",
            "location", "ref_area", "geo",
            "economy"
        ]

        time_terms = [
            "year", "time", "period", "date"
        ]

        measure_terms = [
            "fdi", "investment", "income",
            "welfare", "wage", "employment",
            "value", "gva", "output", "go",
            "production", "export", "import",
            "poverty", "median", "gini",
            "sector", "industry", "own"
        ]

        def matching(terms):
            return [
                c for c in columns
                if any(term in lower[c] for term in terms)
            ]

        record["columns"] = "; ".join(columns)
        record["country_columns"] = "; ".join(
            matching(country_terms)
        )
        record["time_columns"] = "; ".join(
            matching(time_terms)
        )
        record["measure_columns"] = "; ".join(
            matching(measure_terms)
        )
        record["status"] = "headers_inspected"

    except Exception as exc:
        record["status"] = (
            "inspection_failed: "
            + str(exc)[:150]
        )

    catalog.append(record)

catalog = pd.DataFrame(catalog)

save(
    catalog,
    "15_COMPLETE_LOCAL_DATA_INVENTORY.csv"
)


# ============================================================
# STAGE O — COVERAGE OF THE INTEGRATED MASTER
# ============================================================

print("\n=== O. CURRENT VARIABLE COVERAGE ===")

coverage_cols = [
    c for c in base.columns
    if c not in [
        "country_code", "country_name", "year"
    ]
]

coverage = (
    base.groupby(["country_code", "country_name"])[
        coverage_cols
    ]
    .count()
    .reset_index()
)

save(
    coverage,
    "16_INTEGRATED_COVERAGE_BY_COUNTRY.csv"
)

print(
    "\nSelected countries:",
    base["country_code"].nunique()
)

print(
    "Country-year backbone:",
    len(base), "rows"
)

print(
    "Datasets discovered in local data folder:",
    len(catalog)
)

print(
    "\nDataset inventory by extension:"
)

print(
    catalog["extension"]
    .value_counts()
    .to_string()
)

print("\nINTEGRATION STAGE COMPLETE")


# ============================================================
# STAGE P — REPAIR INVENTORY AND INTEGRATE AAMNE
# ============================================================

print("\n=== P1. REPAIR STATA INVENTORY ===")

repaired = catalog.copy()

for idx in repaired.index[repaired["extension"].eq(".dta")]:

    relative = str(
        repaired.at[idx, "file"]
    ).replace("\\", "/")

    path = ROOT / relative

    try:
        with pd.read_stata(
            path,
            iterator=True,
            convert_categoricals=False
        ) as reader:

            snippet = reader.read(nrows=3)

        cols = [str(c) for c in snippet.columns]

        repaired.at[idx, "columns"] = "; ".join(cols)
        repaired.at[idx, "status"] = "headers_inspected"

        repaired.at[idx, "country_columns"] = "; ".join(
            c for c in cols
            if any(
                w in c.lower()
                for w in ["country", "iso", "cou"]
            )
        )

        repaired.at[idx, "time_columns"] = "; ".join(
            c for c in cols
            if any(
                w in c.lower()
                for w in ["year", "time", "date"]
            )
        )

        repaired.at[idx, "measure_columns"] = "; ".join(
            c for c in cols
            if any(
                w in c.lower()
                for w in [
                    "fdi", "flow", "stock",
                    "income", "wage", "gva",
                    "value", "employment",
                    "growth", "sector", "industry"
                ]
            )
        )

    except Exception as exc:
        repaired.at[idx, "status"] = (
            f"inspection_failed: {exc}"[:180]
        )

save(repaired, "17_CORRECTED_DATA_INVENTORY.csv")

print(
    "Stata files successfully inspected:",
    int(
        (
            repaired.loc[
                repaired["extension"].eq(".dta"),
                "status"
            ] == "headers_inspected"
        ).sum()
    )
)


# ============================================================
# P2 — LOAD RAW OECD ANALYTICAL AMNE
# ============================================================

print("\n=== P2. LOADING AAMNE ===")

AMNE = (
    ROOT / "data/raw/oecd_aamne"
    / "aamne-xvem (1).csv"
)

amne = pd.read_csv(
    AMNE,
    usecols=[
        "year", "cou", "own", "isic",
        "GO", "GVA", "flag_go", "flag_gva"
    ],
    low_memory=False
)

amne = amne.rename(
    columns={"cou": "country_code"}
)

amne["country_code"] = (
    amne["country_code"]
    .astype("string")
    .str.upper()
    .str.strip()
)

amne["own"] = (
    amne["own"].astype("string")
    .str.upper()
    .str.strip()
)

amne["isic"] = (
    amne["isic"].astype("string")
    .str.upper()
    .str.strip()
)

amne["year"] = pd.to_numeric(
    amne["year"], errors="coerce"
)

for var in ["GO", "GVA"]:
    amne[var] = pd.to_numeric(
        amne[var], errors="coerce"
    )

# Retain all available observations for our
# historically selected countries.
amne = amne[
    amne["country_code"].isin(selected_codes)
    & amne["year"].between(2000, 2023)
].copy()

amne["year"] = amne["year"].astype(int)

unexpected = set(
    amne["own"].dropna()
) - {"D", "F"}

if unexpected:
    raise ValueError(
        f"Unexpected ownership codes: {unexpected}"
    )

keys = ["country_code", "year", "isic"]

if amne.duplicated(keys + ["own"]).any():
    raise ValueError(
        "Duplicate AAMNE country-year-industry-ownership"
    )

industries = sorted(
    amne["isic"].dropna().unique()
)

print(
    "Selected countries found in AAMNE:",
    amne["country_code"].nunique()
)

print(
    "AAMNE coverage:",
    amne["year"].min(),
    "to",
    amne["year"].max()
)

print("Industries:", len(industries))
print(", ".join(industries))

print("\nValue-added flags:")
print(amne["flag_gva"].value_counts(dropna=False))


# ============================================================
# P3 — CONSTRUCT OWNERSHIP-SPLIT INDUSTRY PANEL
# ============================================================

print("\n=== P3. OWNERSHIP-SPLIT INDUSTRY PANEL ===")

domestic = amne[
    amne["own"].eq("D")
][
    keys + ["GO", "GVA", "flag_go", "flag_gva"]
].rename(columns={
    "GO": "go_domestic",
    "GVA": "gva_domestic",
    "flag_go": "go_domestic_flag",
    "flag_gva": "gva_domestic_flag"
})

foreign = amne[
    amne["own"].eq("F")
][
    keys + ["GO", "GVA", "flag_go", "flag_gva"]
].rename(columns={
    "GO": "go_foreign",
    "GVA": "gva_foreign",
    "flag_go": "go_foreign_flag",
    "flag_gva": "gva_foreign_flag"
})

industry = domestic.merge(
    foreign,
    on=keys,
    how="outer",
    validate="one_to_one"
)

for measure in ["go", "gva"]:

    d = industry[f"{measure}_domestic"]
    f = industry[f"{measure}_foreign"]

    valid = (
        d.notna()
        & f.notna()
        & (d >= 0)
        & (f >= 0)
        & ((d + f) > 0)
    )

    industry[f"{measure}_pair_valid"] = valid

    industry[f"foreign_{measure}_share"] = (
        f.div(d + f).where(valid)
    )

industry["source"] = (
    "OECD Analytical AMNE: aamne-xvem (1).csv"
)

save(
    industry,
    "18_AAMNE_INDUSTRY_OWNERSHIP_PANEL.csv"
)


# ============================================================
# P4 — AGGREGATE TO COUNTRY-YEAR
# ============================================================

print("\n=== P4. COUNTRY-YEAR AAMNE MEASURES ===")

# Only construct national ownership shares if
# the standard 41-industry coverage is present.
#
# Retain all industry observations regardless.
# Do not create national shares from partial coverage.

suspect_total_codes = {
    "TOTAL", "TOT", "ALL",
    "D01T99", "A01T99", "A01T98"
}

can_aggregate = (
    len(industries) == 41
    and not bool(
        set(industries) & suspect_total_codes
    )
)

country_year = (
    industry.groupby(["country_code", "year"])
    .agg(
        n_industries=("isic", "nunique"),
        n_gva_pairs=("gva_pair_valid", "sum"),
        n_go_pairs=("go_pair_valid", "sum"),
        gva_domestic=("gva_domestic", "sum"),
        gva_foreign=("gva_foreign", "sum"),
        go_domestic=("go_domestic", "sum"),
        go_foreign=("go_foreign", "sum")
    )
    .reset_index()
)

for measure in ["gva", "go"]:

    complete = (
        can_aggregate
        & country_year["n_industries"].eq(41)
        & country_year[f"n_{measure}_pairs"].eq(41)
    )

    d = country_year[f"{measure}_domestic"]
    f = country_year[f"{measure}_foreign"]

    country_year[
        f"{measure}_complete"
    ] = complete

    country_year[
        f"foreign_{measure}_share"
    ] = (
        f.div(d + f)
        .where(complete & ((d + f) > 0))
    )

    # Suppress incomplete national totals.
    country_year.loc[
        ~complete,
        [
            f"{measure}_domestic",
            f"{measure}_foreign"
        ]
    ] = np.nan

country_year = country_year.rename(
    columns={
        col: "aamne_" + col
        for col in country_year.columns
        if col not in ["country_code", "year"]
    }
)

save(
    country_year,
    "19_AAMNE_COUNTRY_YEAR.csv"
)

print(
    "National aggregation permitted:",
    can_aggregate
)

if not can_aggregate:
    print(
        "Review the industry classification before "
        "aggregating to national totals."
    )


# ============================================================
# P5 — EXTEND MASTER WITHOUT DROPPING COUNTRIES
# ============================================================

print("\n=== P5. EXTENDING MASTER PANEL ===")

master = base.merge(
    country_year,
    on=["country_code", "year"],
    how="left",
    validate="one_to_one"
)

save(
    master,
    "20_MASTER_WITH_AAMNE.csv"
)


# ============================================================
# P6 — AAMNE COVERAGE AUDIT
# ============================================================

print("\n=== P6. COUNTRY COVERAGE ===")

audit = (
    base[["country_code", "country_name"]]
    .drop_duplicates()
)

aamne_coverage = (
    country_year.groupby("country_code")
    .agg(
        first_year=("year", "min"),
        last_year=("year", "max"),
        country_years=("year", "nunique"),
        complete_gva_years=(
            "aamne_gva_complete", "sum"
        ),
        complete_go_years=(
            "aamne_go_complete", "sum"
        )
    )
    .reset_index()
)

audit = audit.merge(
    aamne_coverage,
    on="country_code",
    how="left",
    validate="one_to_one"
)

for col in [
    "country_years",
    "complete_gva_years",
    "complete_go_years"
]:
    audit[col] = (
        audit[col]
        .fillna(0)
        .astype(int)
    )

save(
    audit,
    "21_AAMNE_COVERAGE_BY_SELECTED_COUNTRY.csv"
)

print(audit.to_string(index=False))


# ============================================================
# P7 — PRESERVE IRISH OWNERSHIP DATA
# ============================================================

print("\n=== P7. IRISH MICRO-SECTOR DATA ===")

# These are independent Irish source series.
# Preserve the original industry classifications
# rather than forcing them into an OECD total.

irish_files = [
    ("ana12_ownership_panel.csv", "CSO ANA12"),
    ("absei_master_panel.csv", "ABSEI"),
    ("absei_sourcing_shares.csv", "ABSEI sourcing")
]

for filename, source in irish_files:

    path = ROOT / "data/processed" / filename

    if not path.exists():
        continue

    frame = pd.read_csv(path)

    frame.insert(0, "country_code", "IRL")
    frame.insert(1, "source_dataset", source)

    save(
        frame,
        "22_IRL_" + filename
    )

print("\nSTAGE P COMPLETE")


# ============================================================
# STAGE Q — MULTI-SOURCE INTEGRATION AND COVERAGE RECOVERY
# ============================================================

print("\n=== Q1. COMPARING THE TWO AAMNE DATASETS ===")

ALT_AMNE = (
    ROOT / "data/raw/oecd_aamne"
    / "aamne-mne-xvem (2).csv"
)

alt = pd.read_csv(
    ALT_AMNE,
    usecols=[
        "year", "cou", "own", "isic", "GO", "GVA"
    ],
    low_memory=False
)

alt = alt.rename(columns={"cou": "country_code"})

for df in [alt]:
    df["country_code"] = (
        df["country_code"].astype(str).str.upper().str.strip()
    )
    df["own"] = df["own"].astype(str).str.upper().str.strip()
    df["isic"] = df["isic"].astype(str).str.upper().str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")

    for col in ["GO", "GVA"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

alt = alt[
    alt["country_code"].isin(selected_codes)
    & alt["year"].between(2000, 2023)
].copy()

alt["year"] = alt["year"].astype(int)

compare_keys = ["country_code", "year", "own", "isic"]

if alt.duplicated(compare_keys).any():
    raise ValueError("Duplicate cells in alternative AAMNE")

comparison = amne[
    compare_keys + ["GO", "GVA"]
].merge(
    alt[compare_keys + ["GO", "GVA"]],
    on=compare_keys,
    how="outer",
    suffixes=("_original", "_alternative"),
    validate="one_to_one"
)

for var in ["GO", "GVA"]:

    a = comparison[f"{var}_original"]
    b = comparison[f"{var}_alternative"]

    comparison[f"{var}_both_observed"] = (
        a.notna() & b.notna()
    )

    comparison[f"{var}_agree"] = (
        comparison[f"{var}_both_observed"]
        & np.isclose(
            a, b, rtol=1e-8, atol=1e-8,
            equal_nan=False
        )
    )

    comparison[f"{var}_alternative_only"] = (
        a.isna() & b.notna()
    )

    comparison[f"{var}_conflict"] = (
        comparison[f"{var}_both_observed"]
        & ~comparison[f"{var}_agree"]
    )

compare_summary = (
    comparison.groupby("country_code")
    .agg(
        rows=("year", "size"),
        go_both=("GO_both_observed", "sum"),
        go_conflicts=("GO_conflict", "sum"),
        go_alternative_only=("GO_alternative_only", "sum"),
        gva_both=("GVA_both_observed", "sum"),
        gva_conflicts=("GVA_conflict", "sum"),
        gva_alternative_only=(
            "GVA_alternative_only", "sum"
        )
    )
    .reset_index()
)

save(
    compare_summary,
    "23_AAMNE_SOURCE_COMPARISON.csv"
)

save(
    comparison[
        comparison["GO_conflict"]
        | comparison["GVA_conflict"]
        | comparison["GO_alternative_only"]
        | comparison["GVA_alternative_only"]
    ],
    "24_AAMNE_DIFFERENCES_AND_POTENTIAL_RECOVERY.csv"
)

print(compare_summary.to_string(index=False))

# Do not automatically combine different AAMNE files:
# first establish equivalent definitions and units.


# ============================================================
# Q2 — IDENTIFY THE INDUSTRIES WITH MISSING OWNERSHIP DATA
# ============================================================

print("\n=== Q2. INVESTIGATING OWNERSHIP COVERAGE ===")

industry_coverage = (
    industry.groupby(["country_code", "year"])
    .agg(
        industries=("isic", "nunique"),
        complete_gva_industries=("gva_pair_valid", "sum"),
        complete_go_industries=("go_pair_valid", "sum"),
        domestic_gva_observed=("gva_domestic", "count"),
        foreign_gva_observed=("gva_foreign", "count"),
        domestic_go_observed=("go_domestic", "count"),
        foreign_go_observed=("go_foreign", "count")
    )
    .reset_index()
)

save(
    industry_coverage,
    "25_AAMNE_INDUSTRY_COMPLETENESS.csv"
)

missing_industries = industry[
    ~industry["gva_pair_valid"]
    | ~industry["go_pair_valid"]
].copy()

save(
    missing_industries,
    "26_AAMNE_MISSING_OWNERSHIP_CELLS.csv"
)

print("\nSingapore's industry completeness:")
print(
    industry_coverage[
        industry_coverage["country_code"].eq("SGP")
    ].to_string(index=False)
)


# ============================================================
# Q3 — ATTACH EACH DISTINCT EXPOSURE MEASURE
# TO THE EXISTING HOUSEHOLD WELFARE SPELLS
# ============================================================

print("\n=== Q3. CONSTRUCTING MULTI-SOURCE WELFARE PANEL ===")

# master contains UNCTAD, WDI, TEP and AAMNE
# at country-year level.
annual = master.set_index(
    ["country_code", "year"]
).sort_index()

exposure_variables = {
    "unctad_stock_pct_gdp":
        "unctad_fdi_stock_pct_gdp",

    "aamne_foreign_gva_share":
        "aamne_foreign_gva_share",

    "aamne_foreign_go_share":
        "aamne_foreign_go_share"
}

# Begin with ALL comparable welfare intervals for the
# selected countries, not just the existing TEP sample.
combined = selected_spells.copy()

new_records = []

for spell in combined.itertuples(index=False):

    result = {"spell_id": spell.spell_id}

    windows = {
        "prior": range(
            spell.start_year - PRIOR_YEARS,
            spell.start_year
        ),
        "during": range(
            spell.start_year,
            spell.end_year
        )
    }

    for period, years in windows.items():

        years = list(years)

        index = pd.MultiIndex.from_tuples(
            [(spell.country_code, year) for year in years],
            names=["country_code", "year"]
        )

        window = annual.reindex(index)

        for short_name, source_col in exposure_variables.items():

            values = pd.to_numeric(
                window[source_col],
                errors="coerce"
            )

            observed = values.notna().sum()
            complete = observed == len(years)

            prefix = f"{period}_{short_name}"

            result[f"{prefix}_years"] = int(observed)
            result[f"{prefix}_complete"] = bool(complete)

            # A partial mean is preserved as descriptive
            # information but is never passed off as
            # complete exposure.
            result[f"{prefix}_partial_mean"] = (
                values.mean()
                if observed > 0
                else np.nan
            )

            result[f"{prefix}_mean"] = (
                values.mean()
                if complete
                else np.nan
            )

    new_records.append(result)

new_columns = pd.DataFrame(new_records)

combined = combined.merge(
    new_columns,
    on="spell_id",
    validate="one_to_one"
)

# Preserve the TEP measures already attached
# in Stage H. They are distinct from UNCTAD
# stocks and AAMNE ownership shares.

measures = [
    "unctad_stock_pct_gdp",
    "aamne_foreign_gva_share",
    "aamne_foreign_go_share"
]

for measure in measures:

    for period in ["prior", "during"]:

        exposure_flag = (
            f"{period}_{measure}_complete"
        )

        ready_flag = (
            f"ready_{period}_{measure}"
        )

        combined[ready_flag] = (
            combined[exposure_flag]
            & combined["log_initial_gdppc"].notna()
            & combined["median_growth"].notna()
            & combined["bottom40_growth"].notna()
        )

save(
    combined,
    "27_ALL_WELFARE_SPELLS_MULTISOURCE.csv"
)


# ============================================================
# Q4 — MEASURE THE EXPANDED REGRESSION COVERAGE
# ============================================================

print("\n=== Q4. COMPARING COVERAGE BY SOURCE ===")

coverage_fields = {
    "welfare_spells": ("spell_id", "size"),
    "tep_prior": ("prior_fdi_complete", "sum"),
    "tep_during": ("during_fdi_complete", "sum")
}

for measure in measures:

    for period in ["prior", "during"]:

        field_name = f"{period}_{measure}_complete"

        coverage_fields[
            f"{measure}_{period}"
        ] = (field_name, "sum")

country_coverage = (
    combined.groupby("country_code")
    .agg(**coverage_fields)
    .reset_index()
)

all_selected = selected[
    ["country_code", "country_name"]
].copy()

country_coverage = all_selected.merge(
    country_coverage,
    on="country_code",
    how="left",
    validate="one_to_one"
)

count_columns = [
    c for c in country_coverage.columns
    if c not in ["country_code", "country_name"]
]

country_coverage[count_columns] = (
    country_coverage[count_columns]
    .fillna(0)
    .astype(int)
)

save(
    country_coverage,
    "28_MULTISOURCE_WELFARE_COVERAGE.csv"
)

print("\nCoverage of the selected 20 countries:")

print(
    country_coverage.to_string(index=False)
)

print("\nTotal usable preceding-exposure intervals:")

for source, field in [
    ("TEP sectoral FDI", "prior_fdi_complete"),
    (
        "UNCTAD FDI stock",
        "prior_unctad_stock_pct_gdp_complete"
    ),
    (
        "AAMNE foreign GVA share",
        "prior_aamne_foreign_gva_share_complete"
    ),
    (
        "AAMNE foreign output share",
        "prior_aamne_foreign_go_share_complete"
    )
]:

    subset = combined[combined[field]]

    print(
        f"{source}: "
        f"{len(subset)} intervals, "
        f"{subset['country_code'].nunique()} countries"
    )

print("\nSTAGE Q COMPLETE")


# ============================================================
# STAGE R — STAGE 1 REGRESSIONS AND ROBUSTNESS
# ============================================================

import statsmodels.formula.api as smf

print("\n=== R. STAGE 1 EMPIRICAL ANALYSIS ===")

# 'combined' comes from Stage Q and contains all
# 68 selected-country comparable welfare intervals.

required = [
    "prior_unctad_stock_pct_gdp_mean",
    "during_unctad_stock_pct_gdp_mean",
    "prior_aamne_foreign_gva_share_mean",
    "prior_fdi_complete",
    "median_growth",
    "bottom40_growth",
    "period_5yr",
]

missing = [c for c in required if c not in combined.columns]

if missing:
    raise ValueError(f"Missing Stage Q columns: {missing}")

# Three preceding-exposure indicators.
# Stocks and flows are transformed to reduce leverage
# from exceptionally large financial-centre observations.
# AAMNE share is expressed in units of 10 percentage points.

combined["x_stock_prior"] = np.arcsinh(
    combined["prior_unctad_stock_pct_gdp_mean"] / 100
)

combined["x_aamne_prior"] = (
    combined["prior_aamne_foreign_gva_share_mean"] * 10
)

tep_cols = [
    "prior_fdi_prim_pct_gdp",
    "prior_fdi_manu_pct_gdp",
    "prior_fdi_serv_pct_gdp"
]

tep_total = combined[tep_cols].sum(
    axis=1, min_count=3
).where(combined["prior_fdi_complete"])

combined["x_tep_prior"] = np.arcsinh(
    tep_total / 10
)

# Concurrent FDI is a separate, secondary specification.
combined["x_stock_during"] = np.arcsinh(
    combined["during_unctad_stock_pct_gdp_mean"] / 100
)


def estimate(data, x, y):

    fields = [
        "country_code", "period_5yr",
        "start_year", "end_year", x, y
    ]

    sample = data[fields].dropna().copy()

    if (
        len(sample) < 10
        or sample["country_code"].nunique() < 3
    ):
        return None

    formula = (
        f"{y} ~ {x}"
        " + C(country_code)"
        " + C(period_5yr)"
    )

    model = smf.ols(
        formula, data=sample
    ).fit()

    if model.df_resid < 2:
        return None

    # Calculate the variation in exposure remaining
    # after removing country and period fixed effects.
    residual_x = smf.ols(
        f"{x} ~ C(country_code) + C(period_5yr)",
        data=sample
    ).fit().resid

    within_sd = float(
        np.sqrt(np.mean(residual_x**2))
    )

    if within_sd < 1e-10:
        return None

    # Country-clustered inference is diagnostic only
    # because the number of countries is very small.
    robust = model.get_robustcov_results(
        cov_type="cluster",
        groups=sample["country_code"]
    )

    pos = list(model.params.index).index(x)

    beta = float(model.params[x])
    se = float(robust.bse[pos])

    return {
        "n_intervals": len(sample),
        "n_countries": sample["country_code"].nunique(),
        "beta": beta,
        "cluster_se": se,
        "exploratory_p": float(robust.pvalues[pos]),
        "within_sd": within_sd,
        "beta_per_within_sd": beta * within_sd,
        "se_per_within_sd": se * within_sd,
        "residual_df": float(model.df_resid)
    }


welfare_outcomes = [
    "median_growth",
    "bottom40_growth",
    "bottom40_minus_median_growth"
]

production_outcomes = [
    "manufacturing_va_growth",
    "services_va_growth"
]

specifications = [
    ("UNCTAD_prior", "x_stock_prior"),
    ("AAMNE_prior", "x_aamne_prior"),
    ("TEP_prior", "x_tep_prior"),
    ("UNCTAD_concurrent", "x_stock_during")
]

results = []
robustness = []

for label, x in specifications:

    eligible = combined[
        combined[x].notna()
    ].copy()

    # Deterministic non-overlapping outcome intervals.
    chosen = []

    for country, group in eligible.groupby("country_code"):

        last_end = -np.inf

        for index, row in group.sort_values(
            ["end_year", "start_year"]
        ).iterrows():

            if row["start_year"] >= last_end:
                chosen.append(index)
                last_end = row["end_year"]

    nonoverlap = eligible.loc[chosen]

    outcomes = welfare_outcomes.copy()

    if label != "UNCTAD_concurrent":
        outcomes += production_outcomes

    for y in outcomes:

        main = estimate(eligible, x, y)

        if main is None:
            continue

        results.append({
            "specification": label,
            "outcome": y,
            **main
        })

        # Robustness checks target household welfare.
        if y not in welfare_outcomes:
            continue

        no_overlap_result = estimate(
            nonoverlap, x, y
        )

        leave_one_out = []

        for country in eligible["country_code"].unique():

            reduced = eligible[
                eligible["country_code"] != country
            ]

            alternative = estimate(reduced, x, y)

            if alternative is not None:
                leave_one_out.append((
                    country,
                    alternative["beta"]
                ))

        sign_changes = [
            country
            for country, beta in leave_one_out
            if np.sign(beta) != np.sign(main["beta"])
        ]

        robustness.append({
            "specification": label,
            "outcome": y,
            "nonoverlap_n": len(nonoverlap),
            "nonoverlap_beta_per_within_sd": (
                no_overlap_result["beta_per_within_sd"]
                if no_overlap_result is not None
                else np.nan
            ),
            "leave_one_out_negative": sum(
                beta < 0
                for _, beta in leave_one_out
            ),
            "leave_one_out_positive": sum(
                beta > 0
                for _, beta in leave_one_out
            ),
            "sign_reversals_omitting": "; ".join(
                sign_changes
            )
        })


results = pd.DataFrame(results)
robustness = pd.DataFrame(robustness)

save(
    results,
    "29_STAGE1_REGRESSION_RESULTS.csv"
)

save(
    robustness,
    "30_STAGE1_ROBUSTNESS.csv"
)

save(
    combined,
    "31_STAGE1_FINAL_MULTISOURCE_PANEL.csv"
)

print("\n=== REGRESSION RESULTS ===")

display_cols = [
    "specification",
    "outcome",
    "n_intervals",
    "n_countries",
    "beta_per_within_sd",
    "se_per_within_sd",
    "exploratory_p"
]

print(
    results[display_cols]
    .round(4)
    .to_string(index=False)
)

print("\n=== ROBUSTNESS ===")

print(
    robustness.to_string(index=False)
)

print("\nSTAGE 1 EMPIRICAL PASS COMPLETE")


# ============================================================
# STAGE S — FULL INTERNATIONAL REGRESSIONS
# AND PRELIMINARY STAGE 2 COUNTRY DIAGNOSIS
# ============================================================

import statsmodels.formula.api as smf

print("\n=== S. FULL INTERNATIONAL SAMPLE ===")

# IMPORTANT: spells contains all 1,445 international intervals.
# Do not use combined, which contains the selected countries only.

full = spells.copy()
full["high_fdi"] = full["country_code"].isin(selected_codes)

# GDP per capita immediately BEFORE the four-year FDI window.
# Example: 2015–2018 FDI, 2019–2023 welfare,
# with baseline income measured in 2014.

income_pre = wdi[
    ["country_code", "year", "real_gdppc"]
].rename(columns={
    "year": "pre_fdi_year",
    "real_gdppc": "gdppc_pre_fdi"
})

full["pre_fdi_year"] = full["start_year"] - 5

full = full.merge(
    income_pre,
    on=["country_code", "pre_fdi_year"],
    how="left",
    validate="many_to_one"
)

full["log_gdppc_pre_fdi"] = np.log(
    full["gdppc_pre_fdi"].where(
        full["gdppc_pre_fdi"] > 0
    )
)

# Sectoral FDI is already expressed in percentage points of GDP.
# The inverse hyperbolic sine transformation permits zero
# and negative FDI flows while reducing extreme-value leverage.

for window in ["prior", "during"]:
    for sec in ["prim", "manu", "serv"]:

        source = f"{window}_fdi_{sec}_pct_gdp"
        target = f"x_{window}_{sec}"

        full[target] = np.arcsinh(full[source])

        full.loc[
            ~full[f"{window}_fdi_complete"],
            target
        ] = np.nan


X_prior = [
    "x_prior_prim",
    "x_prior_manu",
    "x_prior_serv"
]

X_during = [
    "x_during_prim",
    "x_during_manu",
    "x_during_serv"
]

y_welfare = [
    "median_growth",
    "bottom40_growth",
    "bottom40_minus_median_growth"
]

y_production = [
    "agriculture_va_growth",
    "manufacturing_va_growth",
    "services_va_growth"
]

# Full eligible sample, regardless of historical FDI cluster.
main = full[full["prior_fdi_complete"]].copy()

save(
    full,
    "32_STAGE1_ALL_COUNTRY_WELFARE_SPELLS.csv"
)

save(
    main,
    "33_STAGE1_FULL_ELIGIBLE_SAMPLE.csv"
)

print(
    f"Main sample: {len(main)} intervals in "
    f"{main.country_code.nunique()} countries"
)

print(
    "High-FDI subgroup:",
    len(main[main["high_fdi"]]),
    "intervals in",
    main.loc[
        main["high_fdi"], "country_code"
    ].nunique(),
    "countries"
)

print(
    "Intervals with interpolated prior FDI:",
    int(main["prior_interpolated_years"].gt(0).sum())
)


# ============================================================
# S1 — NON-OVERLAPPING SAMPLE GENERATOR
# ============================================================

def nonoverlap(df):

    keep = []

    for _, group in df.groupby("country_code"):

        last_end = -np.inf

        for idx, row in group.sort_values(
            ["end_year", "start_year", "spell_id"]
        ).iterrows():

            # Strict inequality prevents reusing
            # the same survey endpoint.
            if row["start_year"] > last_end:

                keep.append(idx)
                last_end = row["end_year"]

    return df.loc[keep].copy()


# ============================================================
# S2 — REGRESSION FUNCTION
# ============================================================

FE = (
    "C(country_code) "
    "+ C(period_5yr) "
    "+ C(welfare_type)"
)

rows = []
samples = []


def estimate(
    df,
    specification,
    outcome,
    X=X_prior,
    income_control=False,
    balance=False
):

    needed = [
        outcome,
        "country_code",
        "period_5yr",
        "welfare_type",
        "end_year"
    ] + X

    if income_control:
        needed.append("log_gdppc_pre_fdi")

    d = df.dropna(subset=needed).copy()

    G = d["country_code"].nunique()

    identifying = int(
        d.groupby("country_code")["end_year"]
        .nunique()
        .ge(2)
        .sum()
    )

    if len(d) < 15 or G < 3:

        samples.append({
            "specification": specification,
            "outcome": outcome,
            "n": len(d),
            "countries": G,
            "status": "too small"
        })

        return

    controls = FE

    if income_control:
        controls += " + log_gdppc_pre_fdi"

    formula = (
        outcome
        + " ~ "
        + " + ".join(X)
        + " + "
        + controls
    )

    # Equal total weights across countries: sensitivity only.
    if balance:

        weights = (
            1.0
            / d.groupby("country_code")["country_code"]
            .transform("size")
        )

        model = smf.wls(
            formula,
            data=d,
            weights=weights
        ).fit()

    else:

        weights = None

        model = smf.ols(
            formula,
            data=d
        ).fit()

    if model.df_resid < 2:
        return

    # Do not report conventional clustered significance
    # for the five-country high-FDI subgroup.
    infer = G >= 10

    if infer:

        model = model.get_robustcov_results(
            cov_type="cluster",
            groups=d["country_code"],
            use_t=True
        )

    samples.append({
        "specification": specification,
        "outcome": outcome,
        "n": len(d),
        "countries": G,
        "within_country_identifying": identifying,
        "status": (
            "exploratory country-clustered"
            if infer
            else "descriptive only: fewer than 10 clusters"
        )
    })

    for x in X:

        pos = model.model.exog_names.index(x)

        # Residualize the regressor against the same controls.
        # This makes effect sizes interpretable in units of
        # remaining within-model exposure variation.

        if balance:

            residual = smf.wls(
                x + " ~ " + controls,
                data=d,
                weights=weights
            ).fit().resid

            sd = float(np.sqrt(
                np.average(
                    residual**2,
                    weights=weights
                )
            ))

        else:

            residual = smf.ols(
                x + " ~ " + controls,
                data=d
            ).fit().resid

            sd = float(np.sqrt(
                np.mean(residual**2)
            ))

        beta = float(
            np.asarray(model.params)[pos]
        )

        se = (
            float(np.asarray(model.bse)[pos])
            if infer else np.nan
        )

        p_value = (
            float(np.asarray(model.pvalues)[pos])
            if infer else np.nan
        )

        rows.append({
            "specification": specification,
            "outcome": outcome,
            "predictor": x,
            "n": len(d),
            "countries": G,
            "within_country_identifying": identifying,
            "beta_per_asinh_unit": beta,
            "within_sd": sd,
            "effect_per_within_sd_pp": beta * sd,
            "cluster_se_per_within_sd_pp": se * sd,
            "exploratory_p": p_value
        })


# ============================================================
# S3 — MAIN ESTIMATES
# ============================================================

# All three sectoral FDI exposures appear together.
# Country FE, five-year period FE, welfare-type control.

for y in y_welfare + y_production:

    estimate(
        main,
        "MAIN_joint_sectoral_prior",
        y
    )


# ============================================================
# S4 — ROBUSTNESS CHECKS
# ============================================================

# A. Control for GDP per capita measured before FDI exposure.

for y in y_welfare:

    estimate(
        main,
        "ROBUST_pre_FDI_GDPpc",
        y,
        income_control=True
    )


# B. Exclude intervals containing interpolated FDI.

observed_only = main[
    main["prior_interpolated_years"].eq(0)
]

for y in y_welfare:

    estimate(
        observed_only,
        "ROBUST_observed_FDI_only",
        y
    )


# C. Avoid overlapping periods and repeated survey endpoints.

for y in y_welfare:

    eligible = main.dropna(
        subset=[y] + X_prior
    )

    estimate(
        nonoverlap(eligible),
        "ROBUST_nonoverlap",
        y
    )


# D. Prevent countries with more surveys dominating.

for y in y_welfare:

    estimate(
        main,
        "ROBUST_country_balanced",
        y,
        balance=True
    )


# E. Concurrent exposure as a secondary specification.

concurrent = full[
    full["during_fdi_complete"]
]

for y in y_welfare:

    estimate(
        concurrent,
        "SECONDARY_concurrent",
        y,
        X=X_during
    )


# F. Historically exceptional FDI countries.

for y in y_welfare:

    estimate(
        main[main["high_fdi"]],
        "SUBGROUP_extreme_FDI",
        y
    )


# ============================================================
# S5 — EXPORT REGRESSION RESULTS
# ============================================================

results = pd.DataFrame(rows)
audit = pd.DataFrame(samples)

save(
    results,
    "34_STAGE1_INTERNATIONAL_REGRESSIONS.csv"
)

save(
    audit,
    "35_STAGE1_REGRESSION_SAMPLE_AUDIT.csv"
)

print("\n=== MAIN REGRESSION RESULTS ===")

print(
    results.loc[
        results["specification"].eq(
            "MAIN_joint_sectoral_prior"
        ),
        [
            "outcome",
            "predictor",
            "n",
            "countries",
            "effect_per_within_sd_pp",
            "cluster_se_per_within_sd_pp",
            "exploratory_p"
        ]
    ]
    .round(4)
    .to_string(index=False)
)

print("\n=== DISTRIBUTIONAL-GAP ROBUSTNESS ===")

print(
    results.loc[
        results["outcome"].eq(
            "bottom40_minus_median_growth"
        ),
        [
            "specification",
            "predictor",
            "n",
            "countries",
            "effect_per_within_sd_pp",
            "exploratory_p"
        ]
    ]
    .round(4)
    .to_string(index=False)
)


# ============================================================
# STAGE T — PRELIMINARY STAGE 2 COUNTRY DIAGNOSIS
# ============================================================

print("\n=== T. COMPARATIVE DIAGNOSIS ===")

metrics = [
    "median_growth",
    "bottom40_growth",
    "manufacturing_va_growth",
    "services_va_growth"
]

comparison = []

for _, country in profiles.loc[
    profiles["selected_fdi"]
].iterrows():

    country_spells = full.loc[
        full["country_code"].eq(
            country["country_code"]
        )
    ]

    # Four outcomes must cover identical welfare intervals.
    comparable = country_spells.dropna(
        subset=metrics
    )

    nonoverlap_intervals = nonoverlap(comparable)

    record = {
        "country_code": country["country_code"],
        "country_name": country["country_name"],
        "all_welfare_spells": len(country_spells),
        "nonoverlap_spells": len(nonoverlap_intervals)
    }

    for col in metrics:

        record["annual_" + col] = (
            float(
                np.average(
                    nonoverlap_intervals[col],
                    weights=nonoverlap_intervals["gap"]
                )
            )
            if len(nonoverlap_intervals)
            else np.nan
        )

    record["annual_bottom40_minus_median"] = (
        record["annual_bottom40_growth"]
        - record["annual_median_growth"]
    )

    # WDI sectoral GVA includes foreign-owned production.
    record["production_measure"] = (
        "WDI real sectoral value added; "
        "NOT domestic-owned value added"
    )

    comparison.append(record)

stage2 = (
    pd.DataFrame(comparison)
    .sort_values("country_name")
)

save(
    stage2,
    "36_STAGE2_COUNTRY_DIAGNOSIS.csv"
)

print(
    stage2[
        [
            "country_code",
            "all_welfare_spells",
            "nonoverlap_spells",
            "annual_median_growth",
            "annual_bottom40_growth",
            "annual_manufacturing_va_growth",
            "annual_services_va_growth"
        ]
    ]
    .round(3)
    .to_string(index=False)
)

print(
    "\nSTAGE 1 REGRESSIONS "
    "AND PRELIMINARY STAGE 2 COMPLETE"
)


# ============================================================
# STAGE U — DISTRIBUTIONAL HETEROGENEITY
# Uses variables already created in Script 44.
# ============================================================

from statsmodels.stats.multitest import multipletests

print("\n=== U1. RECONSTRUCTING PIP DECILES ===")

survey_keys = [
    "country_code", "year",
    "reporting_level", "welfare_type"
]

# Keep only validated, comparable, non-interpolated surveys.
valid_surveys = welfare[survey_keys].drop_duplicates()

pct = pip.merge(
    valid_surveys,
    on=survey_keys,
    how="inner",
    validate="many_to_one"
)

pct = pct[pct["percentile"].between(1, 100)].copy()

pct["decile"] = (
    (pct["percentile"].astype(int) - 1) // 10 + 1
)

pct["weighted_welfare"] = (
    pct["avg_welfare"] * pct["pop_share"]
)

# Check that our percentile calculations reproduce the
# bottom-40% means used in the original regressions.
check = (
    pct[pct["percentile"].le(40)]
    .groupby(survey_keys)
    .agg(
        weighted_total=("weighted_welfare", "sum"),
        population_weight=("pop_share", "sum")
    )
    .reset_index()
)

check["reconstructed_bottom40"] = (
    check["weighted_total"] / check["population_weight"]
)

check = check.merge(
    welfare[survey_keys + ["bottom40_welfare"]],
    on=survey_keys,
    validate="one_to_one"
)

if not np.allclose(
    check["reconstructed_bottom40"],
    check["bottom40_welfare"],
    rtol=1e-7,
    atol=1e-7
):
    raise ValueError("PIP bottom-40% reconstruction mismatch")

# Population-weighted means of each ten-percentile group.
dec = (
    pct.groupby(survey_keys + ["decile"])
    .agg(
        n_bins=("percentile", "nunique"),
        n_observed=("avg_welfare", "count"),
        weight=("pop_share", "sum"),
        weighted_total=("weighted_welfare", "sum")
    )
    .reset_index()
)

dec["decile_mean"] = (
    dec["weighted_total"] / dec["weight"]
)

invalid = (
    dec["n_bins"].ne(10)
    | dec["n_observed"].ne(10)
    | dec["weight"].le(0)
    | ~np.isfinite(dec["decile_mean"])
)

dec.loc[invalid, "decile_mean"] = np.nan

wide = dec.pivot(
    index=survey_keys,
    columns="decile",
    values="decile_mean"
).reset_index()

wide.columns = [
    f"d{int(c)}" if isinstance(c, (int, np.integer))
    else c
    for c in wide.columns
]

# Match both endpoints of each original welfare interval.
start = wide.drop(columns="reporting_level").rename(
    columns={
        "year": "start_year",
        **{
            f"d{i}": f"start_d{i}"
            for i in range(1, 11)
        }
    }
)

end = wide.drop(columns="reporting_level").rename(
    columns={
        "year": "end_year",
        **{
            f"d{i}": f"end_d{i}"
            for i in range(1, 11)
        }
    }
)

merge_start = [
    "country_code", "welfare_type", "start_year"
]
merge_end = [
    "country_code", "welfare_type", "end_year"
]

if start.duplicated(merge_start).any():
    raise ValueError("Duplicate PIP start surveys")

if end.duplicated(merge_end).any():
    raise ValueError("Duplicate PIP end surveys")

panel = full.merge(
    start,
    on=merge_start,
    how="left",
    validate="many_to_one"
)

panel = panel.merge(
    end,
    on=merge_end,
    how="left",
    validate="many_to_one"
)

assert len(panel) == len(full)


# First calculate annualized welfare growth for all ten deciles.
for i in range(1, 11):

    a = panel[f"start_d{i}"]
    b = panel[f"end_d{i}"]

    ratio = (b / a).where(
        (a > 0) & (b > 0)
    )

    panel[f"g_d{i}"] = (
        100 * np.log(ratio) / panel["gap"]
    )

# Then calculate growth relative to D5.
# All ten decile growth variables now exist.
for i in range(1, 11):

    if i != 5:

        panel[f"gap_d{i}_d5"] = (
            panel[f"g_d{i}"]
            - panel["g_d5"]
        )



save(panel, "37_STAGE1_DECILE_GROWTH_PANEL.csv")

print("Original welfare intervals:", len(panel))
print("Prior-sectoral-FDI intervals:",
      int(panel["prior_fdi_complete"].sum()))

for i in range(1, 11):
    print(
        f"D{i} valid growth intervals:",
        int(panel[f"g_d{i}"].notna().sum())
    )


# ============================================================
# U2 — FIXED-EFFECTS DISTRIBUTIONAL REGRESSIONS
# ============================================================

print("\n=== U2. DECILE REGRESSIONS ===")

X = [
    "x_prior_prim",
    "x_prior_manu",
    "x_prior_serv"
]

base = panel[panel["prior_fdi_complete"]].copy()

controls = (
    "log_gdppc_pre_fdi"
    " + C(country_code)"
    " + C(period_5yr)"
    " + C(welfare_type)"
)

regression_rows = []
sample_audit = []


def decile_regress(data, specification, outcomes):

    for outcome in outcomes:

        required = [
            outcome,
            "log_gdppc_pre_fdi"
        ] + X

        d = data.dropna(subset=required).copy()

        # Select non-overlapping spells AFTER identifying
        # eligible observations for this outcome.
        if specification == "ROBUST_nonoverlap":
            d = nonoverlap(d)

        n_countries = d["country_code"].nunique()

        sample_audit.append({
            "specification": specification,
            "outcome": outcome,
            "n_intervals": len(d),
            "n_countries": n_countries
        })

        if len(d) < 50 or n_countries < 20:
            continue

        formula = (
            f"{outcome} ~ "
            + " + ".join(X)
            + " + "
            + controls
        )

        model = smf.ols(
            formula,
            data=d
        ).fit(
            cov_type="cluster",
            cov_kwds={
                "groups": d["country_code"]
            },
            use_t=True
        )

        for x in X:

            # Express coefficients per standard deviation
            # of exposure after removing fixed effects
            # and baseline-income variation.
            residual = smf.ols(
                f"{x} ~ {controls}",
                data=d
            ).fit().resid

            within_sd = float(
                np.sqrt(np.mean(residual**2))
            )

            regression_rows.append({
                "specification": specification,
                "outcome": outcome,
                "sector": x,
                "n_intervals": len(d),
                "n_countries": n_countries,
                "effect_pp_per_within_sd": (
                    float(model.params[x]) * within_sd
                ),
                "se_pp_per_within_sd": (
                    float(model.bse[x]) * within_sd
                ),
                "p_value": float(model.pvalues[x])
            })


relative_outcomes = [
    f"gap_d{i}_d5"
    for i in range(1, 11)
    if i != 5
]

absolute_outcomes = [
    f"g_d{i}"
    for i in range(1, 11)
]

# Principal test: which deciles gain relative to D5?
decile_regress(
    base,
    "PRIMARY_relative_to_D5",
    relative_outcomes
)

# Descriptive growth effects for each decile.
decile_regress(
    base,
    "DESCRIPTIVE_absolute_decile",
    absolute_outcomes
)

# Sensitivity: exclude TEP's interpolated observations.
decile_regress(
    base[base["prior_interpolated_years"].eq(0)],
    "ROBUST_no_interpolated_FDI",
    relative_outcomes
)

# Income-only surveys, avoiding income/consumption mixing.
decile_regress(
    base[base["welfare_type"].eq("income")],
    "ROBUST_income_only",
    relative_outcomes
)

# Avoid overlapping welfare intervals.
decile_regress(
    base,
    "ROBUST_nonoverlap",
    relative_outcomes
)

results = pd.DataFrame(regression_rows)
audit = pd.DataFrame(sample_audit)

if results.empty:
    raise ValueError("No decile regressions estimated")

# Correct for testing 27 decile-sector hypotheses.
# Benjamini–Hochberg false-discovery-rate adjustment.
results["fdr_q"] = np.nan

primary_mask = results["specification"].eq(
    "PRIMARY_relative_to_D5"
)

results.loc[primary_mask, "fdr_q"] = multipletests(
    results.loc[primary_mask, "p_value"],
    method="fdr_bh"
)[1]

save(
    results,
    "38_STAGE1_DECILE_REGRESSIONS.csv"
)

save(
    audit,
    "39_STAGE1_DECILE_SAMPLE_AUDIT.csv"
)

print("\n=== PRIMARY DISTRIBUTIONAL RESULTS ===")

print(
    results.loc[
        primary_mask,
        [
            "outcome",
            "sector",
            "n_intervals",
            "n_countries",
            "effect_pp_per_within_sd",
            "p_value",
            "fdr_q"
        ]
    ]
    .round(4)
    .to_string(index=False)
)


# ============================================================
# STAGE V — BASELINE EMPLOYMENT STRUCTURE
# ============================================================

print("\n=== V1. EMPLOYMENT DATA FROM EXISTING WDI ZIP ===")

employment_indicators = {
    "SL.AGR.EMPL.ZS": "emp_agriculture_pct",
    "SL.IND.EMPL.ZS": "emp_industry_pct",
    "SL.SRV.EMPL.ZS": "emp_services_pct"
}

frames = []

with ZipFile(WDI_ZIP) as archive:

    with archive.open("WDICSV.csv") as f:

        reader = pd.read_csv(
            f,
            chunksize=8000,
            low_memory=False,
            usecols=lambda col: col in (
                ["Country Code", "Indicator Code"]
                + [str(y) for y in range(1970, 2026)]
            )
        )

        for chunk in reader:

            part = chunk[
                chunk["Indicator Code"].isin(
                    employment_indicators
                )
            ]

            if not part.empty:
                frames.append(part.copy())

if not frames:

    print(
        "Employment indicators absent from local WDI. "
        "Decile regression outputs are complete."
    )

else:

    emp = pd.concat(frames, ignore_index=True)

    year_cols = [
        c for c in emp.columns
        if str(c).isdigit()
    ]

    emp = emp.melt(
        id_vars=["Country Code", "Indicator Code"],
        value_vars=year_cols,
        var_name="pre_fdi_year",
        value_name="employment_pct"
    )

    emp["pre_fdi_year"] = pd.to_numeric(
        emp["pre_fdi_year"]
    ).astype(int)

    emp["employment_pct"] = pd.to_numeric(
        emp["employment_pct"],
        errors="coerce"
    )

    emp["indicator"] = (
        emp["Indicator Code"].map(employment_indicators)
    )

    emp = emp.rename(columns={
        "Country Code": "country_code"
    })

    if emp.duplicated(
        ["country_code", "pre_fdi_year", "indicator"]
    ).any():
        raise ValueError("Duplicate WDI employment indicators")

    emp = emp.pivot(
        index=["country_code", "pre_fdi_year"],
        columns="indicator",
        values="employment_pct"
    ).reset_index()

    emp.columns.name = None

    capacity = base.merge(
        emp,
        on=["country_code", "pre_fdi_year"],
        how="left",
        validate="many_to_one"
    )

    save(
        capacity,
        "40_STAGE1_DECILE_EMPLOYMENT_PANEL.csv"
    )

    # Match each FDI sector to broad pre-existing
    # employment structure. Industry employment includes
    # mining, construction and utilities, not just manufacturing.
    pairs = [
        ("prim", "emp_agriculture_pct"),
        ("manu", "emp_industry_pct"),
        ("serv", "emp_services_pct")
    ]

    interaction_rows = []

    for sector, employment_col in pairs:

        if employment_col not in capacity.columns:
            continue

        x = f"x_prior_{sector}"

        for outcome in [
            "gap_d1_d5",
            "gap_d2_d5",
            "gap_d9_d5",
            "gap_d10_d5"
        ]:

            required = (
                [outcome, employment_col, "log_gdppc_pre_fdi"]
                + X
            )

            d = capacity.dropna(
                subset=required
            ).copy()

            n_countries = d["country_code"].nunique()

            if len(d) < 50 or n_countries < 20:
                continue

            # Employment differences measured in units
            # of 10 percentage points.
            d["employment_centered_10pp"] = (
                d[employment_col]
                - d[employment_col].mean()
            ) / 10

            term = f"{x}:employment_centered_10pp"

            formula = (
                f"{outcome} ~ "
                + " + ".join(X)
                + " + employment_centered_10pp"
                + f" + {term}"
                + " + "
                + controls
            )

            model = smf.ols(
                formula,
                data=d
            ).fit(
                cov_type="cluster",
                cov_kwds={
                    "groups": d["country_code"]
                },
                use_t=True
            )

            interaction_rows.append({
                "outcome": outcome,
                "sector": sector,
                "employment_proxy": employment_col,
                "n_intervals": len(d),
                "n_countries": n_countries,
                "interaction_beta": float(
                    model.params[term]
                ),
                "cluster_se": float(
                    model.bse[term]
                ),
                "p_value": float(
                    model.pvalues[term]
                )
            })

    interaction_results = pd.DataFrame(
        interaction_rows
    )

    if not interaction_results.empty:

        interaction_results["fdr_q"] = multipletests(
            interaction_results["p_value"],
            method="fdr_bh"
        )[1]

        save(
            interaction_results,
            "41_STAGE1_EMPLOYMENT_HETEROGENEITY.csv"
        )

        print("\n=== EMPLOYMENT INTERACTIONS ===")

        print(
            interaction_results
            .round(4)
            .to_string(index=False)
        )

    else:

        print(
            "Insufficient matched employment coverage "
            "for interaction regressions."
        )

print("\nSTAGE 1 DISTRIBUTIONAL EXTENSION COMPLETE")


# ============================================================
# STAGE W — VALIDATE EMPLOYMENT-CONDITIONAL INEQUALITY
# ============================================================

print("\n=== W. VALIDATING DISTRIBUTIONAL HETEROGENEITY ===")

w = capacity.copy()

def grouped_growth(df, deciles):
    start = sum(df[f"start_d{i}"] for i in deciles)
    end = sum(df[f"end_d{i}"] for i in deciles)

    ratio = (end / start).where(
        (start > 0) & (end > 0)
    )

    return 100 * np.log(ratio) / df["gap"]


w["bottom20_growth"] = grouped_growth(w, [1, 2])
w["top20_growth"] = grouped_growth(w, [9, 10])
w["uppermiddle20_growth"] = grouped_growth(w, [8, 9])

w["bottom20_minus_top20"] = (
    w["bottom20_growth"] - w["top20_growth"]
)

w["bottom20_minus_uppermiddle20"] = (
    w["bottom20_growth"] - w["uppermiddle20_growth"]
)

# Common pre-FDI employment centering.
employment_mean = w["emp_industry_pct"].mean()

w["industry_employment_10pp"] = (
    w["emp_industry_pct"] - employment_mean
) / 10

# Standardize manufacturing exposure using the variation
# remaining after the main controls.
sd_data = w.dropna(subset=[
    "x_prior_manu",
    "log_gdppc_pre_fdi"
]).copy()

sd_model = smf.ols(
    "x_prior_manu ~ log_gdppc_pre_fdi"
    " + C(country_code)"
    " + C(period_5yr)"
    " + C(welfare_type)",
    data=sd_data
).fit()

x_sd = float(
    np.sqrt(np.mean(sd_model.resid**2))
)

if x_sd <= 0:
    raise ValueError("No residual manufacturing-FDI variation")

w["manufacturing_by_industry"] = (
    w["x_prior_manu"] / x_sd
) * w["industry_employment_10pp"]

predictors = [
    "x_prior_prim",
    "x_prior_manu",
    "x_prior_serv",
    "industry_employment_10pp",
    "manufacturing_by_industry",
    "log_gdppc_pre_fdi"
]

formula_controls = (
    " + C(country_code)"
    " + C(period_5yr)"
    " + C(welfare_type)"
)

outputs = []

for outcome in [
    "bottom20_minus_top20",
    "bottom20_minus_uppermiddle20"
]:

    eligible = w.dropna(
        subset=predictors + [outcome]
    ).copy()

    specifications = {
        "baseline": eligible,
        "income_only": eligible[
            eligible["welfare_type"].eq("income")
        ],
        "observed_FDI_only": eligible[
            eligible["prior_interpolated_years"].eq(0)
        ],
        "nonoverlap": nonoverlap(eligible),
        "country_balanced": eligible
    }

    for spec, data in specifications.items():

        if (
            len(data) < 30
            or data["country_code"].nunique() < 15
        ):
            continue

        formula = (
            outcome + " ~ "
            + " + ".join(predictors)
            + formula_controls
        )

        if spec == "country_balanced":

            weights = 1 / data.groupby(
                "country_code"
            )["country_code"].transform("size")

            model = smf.wls(
                formula,
                data=data,
                weights=weights
            )

        else:

            model = smf.ols(
                formula,
                data=data
            )

        fit = model.fit(
            cov_type="cluster",
            cov_kwds={
                "groups": data["country_code"]
            },
            use_t=True
        )

        term = "manufacturing_by_industry"

        ci = fit.conf_int().loc[term]

        outputs.append({
            "outcome": outcome,
            "specification": spec,
            "intervals": len(data),
            "countries": data["country_code"].nunique(),
            "interaction_beta": fit.params[term],
            "cluster_se": fit.bse[term],
            "ci95_lower": ci.iloc[0],
            "ci95_upper": ci.iloc[1],
            "p_value": fit.pvalues[term]
        })

validation = pd.DataFrame(outputs)

save(
    w,
    "42_STAGE1_CONDITIONAL_DISTRIBUTION_PANEL.csv"
)

save(
    validation,
    "43_STAGE1_CONDITIONAL_ROBUSTNESS.csv"
)

print(
    "\nManufacturing exposure residual SD:",
    round(x_sd, 4)
)

print("\n=== CONDITIONAL ROBUSTNESS RESULTS ===")

print(
    validation.round(4).to_string(index=False)
)

print("\nSTAGE W COMPLETE")


# ============================================================
# STAGE X — FINAL INFLUENCE AND SPECIFICITY CHECKS
# ============================================================

print("\n=== X. FINAL VALIDATION ===")

outcome = "bottom20_minus_uppermiddle20"
term = "manufacturing_by_industry"

d = w.dropna(
    subset=[outcome] + predictors
).copy()

base_formula = (
    outcome + " ~ "
    + " + ".join(predictors)
    + formula_controls
)

def run_check(data, formula, label):

    fit = smf.ols(
        formula, data=data
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": data["country_code"]},
        use_t=True
    )

    return {
        "check": label,
        "n": len(data),
        "countries": data["country_code"].nunique(),
        "beta": fit.params[term],
        "se": fit.bse[term],
        "p": fit.pvalues[term]
    }

checks = [
    run_check(d, base_formula, "baseline")
]

# Test whether the manufacturing interaction is merely
# capturing the association of other FDI sectors with
# an industrialized workforce.

specificity_formula = (
    base_formula
    + " + x_prior_prim:industry_employment_10pp"
    + " + x_prior_serv:industry_employment_10pp"
)

checks.append(
    run_check(
        d, specificity_formula,
        "all_sector_interactions"
    )
)

# Allow each country a separate linear time trend.
d["time_centered"] = (
    d["start_year"] - d["start_year"].mean()
)

trend_formula = (
    base_formula
    + " + C(country_code):time_centered"
)

checks.append(
    run_check(
        d, trend_formula,
        "country_specific_trends"
    )
)

# Leave-one-country-out influence check.
influence = []

for country in sorted(d["country_code"].unique()):

    reduced = d[
        d["country_code"] != country
    ]

    fit = smf.ols(
        base_formula, data=reduced
    ).fit()

    influence.append({
        "country_omitted": country,
        "beta": fit.params[term]
    })

checks_df = pd.DataFrame(checks)
influence_df = pd.DataFrame(influence)

save(
    checks_df,
    "44_STAGE1_FINAL_SPECIFICATION_CHECKS.csv"
)

save(
    influence_df,
    "45_STAGE1_COUNTRY_INFLUENCE.csv"
)

print("\n=== FINAL SPECIFICATION CHECKS ===")
print(checks_df.round(4).to_string(index=False))

print("\n=== LEAVE-ONE-COUNTRY-OUT ===")
print("Lowest coefficient:",
      round(influence_df["beta"].min(), 4))
print("Highest coefficient:",
      round(influence_df["beta"].max(), 4))
print("Number of sign reversals:",
      int((influence_df["beta"] > 0).sum()))

print("\nSTAGE X COMPLETE")
