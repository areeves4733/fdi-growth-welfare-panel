"""Create EDITABLE appendix tables for Google Docs from Script 45 outputs.

Run AFTER scripts/45_build_thesis_appendix.py:
    pip install python-docx pandas
    python scripts/46_export_appendix_tables_docx.py

Outputs in outputs/thesis_appendix:
    THESIS_APPENDIX_TABLES.docx  (all tables)
    Table_A1_editable.docx, ..., Table_A5_editable.docx (one section each)

No regression is rerun. No data values are invented or changed, only display formatting.
Override thesis directory with THESIS_ROOT environment variable if necessary.
"""
from pathlib import Path
import os
import math
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(os.environ.get("THESIS_ROOT", r"G:\My Drive\Columbia Thesis"))
OUT = ROOT / "outputs" / "thesis_appendix"
OUT.mkdir(parents=True, exist_ok=True)

TABLES = [
    ("Table A1. Construction of the international estimation sample",
     "Table_A1_sample_flow.csv",
     "Counts are taken from the completed data-construction and estimation outputs. Survey intervals are not necessarily independent."),
    ("Table A2. Variable definitions, sources, and timing",
     "Table_A2_codebook.csv",
     "FDI: foreign direct investment; PIP: Poverty and Inequality Platform; WDI: World Development Indicators; AMNE: Activities of Multinational Enterprises; IHS/asinh: inverse hyperbolic sine."),
    ("Table A3. Ownership-disaggregated data coverage and source discrepancies",
     "Table_A3_AMNE_coverage_and_conflicts.csv",
     "The two AMNE source files are not automatically combined; conflicting overlapping cells require definition and vintage checks. Missing ownership pairs do not imply zero production."),
    ("Table A4(a). Sectoral FDI and annualized household welfare growth",
     "Table_A4a_main_FDI_regressions.csv",
     "Coefficient (country-clustered standard error) in annual percentage points per residual standard deviation of IHS-transformed FDI exposure; country and five-year period fixed effects and welfare-type controls. Not causal estimates."),
    ("Table A4(b). Decile-relative estimates and multiple-testing adjustment",
     "Table_A4b_primary_deciles_FDR.csv",
     "Dependent variable: annualized welfare growth of the indicated decile minus decile five. Each sectoral coefficient is scaled by its residual standard deviation. BH-FDR correction across the 27 primary tests."),
    ("Table A5(a). Exploratory manufacturing FDI × industrial employment interaction",
     "Table_A5a_interaction_robustness.csv",
     "Outcome: growth among the bottom 20% minus growth among percentiles 71–90. Interaction units: one residual standard deviation of manufacturing FDI exposure × 10 percentage points of industrial employment. Post-selection analysis; not causal."),
    ("Table A5(b). Additional interaction specification checks",
     "Table_A5b_interaction_additional_checks.csv",
     "Same outcome and interaction as Table A5(a). Country-clustered standard errors. These are exploratory specifications."),
]
# Optional individual-country influence table; off by default because it is long.
INCLUDE_LEAVE_ONE_OUT = False
if INCLUDE_LEAVE_ONE_OUT:
    TABLES.append(("Table A5(c). Leave-one-country-out coefficient audit",
                   "Table_A5c_leave_one_country_out.csv",
                   "Each row removes one country from the exploratory baseline regression. Coefficients are not causal."))

# Short, interpretable headings. Underlying CSV remains unchanged.
LABELS = {
    "country_code": "Code", "country_name": "Country",
    "first_year": "First year", "last_year": "Last year",
    "country_years": "Years", "complete_gva_years": "Complete GVA years",
    "complete_go_years": "Complete output years",
    "gva_both": "GVA cells in both files", "gva_conflicts": "GVA discrepancies",
    "GVA_disagreement_percent": "Disagree (%)",
    "outcome": "Outcome", "sector": "Sector",
    "n_intervals": "Intervals", "n_countries": "Countries",
    "effect_pp_per_within_sd": "Coefficient (pp)",
    "se_pp_per_within_sd": "Clustered SE",
    "p_value": "p-value", "fdr_q": "FDR q-value",
    "specification": "Specification", "intervals": "Intervals",
    "interaction_beta": "Interaction β", "cluster_se": "Clustered SE",
    "ci95_lower": "95% CI lower", "ci95_upper": "95% CI upper",
    "check": "Check", "n": "Intervals", "beta": "Interaction β",
    "se": "Clustered SE", "p": "p-value",
    "country_omitted": "Omitted country",
}
SECTORS = {
    "x_prior_prim": "Primary", "x_prior_manu": "Manufacturing", "x_prior_serv": "Services"
}
SPECIFICATIONS = {
    "baseline": "Baseline", "income_only": "Income surveys only",
    "observed_FDI_only": "Without interpolated FDI", "nonoverlap": "Non-overlapping intervals",
    "country_balanced": "Equal country weighting",
    "all_sector_interactions": "All sector interactions",
    "country_specific_trends": "Country-specific trends",
}
COUNT_COLUMNS = {"Observations", "Countries", "Intervals", "Years", "First year", "Last year", "Complete GVA years", "Complete output years", "GVA cells in both files", "GVA discrepancies"}
PVAL_COLUMNS = {"p-value", "FDR q-value"}


def clean_value(value, heading):
    if pd.isna(value):
        return "—"
    if isinstance(value, str):
        if heading == "Sector" and value in SECTORS:
            return SECTORS[value]
        if heading in {"Specification", "Check"} and value in SPECIFICATIONS:
            return SPECIFICATIONS[value]
        if heading == "Outcome" and value.startswith("gap_d") and value.endswith("_d5"):
            try:
                number = int(value.split("_")[1][1:])
                return f"Decile {number} − decile 5"
            except (IndexError, ValueError):
                pass
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return "—"
        if heading in {"First year", "Last year"}:
            return f"{int(round(value))}"
        if heading in COUNT_COLUMNS:
            return f"{int(round(value)):,}"
        if heading in PVAL_COLUMNS:
            return f"{value:.4f}"
        if heading == "Disagree (%)":
            return f"{value:.1f}"
        return f"{value:.3f}"
    return str(value)


def load_table(filename):
    path = OUT / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. First run Script 45 to create the CSV appendix tables.")
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    if df.empty:
        raise ValueError(f"No rows in {path}")
    return df.rename(columns=LABELS)


def set_cell_shading(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def keep_row_together(row):
    trPr = row._tr.get_or_add_trPr()
    e = OxmlElement("w:cantSplit")
    trPr.append(e)


def repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    e = OxmlElement("w:tblHeader")
    e.set(qn("w:val"), "true")
    trPr.append(e)


def set_cell_margins(cell, top=75, start=80, bottom=75, end=80):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcMar = tcPr.first_child_found_in("w:tcMar")
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar")
        tcPr.append(tcMar)
    for m, v in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        el = tcMar.find(qn("w:"+m))
        if el is None:
            el = OxmlElement("w:"+m)
            tcMar.append(el)
        el.set(qn("w:w"), str(v))
        el.set(qn("w:type"), "dxa")


def new_doc():
    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = Inches(11), Inches(8.5)
    section.left_margin = Inches(0.55)
    section.right_margin = Inches(0.55)
    section.top_margin = Inches(0.55)
    section.bottom_margin = Inches(0.55)
    styles = doc.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(9)
    styles["Normal"].paragraph_format.space_after = Pt(0)
    styles["Title"].font.name = "Arial"
    styles["Title"].font.size = Pt(15)
    styles["Title"].font.bold = True
    styles["Title"].font.color.rgb = RGBColor(30, 48, 65)
    return doc


def append_formatted_table(doc, title, filename, note):
    df = load_table(filename)
    if "A4(b)" in title:
        df = df.assign(_decile_number=df["Outcome"].str.extract(r"gap_d(\d+)_d5").astype(int)).sort_values(["_decile_number", "Sector"], kind="stable").drop(columns="_decile_number")
    heading = doc.add_paragraph(style="Title")
    heading.add_run(title)
    heading.paragraph_format.space_after = Pt(9)

    table = doc.add_table(rows=1, cols=len(df.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    total_width = 9.85
    # Longer text columns receive more space; each heading gets a minimum share.
    weights = []
    for c in df.columns:
        max_data = max((len(str(s)) for s in df[c].head(35)), default=5)
        score = max(len(str(c)), min(max_data, 44))
        if str(c) in ("Definition", "Selection stage", "Source", "Timing", "Outcome", "Variable"):
            score *= 1.25
        weights.append(max(9, score))
    min_width = 0.55 if len(weights) > 7 else 0.72
    remaining = total_width - len(weights)*min_width
    ws = [min_width + remaining*(w/sum(weights)) for w in weights]
    for i, col in enumerate(df.columns):
        table.columns[i].width = Inches(ws[i])
        c = table.rows[0].cells[i]
        c.width = Inches(ws[i])
        c.text = str(col)
        c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_shading(c, "243B55")
        set_cell_margins(c, 90, 90, 90, 90)
        for p in c.paragraphs:
            p.paragraph_format.space_after = Pt(0)
            for r in p.runs:
                r.font.name = "Arial"
                r.font.size = Pt(7.1 if len(df.columns) >= 8 else 8)
                r.font.bold = True
                r.font.color.rgb = RGBColor(255, 255, 255)
    repeat_header(table.rows[0])
    keep_row_together(table.rows[0])

    for ridx, row in enumerate(df.itertuples(index=False, name=None)):
        tr = table.add_row()
        keep_row_together(tr)
        for cidx, (heading, value) in enumerate(zip(df.columns, row)):
            c = tr.cells[cidx]
            c.width = Inches(ws[cidx])
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            c.text = clean_value(value, heading)
            set_cell_margins(c)
            if ridx % 2 == 1:
                set_cell_shading(c, "F1F4F7")
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if isinstance(value, (float, int)) else WD_ALIGN_PARAGRAPH.LEFT
                for r in p.runs:
                    r.font.name = "Arial"
                    r.font.size = Pt(7 if len(df.columns) >= 8 else (7.7 if len(df.columns) >= 6 else 8.4))
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(6)
    paragraph.paragraph_format.space_after = Pt(1)
    run = paragraph.add_run("Notes. " + note)
    run.italic = True
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(75, 88, 102)
    return df.shape


def main():
    master = new_doc()
    for i, (title, filename, note) in enumerate(TABLES):
        if i:
            master.add_page_break()
        shape = append_formatted_table(master, title, filename, note)
        print(f"Created table: {title}: {shape[0]} rows, {shape[1]} columns")
        # Each section is also saved separately, for direct copy/paste into Google Docs.
        solo = new_doc()
        append_formatted_table(solo, title, filename, note)
        solo_path = OUT / (filename.replace(".csv", "_editable.docx"))
        solo.save(solo_path)
    master_path = OUT / "THESIS_APPENDIX_TABLES.docx"
    master.save(master_path)
    print("\nCompleted:", master_path)
    print("Upload the DOCX to Google Drive → Open with Google Docs; then copy/edit the tables.")


if __name__ == "__main__":
    main()
