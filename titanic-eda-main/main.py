"""Run the complete Titanic EDA pipeline.

This script:
- Loads the Titanic dataset (Seaborn, with local CSV fallback)
- Performs cleaning and feature engineering
- Computes statistical summaries
- Generates required charts
- Saves analysis tables and a PDF report
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.analysis import (
    AGE_BINS,
    AGE_LABELS,
    add_features,
    descriptive_statistics,
    frequency_table,
    overall_survival_summary,
    survival_rate_table,
    compute_key_metrics,
    three_question_answers,
)
from src.data_cleaning import clean_titanic_data, missing_value_summary
from src.data_loading import describe_columns, get_dataset_overview, identify_variable_types, load_titanic_dataset
from src.visualization import generate_all_charts


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
CHARTS_DIR = OUTPUTS / "charts"
REPORTS_DIR = OUTPUTS / "reports"


def ensure_dirs() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def df_to_table_data(df: pd.DataFrame, max_rows: int = 20) -> list[list[str]]:
    display_df = df.head(max_rows).copy()
    # Convert categorical/object columns to string to avoid fillna category errors (e.g., age_group/fare_group)
    for col in display_df.columns:
        if str(display_df[col].dtype) == "category":
            display_df[col] = display_df[col].astype(str)
    display_df = display_df.fillna("")
    display_df = display_df.replace({"nan": "", "<NA>": "NaN"})
    cols = [str(c) for c in display_df.columns]
    rows = [[str(v) for v in row] for row in display_df.values.tolist()]
    return [cols] + rows


def make_rl_table(df: pd.DataFrame, max_rows: int = 20, col_widths=None):
    data = df_to_table_data(df, max_rows=max_rows)
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2F4F6F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#EDF3F8")]),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def build_pdf_report(
    report_path: Path,
    overview: dict,
    missing_before: pd.DataFrame,
    cleaning_report: dict,
    metrics: dict,
    overall: pd.DataFrame,
) -> None:
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["Normal"], fontSize=9, leading=12))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], fontSize=12, leading=14, spaceBefore=8, spaceAfter=4))
    story = []

    story.append(Paragraph("Titanic Exploratory Data Analysis - Final Report", styles["Title"]))
    story.append(Paragraph("Project 01 | Python for Data Analytics | InternCircle", styles["Normal"]))
    story.append(Spacer(1, 0.15 * inch))

    story.append(Paragraph("1. Questions Written Before Looking at the Data", styles["Section"]))
    for idx, question in enumerate(
        [
            "Did women survive more frequently than men?",
            "Did ticket class matter for survival?",
            "Was age related to survival?",
        ],
        1,
    ):
        story.append(Paragraph(f"{idx}. {question}", styles["Small"]))

    story.append(Paragraph("2. Project Objective", styles["Section"]))
    story.append(
        Paragraph(
            "This project investigates the Titanic passenger dataset to identify patterns and relationships associated with survival. "
            "The analysis uses real calculations from the dataset (no fabricated statistics).",
            styles["Small"],
        )
    )

    story.append(Paragraph("3. Dataset Overview", styles["Section"]))
    story.append(
        Paragraph(
            f"Rows: <b>{overview['rows']}</b> | Columns: <b>{overview['columns']}</b> | "
            f"Duplicate rows (raw): <b>{overview['duplicate_rows']}</b>",
            styles["Small"],
        )
    )
    story.append(Paragraph(f"Columns: {', '.join(overview['column_names'])}", styles["Small"]))

    story.append(Paragraph("4. Data Quality (Missing Values Before Cleaning)", styles["Section"]))
    if missing_before.empty:
        story.append(Paragraph("No missing values detected.", styles["Small"]))
    else:
        story.append(make_rl_table(missing_before.reset_index().rename(columns={"index": "column"}), max_rows=12))

    story.append(Paragraph("5. Cleaning Decisions & Results", styles["Section"]))
    cleaning_lines = [
        f"Age missing before/after: {cleaning_report['age_missing_before']} -> {cleaning_report['age_missing_after']} ({cleaning_report['age_fill_strategy']})",
        f"Embarked missing before/after: {cleaning_report['embarked_missing_before']} -> {cleaning_report['embarked_missing_after']} (Mode: {cleaning_report['embarked_mode_used']})",
        f"Deck dropped: {cleaning_report['dropped_deck']} (missing {cleaning_report['deck_missing_before']} rows, {cleaning_report['deck_missing_percent_before']}%)",
        f"Duplicate rows: {cleaning_report['raw_duplicate_rows']} in raw data, {cleaning_report['duplicate_rows']} after imputation/cleaning "
        "(kept; no unique passenger ID to confirm erroneous duplication)",
        f"Rows after cleaning: {cleaning_report['rows_after_cleaning']}, Columns after cleaning: {cleaning_report['columns_after_cleaning']}",
    ]
    for line in cleaning_lines:
        story.append(Paragraph(f"- {line}", styles["Small"]))

    story.append(Paragraph("6. Key Statistical Results (Actual)", styles["Section"]))
    story.append(Paragraph(f"Overall survival rate: <b>{metrics['overall_survival_rate_pct']:.2f}%</b>", styles["Small"]))
    story.append(make_rl_table(overall, max_rows=5))
    story.append(Spacer(1, 0.05 * inch))

    story.append(Paragraph("Survival by Gender", styles["Small"]))
    story.append(make_rl_table(metrics["gender_table"], max_rows=5))
    story.append(Spacer(1, 0.05 * inch))
    story.append(
        Paragraph(
            f"Female survival: <b>{metrics['female_survival_rate_pct']:.2f}%</b> | "
            f"Male survival: <b>{metrics['male_survival_rate_pct']:.2f}%</b>",
            styles["Small"],
        )
    )

    story.append(Paragraph("Survival by Passenger Class", styles["Small"]))
    story.append(make_rl_table(metrics["class_table"], max_rows=5))
    story.append(Spacer(1, 0.05 * inch))
    story.append(
        Paragraph(
            f"1st class: <b>{metrics['first_class_survival_rate_pct']:.2f}%</b>, "
            f"2nd: <b>{metrics['second_class_survival_rate_pct']:.2f}%</b>, "
            f"3rd: <b>{metrics['third_class_survival_rate_pct']:.2f}%</b>",
            styles["Small"],
        )
    )

    story.append(Paragraph("Survival by Age Band (sorted by survival rate)", styles["Small"]))
    story.append(
        Paragraph(
            f"Bands from pd.cut: {AGE_BINS} with labels {', '.join(AGE_LABELS)}.",
            styles["Small"],
        )
    )
    story.append(make_rl_table(metrics["age_table"], max_rows=10))
    story.append(Spacer(1, 0.05 * inch))
    story.append(
        Paragraph(
            f"Highest age-band survival: <b>{metrics.get('best_age_group', 'N/A')}</b> "
            f"({metrics.get('best_age_group_rate_pct', float('nan')):.2f}%). "
            f"Lowest: <b>{metrics.get('worst_age_group', 'N/A')}</b> "
            f"({metrics.get('worst_age_group_rate_pct', float('nan')):.2f}%).",
            styles["Small"],
        )
    )

    story.append(Paragraph("Family / Fare Insights", styles["Small"]))
    story.append(
        Paragraph(
            f"Traveling alone: <b>{metrics['alone_survival_rate_pct']:.2f}%</b> | "
            f"With family: <b>{metrics['with_family_survival_rate_pct']:.2f}%</b>. "
            f"Lowest fare group ({metrics.get('lowest_fare_group_label','N/A')}): "
            f"<b>{metrics.get('lowest_fare_group_rate_pct', float('nan')):.2f}%</b>; "
            f"Highest fare group ({metrics.get('highest_fare_group_label','N/A')}): "
            f"<b>{metrics.get('highest_fare_group_rate_pct', float('nan')):.2f}%</b>.",
            styles["Small"],
        )
    )

    story.append(Paragraph("7. Research Question Answers (One Sentence Each)", styles["Section"]))
    for idx, answer in enumerate(three_question_answers(metrics), 1):
        story.append(Paragraph(f"{idx}. {answer}", styles["Small"]))

    story.append(Paragraph("8. Limitations", styles["Section"]))
    limitations = [
        "The dataset is historical and incomplete (e.g., missing age/deck values) and may contain recording biases.",
        "Survival patterns show associations, not causal effects.",
        "Some categories (e.g., large families, certain age groups) have small sample sizes.",
    ]
    for lim in limitations:
        story.append(Paragraph(f"- {lim}", styles["Small"]))

    story.append(Paragraph("9. Conclusion", styles["Section"]))
    story.append(
        Paragraph(
            "The analysis shows strong survival disparities by gender and passenger class, with additional variation by age, family size, and fare. "
            "Data cleaning improved usability while preserving records and documenting assumptions. The project demonstrates practical pandas, NumPy, "
            "statistics, and visualization skills on a real dataset.",
            styles["Small"],
        )
    )

    doc = SimpleDocTemplate(str(report_path), pagesize=A4, leftMargin=0.5 * inch, rightMargin=0.5 * inch, topMargin=0.5 * inch, bottomMargin=0.5 * inch)
    doc.build(story)


def main() -> None:
    ensure_dirs()
    df_raw = load_titanic_dataset()
    overview = get_dataset_overview(df_raw)
    var_types = identify_variable_types(df_raw)

    # Save raw snapshot for reference (optional but useful)
    raw_snapshot = REPORTS_DIR / "raw_dataset_snapshot.csv"
    df_raw.head(20).to_csv(raw_snapshot, index=False)

    missing_before = missing_value_summary(df_raw)
    cleaned_df, cleaning_report = clean_titanic_data(df_raw)
    analysis_df = add_features(cleaned_df)

    # Tables
    overall = overall_survival_summary(analysis_df)
    desc = descriptive_statistics(analysis_df)
    gender_table = survival_rate_table(analysis_df, "sex")
    class_table = survival_rate_table(analysis_df, "pclass")
    age_table = survival_rate_table(analysis_df, "age_band", sort_by=None)
    family_table = survival_rate_table(analysis_df, "family_size")
    alone_table = survival_rate_table(analysis_df, "is_alone")
    fare_table = survival_rate_table(analysis_df, "fare_group")
    embarked_table = frequency_table(analysis_df, "embarked")

    metrics = compute_key_metrics(analysis_df)

    # Save tables
    missing_before.reset_index().rename(columns={"index": "column"}).to_csv(REPORTS_DIR / "missing_values_before_cleaning.csv", index=False)
    overall.to_csv(REPORTS_DIR / "overall_survival_summary.csv", index=False)
    desc.to_csv(REPORTS_DIR / "descriptive_statistics.csv")
    gender_table.to_csv(REPORTS_DIR / "survival_by_gender.csv", index=False)
    class_table.to_csv(REPORTS_DIR / "survival_by_class.csv", index=False)
    age_table.to_csv(REPORTS_DIR / "survival_by_age_band.csv", index=False)
    metrics["age_table"].to_csv(REPORTS_DIR / "survival_by_age_band_sorted.csv", index=False)
    family_table.to_csv(REPORTS_DIR / "survival_by_family_size.csv", index=False)
    alone_table.to_csv(REPORTS_DIR / "survival_by_alone_status.csv", index=False)
    fare_table.to_csv(REPORTS_DIR / "survival_by_fare_group.csv", index=False)
    embarked_table.to_csv(REPORTS_DIR / "embarked_frequency.csv", index=False)
    describe_columns(analysis_df).to_csv(REPORTS_DIR / "column_summary.csv", index=False)

    # Charts
    chart_paths = generate_all_charts(analysis_df, str(CHARTS_DIR))

    # PDF report
    report_path = REPORTS_DIR / "Titanic_EDA_Final_Report.pdf"
    build_pdf_report(report_path, overview, missing_before, cleaning_report, metrics, overall)

    # Markdown summary (actual values)
    answers = three_question_answers(metrics)
    summary_path = REPORTS_DIR / "analysis_summary.md"
    summary_lines = [
        "# Titanic EDA - Analysis Summary (Actual Results)",
        "",
        f"- Dataset shape (raw): {overview['rows']} rows x {overview['columns']} columns",
        f"- Overall survival rate: {metrics['overall_survival_rate_pct']:.2f}%",
        f"- Female survival rate: {metrics['female_survival_rate_pct']:.2f}%",
        f"- Male survival rate: {metrics['male_survival_rate_pct']:.2f}%",
        f"- 1st class survival rate: {metrics['first_class_survival_rate_pct']:.2f}%",
        f"- 2nd class survival rate: {metrics['second_class_survival_rate_pct']:.2f}%",
        f"- 3rd class survival rate: {metrics['third_class_survival_rate_pct']:.2f}%",
        f"- Best age-band survival: {metrics.get('best_age_group')} ({metrics.get('best_age_group_rate_pct'):.2f}%)",
        f"- Worst age-band survival: {metrics.get('worst_age_group')} ({metrics.get('worst_age_group_rate_pct'):.2f}%)",
        *[f"- {band} survival rate: {rate:.2f}%" for band, rate in metrics["age_band_rates_pct"].items()],
        f"- Alone survival rate: {metrics['alone_survival_rate_pct']:.2f}%",
        f"- With-family survival rate: {metrics['with_family_survival_rate_pct']:.2f}%",
        f"- Lowest fare group ({metrics.get('lowest_fare_group_label')}) survival: {metrics.get('lowest_fare_group_rate_pct'):.2f}%",
        f"- Highest fare group ({metrics.get('highest_fare_group_label')}) survival: {metrics.get('highest_fare_group_rate_pct'):.2f}%",
        "",
        "## Three Research Question Answers",
        *[f"{i}. {a}" for i, a in enumerate(answers, 1)],
        "",
        "## Generated charts",
        *[f"- {Path(p).name}" for p in chart_paths],
    ]
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    # Submission summary for InternCircle (three one-sentence findings)
    submission_path = REPORTS_DIR / "submission_summary.md"
    submission_lines = [
        "# InternCircle Project 01 - Submission Summary",
        "",
        "**Project:** Exploratory Data Analysis (EDA) on Titanic  ",
        "**Link to project:** https://github.com/vishakan07/titanic-eda  ",
        "**Exported report (HTML):** https://vishakan07.github.io/titanic-eda/Titanic_Exploratory_Data_Analysis.html",
        "",
        "## Three Findings (One Clear Sentence Each)",
        *[f"{i}. {a}" for i, a in enumerate(answers, 1)],
        "",
        "> These are associations observed in the Titanic dataset, not causal effects. No rows were dropped blindly; "
        "missing age was filled with the median age of the same class and sex, `deck` was dropped because "
        f"{cleaning_report['deck_missing_before']} of {overview['rows']} values were missing, and "
        f"missing `embarked` was filled with the most common port ({cleaning_report['embarked_mode_used']}).",
    ]
    submission_path.write_text("\n".join(submission_lines) + "\n", encoding="utf-8")

    # Console output (validation-friendly)
    print("=== TITANIC EDA PIPELINE COMPLETE ===")
    print(f"Raw shape: {overview['rows']} x {overview['columns']}")
    print(f"Numerical columns: {var_types['numerical']}")
    print(f"Categorical columns: {var_types['categorical']}")
    print(f"Missing before (cols with missing): {len(missing_before)}")
    print(f"Cleaning report: {cleaning_report}")
    print(f"Overall survival rate: {metrics['overall_survival_rate_pct']:.2f}%")
    print(f"Female vs Male survival: {metrics['female_survival_rate_pct']:.2f}% vs {metrics['male_survival_rate_pct']:.2f}%")
    print(
        "Class survival (1/2/3): "
        f"{metrics['first_class_survival_rate_pct']:.2f}% / "
        f"{metrics['second_class_survival_rate_pct']:.2f}% / "
        f"{metrics['third_class_survival_rate_pct']:.2f}%"
    )
    print(f"Charts generated: {len(chart_paths)}")
    for p in chart_paths:
        print(f" - {p}")
    print(f"PDF report: {report_path}")
    print(f"Summary markdown: {summary_path}")
    print(f"Submission summary: {submission_path}")
    for i, a in enumerate(answers, 1):
        print(f"Answer Q{i}: {a}")


if __name__ == "__main__":
    main()
