"""Analysis utilities for the Titanic EDA project."""

from __future__ import annotations

import pandas as pd

# Exact age bands specified in the InternCircle Project 01 learner guide.
AGE_BINS = [0, 12, 18, 40, 60, 100]
AGE_LABELS = ["Child", "Teen", "Adult", "Middle-aged", "Senior"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features for analysis while preserving original columns."""
    out = df.copy()

    # Age band using the exact cut points and labels from the PDF guide.
    out["age_band"] = pd.cut(
        out["age"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        include_lowest=True,
    )

    # Family size and alone flag
    out["family_size"] = out["sibsp"].fillna(0) + out["parch"].fillna(0) + 1
    out["is_alone"] = (out["family_size"] == 1).map({True: "Alone", False: "With Family"})

    # Fare categories (quartile-based for balanced groups)
    # Use qcut with duplicates dropped to be robust.
    fare_non_null = out["fare"].dropna()
    if not fare_non_null.empty:
        out["fare_group"] = pd.qcut(out["fare"], q=4, duplicates="drop")
    else:
        out["fare_group"] = pd.Series([pd.NA] * len(out), index=out.index)

    return out


def survival_rate_table(
    df: pd.DataFrame,
    group_col: str,
    sort_by: str = "survival_rate_pct",
    ascending: bool = False,
) -> pd.DataFrame:
    """Compute survival summary by a grouping column, sorted unless disabled.

    The PDF guide asks to sort grouped results; by default tables are sorted by
    survival rate (highest first). Pass ``sort_by=None`` to keep natural order.
    """
    table = (
        df.groupby(group_col, observed=False)
        .agg(
            passengers=("survived", "size"),
            survivors=("survived", "sum"),
            survival_rate=("survived", "mean"),
        )
        .reset_index()
    )
    table["survival_rate_pct"] = (table["survival_rate"] * 100).round(2)
    table["survival_rate"] = table["survival_rate"].round(4)
    if sort_by:
        table = table.sort_values(sort_by, ascending=ascending).reset_index(drop=True)
    return table


def overall_survival_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Overall survival counts and rates."""
    counts = df["survived"].value_counts().sort_index()
    total = int(len(df))
    rows = []
    for survived_value, count in counts.items():
        label = "Survived" if int(survived_value) == 1 else "Did Not Survive"
        rows.append(
            {
                "outcome": label,
                "count": int(count),
                "percent": round((count / total) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics for numerical columns."""
    num = df.select_dtypes(include=["number"])
    return num.describe().T.round(3)


def frequency_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Frequency distribution for a categorical column."""
    counts = df[column].value_counts(dropna=False)
    pct = (df[column].value_counts(dropna=False, normalize=True) * 100).round(2)
    return pd.DataFrame({"count": counts, "percent": pct}).reset_index().rename(columns={"index": column, column: "value"})


def pivot_survival(df: pd.DataFrame, index: str, columns: str) -> pd.DataFrame:
    """Pivot table of survival rate (mean) by two dimensions."""
    piv = pd.pivot_table(df, values="survived", index=index, columns=columns, aggfunc="mean", observed=False)
    return (piv * 100).round(2)


def compute_key_metrics(df: pd.DataFrame) -> dict:
    """Compute key metrics used in report and notebook."""
    metrics = {}
    metrics["overall_survival_rate_pct"] = round(df["survived"].mean() * 100, 2)

    gender = survival_rate_table(df, "sex", sort_by=None)
    class_tbl = survival_rate_table(df, "pclass", sort_by=None)
    age_tbl = survival_rate_table(df, "age_band", sort_by=None)
    age_sorted = age_tbl.sort_values("survival_rate_pct", ascending=False).reset_index(drop=True)
    alone_tbl = survival_rate_table(df, "is_alone", sort_by=None)
    fam_tbl = survival_rate_table(df, "family_size", sort_by=None)
    fare_tbl = survival_rate_table(df, "fare_group", sort_by=None)

    metrics["gender_table"] = gender
    metrics["class_table"] = class_tbl
    metrics["age_table"] = age_sorted
    metrics["age_table_in_band_order"] = age_tbl
    metrics["alone_table"] = alone_tbl
    metrics["family_table"] = fam_tbl
    metrics["fare_table"] = fare_tbl

    # Specific question metrics
    male_rate = float(gender.loc[gender["sex"] == "male", "survival_rate_pct"].iloc[0])
    female_rate = float(gender.loc[gender["sex"] == "female", "survival_rate_pct"].iloc[0])
    metrics["male_survival_rate_pct"] = male_rate
    metrics["female_survival_rate_pct"] = female_rate

    class_rates = {int(r.pclass): float(r.survival_rate_pct) for r in class_tbl.itertuples()}
    metrics["class_survival_rates_pct"] = class_rates
    metrics["first_class_survival_rate_pct"] = class_rates.get(1)
    metrics["second_class_survival_rate_pct"] = class_rates.get(2)
    metrics["third_class_survival_rate_pct"] = class_rates.get(3)

    band_rates = {str(r.age_band): float(r.survival_rate_pct) for r in age_tbl.itertuples()}
    metrics["age_band_rates_pct"] = band_rates
    metrics["child_survival_rate_pct"] = band_rates.get("Child")
    metrics["teen_survival_rate_pct"] = band_rates.get("Teen")
    metrics["adult_survival_rate_pct"] = band_rates.get("Adult")
    metrics["middle_aged_survival_rate_pct"] = band_rates.get("Middle-aged")
    metrics["senior_survival_rate_pct"] = band_rates.get("Senior")

    # Age association: compare highest and lowest age-band rates
    age_valid = age_sorted.dropna(subset=["age_band"])
    if not age_valid.empty:
        best_age = age_valid.iloc[0]
        worst_age = age_valid.iloc[-1]
        metrics["best_age_group"] = str(best_age["age_band"])
        metrics["best_age_group_rate_pct"] = float(best_age["survival_rate_pct"])
        metrics["worst_age_group"] = str(worst_age["age_band"])
        metrics["worst_age_group_rate_pct"] = float(worst_age["survival_rate_pct"])

    # Family insights
    if not alone_tbl.empty:
        alone_rate = float(alone_tbl.loc[alone_tbl["is_alone"] == "Alone", "survival_rate_pct"].iloc[0])
        withfam_rate = float(alone_tbl.loc[alone_tbl["is_alone"] == "With Family", "survival_rate_pct"].iloc[0])
        metrics["alone_survival_rate_pct"] = alone_rate
        metrics["with_family_survival_rate_pct"] = withfam_rate

    # Fare insight: compare highest vs lowest fare quartile
    fare_valid = fare_tbl.dropna().copy()
    if not fare_valid.empty:
        metrics["lowest_fare_group_rate_pct"] = float(fare_valid.iloc[0]["survival_rate_pct"])
        metrics["highest_fare_group_rate_pct"] = float(fare_valid.iloc[-1]["survival_rate_pct"])
        metrics["lowest_fare_group_label"] = str(fare_valid.iloc[0]["fare_group"])
        metrics["highest_fare_group_label"] = str(fare_valid.iloc[-1]["fare_group"])

    return metrics


def three_question_answers(metrics: dict) -> list[str]:
    """Return one clear sentence per research question with actual numbers."""
    return [
        (
            f"Women survived at about {metrics['female_survival_rate_pct']:.0f} percent "
            f"({metrics['female_survival_rate_pct']:.2f}%) compared with about "
            f"{metrics['male_survival_rate_pct']:.0f} percent ({metrics['male_survival_rate_pct']:.2f}%) for men."
        ),
        (
            f"First-class passengers survived at {metrics['first_class_survival_rate_pct']:.2f}% "
            f"compared with {metrics['second_class_survival_rate_pct']:.2f}% in 2nd class and "
            f"{metrics['third_class_survival_rate_pct']:.2f}% in 3rd class."
        ),
        (
            f"Age was associated with survival: {metrics['best_age_group']} passengers had the highest "
            f"survival rate ({metrics['best_age_group_rate_pct']:.2f}%) and {metrics['worst_age_group']} "
            f"the lowest ({metrics['worst_age_group_rate_pct']:.2f}%), an association rather than proof of cause."
        ),
    ]
