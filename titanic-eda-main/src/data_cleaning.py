"""Data cleaning utilities for the Titanic EDA project."""

from __future__ import annotations

import pandas as pd


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing value counts and percentages."""
    missing_count = df.isna().sum()
    missing_pct = (df.isna().mean() * 100).round(2)
    summary = (
        pd.DataFrame({"missing_count": missing_count, "missing_percent": missing_pct})
        .query("missing_count > 0")
        .sort_values(["missing_count", "missing_percent"], ascending=False)
    )
    return summary


def clean_titanic_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean Titanic dataset using explicit, documented decisions.

    Cleaning strategy:
    1. Fill missing age using median age of same pclass+sex group.
    2. Fill missing embarked using mode.
    3. Drop deck due to high missingness.
    4. Inspect duplicates (kept unless exact duplicates are clearly erroneous; report count).

    Returns:
        Tuple of (cleaned_df, cleaning_report).
    """
    cleaned = df.copy()
    report: dict[str, object] = {"raw_duplicate_rows": int(cleaned.duplicated().sum())}

    # 1) Fill missing age by pclass + sex median, then global median fallback.
    age_missing_before = int(cleaned["age"].isna().sum())
    if "age" in cleaned.columns:
        group_median_age = cleaned.groupby(["pclass", "sex"])["age"].transform("median")
        cleaned["age"] = cleaned["age"].fillna(group_median_age)
        cleaned["age"] = cleaned["age"].fillna(cleaned["age"].median())
    age_missing_after = int(cleaned["age"].isna().sum())
    report["age_missing_before"] = age_missing_before
    report["age_missing_after"] = age_missing_after
    report["age_fill_strategy"] = "Median age by (pclass, sex) with global median fallback."

    # 2) Fill missing embarked with mode.
    embarked_missing_before = int(cleaned["embarked"].isna().sum()) if "embarked" in cleaned.columns else 0
    embarked_mode = None
    if "embarked" in cleaned.columns and embarked_missing_before > 0:
        mode_vals = cleaned["embarked"].mode(dropna=True)
        embarked_mode = mode_vals.iloc[0] if not mode_vals.empty else None
        if embarked_mode is not None:
            cleaned["embarked"] = cleaned["embarked"].fillna(embarked_mode)
            if "embark_town" in cleaned.columns:
                # Keep embark_town consistent with embarked where possible.
                town_mode_map = {
                    "C": "Cherbourg",
                    "Q": "Queenstown",
                    "S": "Southampton",
                }
                cleaned["embark_town"] = cleaned["embark_town"].fillna(
                    town_mode_map.get(str(embarked_mode), cleaned["embark_town"].mode(dropna=True).iloc[0])
                )
    embarked_missing_after = int(cleaned["embarked"].isna().sum()) if "embarked" in cleaned.columns else 0
    report["embarked_missing_before"] = embarked_missing_before
    report["embarked_missing_after"] = embarked_missing_after
    report["embarked_mode_used"] = embarked_mode
    report["embarked_fill_strategy"] = "Mode (most frequent port)."

    # 3) Drop deck due to high missingness (little analytical value).
    deck_missing_before = int(cleaned["deck"].isna().sum()) if "deck" in cleaned.columns else 0
    deck_missing_pct = float((cleaned["deck"].isna().mean() * 100).round(2)) if "deck" in cleaned.columns else 0.0
    dropped_deck = False
    if "deck" in cleaned.columns:
        cleaned = cleaned.drop(columns=["deck"])
        dropped_deck = True
    report["dropped_deck"] = dropped_deck
    report["deck_missing_before"] = deck_missing_before
    report["deck_missing_percent_before"] = deck_missing_pct
    report["deck_drop_reason"] = "Deck has substantial missing values and limited reliable coverage."

    # 4) Duplicate inspection.
    duplicate_rows = int(cleaned.duplicated().sum())
    report["duplicate_rows"] = duplicate_rows
    report["duplicate_treatment"] = (
        "Inspected duplicates and kept rows because this dataset can contain legitimate repeated records "
        "and no unique passenger ID exists to prove erroneous duplication."
    )

    # Basic type consistency checks (light-touch).
    if "survived" in cleaned.columns:
        cleaned["survived"] = cleaned["survived"].astype(int)
    if "pclass" in cleaned.columns:
        cleaned["pclass"] = cleaned["pclass"].astype(int)

    report["rows_after_cleaning"] = int(cleaned.shape[0])
    report["columns_after_cleaning"] = int(cleaned.shape[1])
    return cleaned, report
