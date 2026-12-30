"""Data loading utilities for the Titanic EDA project."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import seaborn as sns


COLUMN_DESCRIPTIONS = {
    "survived": "Survival outcome (0 = did not survive, 1 = survived).",
    "pclass": "Passenger class (1 = first, 2 = second, 3 = third).",
    "sex": "Passenger sex (male/female).",
    "age": "Passenger age in years.",
    "sibsp": "Number of siblings/spouses aboard.",
    "parch": "Number of parents/children aboard.",
    "fare": "Ticket fare paid by passenger.",
    "embarked": "Port of embarkation code (C, Q, S).",
    "class": "Passenger class label (First, Second, Third).",
    "who": "Person category (man, woman, child).",
    "adult_male": "Whether passenger is an adult male.",
    "deck": "Cabin deck (many missing values).",
    "embark_town": "Port of embarkation name.",
    "alive": "Survival label (yes/no).",
    "alone": "Whether passenger traveled alone.",
}


def load_titanic_dataset(local_csv_path: Optional[str] = None) -> pd.DataFrame:
    """Load Titanic dataset from seaborn, with optional local CSV fallback.

    Args:
        local_csv_path: Optional path to a local Titanic CSV file.

    Returns:
        Pandas DataFrame containing Titanic data.

    Raises:
        FileNotFoundError: If local_csv_path is provided but does not exist.
        RuntimeError: If seaborn loading fails and no valid fallback is available.
    """
    if local_csv_path:
        csv_path = Path(local_csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Local CSV file not found: {csv_path}")
        df = pd.read_csv(csv_path)
        if df.empty:
            raise ValueError(f"Local CSV file is empty: {csv_path}")
        return df

    try:
        df = sns.load_dataset("titanic")
    except Exception as exc:
        fallback = Path("data/titanic.csv")
        if fallback.exists():
            df = pd.read_csv(fallback)
        else:
            raise RuntimeError(
                "Failed to load seaborn Titanic dataset and no local fallback found at data/titanic.csv. "
                "Connect to the internet or place a Titanic CSV at data/titanic.csv."
            ) from exc

    if df.empty:
        raise ValueError("Loaded Titanic dataset is empty.")
    return df


def get_dataset_overview(df: pd.DataFrame) -> dict:
    """Return basic dataset overview information."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def describe_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a table describing important dataset columns."""
    rows = []
    for col in df.columns:
        rows.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "non_null": int(df[col].notna().sum()),
                "missing": int(df[col].isna().sum()),
                "description": COLUMN_DESCRIPTIONS.get(col, "No description provided."),
            }
        )
    return pd.DataFrame(rows)


def identify_variable_types(df: pd.DataFrame) -> dict:
    """Identify numerical and categorical variables."""
    numerical = df.select_dtypes(include=["number"]).columns.tolist()
    categorical = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    return {"numerical": numerical, "categorical": categorical}
