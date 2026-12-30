"""Visualization utilities for Titanic EDA project."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def _setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update(
        {
            "figure.figsize": (10, 6),
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.titlesize": 15,
        }
    )


def _save_and_close(fig: plt.Figure, output_path: Path) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


def plot_overall_survival(df: pd.DataFrame, output_dir: str) -> str:
    _setup_style()
    counts = df["survived"].value_counts().sort_index()
    labels = ["Did Not Survive", "Survived"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    colors = ["#d9534f", "#5cb85c"]

    fig, ax = plt.subplots()
    bars = ax.bar(labels, values, color=colors, edgecolor="black", alpha=0.85)
    ax.set_title("Overall Passenger Survival Distribution")
    ax.set_xlabel("Outcome")
    ax.set_ylabel("Number of Passengers")
    total = sum(values)
    for bar, val in zip(bars, values):
        pct = (val / total * 100) if total else 0
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5, f"{val} ({pct:.1f}%)", ha="center", va="bottom")
    ax.set_ylim(0, max(values) * 1.15 if values else 1)
    return _save_and_close(fig, Path(output_dir) / "01_overall_survival_distribution.png")


def plot_survival_by_gender(df: pd.DataFrame, output_dir: str) -> str:
    _setup_style()
    rates = (df.groupby("sex")["survived"].mean() * 100).reset_index()
    fig, ax = plt.subplots()
    sns.barplot(data=rates, x="sex", y="survived", hue="sex", palette="Set2", legend=False, ax=ax)
    ax.set_title("Survival Rate by Gender")
    ax.set_xlabel("Gender")
    ax.set_ylabel("Survival Rate (%)")
    ax.set_ylim(0, 100)
    for i, row in rates.iterrows():
        ax.text(i, row["survived"] + 1.5, f"{row['survived']:.2f}%", ha="center")
    return _save_and_close(fig, Path(output_dir) / "02_survival_rate_by_gender.png")


def plot_survival_by_class(df: pd.DataFrame, output_dir: str) -> str:
    _setup_style()
    rates = (df.groupby("pclass")["survived"].mean() * 100).reset_index()
    rates["pclass_label"] = rates["pclass"].map({1: "1st Class", 2: "2nd Class", 3: "3rd Class"})
    fig, ax = plt.subplots()
    sns.barplot(data=rates, x="pclass_label", y="survived", hue="pclass_label", palette="Blues_d", legend=False, ax=ax)
    ax.set_title("Survival Rate by Passenger Class")
    ax.set_xlabel("Passenger Class")
    ax.set_ylabel("Survival Rate (%)")
    ax.set_ylim(0, 100)
    for i, row in rates.iterrows():
        ax.text(i, row["survived"] + 1.5, f"{row['survived']:.2f}%", ha="center")
    return _save_and_close(fig, Path(output_dir) / "03_survival_rate_by_class.png")


def plot_age_distribution(df: pd.DataFrame, output_dir: str) -> str:
    _setup_style()
    fig, ax = plt.subplots()
    sns.histplot(data=df, x="age", bins=30, kde=True, color="#4c72b0", ax=ax)
    ax.set_title("Passenger Age Distribution")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Number of Passengers")
    return _save_and_close(fig, Path(output_dir) / "04_age_distribution.png")


def plot_age_band_vs_survival(df: pd.DataFrame, output_dir: str) -> str:
    _setup_style()
    order = ["Child", "Teen", "Adult", "Middle-aged", "Senior"]
    rates = (df.groupby("age_band", observed=False)["survived"].mean() * 100).reindex(order).reset_index()
    fig, ax = plt.subplots()
    sns.barplot(data=rates, x="age_band", y="survived", color="#55a868", ax=ax)
    ax.set_title("Survival Rate by Age Band")
    ax.set_xlabel("Age Band (0-12, 12-18, 18-40, 40-60, 60-100)")
    ax.set_ylabel("Survival Rate (%)")
    ax.set_ylim(0, 100)
    for i, row in rates.iterrows():
        val = row["survived"]
        if pd.notna(val):
            ax.text(i, val + 1.5, f"{val:.2f}%", ha="center")
    return _save_and_close(fig, Path(output_dir) / "05_age_band_vs_survival.png")


def plot_gender_class_survival(df: pd.DataFrame, output_dir: str) -> str:
    _setup_style()
    rates = (df.groupby(["pclass", "sex"])["survived"].mean() * 100).reset_index()
    rates["pclass_label"] = rates["pclass"].map({1: "1st", 2: "2nd", 3: "3rd"})
    fig, ax = plt.subplots()
    sns.barplot(data=rates, x="pclass_label", y="survived", hue="sex", palette="Set1", ax=ax)
    ax.set_title("Survival Rate by Gender and Passenger Class")
    ax.set_xlabel("Passenger Class")
    ax.set_ylabel("Survival Rate (%)")
    ax.set_ylim(0, 110)
    ax.legend(title="Gender")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=2, fontsize=8)
    return _save_and_close(fig, Path(output_dir) / "06_gender_class_survival.png")


def plot_family_size_vs_survival(df: pd.DataFrame, output_dir: str) -> str:
    _setup_style()
    rates = (df.groupby("family_size")["survived"].mean() * 100).reset_index()
    counts = df.groupby("family_size").size().reset_index(name="passengers")
    merged = rates.merge(counts, on="family_size")
    fig, ax = plt.subplots()
    sns.lineplot(data=merged, x="family_size", y="survived", marker="o", ax=ax, color="#c44e52")
    ax.set_title("Survival Rate by Family Size")
    ax.set_xlabel("Family Size (including passenger)")
    ax.set_ylabel("Survival Rate (%)")
    ax.set_ylim(0, max(100, merged["survived"].max() + 10))
    ax.set_xticks(sorted(merged["family_size"].unique()))
    for _, row in merged.iterrows():
        ax.text(row["family_size"], row["survived"] + 1.2, f"{row['survived']:.1f}%\n(n={int(row['passengers'])})", ha="center", fontsize=8)
    return _save_and_close(fig, Path(output_dir) / "07_family_size_vs_survival.png")


def plot_fare_distribution(df: pd.DataFrame, output_dir: str) -> str:
    _setup_style()
    fig, ax = plt.subplots()
    sns.histplot(data=df, x="fare", bins=40, kde=True, color="#8172b3", ax=ax)
    ax.set_title("Fare Distribution")
    ax.set_xlabel("Fare")
    ax.set_ylabel("Number of Passengers")
    return _save_and_close(fig, Path(output_dir) / "08_fare_distribution.png")


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: str) -> str:
    _setup_style()
    cols = [c for c in ["survived", "pclass", "age", "sibsp", "parch", "fare", "family_size"] if c in df.columns]
    corr = df[cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, ax=ax, vmin=-1, vmax=1)
    ax.set_title("Correlation Heatmap (Numerical Features)")
    return _save_and_close(fig, Path(output_dir) / "09_correlation_heatmap.png")


def generate_all_charts(df: pd.DataFrame, output_dir: str) -> list[str]:
    """Generate all required charts and return file paths."""
    paths = [
        plot_overall_survival(df, output_dir),
        plot_survival_by_gender(df, output_dir),
        plot_survival_by_class(df, output_dir),
        plot_age_distribution(df, output_dir),
        plot_age_band_vs_survival(df, output_dir),
        plot_gender_class_survival(df, output_dir),
        plot_family_size_vs_survival(df, output_dir),
        plot_fare_distribution(df, output_dir),
        plot_correlation_heatmap(df, output_dir),
    ]
    return paths
