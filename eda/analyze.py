"""Exploratory data analysis: summary stats + relationship plots."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def run_eda(df, features, target, out_dir):
    """Print a textual summary and save a few relationship plots."""
    print("\n==================== EDA ====================")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Duplicated rows: {int(df.duplicated().sum())}")
    print("\nMissing values:")
    print(df[features + [target]].isna().sum().to_string())
    print("\nTarget value counts:")
    print(df[target].value_counts().to_string())
    print("=============================================\n")

    # 1. Target distribution ------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    order = df[target].value_counts().index
    sns.countplot(data=df, y=target, order=order, ax=ax)
    ax.set_title(f"Distribution of {target}")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_target_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Stacked bars: each demographic feature vs target --------------------
    n = len(features)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)
    for i, (ax, feat) in enumerate(zip(axes[0], features)):
        ct = pd.crosstab(df[feat], df[target], normalize="index")
        ct.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            legend=(i == n - 1),
            colormap="viridis",
        )
        ax.set_title(feat, fontsize=9)
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelrotation=45)
    fig.suptitle(f"{target} vs demographic features", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_dir / "eda_demographics_vs_target.png", dpi=150)
    plt.close(fig)

    # 3. Correlation between the three scale totals --------------------------
    scale_cols = [c for c in ["Anxiety Value", "Stress Value", "Depression Value"] if c in df.columns]
    if scale_cols:
        corr = df[scale_cols].corr()
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        ax.set_title("Correlation between Anxiety/Stress/Depression totals")
        fig.tight_layout()
        fig.savefig(out_dir / "eda_scale_correlation.png", dpi=150)
        plt.close(fig)
