"""Static report charts (matplotlib). One consistent colour per segment across every figure."""
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.config import FIGURES, GREY, PALETTE, TEXT, TEXT_MUTED

SEGMENT_ORDER = ["Champions", "Potential Loyalists", "At Risk", "Lost / Hibernating"]

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": GREY, "axes.labelcolor": TEXT_MUTED, "xtick.color": TEXT_MUTED, "ytick.color": TEXT_MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "text.color": TEXT, "legend.frameon": False,
})


def seg_colors(segments) -> dict:
    known = [s for s in SEGMENT_ORDER if s in set(segments)]
    extra = sorted(set(segments) - set(known))
    return {s: PALETTE[i] for i, s in enumerate(known + extra)}


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, facecolor="white")
    return fig


def monthly_revenue(sales: pd.DataFrame):
    m = sales.set_index("InvoiceDate").resample("MS")["Revenue"].sum()
    m = m.iloc[:-1]  # Dec 2011 is a partial month (data ends 9 Dec)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(m.index, m.values / 1e3, color=PALETTE[0], lw=2, marker="o", ms=4)
    full_years = m.groupby(m.index.year).filter(lambda g: len(g) >= 6)
    for d in full_years.groupby(full_years.index.year).idxmax():
        ax.annotate(f"£{m[d]/1e3:,.0f}k", (d, m[d] / 1e3), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=9, color=TEXT)
    ax.set_title("Monthly revenue: strong Sep-Nov (holiday stock-up) peak every year")
    ax.set_ylabel("Revenue (£ thousands)")
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    ax.set_ylim(0, m.max() / 1e3 * 1.15)
    return _save(fig, "01_monthly_revenue.png")


def rfm_distributions(cust: pd.DataFrame):
    cols = ["Recency", "Frequency", "Monetary"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    for i, c in enumerate(cols):
        axes[0, i].hist(cust[c], bins=50, color=PALETTE[0], edgecolor="white", linewidth=0.5)
        axes[0, i].xaxis.set_major_locator(mtick.MaxNLocator(4))
        axes[0, i].xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x/1e3:,.0f}k" if x >= 1e4 else f"{x:,.0f}"))
        axes[0, i].set_title(f"{c} (raw)  skew = {cust[c].skew():.1f}", fontsize=10)
        axes[1, i].hist(np.log1p(cust[c]), bins=50, color=PALETTE[0], edgecolor="white", linewidth=0.5)
        axes[1, i].set_title(f"log(1 + {c})  skew = {np.log1p(cust[c]).skew():.1f}", fontsize=10)
        axes[1, 0].set_ylabel("Customers"); axes[0, 0].set_ylabel("Customers")
    fig.suptitle("Frequency and Monetary are extremely right-skewed; log(1+x) tames them before K-Means",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "02_rfm_distributions.png")


def k_selection(scores: pd.DataFrame, chosen_k: int):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    specs = [("inertia", "Inertia (elbow) - lower is tighter"),
             ("silhouette", "Silhouette - higher is better"),
             ("davies_bouldin", "Davies-Bouldin - lower is better")]
    for ax, (col, title) in zip(axes, specs):
        ax.plot(scores["k"], scores[col], color=TEXT_MUTED, lw=2, marker="o", ms=5)
        row = scores.loc[scores["k"] == chosen_k].iloc[0]
        ax.plot(chosen_k, row[col], marker="o", ms=10, color=PALETTE[1], mec="white", mew=2, zorder=3)
        ax.annotate(f"k={chosen_k}", (chosen_k, row[col]), xytext=(8, 8), textcoords="offset points", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Number of clusters (k)")
        ax.set_xticks(scores["k"])
    fig.suptitle(f"Choosing k: k={chosen_k} sits at the elbow and is the best-scoring option beyond the trivial k=2",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "03_k_selection.png")


def segment_share(summary: pd.DataFrame):
    s = summary.iloc[::-1]
    y = np.arange(len(s)); h = 0.38
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.barh(y + h / 2, s["pct_customers"], height=h - 0.03, color=GREY, label="% of customers")
    ax.barh(y - h / 2, s["pct_revenue"], height=h - 0.03, color=PALETTE[0], label="% of revenue")
    for yi, (pc, pr) in enumerate(zip(s["pct_customers"], s["pct_revenue"])):
        ax.text(pc + 0.8, yi + h / 2, f"{pc:.0f}%", va="center", fontsize=9, color=TEXT_MUTED)
        ax.text(pr + 0.8, yi - h / 2, f"{pr:.0f}%", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, s.index)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_xlim(0, 85)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    top = summary.iloc[0]
    ax.set_title(f"{summary.index[0]}: {top.pct_customers:.0f}% of customers bring in {top.pct_revenue:.0f}% of revenue")
    return _save(fig, "04_segment_share.png")


def segment_profiles(cust: pd.DataFrame, seg_col="Segment"):
    med = cust.groupby(seg_col)[["Recency", "Frequency", "Monetary"]].median().reindex(
        [s for s in SEGMENT_ORDER if s in cust[seg_col].unique()])
    colors = seg_colors(med.index)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    fmt = {"Recency": lambda v: f"{v:,.0f} days", "Frequency": lambda v: f"{v:,.0f} order{'s' if v != 1 else ''}",
           "Monetary": lambda v: f"£{v:,.0f}"}
    titles = {"Recency": "Days since last order (median)", "Frequency": "Orders placed (median)",
              "Monetary": "Total spend (median)"}
    for ax, col in zip(axes, med.columns):
        vals = med[col][::-1]
        ax.barh(vals.index, vals.values, color=[colors[s] for s in vals.index], height=0.6)
        for i, v in enumerate(vals.values):
            ax.text(v, i, "  " + fmt[col](v), va="center", fontsize=9)
        ax.set_title(titles[col], fontsize=10)
        ax.set_xlim(0, vals.max() * 1.35)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(mtick.MaxNLocator(5, integer=True))
        ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    fig.suptitle("Segment profiles", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "05_segment_profiles.png")


def pca_small_multiples(Xs: np.ndarray, segments: pd.Series):
    pts = PCA(n_components=2, random_state=0).fit(Xs)
    xy = pts.transform(Xs)
    order = [s for s in SEGMENT_ORDER if s in segments.unique()]
    colors = seg_colors(order)
    fig, axes = plt.subplots(1, len(order), figsize=(4 * len(order), 3.8), sharex=True, sharey=True)
    for ax, s in zip(axes, order):
        m = (segments == s).values
        ax.scatter(xy[~m, 0], xy[~m, 1], s=4, color="#e3e3e3", linewidths=0)
        ax.scatter(xy[m, 0], xy[m, 1], s=8, color=colors[s], linewidths=0, alpha=0.8)
        ax.set_title(f"{s}  (n={m.sum():,})", fontsize=10)
        ax.set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    ev = pts.explained_variance_ratio_.sum()
    fig.suptitle(f"Clusters in PCA space (2 components explain {ev:.0%} of variance): segments are well separated",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "06_pca_clusters.png")


RULE_ORDER = ["Champions", "Loyal", "New / Promising", "Need Attention", "At Risk", "Can't Lose Them", "Hibernating"]


def method_crosstab(ct: pd.DataFrame):
    ct = ct.reindex(columns=[c for c in RULE_ORDER if c in ct.columns])
    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(pct.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(pct.columns)), pct.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(pct.index)), pct.index)
    ax.grid(False)
    for i in range(pct.shape[0]):
        for j in range(pct.shape[1]):
            v = pct.values[i, j]
            if v >= 1:
                ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                        color="white" if v > 55 else TEXT)
    ax.set_xlabel("Rule-based RFM segment")
    ax.set_title("K-Means vs rule-based RFM (row %): the extremes match, the middle segments split differently")
    fig.colorbar(im, ax=ax, format=mtick.PercentFormatter(decimals=0), shrink=0.8)
    return _save(fig, "07_kmeans_vs_rules.png")
