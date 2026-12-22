"""End-to-end customer segmentation pipeline.

    python -m src.download_data      # once: fetch + cache the raw data
    python run_pipeline.py --k 4     # clean -> features -> cluster -> report
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import pandas as pd

from src import data_prep, features, segmentation as seg, viz
from src.config import DATA_PROCESSED, REPORTS

PLAYBOOK = {
    "Champions": "Reward & retain: loyalty tier, early access to new ranges, account manager for top wholesalers. Ask for referrals/reviews.",
    "Potential Loyalists": "Grow frequency: second-order incentive, replenishment reminders, cross-sell bundles based on what they bought.",
    "At Risk": "Win back before they churn: personalised 'we miss you' offer, survey on why they slowed down, prioritise before Q4.",
    "Lost / Hibernating": "Low-cost reactivation only: include in seasonal (Nov) campaigns; suppress from expensive channels if no response.",
}


def segment_summary(cust: pd.DataFrame) -> pd.DataFrame:
    g = cust.groupby("Segment")
    out = pd.DataFrame({
        "customers": g.size(),
        "median_recency_days": g["Recency"].median(),
        "median_orders": g["Frequency"].median(),
        "median_spend_gbp": g["Monetary"].median().round(0),
        "median_aov_gbp": g["AvgOrderValue"].median().round(0),
        "total_revenue_gbp": g["Monetary"].sum().round(0),
        "avg_return_rate": g["ReturnRate"].mean().round(3),
        "pct_uk": g["Country"].apply(lambda s: (s == "United Kingdom").mean() * 100).round(1),
    })
    out["pct_customers"] = (out["customers"] / out["customers"].sum() * 100).round(1)
    out["pct_revenue"] = (out["total_revenue_gbp"] / out["total_revenue_gbp"].sum() * 100).round(1)
    out["recommended_action"] = out.index.map(PLAYBOOK)
    order = [s for s in viz.SEGMENT_ORDER if s in out.index]
    return out.loc[order + [s for s in out.index if s not in order]]


def main(k: int):
    sales, cancels, clean_log = data_prep.clean(data_prep.load_raw())
    cust = features.build_customer_features(sales, cancels)
    scores = features.rfm_scores(cust)
    cust = cust.join(scores)
    cust["RuleSegment"] = features.rule_based_segment(scores)

    Xs = seg.scale(features.model_matrix(cust))
    k_scores = seg.evaluate_k(Xs)
    km = seg.fit_kmeans(Xs, k)
    cust["Cluster"] = km.labels_
    cust["Segment"] = seg.name_clusters(cust, km.labels_)
    stab = seg.stability(Xs, k)

    summary = segment_summary(cust)
    ct = pd.crosstab(cust["Segment"], cust["RuleSegment"]).reindex(summary.index)

    # outputs
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    cust.to_csv(DATA_PROCESSED / "customer_features.csv")
    cust[["Segment", "RuleSegment", "Recency", "Frequency", "Monetary", "Country"]].round(2).to_csv(
        REPORTS / "customer_segments.csv")
    summary.to_csv(REPORTS / "segment_summary.csv")
    k_scores.round(4).to_csv(REPORTS / "k_selection_scores.csv", index=False)
    clean_log.to_csv(REPORTS / "cleaning_log.csv", index=False)
    row = k_scores.set_index("k").loc[k]
    metrics = {"k": k, "customers": int(len(cust)), "transactions_used": int(len(sales)),
               "silhouette": round(float(row.silhouette), 3), "davies_bouldin": round(float(row.davies_bouldin), 3),
               "stability_ari": round(stab, 3),
               "date_range": [str(sales.InvoiceDate.min().date()), str(sales.InvoiceDate.max().date())]}
    (REPORTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    viz.monthly_revenue(sales)
    viz.rfm_distributions(cust)
    viz.k_selection(k_scores, k)
    viz.segment_share(summary)
    viz.segment_profiles(cust)
    viz.pca_small_multiples(Xs, cust["Segment"])
    viz.method_crosstab(ct)

    print("\n", summary.drop(columns="recommended_action").to_string())
    print("\n", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=4, help="number of K-Means clusters")
    main(p.parse_args().k)
