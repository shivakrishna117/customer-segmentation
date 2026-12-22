"""Customer-level feature engineering: RFM plus behavioural extras."""
import numpy as np
import pandas as pd


def build_customer_features(sales: pd.DataFrame, cancels: pd.DataFrame) -> pd.DataFrame:
    snapshot = sales["InvoiceDate"].max() + pd.Timedelta(days=1)

    cust = sales.groupby("CustomerID").agg(
        last_purchase=("InvoiceDate", "max"),
        first_purchase=("InvoiceDate", "min"),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
        items=("Quantity", "sum"),
        unique_products=("StockCode", "nunique"),
        Country=("Country", lambda s: s.mode().iat[0]),
    )
    cust["Recency"] = (snapshot - cust["last_purchase"]).dt.days
    cust["Tenure"] = (snapshot - cust["first_purchase"]).dt.days
    cust["AvgOrderValue"] = cust["Monetary"] / cust["Frequency"]

    returned = cancels.groupby("CustomerID")["Revenue"].sum().abs()
    cust["ReturnRate"] = (returned.reindex(cust.index).fillna(0) / cust["Monetary"]).clip(upper=1)

    cols = ["Recency", "Frequency", "Monetary", "Tenure", "AvgOrderValue",
            "unique_products", "ReturnRate", "Country"]
    return cust[cols]


def rfm_scores(cust: pd.DataFrame) -> pd.DataFrame:
    """Classic 1-5 quintile RFM scores (5 = best)."""
    out = pd.DataFrame(index=cust.index)
    out["R"] = pd.qcut(cust["Recency"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    # rank first: many customers share Frequency=1, which breaks equal-width quantile edges
    out["F"] = pd.qcut(cust["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["M"] = pd.qcut(cust["Monetary"], 5, labels=[1, 2, 3, 4, 5]).astype(int)
    return out


def rule_based_segment(scores: pd.DataFrame) -> pd.Series:
    """Industry-standard RFM segment map, using R and the average of F & M."""
    r, fm = scores["R"], (scores["F"] + scores["M"]) / 2

    def label(r, fm):
        if r >= 4 and fm >= 4:
            return "Champions"
        if r >= 3 and fm >= 3:
            return "Loyal"
        if r >= 4 and fm < 3:
            return "New / Promising"
        if r <= 2 and fm >= 4:
            return "Can't Lose Them"
        if r <= 2 and fm >= 2.5:
            return "At Risk"
        if r == 3:
            return "Need Attention"
        return "Hibernating"

    return pd.Series([label(a, b) for a, b in zip(r, fm)], index=scores.index, name="RuleSegment")


def model_matrix(cust: pd.DataFrame) -> pd.DataFrame:
    """Log-transform the heavily right-skewed RFM columns before scaling."""
    return np.log1p(cust[["Recency", "Frequency", "Monetary"]])
