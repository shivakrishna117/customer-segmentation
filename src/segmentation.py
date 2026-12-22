"""K-Means segmentation: choosing k, fitting, stability check and naming."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE


def scale(X: pd.DataFrame) -> np.ndarray:
    return StandardScaler().fit_transform(X)


def evaluate_k(Xs: np.ndarray, k_range=range(2, 11)) -> pd.DataFrame:
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(Xs, km.labels_, sample_size=4000, random_state=RANDOM_STATE),
            "davies_bouldin": davies_bouldin_score(Xs, km.labels_),
        })
    return pd.DataFrame(rows)


def fit_kmeans(Xs: np.ndarray, k: int) -> KMeans:
    return KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(Xs)


def stability(Xs: np.ndarray, k: int, seeds=range(10)) -> float:
    """Mean Adjusted Rand Index of clusterings from different random seeds vs seed 0."""
    base = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Xs)
    scores = [adjusted_rand_score(base, KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(Xs))
              for s in seeds if s != 0]
    return float(np.mean(scores))


def name_clusters(cust: pd.DataFrame, labels: np.ndarray) -> pd.Series:
    """Give each cluster a business name from its median R/F/M relative to the overall median."""
    prof = cust.assign(c=labels).groupby("c")[["Recency", "Frequency", "Monetary"]].median()
    med = cust[["Recency", "Frequency", "Monetary"]].median()
    names = {}
    for c, p in prof.iterrows():
        recent = p.Recency <= med.Recency
        valuable = p.Frequency > med.Frequency and p.Monetary > med.Monetary
        if recent and valuable:
            names[c] = "Champions"
        elif recent:
            names[c] = "Potential Loyalists"
        elif valuable:
            names[c] = "At Risk"
        else:
            names[c] = "Lost / Hibernating"
    # ties (two clusters with the same name): the higher-value one gets a distinct label
    s = pd.Series(names)
    for name, grp in s.groupby(s):
        if len(grp) > 1:
            order = prof.loc[grp.index, "Monetary"].sort_values(ascending=False).index
            for i, c in enumerate(order):
                s[c] = f"{name} ({'high' if i == 0 else 'low'} value)" if len(order) == 2 else f"{name} {i+1}"
    return pd.Series(labels, index=cust.index).map(s).rename("Segment")
