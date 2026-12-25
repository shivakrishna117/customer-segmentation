# Customer Segmentation: UK Online Retailer (RFM + K-Means)

Segmenting 5,852 real customers of a UK online gift-ware retailer from two years of transaction data (776k cleaned line items), then turning the segments into marketing actions.

![Segment share](reports/figures/04_segment_share.png)

## Business problem

The retailer sends the same emails and offers to every customer. Marketing wants to know:

1. Which groups of customers behave differently?
2. How much revenue does each group bring in?
3. What should we do differently for each group?

## Dataset

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) from the UCI Machine Learning Repository (CC BY 4.0). Every transaction of a UK-based, non-store online retailer between **01 Dec 2009 and 09 Dec 2011**: 1,067,371 rows covering invoice, product, quantity, price, customer ID and country. Many of the customers are wholesalers.

## Approach

| Step | What I did | Why |
|---|---|---|
| Cleaning | Dropped rows without a Customer ID (23%), duplicates, postage/fee/adjustment codes, zero prices. Kept cancellations aside. | Can't segment anonymous rows. Fees aren't customer behaviour. Cancellations become a return-rate feature. ([cleaning log](reports/cleaning_log.csv)) |
| Features | Recency, Frequency, Monetary per customer, plus tenure, average order value, distinct products and return rate | RFM is the standard retail framework and easy to explain to marketing |
| Baseline | Rule-based RFM: quintile scores 1-5 mapped to named segments | What most CRM teams already use. Gives something to compare against |
| Model | K-Means on log(1+x), standardised RFM | Frequency and Monetary have skew of 12 and 25. Without the log, a few big wholesalers decide the clusters |
| Choosing k | Elbow, silhouette, Davies-Bouldin for k = 2..10 | k = 4 is the elbow and scores best of any k above 2 (k = 2 only splits active from lapsed) |
| Validation | Re-ran with 10 random seeds and compared with the Adjusted Rand Index | ARI = 0.997, so the segments are stable |

## Results

| Segment | Customers | % customers | % revenue | Median days since last order | Median orders | Median spend |
|---|---:|---:|---:|---:|---:|---:|
| **Champions** | 1,182 | 20% | **73%** | 16 | 13 | £4,905 |
| **Potential Loyalists** | 1,246 | 21% | 6% | 24 | 3 | £720 |
| **At Risk** | 1,455 | 25% | 17% | 184 | 4 | £1,455 |
| **Lost / Hibernating** | 1,969 | 34% | 4% | 401 | 1 | £276 |

Silhouette 0.37, Davies-Bouldin 0.93, seed stability (ARI) 0.997. Full numbers are in [segment_summary.csv](reports/segment_summary.csv); every customer's label is in [customer_segments.csv](reports/customer_segments.csv).

![Segment profiles](reports/figures/05_segment_profiles.png)

### Recommendations

| Segment | Action |
|---|---|
| Champions | Protect them. Loyalty tier, early access to new ranges, an account manager for the biggest wholesale buyers. Ask for referrals. |
| Potential Loyalists | Push for the 2nd and 3rd order. Replenishment reminders and cross-sell bundles based on past baskets. |
| At Risk | Win-back campaign before the Sep-Nov peak. These customers generated £2.9M historically. Bringing back 10% of them at their median spend is worth roughly £210k. |
| Lost / Hibernating | Cheap channels only (seasonal email). Stop spending paid media on them if they don't respond. |

### Other findings

- Revenue peaks every September to November as shops stock up for Christmas, so campaign timing matters ([chart](reports/figures/01_monthly_revenue.png)).
- The UK is 84% of revenue. EIRE's revenue comes from just 3 very large accounts.
- K-Means and rule-based RFM agree on Champions (90% overlap) and Lost customers (69%). They differ in the middle: the rule-based "Loyal" group mixes recent buyers with customers who have gone quiet for months, and K-Means separates them ([heatmap](reports/figures/07_kmeans_vs_rules.png)).

## Limitations and next steps

- Guest checkouts have no customer ID, so the segments cover registered customers only.
- RFM uses the full 2-year window. For ongoing use I'd recompute monthly on a rolling 12 months.
- Wholesale and retail customers are mixed. Splitting them first would probably give sharper segments.
- Next: a churn model for the At Risk group, customer lifetime value (BG/NBD + Gamma-Gamma), and A/B tests of the segment campaigns.

## Project structure

```
customer-segmentation/
├── notebooks/
│   └── customer_segmentation.ipynb   # full walkthrough with outputs (start here)
├── src/
│   ├── config.py           # paths, colours
│   ├── download_data.py    # fetch dataset from UCI, cache as CSV
│   ├── data_prep.py        # cleaning rules
│   ├── features.py         # RFM features, quintile scores, rule-based segments
│   ├── segmentation.py     # choosing k, K-Means, stability, segment naming
│   └── viz.py              # report charts
├── run_pipeline.py         # runs everything end to end and writes reports/
├── reports/
│   ├── figures/            # all charts
│   ├── segment_summary.csv
│   ├── customer_segments.csv
│   ├── k_selection_scores.csv
│   ├── cleaning_log.csv
│   └── metrics.json
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/shivakrishna117/customer-segmentation.git
cd customer-segmentation
pip install -r requirements.txt

python -m src.download_data     # downloads ~45 MB from UCI and converts to CSV (about 2-3 minutes, once)
python run_pipeline.py --k 4    # cleans, builds features, clusters, writes reports/ and figures
jupyter notebook notebooks/customer_segmentation.ipynb
```

## Tools

Python, pandas, NumPy, scikit-learn (K-Means, PCA, silhouette, Davies-Bouldin, ARI), matplotlib, Jupyter.

## Data citation

Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D
