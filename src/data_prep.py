"""Load and clean the raw transaction log.

Cleaning decisions (each one is logged so the numbers are auditable):
1. Drop rows with no Customer ID - they can't be attributed to a customer.
2. Drop exact duplicate rows (system double-logging).
3. Split out cancellations (Invoice starting with "C"); they're kept separately
   to compute each customer's return rate.
4. Keep only real products: StockCodes like POST, DOT, M, BANK CHARGES,
   AMAZONFEE, ADJUST, TEST001 are postage, fees and manual adjustments.
5. Keep Quantity > 0 and Price > 0.
"""
import pandas as pd

from src.config import RAW_CSV

PRODUCT_CODE = r"^(\d{5}|DCGS)"  # 5-digit product codes (+ variant letter) and DCGS gift sets


def load_raw() -> pd.DataFrame:
    if not RAW_CSV.exists():
        raise FileNotFoundError("Raw data missing - run `python -m src.download_data` first.")
    df = pd.read_csv(RAW_CSV, dtype={"Invoice": str, "StockCode": str}, parse_dates=["InvoiceDate"])
    return df.rename(columns={"Customer ID": "CustomerID"})


def clean(df: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (sales, cancellations, cleaning_log)."""
    log = [("Raw rows", len(df))]

    df = df.dropna(subset=["CustomerID"]).copy()
    df["CustomerID"] = df["CustomerID"].astype(int)
    log.append(("After dropping missing Customer ID", len(df)))

    df = df.drop_duplicates()
    log.append(("After dropping duplicates", len(df)))

    df["Revenue"] = df["Quantity"] * df["Price"]
    is_cancel = df["Invoice"].str.startswith("C")
    cancels = df[is_cancel].copy()
    sales = df[~is_cancel]
    log.append(("After removing cancellations", len(sales)))

    sales = sales[sales["StockCode"].str.upper().str.match(PRODUCT_CODE)]
    log.append(("After removing postage/fees/adjustments", len(sales)))

    sales = sales[(sales["Quantity"] > 0) & (sales["Price"] > 0)].copy()
    log.append(("After keeping Quantity>0 and Price>0", len(sales)))

    log = pd.DataFrame(log, columns=["step", "rows"])
    log["rows_removed"] = (-log["rows"].diff()).fillna(0).astype(int)
    if verbose:
        print(log.to_string(index=False))
    return sales, cancels, log
