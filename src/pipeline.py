"""DataAnalyzer: load, clean, flag outliers and score customers (RFM).

Steps, in the order the notebook calls them:
    load_data()              -> read the sales table and the product images
    handle_missing_values()  -> fill missing values from the same group
    remove_invalid_rows()    -> drop rows that are not real customer purchases
    detect_outliers()        -> flag (not drop) values above/below the IQR fences
    calculate_rfm()          -> one row per customer with R, F, M and 1-5 scores
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

PathLike = Union[str, Path]


class DataAnalyzer:
    """Holds the sales table and runs each analysis step on it."""

    def __init__(self, transactions_path: PathLike, images_path: PathLike) -> None:
        self.transactions_path = Path(transactions_path)
        self.images_path = Path(images_path)
        self.df: Optional[pd.DataFrame] = None
        self.stock_codes: Optional[np.ndarray] = None
        self.images: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ load
    def load_data(self) -> pd.DataFrame:
        """Read the sales CSV and the image archive.

        Invoice and StockCode stay text: codes such as "C536383" or "85123A"
        would break as numbers, and the leading "C" marks a cancellation.
        InvoiceDate is parsed as a date so Recency can be computed by subtraction.
        """
        self.df = pd.read_csv(
            self.transactions_path,
            dtype={"Invoice": str, "StockCode": str},
            parse_dates=["InvoiceDate"],
        )
        with np.load(self.images_path) as archive:
            self.stock_codes = archive["stock_codes"]  # (N,) text, same order as images
            self.images = archive["images"]  # (N, 28, 28) uint8, 0 = black, 255 = white
        return self.df

    # --------------------------------------------------------------- missing
    def handle_missing_values(
        self,
        column: str = "Description",
        group_col: str = "StockCode",
        strategy: str = "mode",
        drop_cols: Tuple[str, ...] = (),
    ) -> pd.DataFrame:
        """Fill blanks in `column` with a value taken from rows of the same group.

        strategy: "mode" (most frequent value, for text), "median" or "mean" (numbers).
        drop_cols: columns whose blanks cannot be filled; those rows are dropped.
        Blanks in groups with no known value stay blank (nothing to copy from).
        """
        df = self._require_df()
        group = df.groupby(group_col)[column]
        if strategy == "mode":
            fill = group.transform(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
        elif strategy in ("median", "mean"):
            fill = group.transform(strategy)
        else:
            raise ValueError(f"unknown strategy: {strategy!r} (use 'mode', 'median' or 'mean')")

        df[column] = df[column].fillna(fill)
        if drop_cols:
            df = df.dropna(subset=list(drop_cols))
        self.df = df
        return df

    # ----------------------------------------------------------- invalid rows
    def remove_invalid_rows(self, customer_col: str = "Customer ID") -> Dict[str, int]:
        """Drop rows that are not a real purchase by a known customer, in this order:

        1. invoice starts with "C" (cancellation)
        2. quantity <= 0 (stock correction)
        3. price <= 0 (free item / bookkeeping)
        4. no customer id (cannot be scored)

        Adds Amount = Quantity * Price. Returns how many rows each rule removed.
        """
        df = self._require_df()
        rules = {
            "cancelled": df["Invoice"].str.startswith("C"),
            "quantity<=0": df["Quantity"] <= 0,
            "price<=0": df["Price"] <= 0,
            "no customer": df[customer_col].isna(),
        }
        removed: Dict[str, int] = {}
        keep = pd.Series(True, index=df.index)
        for name, bad in rules.items():
            hit = keep & bad
            removed[name] = int(hit.sum())
            keep &= ~bad

        df = df[keep].copy()
        df["Amount"] = df["Quantity"] * df["Price"]
        self.df = df
        return removed

    # -------------------------------------------------------------- outliers
    def detect_outliers(
        self,
        column: str = "Amount",
        threshold: float = 1.5,
        flag_col: str = "is_outlier",
    ) -> Dict[str, float]:
        """Flag values outside [Q1 - threshold*IQR, Q3 + threshold*IQR]. Rows are kept.

        Large amounts here are mostly real bulk orders (about half of revenue),
        so they are marked for the before/after boxplot instead of deleted.
        """
        df = self._require_df()
        values = df[column]
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr

        df[flag_col] = (values < lower) | (values > upper)
        return {
            "q1": float(q1),
            "q3": float(q3),
            "iqr": float(iqr),
            "lower": float(lower),
            "upper": float(upper),
            "count": int(df[flag_col].sum()),
        }

    # ------------------------------------------------------------------- RFM
    def calculate_rfm(
        self,
        customer_col: str = "Customer ID",
        date_col: str = "InvoiceDate",
        invoice_col: str = "Invoice",
        amount_col: str = "Amount",
        snapshot_date: Optional[Union[str, pd.Timestamp]] = None,
        n_scores: int = 5,
    ) -> pd.DataFrame:
        """One row per customer: Recency (days), Frequency (invoices), Monetary (sum).

        snapshot_date: the "today" for Recency. Default: the day after the last
        transaction date in the data.
        Scores 1..n_scores split customers into equal-sized groups by rank.
        Recency is reversed (fewer days = higher score).
        """
        df = self._require_df()
        if snapshot_date is None:
            snapshot = df[date_col].max().normalize() + pd.Timedelta(days=1)
        else:
            snapshot = pd.Timestamp(snapshot_date)

        rfm = df.groupby(customer_col).agg(
            Recency=(date_col, lambda d: (snapshot - d.max()).days),
            Frequency=(invoice_col, "nunique"),
            Monetary=(amount_col, "sum"),
        )

        high_is_good = list(range(1, n_scores + 1))
        rfm["R"] = self._score(rfm["Recency"], high_is_good[::-1], n_scores)
        rfm["F"] = self._score(rfm["Frequency"], high_is_good, n_scores)
        rfm["M"] = self._score(rfm["Monetary"], high_is_good, n_scores)
        return rfm

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _score(values: pd.Series, labels: list, n_scores: int) -> pd.Series:
        # rank first so ties (e.g. many customers with Frequency 1) still split evenly
        ranked = values.rank(method="first")
        return pd.qcut(ranked, q=n_scores, labels=labels).astype(int)

    def _require_df(self) -> pd.DataFrame:
        if self.df is None:
            raise RuntimeError("call load_data() first")
        return self.df
