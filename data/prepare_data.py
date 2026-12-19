"""One-time data preparation (run once before the notebook).

Sources (cited in README):
- UCI Online Retail II (CC BY 4.0) — transactions, sheet "Year 2010-2011".
- Fashion-MNIST test set (MIT) — 28x28 grayscale images, linked to products by StockCode.

Outputs in data/raw/:
- transactions.csv.gz  : order lines
- product_images.npz   : stock_codes (N,), images (N, 28, 28) uint8

Reading the .xlsx needs `openpyxl` (prep-only, not used in the analysis).
"""

import gzip
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).parent / "raw"
RETAIL_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
FMNIST_URL = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/"
    "master/data/fashion/t10k-images-idx3-ubyte.gz"
)


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url) as resp:
        return resp.read()


def load_transactions() -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(fetch(RETAIL_URL))) as zf:
        xlsx = zf.read("online_retail_II.xlsx")
    return pd.read_excel(io.BytesIO(xlsx), sheet_name="Year 2010-2011")


def load_fmnist_images() -> np.ndarray:
    raw = gzip.decompress(fetch(FMNIST_URL))
    # IDX format: 16-byte header, then uint8 pixels
    return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(-1, 28, 28)


def main() -> None:
    RAW.mkdir(exist_ok=True)

    tx = load_transactions()
    tx.to_csv(RAW / "transactions.csv.gz", index=False)

    # Deterministic link: sorted StockCode i -> image i (wraps if more products than images)
    codes = np.sort(tx["StockCode"].astype(str).unique()).astype("U")  # fixed-width, no pickle
    images = load_fmnist_images()
    linked = images[np.arange(len(codes)) % len(images)]
    np.savez_compressed(RAW / "product_images.npz", stock_codes=codes, images=linked)

    print(f"transactions: {tx.shape}, images: {linked.shape}")


if __name__ == "__main__":
    main()
