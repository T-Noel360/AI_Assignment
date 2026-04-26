"""
Download the International Football Results dataset.
Run this script before opening the notebook.

Usage:
    python download_data.py
"""

import urllib.request
import os

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
URL = 'https://raw.githubusercontent.com/martj42/international_results/master/results.csv'
DEST = os.path.join(DATA_DIR, 'results.csv')


def download():
    os.makedirs(DATA_DIR, exist_ok=True)
    if os.path.exists(DEST):
        print(f"Dataset already exists at {DEST}")
        return
    print(f"Downloading dataset from GitHub...")
    urllib.request.urlretrieve(URL, DEST)
    size_mb = os.path.getsize(DEST) / (1024 * 1024)
    print(f"Downloaded results.csv ({size_mb:.1f} MB) to {DEST}")


if __name__ == "__main__":
    download()
