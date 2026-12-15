"""
download_data.py — Downloads and extracts the IDS benchmark datasets.

Run once:  uv run python download_data.py

Datasets downloaded:
  1. NSL-KDD      (~2 MB)
  2. KDD Cup 1999 10% subset (~18 MB)

CIC-IDS 2017 is large (~6 GB) and requires manual download from:
  https://www.unb.ca/cic/datasets/ids-2017.html
    → Place the 8 daily CSV files in the external CICIDS2017 directory.
"""
import urllib.request
import gzip
import shutil

from config import CICIDS_DIR, DATA_DIR, UNSW_NB15_DIR

DATA_DIR.mkdir(parents=True, exist_ok=True)
CICIDS_DIR.mkdir(parents=True, exist_ok=True)
UNSW_NB15_DIR.mkdir(parents=True, exist_ok=True)


def download(url, dest):
    if dest.exists():
        print(f"  Already exists: {dest.name}")
        return
    print(f"  Downloading {dest.name} ...")
    urllib.request.urlretrieve(url, dest)
    print(f"  Saved: {dest}")


# ── NSL-KDD ───────────────────────────────────────────────────────────────────
# Hosted by the UNB CIC lab (GitHub mirror)
NSL_BASE = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"

download(NSL_BASE + "KDDTrain+.txt", DATA_DIR / "KDDTrain+.txt")
download(NSL_BASE + "KDDTest+.txt",  DATA_DIR / "KDDTest+.txt")

# ── KDD Cup 1999 ──────────────────────────────────────────────────────────────
KDD99_GZ = DATA_DIR / "kddcup.data_10_percent.gz"
KDD99_OUT = DATA_DIR / "kddcup.data_10_percent_corrected"

download(
    "https://ndownloader.figshare.com/files/5976042",
    KDD99_GZ,
)
if KDD99_GZ.exists() and not KDD99_OUT.exists():
    print("  Extracting KDD99 ...")
    with gzip.open(KDD99_GZ, "rb") as f_in, open(KDD99_OUT, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    print(f"  Extracted: {KDD99_OUT.name}")

print("\nNSL-KDD and KDD99 are ready.")
print("\nFor CIC-IDS 2017:")
print("  1. Visit https://www.unb.ca/cic/datasets/ids-2017.html")
print("  2. Download the 8 daily CSV files")
print(f"  3. Place them in: {CICIDS_DIR}/")
print("  Files expected: Monday.csv, Tuesday.csv, ..., Friday.csv")
print("\nFor UNSW-NB15:")
print("  1. Visit https://research.unsw.edu.au/projects/unsw-nb15-dataset")
print("  2. Download the official training-set and testing-set CSV files")
print(f"  3. Place them in: {UNSW_NB15_DIR}/")
