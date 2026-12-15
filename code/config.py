"""Configuration constants and external dataset paths for the IDS pipeline."""
import os
import random
from pathlib import Path

import numpy as np

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
N_FOLDS = 5


def set_global_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy, and TensorFlow when it is available."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE = 256
EPOCHS = 50
PATIENCE = 7
LEARNING_RATE = 1e-3

# ── Directories ───────────────────────────────────────────────────────────────
CODE_DIR = Path(__file__).resolve().parent
BASE_DIR = CODE_DIR.parent
DEFAULT_DATA_DIR = Path("/Volumes/AI/Datasets/Samuel-Paper")
DATA_DIR = Path(os.environ.get("IDS_DATA_DIR", DEFAULT_DATA_DIR)).expanduser()


def validate_data_dir() -> None:
    """Fail clearly when an experiment needs the external dataset volume."""
    try:
        available = DATA_DIR.is_dir()
    except OSError as error:
        raise RuntimeError(
            f"External dataset directory cannot be read: {DATA_DIR}\n"
            "Remount the AI volume or set IDS_DATA_DIR to a readable dataset directory."
        ) from error
    if not available:
        raise RuntimeError(
            f"External dataset directory is unavailable: {DATA_DIR}\n"
            "Mount the AI volume or set IDS_DATA_DIR to an existing external directory."
        )
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "Figures"
TABLES_DIR = RESULTS_DIR / "Tables"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# ── Dataset file paths ────────────────────────────────────────────────────────
# NSL-KDD
NSLKDD_TRAIN = DATA_DIR / "KDDTrain+.txt"
NSLKDD_TEST  = DATA_DIR / "KDDTest+.txt"

# KDD Cup 1999 (10% subset)
KDD99_PATH = DATA_DIR / "kddcup.data_10_percent_corrected"

# CIC-IDS 2017 — place all 8 daily CSV files here
CICIDS_DIR = DATA_DIR / "CICIDS2017" / "MachineLearningCVE"

# UNSW-NB15 official predefined split
UNSW_NB15_DIR = DATA_DIR / "UNSW_NB15"
UNSW_NB15_TRAIN = UNSW_NB15_DIR / "UNSW_NB15_training-set.csv"
UNSW_NB15_TEST = UNSW_NB15_DIR / "UNSW_NB15_testing-set.csv"

# ── Feature column names (KDD99 / NSL-KDD) ───────────────────────────────────
KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label",
]

KDD_CATEGORICAL = ["protocol_type", "service", "flag"]

# ── Attack category mapping (KDD99 multi-class) ───────────────────────────────
KDD_ATTACK_CATEGORIES = {
    "normal": "normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "mailbomb": "DoS",
    "apache2": "DoS", "processtable": "DoS", "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "satan": "Probe", "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L",
    "multihop": "R2L", "phf": "R2L", "spy": "R2L", "warezclient": "R2L",
    "warezmaster": "R2L", "sendmail": "R2L", "named": "R2L",
    "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L",
    "xsnoop": "R2L", "httptunnel": "R2L", "worm": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "ps": "U2R", "sqlattack": "U2R",
    "xterm": "U2R",
}
