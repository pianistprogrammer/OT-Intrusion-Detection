"""
Dataset loaders for NSL-KDD, KDD Cup 1999, CIC-IDS2017, and UNSW-NB15.
All leakage fixes applied: encode/scale AFTER train/test split.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from config import (
    SEED,
    KDD_COLUMNS, KDD_CATEGORICAL, KDD_ATTACK_CATEGORIES,
    NSLKDD_TRAIN, NSLKDD_TEST,
    KDD99_PATH,
    CICIDS_DIR,
    UNSW_NB15_TRAIN,
    UNSW_NB15_TEST,
)


# ── Shared helpers ────────────────────────────────────────────────────────────

def _clean_df(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = df.columns.str.strip()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    return df


def _encode_categoricals_train_only(X_train: pd.DataFrame, X_test: pd.DataFrame,
                                     cat_cols: list):
    """Fit encoders on X_train, handle unseen values in X_test as -1."""
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        X_train[col] = le.fit_transform(X_train[col].astype(str))
        encoders[col] = le
        class_to_index = {
            class_name: index for index, class_name in enumerate(le.classes_)
        }
        X_test[col] = (
            X_test[col].astype(str).map(class_to_index).fillna(-1).astype(int)
        )
    return X_train, X_test, encoders


def _scale(X_train, X_test):
    scaler = StandardScaler()
    train_features_scaled = scaler.fit_transform(X_train)
    test_features_scaled = scaler.transform(X_test)
    return train_features_scaled, test_features_scaled, scaler


def _class_weights(y):
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    return dict(zip(classes, weights))


# ── NSL-KDD ───────────────────────────────────────────────────────────────────

def load_nslkdd(binary=True, scale=True):
    """
    Loads NSL-KDD using its pre-defined train/test split (standard benchmark practice).
    Returns: X_train, X_test, y_train, y_test, feature_names, class_names
    """
    if not NSLKDD_TRAIN.exists():
        raise FileNotFoundError(
            f"NSL-KDD train file not found: {NSLKDD_TRAIN}\n"
            "Download from: https://www.unb.ca/cic/datasets/nsl.html"
        )

    col_names = KDD_COLUMNS + ["difficulty"]
    train_df = pd.read_csv(NSLKDD_TRAIN, header=None, names=col_names)
    test_df = pd.read_csv(NSLKDD_TEST, header=None, names=col_names)
    train_df = _clean_df(train_df)
    test_df = _clean_df(test_df)
    train_df.drop(columns=["difficulty"], inplace=True)
    test_df.drop(columns=["difficulty"], inplace=True)

    # Label handling
    if binary:
        train_df["label"] = (train_df["label"].str.strip().str.lower() != "normal").astype(int)
        test_df["label"] = (test_df["label"].str.strip().str.lower() != "normal").astype(int)
        class_names = ["Normal", "Attack"]
    else:
        train_df["label"] = train_df["label"].str.strip().str.lower().map(
            lambda x: KDD_ATTACK_CATEGORIES.get(x, x))
        test_df["label"] = test_df["label"].str.strip().str.lower().map(
            lambda x: KDD_ATTACK_CATEGORIES.get(x, x))
        le_label = LabelEncoder()
        all_labels = pd.concat([train_df["label"], test_df["label"]]).unique()
        le_label.fit(all_labels)
        train_df["label"] = le_label.transform(train_df["label"])
        test_df["label"] = le_label.transform(test_df["label"])
        class_names = list(le_label.classes_)

    feature_names = [c for c in KDD_COLUMNS if c != "label"]
    X_train = train_df[feature_names].copy()
    X_test = test_df[feature_names].copy()
    y_train = train_df["label"].values
    y_test = test_df["label"].values

    X_train, X_test, _ = _encode_categoricals_train_only(X_train, X_test, KDD_CATEGORICAL)
    if scale:
        train_features, test_features, _ = _scale(X_train.values, X_test.values)
    else:
        train_features = X_train.to_numpy(dtype=np.float32)
        test_features = X_test.to_numpy(dtype=np.float32)

    print(f"NSL-KDD | Train: {train_features.shape}, Test: {test_features.shape} | "
          f"Classes: {class_names}")
    return train_features, test_features, y_train, y_test, feature_names, class_names


# ── KDD Cup 1999 ──────────────────────────────────────────────────────────────

def load_kdd99(binary=True, scale=True):
    """
    KDD Cup 1999 10% subset.
    FIXED: train/test split happens BEFORE label encoding.
    """
    if not KDD99_PATH.exists():
        raise FileNotFoundError(
            f"KDD99 file not found: {KDD99_PATH}\n"
            "Download 10% subset from: http://kdd.ics.uci.edu/databases/kddcup99/"
        )

    df = pd.read_csv(KDD99_PATH, header=None, names=KDD_COLUMNS)
    df = _clean_df(df)

    # Map labels
    df["label_clean"] = df["label"].str.strip().str.rstrip(".")
    if binary:
        df["target"] = (df["label_clean"] != "normal").astype(int)
        class_names = ["Normal", "Attack"]
    else:
        df["category"] = df["label_clean"].map(
            lambda x: KDD_ATTACK_CATEGORIES.get(x, "Other"))
        le_label = LabelEncoder()
        df["target"] = le_label.fit_transform(df["category"])
        class_names = list(le_label.classes_)

    feature_names = [c for c in KDD_COLUMNS if c != "label"]
    X = df[feature_names].copy()
    y = df["target"].values

    # CORRECT ORDER: split FIRST, then encode
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    X_train, X_test, _ = _encode_categoricals_train_only(X_train, X_test, KDD_CATEGORICAL)
    if scale:
        train_features, test_features, _ = _scale(X_train.values, X_test.values)
    else:
        train_features = X_train.to_numpy(dtype=np.float32)
        test_features = X_test.to_numpy(dtype=np.float32)

    print(f"KDD99   | Train: {train_features.shape}, Test: {test_features.shape} | "
          f"Classes: {class_names}")
    return train_features, test_features, y_train, y_test, feature_names, class_names


# ── CIC-IDS 2017 ──────────────────────────────────────────────────────────────

def load_cicids(
    max_benign: int = 300_000,
    min_per_class: int = 500,
    scale: bool = True,
):
    """
    Loads all CSV files from CICIDS_DIR, combines them, stratified-subsamples
    to keep all minority classes while capping BENIGN to avoid imbalance.

    Returns X_train_s, X_test_s, y_train, y_test, feature_names, class_names
    """
    csv_files = sorted(Path(CICIDS_DIR).glob("*.csv")) if CICIDS_DIR.exists() else []
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {CICIDS_DIR}\n"
            "Download CIC-IDS 2017 from: https://www.unb.ca/cic/datasets/ids-2017.html\n"
            f"Place the daily CSV files in {CICIDS_DIR}"
        )

    dfs = []
    for f in csv_files:
        try:
            chunk = pd.read_csv(f, low_memory=False)
            dfs.append(chunk)
        except Exception as e:
            print(f"  Warning: could not read {f.name}: {e}")
    df = pd.concat(dfs, ignore_index=True)
    df = _clean_df(df)

    # Standardise label column name
    label_col = next((c for c in df.columns if "label" in c.lower()), None)
    if label_col is None:
        raise ValueError("Could not find a label column in CICIDS CSVs.")
    df.rename(columns={label_col: "Label"}, inplace=True)
    df["Label"] = df["Label"].str.strip()

    # Cap BENIGN, keep all attack samples
    benign = df[df["Label"] == "BENIGN"]
    attacks = df[df["Label"] != "BENIGN"]

    # Ensure at least min_per_class for each attack type
    attack_parts = []
    for lbl, grp in attacks.groupby("Label"):
        if len(grp) >= min_per_class:
            attack_parts.append(grp)
        else:
            print(f"  Warning: {lbl} has only {len(grp)} samples (< {min_per_class}), keeping all")
            attack_parts.append(grp)
    attacks_filtered = pd.concat(attack_parts)

    benign_sample = benign.sample(
        n=min(max_benign, len(benign)), random_state=SEED)
    df_work = pd.concat([benign_sample, attacks_filtered]).sample(
        frac=1, random_state=SEED).reset_index(drop=True)

    le_label = LabelEncoder()
    df_work["target"] = le_label.fit_transform(df_work["Label"])
    class_names = list(le_label.classes_)

    # Feature columns: numeric only, drop label
    non_feature = {"Label", "target"}
    feature_names = [c for c in df_work.columns
                     if c not in non_feature and df_work[c].dtype in [np.float64, np.float32, np.int64, np.int32]]
    X = df_work[feature_names]
    y = df_work["target"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X.values, y, test_size=0.2, random_state=SEED, stratify=y
    )
    if scale:
        train_features, test_features, _ = _scale(X_train, X_test)
    else:
        train_features = X_train.astype(np.float32, copy=False)
        test_features = X_test.astype(np.float32, copy=False)

    print(f"CICIDS  | Train: {train_features.shape}, Test: {test_features.shape} | "
          f"Classes: {class_names}")
    return train_features, test_features, y_train, y_test, feature_names, class_names


# ── UNSW-NB15 ────────────────────────────────────────────────────────────────

def load_unsw_nb15(
    binary: bool = False,
    scale: bool = True,
    train_path: Path = UNSW_NB15_TRAIN,
    test_path: Path = UNSW_NB15_TEST,
):
    """Load the official UNSW-NB15 split with train-only preprocessing."""
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "UNSW-NB15 split files were not found. Expected:\n"
            f"  {train_path}\n"
            f"  {test_path}\n"
            "Download UNSW_NB15_training-set.csv and "
            "UNSW_NB15_testing-set.csv from the UNSW Research dataset page."
        )

    train_df = _clean_df(pd.read_csv(train_path, low_memory=False))
    test_df = _clean_df(pd.read_csv(test_path, low_memory=False))
    required = {"attack_cat", "label"}
    for split_name, frame in (("training", train_df), ("testing", test_df)):
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"UNSW-NB15 {split_name} file is missing columns {missing}")

    if binary:
        train_labels = train_df["label"].astype(int).to_numpy()
        test_labels = test_df["label"].astype(int).to_numpy()
        class_names = ["Normal", "Attack"]
    else:
        train_categories = train_df["attack_cat"].astype(str).str.strip()
        test_categories = test_df["attack_cat"].astype(str).str.strip()
        label_encoder = LabelEncoder()
        label_encoder.fit(pd.concat([train_categories, test_categories]).unique())
        train_labels = label_encoder.transform(train_categories)
        test_labels = label_encoder.transform(test_categories)
        class_names = list(label_encoder.classes_)

    excluded = {"id", "attack_cat", "label"}
    feature_names = [column for column in train_df.columns if column not in excluded]
    missing_test_features = sorted(set(feature_names) - set(test_df.columns))
    if missing_test_features:
        raise ValueError(
            f"UNSW-NB15 testing file is missing features {missing_test_features}"
        )

    train_features_df = train_df[feature_names].copy()
    test_features_df = test_df[feature_names].copy()
    categorical_columns = [
        column
        for column in feature_names
        if not pd.api.types.is_numeric_dtype(train_features_df[column])
    ]
    train_features_df, test_features_df, _ = _encode_categoricals_train_only(
        train_features_df,
        test_features_df,
        categorical_columns,
    )

    if scale:
        train_features, test_features, _ = _scale(
            train_features_df.to_numpy(dtype=np.float32),
            test_features_df.to_numpy(dtype=np.float32),
        )
    else:
        train_features = train_features_df.to_numpy(dtype=np.float32)
        test_features = test_features_df.to_numpy(dtype=np.float32)

    print(
        f"UNSW-NB15 | Train: {train_features.shape}, Test: {test_features.shape} | "
        f"Classes: {class_names}"
    )
    return (
        train_features,
        test_features,
        train_labels,
        test_labels,
        feature_names,
        class_names,
    )
