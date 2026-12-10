"""Construct binary predicates from the transaction records."""

from pathlib import Path
import hashlib
import pandas as pd
import numpy as np

CATEGORICAL = [
    "acqCountry",
    "merchantCountryCode",
    "posEntryMode",
    "posConditionCode",
    "merchantCategoryCode",
    "transactionType",
]

EMPTY_COLUMNS = [
    "echoBuffer",
    "merchantCity",
    "merchantState",
    "merchantZip",
    "posOnPremises",
    "recurringAuthInd",
]

IDENTIFIER_COLUMNS = [
    "accountNumber",
    "customerId",
    "merchantName",
    "cardLast4Digits",
]

REPLACED_COLUMNS = [
    "transactionDateTime",
    "currentExpDate",
    "accountOpenDate",
    "dateOfLastAddressChange",
    "cardCVV",
    "enteredCVV",
]


def binary_bool(series: pd.Series, name: str) -> np.ndarray:
    if series.dtype == bool:
        return series.to_numpy(dtype=np.uint8)
    text = series.astype("string").str.strip().str.lower()
    mapped = text.map({"true": 1, "false": 0, "1": 1, "0": 0})
    if mapped.isna().any():
        bad = sorted(text[mapped.isna()].dropna().unique().tolist())[:10]
        raise ValueError(f"{name} contains non-Boolean values: {bad}")
    return mapped.to_numpy(dtype=np.uint8)


def encode_transactions(source: Path):
    if not source.exists():
        raise FileNotFoundError(source)

    # String dtypes preserve leading zeroes in POS codes.
    dtype = {name: "string" for name in CATEGORICAL}
    frame = pd.read_csv(source, dtype=dtype, low_memory=False)
    if "isFraud" not in frame:
        raise ValueError("The source does not contain the isFraud label")

    n = len(frame)
    y = binary_bool(frame["isFraud"], "isFraud")
    transaction_time = pd.to_datetime(frame["transactionDateTime"], errors="coerce")
    account_open = pd.to_datetime(frame["accountOpenDate"], errors="coerce")
    address_change = pd.to_datetime(frame["dateOfLastAddressChange"], errors="coerce")
    expiration = pd.to_datetime(
        "01/" + frame["currentExpDate"].astype("string"),
        format="%d/%m/%Y",
        errors="coerce",
    ) + pd.offsets.MonthEnd(0)

    continuous = {
        "creditLimit": pd.to_numeric(frame["creditLimit"], errors="coerce"),
        "availableMoney": pd.to_numeric(frame["availableMoney"], errors="coerce"),
        "transactionAmount": pd.to_numeric(frame["transactionAmount"], errors="coerce"),
        "currentBalance": pd.to_numeric(frame["currentBalance"], errors="coerce"),
        "transactionElapsedDays": (transaction_time - transaction_time.min()).dt.total_seconds()
        / 86400.0,
        "transactionHour": (
            transaction_time.dt.hour
            + transaction_time.dt.minute / 60.0
            + transaction_time.dt.second / 3600.0
        ),
        "accountAgeDays": (transaction_time - account_open).dt.total_seconds() / 86400.0,
        "addressAgeDays": (transaction_time - address_change).dt.total_seconds() / 86400.0,
        "daysToExpiration": (expiration - transaction_time).dt.total_seconds() / 86400.0,
    }

    names: list[str] = []
    arrays: list[np.ndarray] = []
    quantile_metadata: dict[str, dict] = {}
    removed_constant: list[str] = []

    def add_feature(name: str, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.uint8)
        if values.shape != (n,) or not np.isin(values, (0, 1)).all():
            raise ValueError(f"Invalid binary feature {name}")
        if values.min() == values.max():
            removed_constant.append(name)
            return
        names.append(name)
        arrays.append(values)

    # Q10 means the nine empirical decile threshold predicates x <= q.
    # Repeated thresholds and constant predicates are removed.
    for name, raw in continuous.items():
        values = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=np.float64)
        missing = ~np.isfinite(values)
        valid = values[~missing]
        if valid.size == 0:
            removed_constant.append(name)
            quantile_metadata[name] = {"dropped": "all_missing"}
            continue
        median = float(np.median(valid))
        fitted = values.copy()
        fitted[missing] = median
        candidates = np.quantile(valid, np.arange(0.1, 1.0, 0.1), method="linear")
        thresholds: list[dict] = []
        seen_thresholds: set[float] = set()
        for decile, threshold in zip(range(10, 100, 10), candidates):
            threshold = float(threshold)
            if threshold in seen_thresholds:
                continue
            seen_thresholds.add(threshold)
            feature_name = f"{name}<=q{decile}({threshold:.12g})"
            before = len(names)
            add_feature(feature_name, fitted <= threshold)
            if len(names) > before:
                thresholds.append({"decile": decile, "threshold": threshold, "feature": feature_name})
        if missing.any():
            add_feature(f"{name}=MISSING", missing)
        quantile_metadata[name] = {
            "non_missing": int(valid.size),
            "missing": int(missing.sum()),
            "median_for_missing": median,
            "thresholds": thresholds,
        }

    categorical_metadata: dict[str, list[str]] = {}
    for name in CATEGORICAL:
        values = frame[name].astype("string").str.strip().fillna("__MISSING__")
        values = values.mask(values == "", "__MISSING__")
        levels = sorted(values.unique().tolist())
        categorical_metadata[name] = levels
        raw_values = values.to_numpy(dtype=str)
        for level in levels:
            add_feature(f"{name}={level}", raw_values == level)

    # Day of week is a low-cardinality derivative of the raw timestamp.
    day_of_week = transaction_time.dt.day_name().astype("string").fillna("__MISSING__")
    levels = sorted(day_of_week.unique().tolist())
    categorical_metadata["transactionDayOfWeek"] = levels
    raw_day = day_of_week.to_numpy(dtype=str)
    for level in levels:
        add_feature(f"transactionDayOfWeek={level}", raw_day == level)

    add_feature("cardPresent", binary_bool(frame["cardPresent"], "cardPresent"))
    add_feature(
        "expirationDateKeyInMatch",
        binary_bool(frame["expirationDateKeyInMatch"], "expirationDateKeyInMatch"),
    )
    add_feature(
        "cvvMatch",
        (
            pd.to_numeric(frame["cardCVV"], errors="coerce").to_numpy()
            == pd.to_numeric(frame["enteredCVV"], errors="coerce").to_numpy()
        ),
    )

    X = np.column_stack(arrays).astype(np.uint8, copy=False)

    # Delete exact duplicate predicates and complements. A decision-tree split
    # on a complement has exactly the same partitions with its children swapped.
    kept: list[int] = []
    seen: dict[bytes, list[int]] = {}
    removed_duplicate: list[dict] = []
    for j in range(X.shape[1]):
        column = X[:, j]
        packed = np.packbits(column, bitorder="little").tobytes()
        key = hashlib.blake2b(packed, digest_size=16).digest()
        match = next((k for k in seen.get(key, []) if np.array_equal(column, X[:, k])), None)
        relation = "duplicate"
        if match is None:
            complement = np.packbits(1 - column, bitorder="little").tobytes()
            complement_key = hashlib.blake2b(complement, digest_size=16).digest()
            match = next(
                (k for k in seen.get(complement_key, []) if np.array_equal(column, 1 - X[:, k])),
                None,
            )
            relation = "complement"
        if match is not None:
            removed_duplicate.append({"removed": names[j], "kept": names[match], "relation": relation})
            continue
        kept.append(j)
        seen.setdefault(key, []).append(j)

    X = X[:, kept]
    names = [names[j] for j in kept]
    return X, y.astype(np.int32), names, ["0", "1"]
