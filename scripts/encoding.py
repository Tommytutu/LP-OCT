"""Read the benchmark input tables and encode their binary splitting predicates."""

from pathlib import Path
from typing import Any
import hashlib
import numpy as np
import pandas as pd

DECILES = np.arange(0.1, 1.0, 0.1)
MISSING_TOKENS = {"", "?", "nan", "NaN", "None", "NULL", "null"}


def source_files(name: str, root: Path) -> list[Path]:
    paths = {
        "skin": [root / "raw_uci" / "skin/Skin_NonSkin.txt"],
        "spambase": [
            root / "raw_uci" / "spambase/spambase.data",
            root / "raw_uci" / "spambase/spambase.names",
        ],
        "letter": [
            root / "raw_uci" / "letter/letter-recognition.data",
            root / "raw_uci" / "letter/letter-recognition.names",
        ],
        "avila": [
            root / "raw_uci" / "avila/avila/avila-tr.txt",
            root / "raw_uci" / "avila/avila/avila-ts.txt",
            root / "raw_uci" / "avila/avila/avila-description.txt",
        ],
        "htru2": [root / "raw_uci" / "htru2/HTRU_2.csv", root / "raw_uci" / "htru2/Readme.txt"],
        "banknote": [root / "raw_uci" / "banknote/data_banknote_authentication.txt"],
        "compas": [root / "compas.csv"],
        "diabetic": [root / "diabetic.csv"],
        "fico": [root / "fico.csv"],
        "give": [root / "give.csv"],
        "transactions": [root / "transactions.csv"],
    }[name]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing source files for {name}: {missing}")
    return paths


def diabetic_diagnosis_group(value: Any) -> str:
    """Map one ICD-9-CM diagnosis code to a broad disease group."""
    if pd.isna(value):
        return "Missing"
    text = str(value).strip().upper()
    if not text or text in {token.upper() for token in MISSING_TOKENS}:
        return "Missing"
    # Supplementary V codes and external-cause E codes do not lie on the
    # numerical ICD-9 disease axis and are retained in the Other group.
    if text.startswith(("V", "E")):
        return "Other"
    try:
        code = float(text)
    except ValueError:
        return "Missing"
    if 250 <= code < 251:
        return "Diabetes"
    if 390 <= code <= 459 or int(code) == 785:
        return "Circulatory"
    if 460 <= code <= 519 or int(code) == 786:
        return "Respiratory"
    if 520 <= code <= 579 or int(code) == 787:
        return "Digestive"
    if 580 <= code <= 629 or int(code) == 788:
        return "Genitourinary"
    if 710 <= code <= 739:
        return "Musculoskeletal"
    if 800 <= code <= 999:
        return "Injury"
    if 140 <= code <= 239:
        return "Neoplasms"
    return "Other"


def load(name: str, root: Path) -> tuple[pd.DataFrame, pd.Series, str, set[str], dict[str, list[Any]]]:
    """Return X, y, label name, categorical columns, documented special levels."""
    categorical: set[str] = set()
    special: dict[str, list[Any]] = {}
    if name == "skin":
        frame = pd.read_csv(
            root / "raw_uci" / "skin/Skin_NonSkin.txt",
            sep=r"\s+",
            header=None,
            names=["B", "G", "R", "class"],
        )
        return frame.iloc[:, :-1], frame["class"], "class", categorical, special
    if name == "spambase":
        names = []
        for line in (
            (root / "raw_uci" / "spambase/spambase.names").read_text(encoding="latin1").splitlines()
        ):
            if ":" in line and not line.lstrip().startswith("|"):
                candidate = line.split(":", 1)[0].strip()
                if candidate:
                    names.append(candidate)
        if len(names) != 57:
            names = [f"feature_{j + 1}" for j in range(57)]
        frame = pd.read_csv(
            root / "raw_uci" / "spambase/spambase.data", header=None, names=names + ["spam"]
        )
        return frame[names], frame["spam"], "spam", categorical, special
    if name == "letter":
        names = [
            "x_box",
            "y_box",
            "width",
            "height",
            "onpix",
            "x_bar",
            "y_bar",
            "x2bar",
            "y2bar",
            "xybar",
            "x2ybr",
            "xy2br",
            "x_edge",
            "xegvy",
            "y_edge",
            "yegvx",
        ]
        frame = pd.read_csv(
            root / "raw_uci" / "letter/letter-recognition.data", header=None, names=["letter"] + names
        )
        return frame[names], frame["letter"], "letter", categorical, special
    if name == "avila":
        names = [f"F{j}" for j in range(1, 11)] + ["class"]
        parts = [
            pd.read_csv(path, header=None, names=names, skipinitialspace=True)
            for path in source_files(name, root)[:2]
        ]
        frame = pd.concat(parts, ignore_index=True)
        return frame[names[:-1]], frame["class"], "class", categorical, special
    if name == "htru2":
        names = [
            "profile_mean",
            "profile_stdev",
            "profile_skewness",
            "profile_kurtosis",
            "dm_mean",
            "dm_stdev",
            "dm_skewness",
            "dm_kurtosis",
            "class",
        ]
        frame = pd.read_csv(root / "raw_uci" / "htru2/HTRU_2.csv", header=None, names=names)
        return frame[names[:-1]], frame["class"], "class", categorical, special
    if name == "banknote":
        names = ["variance", "skewness", "curtosis", "entropy", "class"]
        frame = pd.read_csv(
            root / "raw_uci" / "banknote/data_banknote_authentication.txt", header=None, names=names
        )
        return frame[names[:-1]], frame["class"], "class", categorical, special

    labels = {
        "compas": "recid",
        "diabetic": "readmitted",
        "fico": "PoorRiskPerformance",
        "give": "SeriousDlqin2yrs",
    }
    frame = pd.read_csv(
        root / f"{name}.csv", low_memory=False, na_values=sorted(MISSING_TOKENS), keep_default_na=True
    )
    label = labels[name]
    if name == "diabetic":
        # IDs are nominal codes; strings, diagnosis codes, age/weight intervals and
        # medication states are categorical. Remaining integer measurements use Q10.
        for column in ("diag_1", "diag_2", "diag_3"):
            frame[column] = frame[column].map(diabetic_diagnosis_group).astype("string")
        categorical = set(frame.select_dtypes(exclude=np.number).columns) - {label}
        categorical.update({"admission_type_id", "discharge_disposition_id", "admission_source_id"})
    if name == "fico":
        # HELOC documentation defines -7, -8 and -9 as distinct special values.
        special = {column: [-9, -8, -7] for column in frame.columns if column != label}
    return frame.drop(columns=[label]), frame[label], label, categorical, special


class Encoder:
    def __init__(self, n: int):
        self.n = n
        self.columns: list[np.ndarray] = []
        self.specs: list[dict[str, Any]] = []
        self.seen: dict[bytes, tuple[int, np.ndarray]] = {}
        self.dropped = {"constant": 0, "duplicate": 0, "complement": 0, "empty_numeric": 0}

    def add(self, values: np.ndarray, spec: dict[str, Any]) -> None:
        values = np.asarray(values, dtype=np.uint8)
        if values.shape != (self.n,) or not np.isin(values, (0, 1)).all():
            raise ValueError("Attempted to add a non-binary predicate")
        count = int(values.sum())
        if count in (0, self.n):
            self.dropped["constant"] += 1
            return
        packed = np.packbits(values, bitorder="little")
        complement = np.packbits(1 - values, bitorder="little")
        key = min(packed.tobytes(), complement.tobytes())
        prior = self.seen.get(key)
        if prior is not None:
            _, existing = prior
            if np.array_equal(values, existing):
                self.dropped["duplicate"] += 1
                return
            if np.array_equal(values, 1 - existing):
                self.dropped["complement"] += 1
                return
        self.seen[key] = (len(self.columns), values)
        self.columns.append(values)
        self.specs.append(spec)


def encode_predictors(
    X: pd.DataFrame, categorical: set[str], special: dict[str, list[Any]]
) -> tuple[np.ndarray, list[dict], dict]:
    encoder = Encoder(len(X))
    per_source: dict[str, dict] = {}
    for column in X.columns:
        raw = X[column]
        info: dict[str, Any] = {
            "input_dtype": str(raw.dtype),
            "input_unique": int(raw.nunique(dropna=True)),
        }
        if column in categorical or not pd.api.types.is_numeric_dtype(raw):
            values = raw.astype("string").fillna("__MISSING__")
            levels = sorted(values.unique().tolist())
            info.update(kind="categorical", levels=levels)
            for level in levels:
                encoder.add(
                    (values == level).to_numpy(dtype=np.uint8),
                    {
                        "name": f"{column}=={level}",
                        "source": column,
                        "encoding": "category_equal",
                        "level": str(level),
                    },
                )
        else:
            numeric = pd.to_numeric(raw, errors="coerce").astype(float)
            missing = numeric.isna().to_numpy()
            if missing.any():
                encoder.add(
                    missing.astype(np.uint8),
                    {"name": f"{column}==MISSING", "source": column, "encoding": "missing"},
                )
            valid = ~missing
            matched_special = []
            for value in special.get(column, []):
                mask = valid & np.isclose(numeric.to_numpy(), float(value))
                if mask.any():
                    matched_special.append(value)
                    encoder.add(
                        mask.astype(np.uint8),
                        {
                            "name": f"{column}==SPECIAL({value})",
                            "source": column,
                            "encoding": "documented_special",
                            "level": value,
                        },
                    )
                    valid &= ~mask
            data = numeric.to_numpy()[valid]
            if not len(data):
                encoder.dropped["empty_numeric"] += 1
                info.update(kind="numeric", special_values=matched_special, thresholds=[])
                per_source[column] = info
                continue
            thresholds = []
            for decile, threshold in zip(
                range(10, 100, 10), np.quantile(data, DECILES, method="linear")
            ):
                threshold = float(threshold)
                if any(threshold == item["threshold"] for item in thresholds):
                    continue
                values = valid & (numeric.to_numpy() <= threshold)
                before = len(encoder.columns)
                spec = {
                    "name": f"{column}<=q{decile}({threshold:.12g})",
                    "source": column,
                    "encoding": "numeric_decile_le",
                    "decile": decile,
                    "threshold": threshold,
                }
                encoder.add(values.astype(np.uint8), spec)
                if len(encoder.columns) > before:
                    thresholds.append({"decile": decile, "threshold": threshold})
            info.update(
                kind="numeric",
                non_missing_non_special=int(valid.sum()),
                missing=int(missing.sum()),
                special_values=matched_special,
                thresholds=thresholds,
            )
        per_source[column] = info
    if not encoder.columns:
        raise ValueError("No nonconstant predictor remains")
    return (
        np.column_stack(encoder.columns),
        encoder.specs,
        {"per_source": per_source, "dropped": encoder.dropped},
    )


def encode_labels(y: pd.Series) -> tuple[np.ndarray, dict[str, int]]:
    values = y.astype("string").fillna("__MISSING__")
    levels = sorted(values.unique().tolist())
    mapping = {str(value): index for index, value in enumerate(levels)}
    encoded = values.map(mapping).to_numpy(dtype=np.int32)
    return encoded, mapping
