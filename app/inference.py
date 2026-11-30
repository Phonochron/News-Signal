"""Load and use the evaluation notebook's model artifacts."""

from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
from pickle import UnpicklingError
from stat import S_ISREG
from zipfile import is_zipfile

import joblib
import pandas as pd


REQUIRED_FILES = (
    "run.json",
    "classical_models.joblib",
    "lstm.keras",
    "validation_metrics.csv",
    "test_metrics.csv",
    "confusion_matrix.png",
    "test_errors.csv",
)
UNSUPPORTED = -1
UNSUPPORTED_LABEL = "Teks belum bisa dianalisis"


@lru_cache(maxsize=16)
def _valid_run(marker: Path, file_stats: tuple[tuple[int, int], ...]) -> bool:
    if any(size == 0 for size, _ in file_stats):
        return False
    try:
        metadata = json.loads(marker.read_text(encoding="utf-8"))
        folder = marker.parent
        selected = metadata["selected_model"]
        if metadata["run_id"] != folder.name or metadata["label_names"] != {"0": "REAL", "1": "HOAX"}:
            return False
        if not 0 <= metadata["lstm"]["threshold"] <= 1 or metadata["split_sizes"]["Test"] < 1:
            return False

        for name in ("validation_metrics.csv", "test_metrics.csv"):
            metrics = pd.read_csv(folder / name)
            if selected not in set(metrics["Model"]):
                return False
            columns = ["Accuracy", "Precision", "Recall", "F1"]
            if not metrics[columns].apply(pd.to_numeric).notna().all().all():
                return False
            if name == "test_metrics.csv" and "Selected" not in metrics:
                return False
        pd.read_csv(folder / "test_errors.csv", usecols=["Title", "Excerpt", "Actual", "Predicted"])
        if not is_zipfile(folder / "lstm.keras"):
            return False
        with (folder / "confusion_matrix.png").open("rb") as image:
            if image.read(8) != b"\x89PNG\r\n\x1a\n":
                return False

        hashes = metadata.get("artifact_sha256")
        if hashes is None:
            classical = load_classical(folder)
            if "tfidf" not in classical or selected not in {*classical["models"], "LSTM"}:
                return False
        else:
            if set(hashes) != set(REQUIRED_FILES) - {"run.json"}:
                return False
            for name, expected in hashes.items():
                with (folder / name).open("rb") as artifact:
                    if file_digest(artifact, "sha256").hexdigest() != expected:
                        return False
    except (OSError, ValueError, KeyError, TypeError, EOFError, UnpicklingError, AttributeError, ImportError):
        return False
    return True


def find_run(*artifact_roots: Path) -> Path:
    for artifact_root in artifact_roots:
        for marker in sorted(artifact_root.glob("*/run.json"), reverse=True):
            run_dir = marker.parent
            try:
                stats = [(run_dir / name).stat() for name in REQUIRED_FILES]
            except OSError:
                continue
            if not all(S_ISREG(stat.st_mode) for stat in stats):
                continue
            signature = tuple((stat.st_size, stat.st_mtime_ns) for stat in stats)
            if _valid_run(marker, signature):
                return run_dir
    raise FileNotFoundError("Run model yang valid belum tersedia. Jalankan semua sel di notebook 02.")


def load_classical(run_dir: Path):
    return joblib.load(run_dir / "classical_models.joblib")


def load_lstm(run_dir: Path):
    from tensorflow import keras

    return keras.models.load_model(run_dir / "lstm.keras", compile=False)


def load_models(run_dir: Path):
    lstm = load_lstm(run_dir)
    return load_classical(run_dir), lstm


def predict_models(
    models, inputs: dict[str, str], threshold: float, model_names: list[str] | None = None
) -> pd.DataFrame:
    classical, lstm = models
    names = list(classical["models"]) + ["LSTM"] if model_names is None else model_names
    report = pd.DataFrame(UNSUPPORTED, index=names, columns=list(inputs)).rename_axis("Model")
    features = classical["tfidf"].transform(list(inputs.values()))
    supported = features.getnnz(axis=1) > 0
    supported_names = [name for name, valid in zip(inputs, supported) if valid]
    if not supported_names:
        return report

    for name in names:
        if name != "LSTM":
            report.loc[name, supported_names] = classical["models"][name].predict(features[supported])
    if "LSTM" in names:
        from tensorflow import constant, string

        texts = [inputs[name] for name in supported_names]
        probabilities = lstm(constant(texts, dtype=string), training=False).numpy().ravel()
        report.loc["LSTM", supported_names] = (probabilities >= threshold).astype(int)
    return report


def linear_terms(classical, inputs: dict[str, str], model_name: str) -> pd.DataFrame:
    model = classical["models"].get(model_name)
    if model is None or not hasattr(model, "coef_"):
        return pd.DataFrame()

    vectorizer = classical["tfidf"]
    feature_names = vectorizer.get_feature_names_out()
    features = vectorizer.transform(list(inputs.values()))
    rows = []
    for version, vector in zip(inputs, features):
        contributions = vector.data * model.coef_[0, vector.indices]
        strongest = sorted(
            zip(vector.indices, contributions), key=lambda term: abs(term[1]), reverse=True
        )[:5]
        for index, contribution in strongest:
            rows.append({
                "Versi": version,
                "Istilah": feature_names[index],
                "Kontribusi": contribution,
                "Arah skor": "HOAX" if contribution > 0 else "REAL",
            })
    return pd.DataFrame(rows)
