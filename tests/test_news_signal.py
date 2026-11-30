"""Regression checks for the shipped News Signal model and application."""

import ast
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from app.analysis_view import predict_labels
from app.batch import batch_results, read_articles
from app.inference import REQUIRED_FILES, UNSUPPORTED, find_run, load_classical, load_models, predict_models
from app.text import normalize_text


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "app" / "demo_artifacts"


class NewsSignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_dir = find_run(BUNDLE)
        cls.metadata = json.loads((cls.run_dir / "run.json").read_text(encoding="utf-8"))
        cls.selected = cls.metadata["selected_model"]
        cls.classical = load_classical(cls.run_dir)

    def test_unknown_text_has_no_label(self):
        result = predict_models(
            (self.classical, None), {"unknown": "qxzvknrpt"}, 0.5, [self.selected]
        )
        self.assertEqual(result.loc[self.selected, "unknown"], UNSUPPORTED)

    def test_single_analysis_loads_lstm_only_on_request(self):
        known = {"text": normalize_text("The city council published its transportation budget.")}
        with patch("app.analysis_view.cached_lstm", side_effect=AssertionError("LSTM must stay lazy")):
            result = predict_labels(self.run_dir, self.metadata, known)
        self.assertEqual(result.index.tolist(), [self.selected])
        self.assertIn(result.iloc[0, 0], {"REAL", "HOAX"})

    def test_batch_recovers_valid_rows_after_oversized_field(self):
        rows = read_articles(
            b"title,text\nLong," + b"x" * 131_073
            + b"\nCouncil,The council announced a public meeting.\nqxzvknrpt,\n"
        )
        names = list(self.classical["models"])
        label_names = {0: "REAL", 1: "HOAX", -1: "Teks belum bisa dianalisis"}

        def predict(inputs):
            return predict_models((self.classical, None), inputs, 0.5, names).map(label_names.__getitem__)

        report = batch_results(rows, names, self.selected, predict)
        self.assertEqual(report["Status"].tolist(), ["Perlu perbaikan", "Selesai", "Perlu perbaikan"])
        self.assertIn("50.000", report.loc[1, "Keterangan"])
        self.assertIn("kosakata", report.loc[3, "Keterangan"])
        self.assertEqual(report.index.tolist(), [1, 2, 3])
        self.assertEqual(report.loc[2, "Prediksi utama"], report.loc[2, self.selected])

    def test_corrupt_run_falls_back_to_bundled_model(self):
        with TemporaryDirectory() as temp:
            local = Path(temp)
            damaged = local / self.run_dir.name
            copytree(self.run_dir, damaged)
            metadata = dict(self.metadata)
            hashes = {}
            for name in REQUIRED_FILES[1:]:
                with (damaged / name).open("rb") as artifact:
                    hashes[name] = file_digest(artifact, "sha256").hexdigest()
            metadata["artifact_sha256"] = hashes
            (damaged / "run.json").write_text(json.dumps(metadata), encoding="utf-8")
            self.assertEqual(find_run(local, BUNDLE), damaged)
            with (damaged / "classical_models.joblib").open("ab") as artifact:
                artifact.write(b"corrupt")
            self.assertEqual(find_run(local, BUNDLE), self.run_dir)

    def test_web_matches_notebook_predictions(self):
        import tensorflow as tf

        classical, lstm = load_models(self.run_dir)
        notebook = json.loads(
            (ROOT / "notebooks/02_model_evaluation.ipynb").read_text(encoding="utf-8")
        )
        cell = next(cell for cell in notebook["cells"] if cell["id"] == "validation")
        function = ast.parse("".join(cell["source"])).body[0]
        scope = {"tfidf": classical["tfidf"], "classical_models": classical["models"], "lstm": lstm, "tf": tf}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "notebook", "exec"), scope)
        inputs = {"title": "city council meeting", "body": "the council published a draft budget"}
        expected = scope["predict_models"](pd.Series(inputs))
        actual = predict_models((classical, lstm), inputs, self.metadata["lstm"]["threshold"])
        for name, prediction in expected.items():
            self.assertEqual(actual.loc[name].tolist(), prediction.tolist())

    def test_app_marks_unsupported_title(self):
        app = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=120).run()
        app.text_input(key="article_title").set_value("qxzvknrpt")
        next(button for button in app.button if button.label == "Analisis artikel").click()
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("kosakata model" in warning.value.lower() for warning in app.warning))
        self.assertTrue(any(metric.label == "Judul" and metric.value == "—" for metric in app.metric))


if __name__ == "__main__":
    unittest.main()
