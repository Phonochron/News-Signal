"""Local Streamlit interface for New Signal."""

import json
from pathlib import Path
import sys

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
STYLES = Path(__file__).resolve().parent / "assets" / "news_signal.css"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analysis_view import show_analysis
from app.inference import find_run


def show_header() -> None:
    st.html(STYLES)
    st.html("""
        <section class="ns-hero" aria-labelledby="ns-title">
          <div class="ns-hero-copy">
            <h1 id="ns-title">New <em>Signal</em></h1>
            <p>Lihat bagaimana perubahan judul dan isi berita berbahasa Inggris
              memengaruhi prediksi.</p>
          </div>
          <div class="ns-signal" aria-hidden="true">
            <div class="ns-signal-track">
              <span style="--amplitude:15%"></span>
              <span style="--amplitude:28%"></span>
              <span style="--amplitude:20%"></span>
              <span style="--amplitude:45%"></span>
              <span style="--amplitude:34%"></span>
              <span style="--amplitude:64%"></span>
              <span style="--amplitude:82%"></span>
              <span style="--amplitude:52%"></span>
              <span style="--amplitude:66%"></span>
              <span style="--amplitude:38%"></span>
              <span style="--amplitude:26%"></span>
              <span style="--amplitude:35%"></span>
              <span style="--amplitude:14%"></span>
            </div>
          </div>
        </section>
    """)
    st.caption("Prediksi didasarkan pada pola teks. Untuk memeriksa klaim, gunakan sumber independen.")


def show_evaluation(run_dir: Path, metadata: dict) -> None:
    validation = pd.read_csv(run_dir / "validation_metrics.csv")
    test = pd.read_csv(run_dir / "test_metrics.csv")
    name = metadata["selected_model"]
    validation_f1 = validation.set_index("Model").loc[name, "F1"]
    test_f1 = test.set_index("Model").loc[name, "F1"]

    st.subheader(f"Model terpilih · {name}")
    st.caption("Model dipilih berdasarkan F1 validation. F1 di sini dihitung untuk kelas HOAX.")
    columns = st.columns(3)
    columns[0].metric("F1 validation", f"{validation_f1:.4f}", border=True)
    columns[1].metric("F1 test", f"{test_f1:.4f}", border=True)
    columns[2].metric("Artikel test", f'{metadata["split_sizes"]["Test"]:,}', border=True)
    st.caption("Skor di atas mengukur performa run aktif pada ISOT.")

    metrics, matrix = st.columns([3, 2], gap="medium")
    with metrics:
        st.subheader("Hasil test")
        st.dataframe(test.drop(columns="Selected").round(4), hide_index=True, width="stretch")
        with st.expander("Hasil validation"):
            st.dataframe(validation.round(4), hide_index=True, width="stretch")
    with matrix:
        st.subheader("Confusion matrix")
        st.image(
            (run_dir / "confusion_matrix.png").read_bytes(),
            caption=f"Label dataset dan prediksi {name} pada test",
            width="stretch",
        )

    show_external_evaluation()
    show_errors(run_dir)


def show_external_evaluation() -> None:
    with st.container(key="ns_external_evaluation"):
        st.subheader("Evaluasi lintas dataset")
        st.caption("Hasil Linear SVM dari eksperimen di notebook. F1 dihitung untuk kelas HOAX.")
        isot, coaid = st.columns(2)
        isot.metric("ISOT · 5.824 artikel", "0,9909", border=True)
        coaid.metric("CoAID · 294 artikel", "0,4170", border=True)
        st.markdown(
            "F1 turun pada sampel berita kesehatan CoAID yang berasal dari sumber dan periode "
            "berbeda. Hasil tinggi di ISOT belum menunjukkan bahwa model bekerja sama baiknya "
            "pada berita dari sumber lain."
        )


def show_errors(run_dir: Path) -> None:
    errors = pd.read_csv(run_dir / "test_errors.csv", keep_default_na=False)
    st.subheader("Jelajahi kesalahan model")
    direction = st.selectbox("Jenis salah prediksi", ("Semua", "REAL → HOAX", "HOAX → REAL"))
    filtered = errors
    if direction != "Semua":
        actual, predicted = direction.split(" → ")
        filtered = errors.loc[errors["Actual"].eq(actual) & errors["Predicted"].eq(predicted)]
    st.caption(f"{len(filtered)} dari {len(errors)} kesalahan berdasarkan label dataset test.")
    st.dataframe(
        filtered.rename(columns={
            "Title": "Judul",
            "Excerpt": "Kutipan",
            "Actual": "Label dataset",
            "Predicted": "Prediksi",
        }),
        column_config={"Kutipan": st.column_config.TextColumn(width="large")},
        hide_index=True,
        width="stretch",
    )


def main() -> None:
    st.set_page_config(page_title="New Signal", layout="centered")
    show_header()

    try:
        run_dir = find_run(ROOT / "artifacts", ROOT / "app" / "demo_artifacts")
        metadata = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        st.error(str(error))
        return

    analysis, evaluation = st.tabs(["Analisis Artikel", "Evaluasi Model"])
    with analysis:
        show_analysis(run_dir, metadata)
    with evaluation:
        show_evaluation(run_dir, metadata)


if __name__ == "__main__":
    main()
