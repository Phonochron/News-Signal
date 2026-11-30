"""Article analysis, comparison, robustness, and batch views."""

from pathlib import Path

import pandas as pd
import streamlit as st

from app.batch import MAX_ARTICLES, MAX_CSV_MIB, batch_results, read_articles
from app.inference import (
    UNSUPPORTED, UNSUPPORTED_LABEL, linear_terms, load_classical, load_lstm, predict_models,
)
from app.text import MAX_ARTICLE_LENGTH, article_inputs, full_article, stress_inputs


EXAMPLE_TITLE = "City council opens consultation on evening bus service"
EXAMPLE_BODY = (
    "The city council published a draft plan to expand evening bus service after "
    "a public meeting on Tuesday. Residents can submit comments through the end "
    "of the month. The transport committee will review the responses before voting.\n\n"
    "The proposal would add three evening departures on weekdays. Staff will publish "
    "ridership estimates and operating costs before the next council meeting."
)

cached_classical = st.cache_resource(show_spinner="Memuat model utama…")(load_classical)
cached_lstm = st.cache_resource(show_spinner="Memuat LSTM untuk perbandingan…")(load_lstm)


def article_fields(prefix: str) -> tuple[str, str]:
    title = st.text_input(
        "Judul", key=f"{prefix}_title", placeholder="Masukkan judul berbahasa Inggris"
    )
    body = st.text_area(
        "Isi artikel",
        key=f"{prefix}_body",
        placeholder="Tempel isi artikel berbahasa Inggris",
        height=160,
        max_chars=MAX_ARTICLE_LENGTH,
    )
    return title, body


def predict_labels(
    run_dir: Path, metadata: dict, inputs: dict[str, str], all_models: bool = False
) -> pd.DataFrame:
    label_names = {int(key): name for key, name in metadata["label_names"].items()}
    label_names[UNSUPPORTED] = UNSUPPORTED_LABEL
    selected = metadata["selected_model"]
    lstm = cached_lstm(run_dir) if all_models or selected == "LSTM" else None
    predictions = predict_models(
        (cached_classical(run_dir), lstm), inputs, metadata["lstm"]["threshold"],
        model_names=None if all_models else [selected],
    )
    return predictions.map(label_names.__getitem__)


def prediction_cards(predictions: pd.DataFrame, selected_model: str) -> None:
    selected = predictions.loc[selected_model]
    st.subheader("Ringkasan prediksi")
    st.caption(f"Model utama berdasarkan F1 validation · {selected_model}")
    for index, (column, (part, label)) in enumerate(zip(st.columns(len(selected)), selected.items())):
        tone = "unknown" if label == UNSUPPORTED_LABEL else label.lower()
        with column.container(key=f"ns_result_{tone}_{index}"):
            st.metric(part, "—" if tone == "unknown" else label, border=True)
            if tone == "unknown":
                st.caption(UNSUPPORTED_LABEL)
    supported = selected[selected.ne(UNSUPPORTED_LABEL)]
    if len(supported) != len(selected):
        st.warning("Kosakata model tidak mengenali kata pada bagian yang belum bisa dianalisis.")
    if supported.nunique() > 1:
        st.info("Prediksi model utama berubah sesuai teks yang dianalisis.")


def download_results(report: pd.DataFrame, selected_model: str, run_dir: Path, mode: str) -> None:
    export = report.copy()
    export.insert(0, "Model utama", export.index == selected_model)
    export.insert(0, "Run", run_dir.name)
    download_csv("Unduh hasil CSV", export.to_csv(), f"news-signal-{mode}.csv")


def download_csv(label: str, contents: str, filename: str) -> None:
    st.download_button(
        label,
        contents.encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        on_click="ignore",
    )


def show_stress_result(
    inputs: dict[str, str], predictions: pd.DataFrame, selected_model: str, run_dir: Path
) -> None:
    comparable = predictions.ne(UNSUPPORTED_LABEL)
    comparable.loc[~comparable["Artikel lengkap"], :] = False
    changes = predictions.ne(predictions["Artikel lengkap"], axis="index") & comparable
    selected = predictions.loc[selected_model]
    summary = selected.to_frame("Prediksi").rename_axis("Variasi")
    summary["Berubah dari artikel lengkap"] = changes.loc[selected_model].map(
        {True: "Ya", False: "—"}
    ).where(comparable.loc[selected_model], "Tidak tersedia")
    st.subheader("Uji ketahanan prediksi")
    st.caption(f"Setiap variasi dibandingkan dengan artikel lengkap · {selected_model}")
    st.dataframe(summary, width="stretch")

    with st.expander("Teks yang diuji"):
        st.caption("Teks setelah preprocessing yang diterima model.")
        for name, text in inputs.items():
            st.markdown(f"**{name}**")
            st.code(text, language=None, wrap_lines=True)
    report = predictions.assign(**{"Jumlah variasi berubah": changes.sum(axis="columns")})
    if len(predictions) > 1:
        with st.expander("Prediksi kelima model"):
            st.dataframe(report, width="stretch")
    download_results(report, selected_model, run_dir, "uji-ketahanan")


def show_single_article(run_dir: Path, metadata: dict) -> None:
    result_key = f"article_result:{run_dir.name}"
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.subheader("Masukkan artikel")
        use_example = st.button("Isi contoh fiktif")
    if use_example:
        st.session_state["article_title"] = EXAMPLE_TITLE
        st.session_state["article_body"] = EXAMPLE_BODY
        st.session_state.pop(result_key, None)

    with st.form("article"):
        title, body = article_fields("article")
        all_models = st.checkbox(
            "Sertakan prediksi kelima model", help="Menampilkan perbandingan dan menambah waktu analisis."
        )
        with st.container(horizontal=True):
            submitted = st.form_submit_button("Analisis artikel", type="primary")
            stress = st.form_submit_button("Uji ketahanan")

    if submitted or stress:
        st.session_state.pop(result_key, None)
        try:
            inputs = stress_inputs(title, body) if stress else article_inputs(title, body)
            if stress and len(inputs) == 1:
                raise ValueError("Tambahkan isi atau judul agar ada variasi teks yang bisa diuji.")
        except ValueError as error:
            st.warning(str(error))
            return
        predictions = predict_labels(run_dir, metadata, inputs, all_models)
        st.session_state[result_key] = inputs, predictions, stress

    if result_key not in st.session_state:
        return
    inputs, predictions, stress = st.session_state[result_key]
    selected_model = metadata["selected_model"]
    if stress:
        show_stress_result(inputs, predictions, selected_model, run_dir)
        return
    prediction_cards(predictions, selected_model)
    if len(predictions) > 1:
        with st.expander("Prediksi kelima model"):
            st.dataframe(predictions, width="stretch")
    download_results(predictions, selected_model, run_dir, "analisis")


def show_comparison(run_dir: Path, metadata: dict) -> None:
    result_key = f"comparison_result:{run_dir.name}"
    with st.form("comparison"):
        original, edited = st.columns(2)
        with original:
            st.subheader("Versi asli")
            original_fields = article_fields("original")
        with edited:
            st.subheader("Versi edit")
            edited_fields = article_fields("edited")
        all_models = st.checkbox(
            "Sertakan prediksi kelima model", help="Menampilkan perbandingan dan menambah waktu analisis."
        )
        submitted = st.form_submit_button("Bandingkan versi", type="primary")

    selected_model = metadata["selected_model"]
    if submitted:
        st.session_state.pop(result_key, None)
        inputs = {}
        for version, fields in (("Versi asli", original_fields), ("Versi edit", edited_fields)):
            try:
                inputs[version] = full_article(*fields)
            except ValueError as error:
                st.warning(f"{version}. {error}")
                return
        predictions = predict_labels(run_dir, metadata, inputs, all_models)
        terms = linear_terms(cached_classical(run_dir), inputs, selected_model)
        same_text = inputs["Versi asli"] == inputs["Versi edit"]
        st.session_state[result_key] = predictions, terms, same_text

    if result_key not in st.session_state:
        return
    predictions, terms, same_text = st.session_state[result_key]
    prediction_cards(predictions, selected_model)
    if same_text:
        st.info("Kedua versi menghasilkan teks yang sama setelah preprocessing.")
    changed = predictions["Versi asli"].ne(predictions["Versi edit"])
    comparable = predictions.ne(UNSUPPORTED_LABEL).all(axis="columns")
    change = changed.map({True: "Ya", False: "Tidak"}).where(comparable, "Tidak tersedia")
    report = predictions.assign(**{"Label berubah": change})
    st.dataframe(report, width="stretch")
    if not terms.empty:
        with st.expander("Istilah yang memengaruhi skor"):
            st.caption("Kontribusi terbesar pada tiap versi. Tanda menunjukkan arah skor model.")
            st.dataframe(terms.round(4), hide_index=True, width="stretch")
    download_results(report, selected_model, run_dir, "perbandingan")


def show_batch(run_dir: Path, metadata: dict) -> None:
    result_key = f"batch_result:{run_dir.name}"
    sample = 'title,text\n"City council meets","Officials discussed the local budget."\n'
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.subheader("Unggah artikel")
        download_csv("Unduh contoh CSV", sample, "news-signal-contoh.csv")
    st.caption(
        f"Gunakan kolom title dan text. Maksimal {MAX_ARTICLES} artikel dan {MAX_CSV_MIB} MB."
    )
    with st.form("batch"):
        uploaded = st.file_uploader("Unggah CSV artikel", type=["csv"], max_upload_size=MAX_CSV_MIB)
        submitted = st.form_submit_button("Analisis CSV", type="primary")

    if submitted:
        st.session_state.pop(result_key, None)
        if uploaded is None:
            st.warning("Unggah file CSV terlebih dahulu.")
            return
        try:
            rows = read_articles(uploaded.getvalue())
        except ValueError as error:
            st.warning(str(error))
            return

        model_names = pd.read_csv(run_dir / "validation_metrics.csv", usecols=["Model"])["Model"]
        with st.spinner("Menganalisis artikel dari CSV…"):
            report = batch_results(
                rows,
                model_names.tolist(),
                metadata["selected_model"],
                lambda inputs: predict_labels(run_dir, metadata, inputs, all_models=True),
            )
        st.session_state[result_key] = uploaded.name, report

    if result_key not in st.session_state:
        return
    filename, report = st.session_state[result_key]
    completed = int(report["Status"].eq("Selesai").sum())
    selected_model = metadata["selected_model"]
    st.subheader("Hasil batch CSV")
    st.text(f"File yang dianalisis: {filename}")
    st.caption(
        f"{completed} dari {len(report)} artikel dianalisis · Model utama: {selected_model}"
    )
    st.dataframe(report, width="stretch")
    export = report.copy()
    export.insert(0, "Model utama", selected_model)
    export.insert(0, "Run", run_dir.name)
    download_csv("Unduh hasil CSV", export.to_csv(), "news-signal-batch.csv")


def show_analysis(run_dir: Path, metadata: dict) -> None:
    with st.container(key="analysis_modes"):
        mode = st.radio(
            "Mode analisis", ("Satu artikel", "Bandingkan dua versi", "Batch CSV"), horizontal=True
        )
    if mode == "Bandingkan dua versi":
        show_comparison(run_dir, metadata)
    elif mode == "Batch CSV":
        show_batch(run_dir, metadata)
    else:
        show_single_article(run_dir, metadata)
