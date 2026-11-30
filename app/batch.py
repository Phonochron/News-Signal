"""Read article CSVs and keep batch predictions aligned with their records."""

from collections.abc import Callable
import csv
from io import StringIO

import pandas as pd

from app.inference import UNSUPPORTED_LABEL
from app.text import full_article


MAX_CSV_MIB = 1
MAX_CSV_BYTES = MAX_CSV_MIB * 1024**2
MAX_ARTICLES = 100
BATCH_SIZE = 16
csv.field_size_limit(MAX_CSV_BYTES)


def read_articles(data: bytes) -> list[tuple[str, str]]:
    if len(data) > MAX_CSV_BYTES:
        raise ValueError(f"Ukuran CSV maksimal {MAX_CSV_MIB} MB.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("Simpan CSV dengan encoding UTF-8.") from error

    rows = []
    try:
        reader = csv.reader(StringIO(text, newline=""), strict=True)
        columns = [name.strip().lower() for name in next(reader, [])]
        if not {"title", "text"}.issubset(columns):
            raise ValueError("CSV harus memuat kolom title dan text dengan pemisah koma.")
        if columns.count("title") != 1 or columns.count("text") != 1:
            raise ValueError("Kolom title dan text masing-masing harus muncul satu kali.")
        title_index, text_index = columns.index("title"), columns.index("text")
        for values in reader:
            if not values:
                continue
            row_number = len(rows) + 1
            if row_number > MAX_ARTICLES:
                raise ValueError(f"CSV dapat memuat hingga {MAX_ARTICLES} artikel.")
            if len(values) != len(columns):
                raise ValueError(f"Jumlah kolom pada baris data {row_number} tidak sesuai header.")
            rows.append((values[title_index], values[text_index]))
    except csv.Error as error:
        raise ValueError(
            "CSV tidak dapat dibaca. Periksa tanda kutip dan panjang kolom."
        ) from error
    if not rows:
        raise ValueError("CSV belum berisi artikel. Tambahkan data setelah header.")
    return rows


def batch_results(
    rows: list[tuple[str, str]],
    model_names: list[str],
    selected_model: str,
    predict: Callable[[dict[str, str]], pd.DataFrame],
) -> pd.DataFrame:
    report = pd.DataFrame(
        "",
        index=pd.RangeIndex(1, len(rows) + 1, name="Baris data"),
        columns=["Status", "Prediksi utama", *model_names, "Keterangan"],
    )
    inputs = {}
    for row_number, (title, body) in enumerate(rows, start=1):
        try:
            inputs[str(row_number)] = full_article(title, body)
        except ValueError as error:
            report.loc[row_number, ["Status", "Keterangan"]] = ["Perlu perbaikan", str(error)]

    valid_rows = list(inputs.items())
    for start in range(0, len(valid_rows), BATCH_SIZE):
        labels = predict(dict(valid_rows[start:start + BATCH_SIZE])).T
        labels.index = labels.index.astype(int)
        unsupported = labels.index[labels[selected_model].eq(UNSUPPORTED_LABEL)]
        report.loc[unsupported, ["Status", "Keterangan"]] = [
            "Perlu perbaikan", "Tidak ada kata yang dikenali kosakata model."
        ]
        supported = labels.loc[~labels.index.isin(unsupported)]
        report.loc[supported.index, "Status"] = "Selesai"
        report.loc[supported.index, "Prediksi utama"] = supported[selected_model]
        report.loc[supported.index, model_names] = supported[model_names]
    return report
