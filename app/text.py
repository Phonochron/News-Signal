"""Text preparation shared by training and the web demo."""

import re


MAX_ARTICLE_LENGTH = 50_000


def normalize_text(text: str) -> str:
    text = re.sub(r"https?://\S+|www\.\S+", " ", text.lower())
    text = re.sub(r"\breuters\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def article_inputs(title: str, body: str) -> dict[str, str]:
    if len(title) + len(body) > MAX_ARTICLE_LENGTH:
        raise ValueError("Judul dan isi dapat memuat hingga 50.000 karakter gabungan.")

    parts = {"Judul": normalize_text(title), "Isi": normalize_text(body)}
    inputs = {name: text for name, text in parts.items() if text}
    if not inputs:
        raise ValueError("Masukkan judul atau isi artikel yang memuat kata atau angka.")
    if len(inputs) == 2:
        inputs["Judul + isi"] = f'{inputs["Judul"]} {inputs["Isi"]}'
    return inputs


def full_article(title: str, body: str) -> str:
    inputs = article_inputs(title, body)
    return inputs.get("Judul + isi") or next(iter(inputs.values()))


def stress_inputs(title: str, body: str) -> dict[str, str]:
    parts = article_inputs(title, body)
    original = parts.get("Judul + isi") or next(iter(parts.values()))
    words = original.split()
    opening = re.split(r"\n\s*\n", body.strip(), maxsplit=1)[0]
    variants = {
        "Isi tanpa judul": parts.get("Isi", ""),
        "Paragraf pembuka": normalize_text(opening),
        "50 kata awal": " ".join(words[:50]),
        "Tanpa 50 kata awal": " ".join(words[50:]),
    }
    inputs = {"Artikel lengkap": original}
    for name, text in variants.items():
        if text and text not in inputs.values():
            inputs[name] = text
    return inputs
