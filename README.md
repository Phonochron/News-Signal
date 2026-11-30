# New Signal

Proyek NLP untuk membandingkan lima model yang mengklasifikasikan artikel berbahasa Inggris sebagai **HOAX** atau **REAL** berdasarkan label dataset. Prediksi menunjukkan pola yang dipelajari dari data. Kebenaran klaim tetap perlu diperiksa melalui sumber independen.

## Struktur

```text
data/
  Fake.csv          Artikel berlabel HOAX (1)
  True.csv          Artikel berlabel REAL (0)
notebooks/          Eksplorasi, training, dan evaluasi di Jupyter
  01_dataset_audit.ipynb
  02_model_evaluation.ipynb
app/                Web New Signal dan preprocessing teks bersama
  demo_artifacts/   Artefak terlatih untuk menjalankan demo
  requirements.txt  Dependensi inference dan Streamlit
artifacts/          Model dan hasil evaluasi dari run lokal
requirements.txt    Dependensi notebook dan web
.gitignore          File lokal yang diabaikan Git
```

Kedua CSV berisi kolom `title`, `text`, `subject`, dan `date`. Judul dan isi akan dipakai sebagai input model. Subjek dan tanggal digunakan untuk audit.

### Sumber data

Nama file dan jumlah rekaman cocok dengan [deskripsi ISOT Fake News Dataset](https://onlineacademiccommunity.uvic.ca/isot/wp-content/uploads/sites/7295/2023/02/ISOT_Fake_News_Dataset_ReadMe.pdf) dari University of Victoria. Baca [halaman dataset ISOT](https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/) untuk sumber asli. Dokumentasi tersebut belum memberi keterangan eksplisit tentang lisensi distribusi ulang artikel.

Notebook 02 juga menyediakan uji lintas dataset menggunakan [snapshot CoAID 05-01-2020 dari Cui dan Lee](https://github.com/cuilimeng/CoAID/tree/master/05-01-2020). Untuk mengulang uji ini, tempatkan `NewsFakeCOVID-19.csv` dan `NewsRealCOVID-19.csv` dari snapshot tersebut di `data/external/coaid/`. File eksternal diabaikan Git.

## Lingkungan lokal

Gunakan Python 3.11. Dari folder proyek di PowerShell, jalankan perintah berikut untuk menyiapkan JupyterLab.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Buka [01 · Dataset Audit](notebooks/01_dataset_audit.ipynb) untuk melihat hasil audit, lalu [02 · Model Training & Evaluation](notebooks/02_model_evaluation.ipynb) untuk mengikuti preprocessing, training lima model, dan evaluasi. Pilih **Run All Cells** untuk mengulang notebook. Keduanya membaca CSV langsung dari `data/`.

Notebook 02 menyimpan metrik dan confusion matrix untuk dilihat langsung. Menjalankan semua sel juga menghasilkan `artifacts/<run-id>/` berisi model, laporan, contoh kesalahan pada test, dan `run.json`. Folder artefak lokal diabaikan Git.

Pada run dengan pembagian berdasarkan grup isi, Linear SVM terpilih dengan **F1 validation 0,9909**. Pada 5.824 artikel test ISOT, akurasinya **99,16%** dan F1 kelas HOAX **0,9909**. Artikel dengan isi identik setelah normalisasi berada dalam split yang sama.

Pada **294 artikel CoAID** yang lolos penyaringan, model yang sama mendapat **akurasi 43,88%**, **F1 HOAX 0,4170**, dan **macro F1 0,4380**. Uji lintas dataset ini menunjukkan bahwa performa tinggi di ISOT belum terbawa ke sampel berita kesehatan dengan periode dan sumber berbeda.

## Demo lokal · New Signal

Jalankan dari folder proyek setelah dependensi terpasang.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Web memuat run lengkap terbaru dari `artifacts/`. Instalasi yang belum menghasilkan run lokal memakai model bawaan di `app/demo_artifacts/`. Di **Analisis Artikel**, pakai contoh fiktif atau masukkan judul dan isi berbahasa Inggris.

- **Satu artikel** membandingkan prediksi judul, isi, dan gabungannya. Klik **Uji ketahanan** untuk mencoba variasi otomatis, melihat teks yang diuji, dan mengecek perubahan label.
- **Bandingkan dua versi** memperlihatkan perubahan label tiap model dan istilah yang berpengaruh pada model linear terpilih.
- **Batch CSV** menganalisis hingga 100 artikel dari file UTF-8 berpemisah koma, dengan kolom `title` dan `text` serta ukuran maksimal 1 MB. Unduh contoh CSV dari aplikasi. Hasil memuat nomor baris data, prediksi tiap model, dan alasan jika artikel perlu diperbaiki.
- **Unduh hasil CSV** menyimpan prediksi yang ditampilkan beserta ID run dan penanda model utama. Untuk analisis tunggal, uji ketahanan, dan perbandingan versi, centang **Sertakan prediksi kelima model** untuk menjalankan model pembanding.
- **Evaluasi Model** memuat metrik, confusion matrix, dan kasus salah prediksi yang bisa difilter berdasarkan arah kesalahannya.

Bagian teks yang tidak punya fitur dalam kosakata TF-IDF menampilkan status **Teks belum bisa dianalisis**. Pada batch, status tersebut tercatat di keterangan baris.

## Pengujian regresi

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Konfigurasi Cloud

Pada Streamlit Community Cloud, pilih `app/streamlit_app.py` sebagai main file dan Python **3.11** di **Advanced settings**. Dependensi web ada di `app/requirements.txt`. Model bawaan sudah terlatih dan bisa dimuat oleh demo tanpa menjalankan notebook.

## Urutan pengerjaan

1. Audit dataset di **01 · Dataset Audit**. Periksa label, kelengkapan artikel, duplikat persis, cakupan tanggal, dan petunjuk bias sumber.
2. Bersihkan data, bagi grup isi secara stratified dengan target 70/15/15, dan latih baseline TF-IDF + Naive Bayes.
3. Bandingkan baseline dengan Logistic Regression, Linear SVM, Voting Ensemble, dan LSTM di **02 · Model Training & Evaluation**. Pilih model berdasarkan F1 validation, lalu evaluasi kelimanya pada test.
4. Buat demo web Streamlit dengan analisis judul dan isi serta tab evaluasi model.
5. Tambahkan perbandingan dua versi, uji ketahanan prediksi, penjelajah kesalahan model, dan unduhan hasil.
6. Verifikasi notebook dan web, lalu publikasikan demo setelah disetujui.
7. Tambahkan analisis banyak artikel lewat unggah CSV setelah demo utama stabil.
