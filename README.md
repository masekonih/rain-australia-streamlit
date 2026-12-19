# Sistem Prediksi Hujan Keesokan Hari (Australia)

Aplikasi web interaktif berbasis **Streamlit** untuk memprediksi potensi hujan esok hari (`RainTomorrow`) di berbagai stasiun cuaca Australia menggunakan pipeline **XGBoost Classifier** (`rain_aus_pipeline.joblib`) dan metadata (`rain_aus_metadata.joblib`).

- **Repository:** `https://github.com/masekonih/rain-australia-streamlit`

## Ringkasan Pemodelan

- **Dataset:** `weatherAUS.csv` (data meteorologi harian stasiun cuaca Australia)
- **Target:** `RainTomorrow` (prediksi potensi hujan keesokan hari)
- **Pipeline & Model:** XGBoost Classifier (`rain_aus_pipeline.joblib`) + metadata (`rain_aus_metadata.joblib`)
- **Evaluasi Data Uji:** ROC-AUC `0,8954` | Recall (Hujan) `79,39%` | Accuracy `81,90%`

## Isi Repositori

- `app.py` — Antarmuka interaktif Streamlit untuk input parameter cuaca harian dan prediksi hujan esok hari.
- `rain_aus_pipeline.joblib` — Pipeline terlatih untuk inferensi `RainTomorrow`.
- `rain_aus_metadata.joblib` — Daftar lokasi, nilai median/modus bawaan, dan daftar kolom fitur.
- `requirements.txt` — Daftar dependensi paket Python (`streamlit>=1.35.0`, `scikit-learn==1.6.1`, `xgboost==3.4.1`, `joblib==1.6.0`, `pandas==2.2.3`, `numpy==2.4.6`).

## 1. Tujuan, Cara Menjalankan & Versi Library

### Tujuan
Membantu analisis awal kondisi atmosfer harian dengan memperkirakan apakah keesokan hari berpotensi hujan atau cerah/berawan, lengkap dengan probabilitas dan indikator transisi (*borderline*).

### Prasyarat Lingkungan
- **Python:** `3.12.x` (direkomendasikan untuk kompatibilitas Streamlit & XGBoost)
- **Dependencies (`requirements.txt`):**
  - `streamlit>=1.35.0`
  - `scikit-learn==1.6.1`
  - `xgboost==3.4.1`
  - `joblib==1.6.0`
  - `pandas==2.2.3`
  - `numpy==2.4.6`

### Menjalankan Secara Lokal
```bash
git clone [https://github.com/masekonih/rain-australia-streamlit.git](https://github.com/masekonih/rain-australia-streamlit.git)
cd rain-australia-streamlit
pip install -r requirements.txt
streamlit run app.py
```

> Catatan artefak: Pastikan `rain_aus_pipeline.joblib` dan `rain_aus_metadata.joblib` berada di direktori yang sama dengan `app.py`.

## 2. Data Dictionary

| Kolom / Input | Tipe di UI | Satuan / Rentang | Makna Meteorologi |
| :--- | :--- | :--- | :--- |
| `Location` | Selectbox | Stasiun cuaca Australia (default `Sydney`) | Lokasi pengamatan |
| `Month` | Slider | `1` – `12` (Jan–Des) | Bulan pengamatan |
| `RainToday` | Radio | `0` (*No*) / `1` (*Yes*) | Status hujan hari ini |
| `Humidity3pm` / `Humidity9am` | Slider | `%` (`0.0`–`100.0`) | Kelembapan relatif sore & pagi |
| `Rainfall` | Number input | `mm` (`0.0`–`400.0`) | Curah hujan hari ini |
| `Sunshine` | Slider | Jam (`0.0`–`14.5`) | Durasi sinar matahari |
| `Cloud3pm` / `Cloud9am` | Slider | Okta (`0.0`–`8.0`) | Tutupan awan sore & pagi |
| `Pressure3pm` | Number input | `hPa` (`970.0`–`1045.0`) | Tekanan udara jam 3 sore |
| `WindGustSpeed` | Number input | `km/h` (`0.0`–`150.0`) | Kecepatan hembusan angin maksimum |
| `WindGustDir` / `WindDir9am` / `WindDir3pm` | Selectbox | Arah mata angin | Arah hembusan & arah angin harian |
| `MinTemp` / `MaxTemp` | Number input | `°C` | Suhu minimum & maksimum |
| `Temp9am` / `Temp3pm` | Number input | `°C` | Suhu pagi & sore |

- **Output Model:** Kelas prediksi (`1` = hujan esok hari, `0` = tidak hujan) beserta probabilitas `rain_prob` dan peluang tidak hujan (`proba[0]`).

## 3. Asumsi dan Keterbatasan

- **Bukan prakiraan BMKG/BoM resmi:** Aplikasi ini bersifat edukatif/analitik dan tidak menggantikan peringatan cuaca resmi maupun sistem radar meteorologi.
- **Imputasi median & modus:** Parameter suhu dan angin opsional terisi otomatis dari `default_medians` dan `default_modes` pada metadata; akurasi dapat turun bila kondisi ekstrem tidak terisi.
- **Zona transisi (borderline):** Probabilitas di kisaran `0.40–0.55` ditandai sebagai area transisi yang sensitif terhadap perubahan cuaca lokal.
- **Konsistensi nama fitur:** Pastikan kunci `input_data` di `app.py` selaras persis dengan `metadata["feature_columns"]` saat *inference*.

## 4. Hasil Evaluasi Model dan Cara Membacanya

- **Performa Test Set (tercantum di sidebar aplikasi):**
  - **Algoritma:** XGBoost Classifier
  - **ROC-AUC:** `0.8954`
  - **Recall (Hujan):** `79.39%`
  - **Accuracy:** `81.90%`
- **Cara membaca:** Prioritaskan **ROC-AUC** dan **Recall (Hujan)** untuk menilai kemampuan model menangkap kejadian hujan, lalu bandingkan dengan probabilitas dua kelas sebelum mengambil keputusan berbasis cuaca.

## 5. Langkah Berikutnya Setelah Hand Over

1. **Kalibrasi threshold:** Evaluasi ambang probabilitas optimal sesuai kebutuhan domain (misalnya mitigasi logistik atau pertanian).
2. **Audit konsistensi skema:** Periksa penamaan *key* pada `input_data` (`Cloud3pn`/`Cloud9an`/`WindDirgan`) agar tidak ada selisih dengan kolom pelatihan.
3. **Monitoring drift:** Pantau pergeseran distribusi musim, curah hujan, dan ketersediaan artefak `.joblib` secara berkala.
