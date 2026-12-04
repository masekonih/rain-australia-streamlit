import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Prediksi Hujan Australia — XGBoost",
    page_icon="🌦️",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    pipeline = joblib.load("rain_aus_pipeline.joblib")
    metadata = joblib.load("rain_aus_metadata.joblib")
    return pipeline, metadata

pipeline, metadata = load_artifacts()

# --- HEADER UTAMA ---
st.title("🌦️ Sistem Prediksi Hujan Keesokan Hari (Australia)")
st.markdown(
    f"Aplikasi Machine Learning berbasis **{metadata['best_model_name']} Classifier** "
    "untuk memprediksi potensi hujan esok hari (`RainTomorrow`) berdasarkan indikator meteorologi harian."
)
st.divider()

# --- SIDEBAR ---
st.sidebar.header("📍 Lokasi & Waktu Pengamatan")
default_loc_idx = metadata["locations"].index("Sydney") if "Sydney" in metadata["locations"] else 0
location = st.sidebar.selectbox("Stasiun Cuaca (Location)", metadata["locations"], index=default_loc_idx)
month = st.sidebar.slider("Bulan Pengamatan (1 = Jan, 12 = Des)", min_value=1, max_value=12, value=6)
rain_today_label = st.sidebar.radio("Apakah Hari Ini Hujan? (RainToday)", ["Tidak (No)", "Ya (Yes)"])
rain_today = 1 if "Ya" in rain_today_label else 0

st.sidebar.divider()
st.sidebar.info(
    "**📊 Performa Model (Test Set)**\n"
    "- **Algoritma:** XGBoost Classifier\n"
    "- **ROC-AUC:** 0.8954\n"
    "- **Recall (Hujan):** 79.39%\n"
    "- **Accuracy:** 81.90%\n\n"
    "*Dikembangkan oleh Eko Sapdo Wigoro*"
)

# --- INPUT PARAMETER UTAMA ---
st.subheader("Parameter Utama Cuaca Harian")
col1, col2, col3 = st.columns(3)

with col1:
    humidity_3pm = st.slider("Kelembapan Jam 3 Sore — Humidity3pm (%)", 0.0, 100.0, float(metadata["default_medians"]["Humidity3pm"]))
    humidity_9am = st.slider("Kelembapan Jam 9 Pagi — Humidity9am (%)", 0.0, 100.0, float(metadata["default_medians"]["Humidity9am"]))
    rainfall = st.number_input("Curah Hujan Hari Ini — Rainfall (mm)", min_value=0.0, max_value=400.0, value=0.0, step=0.2)

with col2:
    sunshine = st.slider("Durasi Sinar Matahari — Sunshine (jam)", 0.0, 14.5, float(metadata["default_medians"]["Sunshine"]))
    cloud_3pm = st.slider("Tutupan Awan Jam 3 Sore — Cloud3pm (0–8 okta)", 0.0, 8.0, float(metadata["default_medians"]["Cloud3pm"]), step=1.0)
    cloud_9am = st.slider("Tutupan Awan Jam 9 Pagi — Cloud9am (0–8 okta)", 0.0, 8.0, float(metadata["default_medians"]["Cloud9am"]), step=1.0)

with col3:
    pressure_3pm = st.number_input("Tekanan Udara Jam 3 Sore — Pressure3pm (hPa)", 970.0, 1045.0, float(metadata["default_medians"]["Pressure3pm"]), step=0.5)
    wind_gust_speed = st.number_input("Kecepatan Hembusan Angin — WindGustSpeed (km/h)", 0.0, 150.0, float(metadata["default_medians"]["WindGustSpeed"]), step=1.0)
    wind_gust_dir = st.selectbox("Arah Hembusan Angin — WindGustDir", metadata["wind_dirs"])

with st.expander("Parameter Suhu & Angin Tambahan (Opsional — Terisi Nilai Median Standar)"):
    c1, c2, c3 = st.columns(3)
    with c1:
        min_temp = st.number_input("Suhu Minimum — MinTemp (°C)", -10.0, 40.0, float(metadata["default_medians"]["MinTemp"]))
        max_temp = st.number_input("Suhu Maksimum — MaxTemp (°C)", -5.0, 50.0, float(metadata["default_medians"]["MaxTemp"]))
    with c2:
        temp_9am = st.number_input("Suhu Jam 9 Pagi — Temp9am (°C)", -10.0, 45.0, float(metadata["default_medians"]["Temp9am"]))
        temp_3pm = st.number_input("Suhu Jam 3 Sore — Temp3pm (°C)", -5.0, 50.0, float(metadata["default_medians"]["Temp3pm"]))
    with c3:
        wind_dir_9am = st.selectbox("Arah Angin Jam 9 Pagi", metadata["wind_dirs"], index=metadata["wind_dirs"].index(metadata["default_modes"]["WindDir9am"]))
        wind_dir_3pm = st.selectbox("Arah Angin Jam 3 Sore", metadata["wind_dirs"], index=metadata["wind_dirs"].index(metadata["default_modes"]["WindDir3pm"]))

# --- TOMBOL & HASIL PREDIKSI ---
if st.button("🔍 Prediksi Cuaca Besok", type="primary", use_container_width=True):
    input_data = dict(metadata["default_medians"])
    input_data.update(metadata["default_modes"])
    input_data.update({
        "Location": location,
        "Month": month,
        "RainToday": rain_today,
        "Humidity3pm": humidity_3pm,
        "Humidity9am": humidity_9am,
        "Rainfall": rainfall,
        "Sunshine": sunshine,
        "Cloud3pm": cloud_3pm,
        "Cloud9am": cloud_9am,
        "Pressure3pm": pressure_3pm,
        "WindGustSpeed": wind_gust_speed,
        "WindGustDir": wind_gust_dir,
        "MinTemp": min_temp,
        "MaxTemp": max_temp,
        "Temp9am": temp_9am,
        "Temp3pm": temp_3pm,
        "WindDir9am": wind_dir_9am,
        "WindDir3pm": wind_dir_3pm
    })

    df_input = pd.DataFrame([input_data])[metadata["feature_columns"]]
    pred = pipeline.predict(df_input)[0]
    proba = pipeline.predict_proba(df_input)[0]
    rain_prob = float(proba[1])

    st.divider()
    res_col1, res_col2 = st.columns([1.6, 1])
    with res_col1:
        if pred == 1:
            st.error(f"### 🌧️ DIPREDIKSI HUJAN ESOK HARI di {location}")
            st.write("Indikator kelembapan, tutupan awan, dan tekanan udara menunjukkan potensi tinggi terjadinya hujan besok.")
        else:
            st.success(f"### ☀️ DIPREDIKSI TIDAK HUJAN (CERAH/BERAWAN) di {location}")
            st.write("Kondisi atmosfer relatif stabil dengan peluang hujan yang rendah untuk keesokan harinya.")
        
        if 0.40 <= rain_prob <= 0.55:
            st.caption("⚠️ *Catatan: Probabilitas berada di area transisi (borderline). Perubahan cuaca lokal masih mungkin terjadi.*")

    with res_col2:
        m1, m2 = st.columns(2)
        m1.metric("Probabilitas Hujan", f"{rain_prob*100:.1f}%")
        m2.metric("Tidak Hujan", f"{float(proba[0])*100:.1f}%")
        st.progress(rain_prob, text="Indikator Peluang Hujan")
