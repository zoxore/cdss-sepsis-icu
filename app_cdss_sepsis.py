"""
Clinical Decision Support System (CDSS) - Deteksi Dini Risiko Sepsis ICU
RSUP Dr. M. Djamil Padang
Model: Random Forest Classifier (15 Variabel Klinis)
Kerangka Manajemen Risiko: ISO 31000:2018 (Rendah / Sedang / Tinggi)
"""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ==============================================================================
# KONFIGURASI HALAMAN & PATH
# ==============================================================================
st.set_page_config(
    page_title="CDSS Deteksi Dini Sepsis ICU - RSUP Dr. M. Djamil",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "rf_sepsis_pipeline.joblib"
META_PATH = BASE_DIR / "model_metadata.json"
SIM_DATA_PATH = BASE_DIR / "pasien_tanpa_label_simulasi.csv"
CLEAN_DATA_PATH = BASE_DIR / "dataset_sepsis_clean.csv"
OUTPUT_DIR = BASE_DIR

# CSS Kustom untuk tampilan klinis yang bersih dan mengurangi beban kognitif
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(90deg, #0f4c81 0%, #1b6ca8 100%);
        padding: 1.2rem 1.5rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .main-header h2 {
        margin: 0;
        font-size: 1.55rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.3rem 0 0 0;
        font-size: 0.92rem;
        opacity: 0.92;
    }
    .risk-card {
        padding: 1.2rem 1.4rem;
        border-radius: 10px;
        border-left: 7px solid;
        margin-bottom: 1rem;
    }
    .risk-low {
        background-color: #f0fff4;
        border-color: #2f855a;
        color: #22543d;
    }
    .risk-med {
        background-color: #fffff0;
        border-color: #d69e2e;
        color: #744210;
    }
    .risk-high {
        background-color: #fff5f5;
        border-color: #c53030;
        color: #742a2a;
    }
    .metric-box {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# LOAD MODEL & METADATA
# ==============================================================================
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


@st.cache_data
def load_ward_sample():
    if SIM_DATA_PATH.exists():
        df_sim = pd.read_csv(SIM_DATA_PATH).head(25).copy()
    else:
        df_sim = pd.read_csv(CLEAN_DATA_PATH).head(25).copy()
    if df_sim["Jenis_Kelamin"].dtype == object:
        df_sim["Jenis_Kelamin"] = (
            df_sim["Jenis_Kelamin"].astype(str).str.strip().str.lower().isin(["laki-laki", "l", "1"])
        ).astype(int)
    df_sim.loc[df_sim["Klorin"] < 60, "Klorin"] = np.nan
    df_sim.loc[df_sim["RR"] > 60, "RR"] = np.nan
    df_sim["Bed_ICU"] = [f"ICU-{i+1:02d}" for i in range(len(df_sim))]
    return df_sim


model, meta = load_artifacts()
FEATURE_COLS = meta["feature_cols"]
FEATURE_LABELS = meta["feature_labels"]
MEDIANS = meta["feature_medians_train"]

# ==============================================================================
# LOGIKA KEPUTUSAN ISO 31000:2018 (BAB 4.6.1)
# ==============================================================================
def classify_iso31000(prob: float):
    """Memetakan probabilitas model (0-1) ke tingkat risiko ISO 31000:2018."""
    if prob < 0.30:
        return {
            "level": "RENDAH",
            "badge": "🟢 RISIKO RENDAH (HIJAU)",
            "css": "risk-low",
            "color": "#2f855a",
            "ringkasan": "Kondisi pasien saat ini stabil dengan probabilitas sepsis rendah (< 30%).",
            "rekomendasi": [
                "Lanjutkan pemantauan tanda vital rutin sesuai SOP ICU (tiap 4–6 jam).",
                "Evaluasi tren klinis dan hasil laboratorium berkala harian.",
                "Dokumentasikan kondisi pada rekam medis elektronik dan pantau perubahan mendadak.",
            ],
        }
    elif prob < 0.60:
        return {
            "level": "SEDANG",
            "badge": "🟡 RISIKO SEDANG (KUNING)",
            "css": "risk-med",
            "color": "#d69e2e",
            "ringkasan": "Terdeteksi sinyal peringatan awal perburukan (probabilitas 30%–59%). Diperlukan pengawasan ketat.",
            "rekomendasi": [
                "Tingkatkan frekuensi observasi tanda vital menjadi tiap 1–2 jam.",
                "Laporkan ke dokter jaga ICU untuk asesmen ulang klinis & skrining fokus infeksi.",
                "Evaluasi ulang parameter laboratorium kunci (AGD/PaO2:FiO2, fungsi ginjal BUN/Kreatinin, Albumin, Trombosit).",
                "Pantau keseimbangan cairan dan perfusi jaringan secara ketat.",
            ],
        }
    else:
        return {
            "level": "TINGGI",
            "badge": "🔴 RISIKO TINGGI (MERAH) — PERINGATAN DINI KRITIS",
            "css": "risk-high",
            "color": "#c53030",
            "ringkasan": "Probabilitas risiko sepsis sangat tinggi (≥ 60%). Diperlukan intervensi medis segera.",
            "rekomendasi": [
                "ESKALASI SEGERA: Hubungi DPJP / Dokter Spesialis Intensivis ICU.",
                "Aktivasi protokol Sepsis Hour-1 Bundle: ambil kultur darah sebelum pemberian antibiotik.",
                "Berikan antibiotik empiris spektrum luas sesegera mungkin sesuai panduan rumah sakit.",
                "Evaluasi hemodinamik (SBP/MAP): siapkan resusitasi cairan kristaloid dan/atau vasopresor bila hipotensi menetap.",
                "Pantau oksigenasi (SpO2, PaO2/FiO2) dan dukungan organ intensif secara kontinu.",
            ],
        }


# Rentang acuan klinis normal untuk deteksi deviasi faktor pemicu
CLINICAL_ALERTS = [
    ("SBP", lambda v: v < 100, lambda v: f"Hipotensi: SBP rendah ({v:.0f} mmHg < 100)"),
    ("HR", lambda v: v > 100, lambda v: f"Takikardia: HR meningkat ({v:.0f} x/mnt > 100)"),
    ("RR", lambda v: v >= 22, lambda v: f"Takipnea (qSOFA): RR meningkat ({v:.0f} x/mnt ≥ 22)"),
    ("Suhu", lambda v: v > 38.0 or v < 36.0, lambda v: f"Suhu abnormal (SIRS): {v:.1f} °C (normal 36–38 °C)"),
    ("SpO2", lambda v: v < 94, lambda v: f"Hipoksemia: SpO2 rendah ({v:.0f}% < 94%)"),
    ("PaO2_FiO2", lambda v: v < 300, lambda v: f"Disfungsi respirasi: PaO2/FiO2 rendah ({v:.1f} < 300)"),
    ("Albumin", lambda v: v < 2.5, lambda v: f"Hipoalbuminemia berat: Albumin rendah ({v:.2f} g/dL < 2,5)"),
    ("Trombosit", lambda v: v < 150, lambda v: f"Trombositopenia (SOFA): Trombosit rendah ({v:.0f} < 150)"),
    ("BUN", lambda v: v > 40, lambda v: f"Azotemia/gangguan ginjal: BUN tinggi ({v:.1f} mg/dL > 40)"),
    ("Kreatinin", lambda v: v > 2.0, lambda v: f"Disfungsi ginjal (SOFA): Kreatinin tinggi ({v:.2f} mg/dL > 2,0)"),
    ("PaCO2", lambda v: v < 32, lambda v: f"Hiperventilasi/alkalosis kompensasi: PaCO2 rendah ({v:.1f} < 32)"),
]


def detect_clinical_triggers(row_dict: dict):
    triggers = []
    for col, cond, msg_fn in CLINICAL_ALERTS:
        val = row_dict.get(col)
        if val is not None and not pd.isna(val) and cond(float(val)):
            triggers.append(msg_fn(float(val)))
    return triggers


# ==============================================================================
# HEADER & SIDEBAR
# ==============================================================================
st.markdown(
    """
    <div class="main-header">
        <h2>🏥 Clinical Decision Support System (CDSS) — Deteksi Dini Risiko Sepsis ICU</h2>
        <p>RSUP Dr. M. Djamil Padang | Algoritma Random Forest (15 Variabel Klinis) &amp; Manajemen Risiko ISO 31000:2018</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## 🏥 CDSS Sepsis ICU")
    st.markdown("### Informasi Sistem")
    st.info(
        "**Model:** Tuned Random Forest\n\n"
        "**AUC-ROC Uji:** 0,9497\n\n"
        "**Sensitivity:** 81,67% | **Specificity:** 92,26%\n\n"
        "**Variabel:** 15 Parameter Klinis ICU"
    )
    st.markdown("### Ambang Risiko ISO 31000:2018")
    st.markdown(
        "- 🟢 **Rendah:** `< 30%`\n"
        "- 🟡 **Sedang:** `30% – 59%`\n"
        "- 🔴 **Tinggi:** `≥ 60%`"
    )
    st.caption(
        "Catatan: CDSS ini merupakan alat bantu pendukung keputusan klinis "
        "dan tidak menggantikan penilaian klinis akhir dokter/DPJP."
    )

# ==============================================================================
# TABS UTAMA
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Papan Pemantauan ICU",
        "🩺 Prediksi Pasien Baru (CDSS)",
        "📁 Analisis Batch (CSV/Excel)",
        "📈 Evaluasi Model & ISO 31000",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: PAPAN PEMANTAUAN ICU (MONITORING BOARD)
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("Papan Pemantauan Risiko Sepsis Pasien ICU (Simulasi Real-Time)")
    st.caption(
        "Menampilkan data pasien ICU anonim yang diprioritaskan otomatis dari risiko tertinggi ke terendah "
        "guna membantu perawat dan dokter mengurangi beban kognitif serta mencegah keterlambatan deteksi."
    )

    df_ward = load_ward_sample()
    probs_ward = model.predict_proba(df_ward[FEATURE_COLS])[:, 1]
    df_ward["Prob_Sepsis"] = probs_ward
    df_ward["Prob_Pct"] = (probs_ward * 100).round(1)
    df_ward["Tingkat_Risiko"] = [classify_iso31000(p)["level"] for p in probs_ward]
    df_ward["Status_Badge"] = [
        "🔴 TINGGI" if p >= 0.60 else ("🟡 SEDANG" if p >= 0.30 else "🟢 RENDAH")
        for p in probs_ward
    ]
    df_ward = df_ward.sort_values("Prob_Sepsis", ascending=False).reset_index(drop=True)

    # KPI Ringkasan
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Pasien Terpantau", len(df_ward))
    c2.metric("🔴 Risiko Tinggi (≥ 60%)", int((df_ward["Tingkat_Risiko"] == "TINGGI").sum()))
    c3.metric("🟡 Risiko Sedang (30–59%)", int((df_ward["Tingkat_Risiko"] == "SEDANG").sum()))
    c4.metric("🟢 Risiko Rendah (< 30%)", int((df_ward["Tingkat_Risiko"] == "RENDAH").sum()))

    st.markdown("---")
    col_tbl, col_det = st.columns([1.35, 1])

    with col_tbl:
        st.markdown("#### Daftar Prioritas Pasien ICU")
        display_cols = ["Bed_ICU", "No_RM", "Usia", "SBP", "HR", "RR", "Suhu", "Prob_Pct", "Status_Badge"]
        df_show = df_ward[display_cols].rename(
            columns={
                "Bed_ICU": "Bed",
                "No_RM": "No. RM",
                "Prob_Pct": "Risiko (%)",
                "Status_Badge": "Status ISO 31000",
            }
        )
        st.dataframe(df_show, use_container_width=True, height=420, hide_index=True)

    with col_det:
        st.markdown("#### Inspeksi Detail Pasien")
        pilihan = st.selectbox(
            "Pilih Bed / Pasien untuk melihat rekomendasi tindakan:",
            options=df_ward.index,
            format_func=lambda i: f"{df_ward.loc[i, 'Bed_ICU']} | RM {df_ward.loc[i, 'No_RM']} — {df_ward.loc[i, 'Status_Badge']} ({df_ward.loc[i, 'Prob_Pct']}%)",
        )
        row_sel = df_ward.loc[pilihan]
        info_sel = classify_iso31000(row_sel["Prob_Sepsis"])

        st.markdown(
            f"""
            <div class="risk-card {info_sel['css']}">
                <strong>{info_sel['badge']}</strong><br/>
                Probabilitas Sepsis: <strong style="font-size:1.3rem;">{row_sel['Prob_Pct']}%</strong><br/>
                <small>{info_sel['ringkasan']}</small>
            </div>
            """,
            unsafe_allow_html=True,
        )

        triggers_sel = detect_clinical_triggers(row_sel.to_dict())
        st.markdown("**Faktor Klinis Pemicu Terdeteksi:**")
        if triggers_sel:
            for t in triggers_sel:
                st.markdown(f"- ⚠️ {t}")
        else:
            st.markdown("- ✅ Tidak ada deviasi kritis mayor pada parameter utama.")

        st.markdown("**Rekomendasi Tindakan Klinis (ISO 31000:2018):**")
        for rec in info_sel["rekomendasi"]:
            st.markdown(f"- {rec}")

# ------------------------------------------------------------------------------
# TAB 2: PREDIKSI PASIEN BARU (REAL-TIME CDSS INPUT)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("Evaluasi Risiko Sepsis Pasien Baru (Input Klinis Real-Time)")
    st.caption(
        "Masukkan 15 parameter klinis pasien ICU atau gunakan tombol skenario contoh di bawah "
        "untuk simulasi pengujian tugas (Usability Testing / Bab 4.7)."
    )

    # Preset Skenario Uji (Bab 4.7.1)
    PRESETS = {
        "Pasien Stabil (Contoh Risiko Rendah)": {
            "Usia": 48.0, "Jenis_Kelamin": 1, "BMI": 24.2,
            "HR": 82.0, "SBP": 130.0, "SpO2": 98.0, "RR": 18.0, "Suhu": 36.6,
            "PaCO2": 38.0, "Albumin": 3.4, "Klorin": 101.0, "PaO2_FiO2": 420.0,
            "Trombosit": 240.0, "BUN": 18.0, "Kreatinin": 0.9,
        },
        "Pasien Waspada (Contoh Risiko Sedang)": {
            "Usia": 59.0, "Jenis_Kelamin": 0, "BMI": 25.0,
            "HR": 104.0, "SBP": 116.0, "SpO2": 94.0, "RR": 23.0, "Suhu": 37.6,
            "PaCO2": 33.0, "Albumin": 2.6, "Klorin": 104.0, "PaO2_FiO2": 330.0,
            "Trombosit": 175.0, "BUN": 38.0, "Kreatinin": 1.6,
        },
        "Pasien Kritis (Contoh Risiko Tinggi)": {
            "Usia": 65.0, "Jenis_Kelamin": 1, "BMI": 23.5,
            "HR": 128.0, "SBP": 82.0, "SpO2": 90.0, "RR": 29.0, "Suhu": 38.9,
            "PaCO2": 25.0, "Albumin": 1.9, "Klorin": 108.0, "PaO2_FiO2": 180.0,
            "Trombosit": 98.0, "BUN": 68.0, "Kreatinin": 3.8,
        },
    }

    if "input_vals" not in st.session_state:
        st.session_state.input_vals = PRESETS["Pasien Waspada (Contoh Risiko Sedang)"].copy()

    pcol1, pcol2, pcol3 = st.columns(3)
    if pcol1.button("🟢 Muat Skenario 1: Pasien Stabil", use_container_width=True):
        st.session_state.input_vals = PRESETS["Pasien Stabil (Contoh Risiko Rendah)"].copy()
    if pcol2.button("🟡 Muat Skenario 2: Pasien Waspada", use_container_width=True):
        st.session_state.input_vals = PRESETS["Pasien Waspada (Contoh Risiko Sedang)"].copy()
    if pcol3.button("🔴 Muat Skenario 3: Pasien Kritis", use_container_width=True):
        st.session_state.input_vals = PRESETS["Pasien Kritis (Contoh Risiko Tinggi)"].copy()

    v = st.session_state.input_vals

    with st.form("form_prediksi_sepsis"):
        st.markdown("##### 1. Demografi Pasien")
        d1, d2, d3 = st.columns(3)
        usia = d1.number_input("Usia (tahun)", min_value=0.0, max_value=150.0, value=float(v["Usia"]), step=1.0)
        jk_str = d2.selectbox("Jenis Kelamin", ["Laki-laki", "Perempuan"], index=0 if v["Jenis_Kelamin"] == 1 else 1)
        bmi = d3.number_input("BMI (kg/m²)", min_value=0.0, value=float(v["BMI"]), step=0.1)

        st.markdown("##### 2. Tanda-Tanda Vital (Bedside Monitor)")
        t1, t2, t3, t4, t5 = st.columns(5)
        hr = t1.number_input("HR / Nadi (x/menit)", min_value=0.0, value=float(v["HR"]), step=1.0)
        sbp = t2.number_input("SBP (mmHg)", min_value=0.0, value=float(v["SBP"]), step=1.0)
        spo2 = t3.number_input("SpO2 (%)", min_value=0.0, max_value=100.0, value=float(v["SpO2"]), step=1.0)
        rr = t4.number_input("RR / Nafas (x/menit)", min_value=0.0, value=float(v["RR"]), step=1.0)
        suhu = t5.number_input("Suhu (°C)", min_value=0.0, value=float(v["Suhu"]), step=0.1)

        st.markdown("##### 3. Parameter Laboratorium & Gas Darah")
        l1, l2, l3, l4 = st.columns(4)
        paco2 = l1.number_input("PaCO2 (mmHg)", min_value=0.0, value=float(v["PaCO2"]), step=0.5)
        albumin = l2.number_input("Albumin (g/dL)", min_value=0.0, value=float(v["Albumin"]), step=0.1)
        klorin = l3.number_input("Klorin (mmol/L)", min_value=0.0, value=float(v["Klorin"]), step=0.5)
        pao2_fio2 = l4.number_input("PaO2/FiO2 (mmHg)", min_value=0.0, value=float(v["PaO2_FiO2"]), step=5.0)

        l5, l6, l7 = st.columns(3)
        trombosit = l5.number_input("Trombosit (10³/µL)", min_value=0.0, value=float(v["Trombosit"]), step=5.0)
        bun = l6.number_input("BUN (mg/dL)", min_value=0.0, value=float(v["BUN"]), step=1.0)
        kreatinin = l7.number_input("Kreatinin (mg/dL)", min_value=0.0, value=float(v["Kreatinin"]), step=0.1)

        submitted = st.form_submit_button("🔍 Analisis Risiko Sepsis Sekarang", type="primary", use_container_width=True)

    if submitted:
        input_dict = {
            "Usia": usia,
            "Jenis_Kelamin": 1 if jk_str == "Laki-laki" else 0,
            "BMI": bmi,
            "HR": hr,
            "SBP": sbp,
            "SpO2": spo2,
            "RR": rr,
            "Suhu": suhu,
            "PaCO2": paco2,
            "Albumin": albumin,
            "Klorin": klorin,
            "PaO2_FiO2": pao2_fio2,
            "Trombosit": trombosit,
            "BUN": bun,
            "Kreatinin": kreatinin,
        }
        df_in = pd.DataFrame([input_dict])[FEATURE_COLS]
        prob = float(model.predict_proba(df_in)[0, 1])
        iso = classify_iso31000(prob)
        triggers = detect_clinical_triggers(input_dict)

        st.markdown("---")
        st.markdown("### Hasil Analisis & Rekomendasi Keputusan Klinis")

        # Soft warning untuk nilai ekstrem / potensi salah ketik tanpa memblokir prediksi
        extreme_notes = []
        if rr > 60:
            extreme_notes.append(f"RR = {rr:g} x/menit (> 60, mohon verifikasi artefak monitor/input)")
        if klorin < 60:
            extreme_notes.append(f"Klorin = {klorin:g} mmol/L (< 60, mohon verifikasi satuan/input)")
        if pao2_fio2 > 700:
            extreme_notes.append(f"PaO2/FiO2 = {pao2_fio2:g} mmHg (> 700, mohon verifikasi nilai FiO2)")
        if trombosit > 1000:
            extreme_notes.append(f"Trombosit = {trombosit:g} 10³/µL (> 1000, trombositosis ekstrem / verifikasi satuan)")
        if extreme_notes:
            st.info(
                "ℹ️ **Catatan Verifikasi Data Ekstrem** (prediksi tetap dihitung): "
                + "; ".join(extreme_notes)
            )

        r1, r2 = st.columns([1.15, 1])
        with r1:
            st.markdown(
                f"""
                <div class="risk-card {iso['css']}">
                    <h4 style="margin:0 0 0.4rem 0;">{iso['badge']}</h4>
                    <div style="font-size:2.2rem; font-weight:800; margin:0.2rem 0;">{prob*100:.1f}%</div>
                    <p style="margin:0;">{iso['ringkasan']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(prob, 0.0), 1.0))

            st.markdown("#### Rekomendasi Mitigasi Risiko (ISO 31000:2018)")
            for idx, rec in enumerate(iso["rekomendasi"], 1):
                st.markdown(f"**{idx}.** {rec}")

        with r2:
            st.markdown("#### Faktor Klinis Abnormal Terdeteksi")
            if triggers:
                for tr in triggers:
                    st.warning(f"⚠️ {tr}")
            else:
                st.success("✅ Seluruh parameter klinis utama berada dalam batas stabil.")

            st.markdown("#### Ringkasan Parameter Kunci Pasien")
            key_df = pd.DataFrame(
                {
                    "Parameter": ["SBP (mmHg)", "HR (x/mnt)", "BUN (mg/dL)", "Suhu (°C)", "PaO2/FiO2", "Albumin (g/dL)"],
                    "Nilai Pasien": [sbp, hr, bun, suhu, pao2_fio2, albumin],
                    "Median Populasi ICU": [
                        MEDIANS["SBP"], MEDIANS["HR"], MEDIANS["BUN"],
                        MEDIANS["Suhu"], MEDIANS["PaO2_FiO2"], MEDIANS["Albumin"],
                    ],
                }
            )
            st.dataframe(key_df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB 3: ANALISIS BATCH (CSV / EXCEL)
# ------------------------------------------------------------------------------
with tab3:
    st.subheader("Prediksi Risiko Sepsis secara Massal (Batch Upload)")
    st.caption(
        "Unggah file CSV atau Excel (.xlsx) yang memiliki 15 kolom variabel klinis "
        "(missing values akan otomatis ditangani oleh pipeline imputasi model)."
    )

    uploaded = st.file_uploader("Pilih file CSV / Excel", type=["csv", "xlsx"])
    if uploaded is not None:
        if uploaded.name.endswith(".csv"):
            df_up = pd.read_csv(uploaded)
        else:
            df_up = pd.read_excel(uploaded)

        missing_cols = [c for c in FEATURE_COLS if c not in df_up.columns]
        if missing_cols:
            st.error(f"Kolom wajib berikut belum ditemukan di file Anda: {missing_cols}")
        else:
            df_pred_in = df_up[FEATURE_COLS].copy()
            if df_pred_in["Jenis_Kelamin"].dtype == object:
                df_pred_in["Jenis_Kelamin"] = (
                    df_pred_in["Jenis_Kelamin"].astype(str).str.strip().str.lower().isin(["laki-laki", "l", "1"])
                ).astype(int)

            probs_up = model.predict_proba(df_pred_in)[:, 1]
            df_out = df_up.copy()
            df_out["Probabilitas_Sepsis_Pct"] = (probs_up * 100).round(2)
            df_out["Tingkat_Risiko_ISO31000"] = [classify_iso31000(p)["level"] for p in probs_up]
            df_out = df_out.sort_values("Probabilitas_Sepsis_Pct", ascending=False)

            st.success(f"Berhasil memprediksi {len(df_out)} pasien!")
            st.dataframe(df_out, use_container_width=True, height=380)
            csv_bytes = df_out.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Unduh Hasil Prediksi (CSV)",
                data=csv_bytes,
                file_name="hasil_prediksi_cdss_sepsis.csv",
                mime="text/csv",
            )

# ------------------------------------------------------------------------------
# TAB 4: EVALUASI MODEL & KERANGKA ISO 31000:2018
# ------------------------------------------------------------------------------
with tab4:
    st.subheader("Transparansi Validasi Model Random Forest & Matriks ISO 31000:2018")

    m_test = meta["test_metrics_thr_050"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("AUC-ROC (Test)", f"{m_test['AUC_ROC']:.4f}")
    k2.metric("Sensitivity / Recall", f"{m_test['Sensitivity_Recall']*100:.2f}%")
    k3.metric("Specificity", f"{m_test['Specificity']*100:.2f}%")
    k4.metric("F1-Score", f"{m_test['F1_Score']:.4f}")
    k5.metric("Accuracy", f"{m_test['Accuracy']*100:.2f}%")

    st.markdown("#### Matriks Logika Keputusan Berbasis ISO 31000:2018")
    iso_table = pd.DataFrame(
        [
            {
                "Rentang Probabilitas": "< 30%",
                "Tingkat Risiko": "🟢 Rendah (Hijau)",
                "Evaluasi Risiko": "Acceptable / Stabil",
                "Perlakuan Risiko (Tindakan Klinis)": "Pemantauan rutin tanda vital tiap 4–6 jam dan evaluasi tren harian.",
            },
            {
                "Rentang Probabilitas": "30% – 59%",
                "Tingkat Risiko": "🟡 Sedang (Kuning)",
                "Evaluasi Risiko": "Tolerable with Monitoring",
                "Perlakuan Risiko (Tindakan Klinis)": "Observasi ketat tiap 1–2 jam, asesmen dokter jaga, cek ulang lab kunci.",
            },
            {
                "Rentang Probabilitas": "≥ 60%",
                "Tingkat Risiko": "🔴 Tinggi (Merah)",
                "Evaluasi Risiko": "Unacceptable / Kritis",
                "Perlakuan Risiko (Tindakan Klinis)": "Eskalasi segera ke DPJP/ICU & aktivasi Sepsis Hour-1 Bundle.",
            },
        ]
    )
    st.table(iso_table)

    st.markdown("#### Visualisasi Kinerja & Interpretabilitas Model")
    g1, g2 = st.columns(2)
    roc_img = OUTPUT_DIR / "gambar_4_4_roc_curve.png"
    cm_img = OUTPUT_DIR / "gambar_4_3_confusion_matrix.png"
    fi_img = OUTPUT_DIR / "gambar_4_5_feature_importance.png"

    if roc_img.exists():
        g1.image(str(roc_img), caption="Kurva ROC Model Random Forest (Data Uji)", use_container_width=True)
    if cm_img.exists():
        g2.image(str(cm_img), caption="Confusion Matrix pada Data Uji (n = 215)", use_container_width=True)
    if fi_img.exists():
        st.image(str(fi_img), caption="Peringkat Kepentingan Variabel Klinis (Feature Importance)", use_container_width=True)
