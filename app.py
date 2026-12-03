"""Streamlit Web App for Students Performance & GradeClass Prediction."""

import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_nilai.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"

GRADE_INFO = {
    0: {
        "label": "Grade A",
        "desc": "Sangat Memuaskan",
        "color": "#16a34a",
        "bg": "#dcfce7",
    },
    1: {
        "label": "Grade B",
        "desc": "Baik",
        "color": "#2563eb",
        "bg": "#dbeafe",
    },
    2: {
        "label": "Grade C",
        "desc": "Cukup",
        "color": "#d97706",
        "bg": "#fef3c7",
    },
    3: {
        "label": "Grade D",
        "desc": "Kurang",
        "color": "#ea580c",
        "bg": "#ffedd5",
    },
    4: {
        "label": "Grade F",
        "desc": "Tidak Lulus / Perlu Perbaikan Serius",
        "color": "#dc2626",
        "bg": "#fee2e2",
    },
}

PARENTAL_SUPPORT_LABELS = {
    0: "0 - Tidak Ada",
    1: "1 - Rendah",
    2: "2 - Sedang",
    3: "3 - Tinggi",
    4: "4 - Sangat Tinggi",
}

PARENTAL_EDU_LABELS = {
    0: "0 - Tidak Sekolah / SD",
    1: "1 - SMA / Sederajat",
    2: "2 - Diploma / Perguruan Tinggi",
    3: "3 - Sarjana (S1)",
    4: "4 - Pascasarjana (S2/S3)",
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata() -> dict:
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {}


def build_recommendations(
    study_time: float,
    absences: int,
    tutoring: int,
    parental_support: int,
    extracurricular: int,
    pred_class: int,
) -> list[str]:
    """Generate personalized study recommendations based on input features."""
    tips = []
    if absences > 10:
        tips.append(
            f"Jumlah absensi cukup tinggi ({absences} kali). Kurangi ketidakhadiran karena "
            "absensi merupakan faktor paling berpengaruh terhadap penurunan nilai."
        )
    elif absences > 4:
        tips.append(
            f"Absensi berada di tingkat sedang ({absences} kali). Usahakan menjaga kehadiran "
            "di bawah 5 kali per semester untuk peluang nilai lebih optimal."
        )
    else:
        tips.append("Tingkat kehadiran sangat baik. Pertahankan konsistensi masuk kelas.")

    if study_time < 8:
        tips.append(
            f"Waktu belajar mandiri masih rendah ({study_time:.1f} jam/minggu). "
            "Tingkatkan minimal menjadi 10–15 jam/minggu dengan jadwal terstruktur."
        )
    elif study_time < 14:
        tips.append(
            f"Waktu belajar mandiri cukup baik ({study_time:.1f} jam/minggu). "
            "Menambah 2–3 jam latihan soal per minggu dapat membantu menaikkan predikat."
        )
    else:
        tips.append(
            f"Alokasi belajar mandiri sangat baik ({study_time:.1f} jam/minggu). "
            "Fokus pada kualitas dan review materi sulit."
        )

    if tutoring == 0 and pred_class >= 2:
        tips.append(
            "Pertimbangkan mengikuti bimbingan belajar/les tambahan atau kelompok belajar "
            "untuk memperkuat pemahaman materi inti."
        )

    if parental_support <= 1:
        tips.append(
            "Dukungan orang tua/lingkungan terdekat tergolong rendah. Komunikasikan target "
            "akademis secara berkala dengan keluarga atau dosen wali."
        )

    if extracurricular == 0 and study_time >= 10 and absences <= 5:
        tips.append(
            "Aktivitas belajar sudah stabil; mengikuti 1 kegiatan ekstrakurikuler dapat "
            "membantu keseimbangan soft-skill dan manajemen waktu."
        )

    return tips


def main() -> None:
    st.set_page_config(
        page_title="Prediksi Performa & Kelas Nilai Siswa",
        page_icon="🎓",
        layout="wide",
    )

    st.title("🎓 Sistem Prediksi Performa & Kelas Nilai Siswa")
    st.caption(
        "Prediksi kategori nilai akhir (Grade A–F) berdasarkan kebiasaan belajar dan "
        "faktor pendukung harian menggunakan Machine Learning."
    )

    if not MODEL_PATH.exists():
        st.error(
            "File model `model_nilai.pkl` belum ditemukan. "
            "Jalankan `python train_model.py` terlebih dahulu."
        )
        st.stop()

    model = load_model()
    metadata = load_metadata()

    col_input, col_result = st.columns([1, 1.2], gap="large")

    with col_input:
        st.subheader("📝 Parameter Input Siswa")
        with st.form("prediction_form"):
            study_time = st.slider(
                "Jam Belajar Mandiri per Minggu (StudyTimeWeekly)",
                min_value=0.0,
                max_value=20.0,
                value=10.0,
                step=0.5,
                help="Total alokasi waktu belajar mandiri di luar jam kelas (0–20 jam).",
            )
            absences = st.slider(
                "Jumlah Ketidakhadiran / Absensi (Absences)",
                min_value=0,
                max_value=30,
                value=5,
                step=1,
                help="Jumlah ketidakhadiran selama satu semester (0–30 kali).",
            )
            tutoring = st.radio(
                "Keikutsertaan Bimbingan Belajar / Les (Tutoring)",
                options=[0, 1],
                format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)",
                horizontal=True,
            )
            parental_support = st.selectbox(
                "Tingkat Dukungan Orang Tua (ParentalSupport)",
                options=list(PARENTAL_SUPPORT_LABELS.keys()),
                index=2,
                format_func=lambda x: PARENTAL_SUPPORT_LABELS[x],
            )
            parental_edu = st.selectbox(
                "Tingkat Pendidikan Orang Tua (ParentalEducation)",
                options=list(PARENTAL_EDU_LABELS.keys()),
                index=2,
                format_func=lambda x: PARENTAL_EDU_LABELS[x],
            )
            extracurricular = st.radio(
                "Keaktifan Ekstrakurikuler (Extracurricular)",
                options=[0, 1],
                format_func=lambda x: "Ya (1)" if x == 1 else "Tidak (0)",
                horizontal=True,
            )

            submitted = st.form_submit_button(
                "🔍 Prediksi Nilai", use_container_width=True, type="primary"
            )

    with col_result:
        st.subheader("📊 Hasil Prediksi & Analisis")

        input_df = pd.DataFrame(
            [
                {
                    "StudyTimeWeekly": study_time,
                    "Absences": absences,
                    "Tutoring": tutoring,
                    "ParentalSupport": parental_support,
                    "ParentalEducation": parental_edu,
                    "Extracurricular": extracurricular,
                }
            ]
        )

        pred_class = int(model.predict(input_df)[0])
        probs = model.predict_proba(input_df)[0]
        classes = [int(c) for c in model.classes_]
        prob_map = {c: float(p) for c, p in zip(classes, probs)}

        info = GRADE_INFO[pred_class]
        confidence = prob_map.get(pred_class, 0.0) * 100

        status_note = "Prediksi real-time berdasarkan input terbaru" if submitted else "Preview prediksi awal (klik **Prediksi Nilai** setelah mengubah input)"
        st.caption(status_note)

        st.markdown(
            f"""
            <div style="
                background-color: {info['bg']};
                border-left: 6px solid {info['color']};
                padding: 1.2rem 1.4rem;
                border-radius: 0.5rem;
                margin-bottom: 1rem;
            ">
                <div style="font-size: 0.9rem; color: #374151; font-weight: 600;">
                    PREDIKSI PREDIKAT NILAI
                </div>
                <div style="font-size: 1.9rem; font-weight: 800; color: {info['color']}; margin: 0.2rem 0;">
                    {info['label']} — {info['desc']}
                </div>
                <div style="font-size: 0.95rem; color: #1f2937;">
                    Tingkat Keyakinan Model: <strong>{confidence:.1f}%</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        prob_df = pd.DataFrame(
            [
                {
                    "Kelas": GRADE_INFO[c]["label"],
                    "Keterangan": GRADE_INFO[c]["desc"],
                    "Probabilitas (%)": round(prob_map.get(c, 0.0) * 100, 2),
                    "Warna": GRADE_INFO[c]["color"],
                }
                for c in sorted(GRADE_INFO.keys())
            ]
        )

        fig = px.bar(
            prob_df,
            x="Kelas",
            y="Probabilitas (%)",
            text="Probabilitas (%)",
            color="Kelas",
            color_discrete_map={
                GRADE_INFO[c]["label"]: GRADE_INFO[c]["color"]
                for c in sorted(GRADE_INFO.keys())
            },
            hover_data=["Keterangan"],
            title="Distribusi Probabilitas Kelas Nilai",
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(
            showlegend=False,
            yaxis_range=[0, 108],
            height=330,
            margin=dict(t=45, b=20, l=20, r=20),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### 💡 Rekomendasi Belajar Otomatis")
        for tip in build_recommendations(
            study_time, absences, tutoring, parental_support, extracurricular, pred_class
        ):
            st.info(tip)

    if metadata:
        with st.expander("ℹ️ Informasi & Performa Model Machine Learning"):
            m_col1, m_col2, m_col3 = st.columns(3)
            m_col1.metric("Algoritma Terpilih", metadata.get("best_model", "-"))
            m_col2.metric(
                "Akurasi Data Uji",
                f"{metadata.get('test_accuracy', 0) * 100:.2f}%",
            )
            m_col3.metric("Total Data Latih & Uji", f"{metadata.get('dataset_rows', 0):,} siswa")

            if metadata.get("model_comparison"):
                st.markdown("**Perbandingan Model (5-Fold CV & Test Set):**")
                comp_df = pd.DataFrame(metadata["model_comparison"])
                comp_df.columns = [
                    "Model",
                    "CV Accuracy (Mean)",
                    "CV Std",
                    "Test Accuracy",
                ]
                st.dataframe(comp_df, use_container_width=True, hide_index=True)

            if metadata.get("feature_importances"):
                imp_df = pd.DataFrame(
                    [
                        {"Fitur": k, "Importance": v}
                        for k, v in metadata["feature_importances"].items()
                    ]
                ).sort_values("Importance", ascending=True)
                fig_imp = px.bar(
                    imp_df,
                    x="Importance",
                    y="Fitur",
                    orientation="h",
                    title="Tingkat Pengaruh Fitur (Feature Importance)",
                    height=260,
                )
                fig_imp.update_layout(margin=dict(t=40, b=20, l=20, r=20))
                st.plotly_chart(fig_imp, use_container_width=True)


if __name__ == "__main__":
    main()
