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
DATA_PATH = BASE_DIR / "data" / "Student_performance_data _.csv"
FEATURES = [
    "StudyTimeWeekly",
    "Absences",
    "Tutoring",
    "ParentalSupport",
    "ParentalEducation",
    "Extracurricular",
]

PRIMARY_NAVY = "#1E3A8A"
ACCENT_AMBER = "#F59E0B"
ACCENT_ORANGE = "#EA580C"

GRADE_INFO = {
    0: {
        "label": "Grade A",
        "desc": "Sangat Memuaskan",
        "color": "#15803D",
        "bg": "#ECFDF5",
        "border": "#10B981",
    },
    1: {
        "label": "Grade B",
        "desc": "Baik",
        "color": "#1E3A8A",
        "bg": "#EFF6FF",
        "border": "#3B82F6",
    },
    2: {
        "label": "Grade C",
        "desc": "Cukup",
        "color": "#B45309",
        "bg": "#FFFBEB",
        "border": "#F59E0B",
    },
    3: {
        "label": "Grade D",
        "desc": "Kurang",
        "color": "#C2410C",
        "bg": "#FFF7ED",
        "border": "#EA580C",
    },
    4: {
        "label": "Grade F",
        "desc": "Perlu Perbaikan Serius",
        "color": "#B91C1C",
        "bg": "#FEF2F2",
        "border": "#EF4444",
    },
}

PARENTAL_SUPPORT_LABELS = {
    0: "Tidak Ada",
    1: "Rendah",
    2: "Sedang",
    3: "Tinggi",
    4: "Sangat Tinggi",
}

PARENTAL_EDU_LABELS = {
    0: "Tidak Sekolah / SD",
    1: "SMA / Sederajat",
    2: "Diploma (D1–D3)",
    3: "Sarjana (S1)",
    4: "Pascasarjana (S2/S3)",
}

PRESETS = {
    "rajin": {
        "study_time": 16.0,
        "absences": 1,
        "tutoring": 1,
        "parental_support": 4,
        "parental_edu": 3,
        "extracurricular": 1,
    },
    "rata": {
        "study_time": 10.0,
        "absences": 6,
        "tutoring": 0,
        "parental_support": 2,
        "parental_edu": 2,
        "extracurricular": 1,
    },
    "berisiko": {
        "study_time": 3.5,
        "absences": 18,
        "tutoring": 0,
        "parental_support": 1,
        "parental_edu": 1,
        "extracurricular": 0,
    },
}


@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Model `model_nilai.pkl` gagal dimuat dan dataset CSV tidak ditemukan."
        )

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES].copy()
    y = df["GradeClass"].astype(int).copy()
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_split=6,
        min_samples_leaf=3,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


@st.cache_data
def load_metadata() -> dict:
    if METADATA_PATH.exists():
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return {}


def init_session_state() -> None:
    defaults = PRESETS["rata"]
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(preset_key: str) -> None:
    for key, val in PRESETS[preset_key].items():
        st.session_state[key] = val


def inject_custom_css() -> None:
    st.markdown(
        f"""
        <style>
        /* Global smooth academic theme */
        .stApp {{
            background-color: #F8FAFC;
            color: #0F172A;
        }}
        .block-container {{
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }}

        /* High-contrast readable typography for all labels & captions */
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {{
            color: #334155 !important;
            font-size: 0.92rem !important;
            font-weight: 500 !important;
            opacity: 1 !important;
        }}
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label {{
            color: #0F172A !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
        }}
        [data-testid="stMarkdownContainer"] p {{
            color: #1E293B;
        }}
        [data-testid="stMetricLabel"] p {{
            color: #334155 !important;
            font-weight: 600 !important;
        }}
        [data-testid="stMetricValue"] {{
            color: {PRIMARY_NAVY} !important;
        }}
        [data-testid="stExpander"] summary {{
            color: {PRIMARY_NAVY} !important;
            font-weight: 700 !important;
        }}

        /* Hero Banner */
        .edu-hero {{
            background: linear-gradient(135deg, {PRIMARY_NAVY} 0%, #1E40AF 65%, #2563EB 100%);
            border-radius: 16px;
            padding: 1.75rem 2rem;
            color: #FFFFFF;
            box-shadow: 0 10px 28px rgba(30, 58, 138, 0.16);
            border-bottom: 4px solid {ACCENT_AMBER};
            margin-bottom: 1.5rem;
        }}
        .edu-hero-badge {{
            display: inline-block;
            background-color: rgba(245, 158, 11, 0.2);
            color: #FDE68A;
            border: 1px solid rgba(245, 158, 11, 0.45);
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }}
        .edu-hero h1 {{
            color: #FFFFFF !important;
            font-size: 1.85rem !important;
            font-weight: 800 !important;
            margin: 0 0 0.35rem 0 !important;
            line-height: 1.25;
        }}
        .edu-hero p {{
            color: #E2E8F0;
            font-size: 0.98rem;
            margin: 0;
            max-width: 780px;
        }}

        /* Section Card Headers */
        .section-title {{
            color: {PRIMARY_NAVY};
            font-size: 1.12rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }}
        .sub-group-label {{
            color: {PRIMARY_NAVY};
            font-size: 0.85rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            border-left: 3px solid {ACCENT_AMBER};
            padding-left: 0.55rem;
            margin: 0.75rem 0 0.6rem 0;
        }}

        /* Smooth Container Cards */
        div[data-testid="stForm"], div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: #FFFFFF;
            border-radius: 14px !important;
            border: 1px solid #E2E8F0 !important;
            box-shadow: 0 4px 18px rgba(15, 23, 42, 0.04);
            transition: box-shadow 0.25s ease, transform 0.25s ease;
        }}

        /* Primary Submit Button (Navy with warm Amber/Orange hover) */
        div[data-testid="stFormSubmitButton"] > button {{
            background: linear-gradient(90deg, {PRIMARY_NAVY} 0%, #1D4ED8 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 0.65rem 1.2rem !important;
            font-weight: 700 !important;
            font-size: 1rem !important;
            box-shadow: 0 4px 12px rgba(30, 58, 138, 0.22);
            transition: all 0.25s ease !important;
        }}
        div[data-testid="stFormSubmitButton"] > button:hover {{
            background: linear-gradient(90deg, {ACCENT_ORANGE} 0%, {ACCENT_AMBER} 100%) !important;
            box-shadow: 0 6px 16px rgba(234, 88, 12, 0.28);
            transform: translateY(-1px);
        }}

        /* Preset Buttons */
        div.stButton > button {{
            border-radius: 10px !important;
            border: 1px solid #CBD5E1 !important;
            background-color: #FFFFFF !important;
            color: {PRIMARY_NAVY} !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
            transition: all 0.2s ease !important;
        }}
        div.stButton > button:hover {{
            border-color: {ACCENT_AMBER} !important;
            background-color: #FFFBEB !important;
            color: #92400E !important;
        }}

        /* Result Card */
        .result-card {{
            border-radius: 14px;
            padding: 1.3rem 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05);
            transition: all 0.25s ease;
        }}

        /* Recommendation Pill */
        .rec-item {{
            background-color: #FFFBEB;
            border-left: 4px solid {ACCENT_AMBER};
            padding: 0.75rem 1rem;
            border-radius: 0 10px 10px 0;
            margin-bottom: 0.55rem;
            color: #1E293B;
            font-size: 0.92rem;
            line-height: 1.45;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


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
            f"Jumlah absensi cukup tinggi (<strong>{absences} kali</strong>). Kurangi ketidakhadiran karena "
            "absensi merupakan faktor paling berpengaruh terhadap penurunan nilai."
        )
    elif absences > 4:
        tips.append(
            f"Absensi berada di tingkat sedang (<strong>{absences} kali</strong>). Usahakan menjaga kehadiran "
            "di bawah 5 kali per semester untuk peluang nilai lebih optimal."
        )
    else:
        tips.append(
            "Tingkat kehadiran sangat baik. Pertahankan konsistensi masuk kelas."
        )

    if study_time < 8:
        tips.append(
            f"Waktu belajar mandiri masih rendah (<strong>{study_time:.1f} jam/minggu</strong>). "
            "Tingkatkan minimal menjadi 10–15 jam/minggu dengan jadwal terstruktur."
        )
    elif study_time < 14:
        tips.append(
            f"Waktu belajar mandiri cukup baik (<strong>{study_time:.1f} jam/minggu</strong>). "
            "Menambah 2–3 jam latihan soal per minggu dapat membantu menaikkan predikat."
        )
    else:
        tips.append(
            f"Alokasi belajar mandiri sangat baik (<strong>{study_time:.1f} jam/minggu</strong>). "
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

    init_session_state()
    inject_custom_css()

    st.markdown(
        """
        <div class="edu-hero">
            <div class="edu-hero-badge">🎓 SISTEM CERDAS AKADEMIK • MACHINE LEARNING</div>
            <h1>Sistem Prediksi Performa &amp; Kelas Nilai Siswa</h1>
            <p>
                Analisis predikat nilai akhir siswa (Grade A–F) secara interaktif berdasarkan
                kebiasaan belajar, kehadiran, dan dukungan keluarga.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        model = load_model()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    metadata = load_metadata()

    col_input, col_result = st.columns([1.02, 1.18], gap="large")

    with col_input:
        st.markdown('<div class="section-title">📝 Parameter Input Siswa</div>', unsafe_allow_html=True)
        st.caption("Pilih contoh profil cepat atau sesuaikan parameter di bawah secara manual:")

        p_col1, p_col2, p_col3 = st.columns(3)
        with p_col1:
            if st.button("🌟 Siswa Rajin", use_container_width=True):
                apply_preset("rajin")
                st.rerun()
        with p_col2:
            if st.button("📘 Rata-rata", use_container_width=True):
                apply_preset("rata")
                st.rerun()
        with p_col3:
            if st.button("⚠️ Berisiko", use_container_width=True):
                apply_preset("berisiko")
                st.rerun()

        with st.form("prediction_form"):
            st.markdown('<div class="sub-group-label">Kebiasaan Belajar &amp; Kehadiran</div>', unsafe_allow_html=True)
            study_time = st.slider(
                "Jam Belajar Mandiri per Minggu",
                min_value=0.0,
                max_value=20.0,
                value=float(st.session_state["study_time"]),
                step=0.5,
                format="%.1f jam",
                help="Total alokasi waktu belajar mandiri di luar jam kelas (0–20 jam/minggu).",
            )
            absences = st.slider(
                "Jumlah Ketidakhadiran (Absensi / Semester)",
                min_value=0,
                max_value=30,
                value=int(st.session_state["absences"]),
                step=1,
                format="%d kali",
                help="Total ketidakhadiran/bolos selama satu semester (0–30 kali).",
            )

            st.markdown('<div class="sub-group-label">Dukungan &amp; Aktivitas Siswa</div>', unsafe_allow_html=True)
            tutoring = st.segmented_control(
                "Bimbingan Belajar / Les Tambahan",
                options=[0, 1],
                default=int(st.session_state["tutoring"]),
                format_func=lambda x: "Ya, Ikut Les" if x == 1 else "Tidak Ikut",
                selection_mode="single",
            )
            if tutoring is None:
                tutoring = 0

            extracurricular = st.segmented_control(
                "Keaktifan Ekstrakurikuler",
                options=[0, 1],
                default=int(st.session_state["extracurricular"]),
                format_func=lambda x: "Ya, Aktif" if x == 1 else "Tidak Aktif",
                selection_mode="single",
            )
            if extracurricular is None:
                extracurricular = 0

            parental_support = st.select_slider(
                "Tingkat Dukungan Orang Tua",
                options=list(PARENTAL_SUPPORT_LABELS.keys()),
                value=int(st.session_state["parental_support"]),
                format_func=lambda x: PARENTAL_SUPPORT_LABELS[x],
            )

            parental_edu = st.selectbox(
                "Pendidikan Terakhir Orang Tua",
                options=list(PARENTAL_EDU_LABELS.keys()),
                index=int(st.session_state["parental_edu"]),
                format_func=lambda x: PARENTAL_EDU_LABELS[x],
            )

            submitted = st.form_submit_button(
                "🔍 Prediksi Nilai Sekarang", use_container_width=True
            )

            if submitted:
                st.session_state["study_time"] = study_time
                st.session_state["absences"] = absences
                st.session_state["tutoring"] = tutoring
                st.session_state["parental_support"] = parental_support
                st.session_state["parental_edu"] = parental_edu
                st.session_state["extracurricular"] = extracurricular

    with col_result:
        st.markdown('<div class="section-title">📊 Hasil Prediksi &amp; Analisis</div>', unsafe_allow_html=True)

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

        status_note = (
            "Hasil prediksi terbaru berdasarkan parameter yang Anda pilih."
            if submitted
            else "Menampilkan preview prediksi awal. Ubah parameter lalu klik **Prediksi Nilai Sekarang**."
        )
        st.caption(status_note)

        st.markdown(
            f"""
            <div class="result-card" style="
                background-color: {info['bg']};
                border: 1px solid {info['border']}40;
                border-left: 6px solid {info['border']};
            ">
                <div style="font-size: 0.82rem; color: #475569; font-weight: 700; letter-spacing: 0.04em;">
                    PREDIKSI PREDIKAT NILAI AKHIR
                </div>
                <div style="font-size: 2rem; font-weight: 800; color: {info['color']}; margin: 0.2rem 0 0.35rem 0;">
                    {info['label']} — {info['desc']}
                </div>
                <div style="font-size: 0.95rem; color: #1E293B;">
                    Tingkat Keyakinan Model:
                    <span style="
                        background-color: {PRIMARY_NAVY};
                        color: #FFFFFF;
                        padding: 0.15rem 0.6rem;
                        border-radius: 999px;
                        font-weight: 700;
                        font-size: 0.88rem;
                        margin-left: 0.25rem;
                    ">{confidence:.1f}%</span>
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
        fig.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="outside",
            marker_line_width=0,
        )
        fig.update_layout(
            showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            yaxis_range=[0, 110],
            yaxis_title="Probabilitas (%)",
            xaxis_title="",
            title_font=dict(size=15, color=PRIMARY_NAVY),
            height=310,
            margin=dict(t=45, b=15, l=15, r=15),
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            f'<div class="section-title" style="margin-top:0.4rem;">💡 Rekomendasi Belajar Otomatis</div>',
            unsafe_allow_html=True,
        )
        for tip in build_recommendations(
            study_time, absences, tutoring, parental_support, extracurricular, pred_class
        ):
            st.markdown(f'<div class="rec-item">{tip}</div>', unsafe_allow_html=True)

    if metadata:
        with st.expander("ℹ️ Informasi & Performa Model Machine Learning"):
            m_col1, m_col2, m_col3 = st.columns(3)
            m_col1.metric("Algoritma Terpilih", metadata.get("best_model", "-"))
            m_col2.metric(
                "Akurasi Data Uji",
                f"{metadata.get('test_accuracy', 0) * 100:.2f}%",
            )
            m_col3.metric(
                "Total Data Latih & Uji", f"{metadata.get('dataset_rows', 0):,} siswa"
            )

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
                    color_discrete_sequence=[PRIMARY_NAVY],
                    height=260,
                )
                fig_imp.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    title_font=dict(size=14, color=PRIMARY_NAVY),
                    margin=dict(t=40, b=20, l=20, r=20),
                )
                st.plotly_chart(fig_imp, use_container_width=True)


if __name__ == "__main__":
    main()
