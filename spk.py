"""
=============================================================
  SPK REKOMENDASI MENU MAKANAN UNTUK PASIEN IBD
  Metode: Decision Tree (Analisis Kondisi) + TOPSIS (Rekomendasi Makanan)
  Diet: Specific Carbohydrate Diet (SCD)

  Referensi filter SCD:
  - Gottschall, E. (2012) — SCD ketat
  - Olendzki et al. (2014) — SCD berbasis bukti klinis

  Logika kondisi (3 level):
  - Flare-Up Berat / Flare-Up Ringan → SCD KETAT
    Karbo: hanya singkong & talas (kentang & ubi dilarang)
  - Remission → SCD BERTAHAP (Olendzki et al., 2014 — fase bertahap)
    Karbo: singkong & talas DIIZINKAN kembali (pati mudah dicerna)
    Kentang & ubi jalar tetap dilarang
  - Healthy → SCD FLEKSIBEL
    Kentang & ubi boleh (tidak ada tanda IBD aktif)
=============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import plotly.graph_objects as go
import datetime
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="SPK Diet IBD",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Lora:ital,wght@0,400;0,600;1,400&display=swap');

html, body, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }

.main-header {
    background: linear-gradient(135deg, #0f4c81 0%, #1a7a5e 100%);
    padding: 2.2rem 2.5rem; border-radius: 20px; margin-bottom: 2rem;
    color: white; text-align: center; position: relative; overflow: hidden;
}
.main-header::before {
    content:''; position:absolute; top:-40px; right:-40px;
    width:200px; height:200px; background:rgba(255,255,255,0.05); border-radius:50%;
}
.main-header h1 { font-size:1.9rem; font-weight:800; margin:0; letter-spacing:-0.5px; }
.main-header p  { font-size:0.9rem; margin:0.6rem 0 0; opacity:0.85; }

.condition-card {
    border-radius:16px; padding:1.4rem 1.6rem; text-align:center;
    font-weight:700; font-size:1rem; margin:0.5rem 0;
    box-shadow:0 4px 20px rgba(0,0,0,0.08);
}
.flare-berat  { background:#fff1f0; color:#b91c1c; border:1.5px solid #fecaca; }
.flare-ringan { background:#fffbeb; color:#b45309; border:1.5px solid #fde68a; }
.remission    { background:#f0fdf4; color:#15803d; border:1.5px solid #bbf7d0; }
.healthy      { background:#eff6ff; color:#1d4ed8; border:1.5px solid #bfdbfe; }

.section-title {
    font-size:1.1rem; font-weight:700; color:#0f4c81;
    border-bottom:2.5px solid #0f4c81;
    padding-bottom:0.35rem; margin:1.8rem 0 1.2rem; letter-spacing:-0.2px;
}
.meal-time-header {
    font-family:'Lora',serif; font-size:1.05rem; font-weight:600;
    padding:0.6rem 1rem; border-radius:10px;
    border-left:4px solid #0f4c81; margin-bottom:1rem;
}
.food-badge {
    display:inline-flex; align-items:center; gap:4px;
    padding:0.2rem 0.65rem; border-radius:999px;
    font-size:0.7rem; font-weight:700; letter-spacing:0.4px;
    text-transform:uppercase; margin-bottom:0.45rem;
}
.badge-karbo   { background:#fef3c7; color:#92400e; }
.badge-lauk    { background:#fee2e2; color:#991b1b; }
.badge-sayur   { background:#dcfce7; color:#166534; }
.badge-buah    { background:#f3e8ff; color:#6b21a8; }
.badge-cemilan { background:#e0f2fe; color:#075985; }
.badge-minuman { background:#d1fae5; color:#065f46; }

.food-row {
    display:flex; align-items:center; gap:8px;
    padding:0.5rem 0.65rem; border-radius:9px; margin-bottom:4px;
    background:#f8fafc; border:1px solid #e2e8f0; font-size:0.84rem;
}
.food-row-best {
    display:flex; align-items:center; gap:8px;
    padding:0.5rem 0.65rem; border-radius:9px; margin-bottom:4px;
    background:#f0fdf4; border:1.5px solid #86efac; font-size:0.84rem;
}
.food-rank  { font-size:0.95rem; min-width:20px; text-align:center; }
.food-name  { font-weight:600; color:#1e293b; flex:1; white-space:normal; word-break:break-word; }
.food-meta  { font-size:0.74rem; color:#94a3b8; white-space:nowrap; }
.food-score      { font-size:0.71rem; font-weight:700; color:#0f4c81; background:#eff6ff; padding:2px 6px; border-radius:6px; white-space:nowrap; }
.food-score-best { font-size:0.71rem; font-weight:700; color:#166534; background:#dcfce7; padding:2px 6px; border-radius:6px; white-space:nowrap; }

.meal-card-wrap {
    background:white; border-radius:16px; padding:1.2rem 1.3rem;
    border:1px solid #e2e8f0; box-shadow:0 2px 12px rgba(0,0,0,0.05); margin-bottom:1rem;
}
.meal-card-wrap-best {
    background:white; border-radius:16px; padding:1.2rem 1.3rem;
    border:1.5px solid #86efac; box-shadow:0 2px 16px rgba(34,197,94,0.10); margin-bottom:1rem;
}

.info-box  { background:#eff6ff; border-left:4px solid #3b82f6; border-radius:10px; padding:0.9rem 1.1rem; margin:0.8rem 0; font-size:0.875rem; color:#1e40af; }
.warn-box  { background:#fffbeb; border-left:4px solid #f59e0b; border-radius:10px; padding:0.9rem 1.1rem; margin:0.8rem 0; font-size:0.875rem; color:#92400e; }
.best-box  { background:#f0fdf4; border-left:4px solid #22c55e; border-radius:10px; padding:0.9rem 1.1rem; margin:0.8rem 0; font-size:0.875rem; color:#166534; }
.daily-box { background:#faf5ff; border-left:4px solid #a855f7; border-radius:10px; padding:0.9rem 1.1rem; margin:0.8rem 0; font-size:0.875rem; color:#6b21a8; }
.scd-note-box { background:#fef9e7; border-left:4px solid #d97706; border-radius:10px; padding:0.9rem 1.1rem; margin:0.8rem 0; font-size:0.82rem; color:#78350f; line-height:1.7; }

[data-testid="stSidebar"] { background:#f8fafc; }
[data-testid="stSidebar"] * { color:#1e293b !important; }
[data-testid="stSidebar"] h3 { color:#0f4c81 !important; font-size:0.95rem !important; }
.sidebar-section {
    background:white; border-radius:12px; padding:0.9rem 1rem;
    margin-bottom:0.8rem; border:1px solid #e2e8f0;
    font-size:0.85rem; line-height:1.8; color:#1e293b;
}
.stButton>button {
    background:linear-gradient(135deg,#0f4c81,#1a7a5e);
    color:white; border:none; border-radius:12px;
    padding:0.7rem 2rem; font-weight:700; font-size:0.95rem; width:100%;
    box-shadow:0 4px 15px rgba(15,76,129,0.25); transition:all 0.2s;
}
.stButton>button:hover { transform:translateY(-2px); box-shadow:0 8px 25px rgba(15,76,129,0.35); }
.slot-divider { border:none; border-top:1px dashed #e2e8f0; margin:0.7rem 0; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  KONSTANTA SCD
#  Sumber: Gottschall (2012) & Olendzki et al. (2014)
# ═══════════════════════════════════════════════════════════

# ── Grain yang SELALU dilarang SCD (semua kondisi) ────────────────────
# Beras, ketan, mie, roti, jagung, sagu = polisakarida kompleks
SCD_GRAIN_ALWAYS = {
    # Beras & nasi
    'beras giling masak (nasi)', 'beras ketan hitam kukus', 'beras ketan hitam tape',
    'beras ketan putih kukus', 'beras ketan putih tape', 'ketan hitam matang',
    'ketan putih matang', 'nasi', 'nasi beras merah', 'nasi goreng', 'nasi jagung',
    'nasi rames', 'nasi tim', 'nasi uduk', 'buras', 'ketupat ketan', 'ketupat tahu',
    'gendar goreng', 'gatot', 'tiwul', 'bubur', 'bubur tinotuan (manado)', 'dodol', 'jenang',
    # Mie & pasta
    'bihun', 'bihun goreng', 'bihun goreng instan', 'mie aceh rebus', 'mie ayam',
    'mie bakso', 'mie goreng', 'mie pangsit basah', 'misoa', 'makaroni', 'spaghetti',
    # Roti & produk tepung terigu
    'roti gambang', 'roti putih', 
    # Sagu
    'bubur sagu', 'papeda',
    # Cemilan berbasis ketan/beras
    'tapai beras', 'tapai ketan hitam', 'tapai ketan putih',
    'widaran', 'yangko', 'wingko babat', 'onde-onde', 'ongol-ongol', 'intip goreng', 'misro',
}

# ── Karbo yang dilarang saat FLARE-UP (SCD KETAT) ─────────────────────
# Saat flare: semua umbi dilarang termasuk singkong & talas
# Referensi: Gottschall (2012) — semua pati dilarang saat inflamasi aktif
SCD_FLARE_KARBO_FORBIDDEN = {
    # Kentang dan olahannya
    'kentang', 'kentang goreng', 'kentang rebus', 'kentang kukus',
    'kentang panggang', 'perkedel kentang', 'kroket kentang',
    'sup kentang', 'kentang balado', 'keripik kentang', 'keripik gadung',
    # Ubi jalar dan olahannya
    'ubi cilembu', 'ubi jalar goreng', 'ubi jalar kuning kukus',	'ubi jalar kuning segar', 'ubi jalar manis segar', 'ubi jalar merah', 'ubi jalar merah segar', 'ubi jalar putih', 'ubi jalar rebus', 'ubi jalar sayur', 'kolak ubi', 'ubi goreng', 'ubi rebus', 'ubi kukus','keripik ubi', 'kue ubi',
    # Singkong dan olahannya — dilarang saat flare aktif
    'singkong', 'singkong kukus', 'singkong goreng', 'singkong tape',
    'getuk singkong', 'opak singkong', 'kecimpring singkong goreng',
    'keripik singkong', 'kerimpik singkong berbumbu', 'ketela pohon kuning', 'ketela singkong segar', 'ketela pohon/singkong kukus', 'getuk lindri', 'getuk goreng',
    # Talas dan olahannya — dilarang saat flare aktif
    'talas', 'tales', 'talas bogor kukus', 'tales kukus', 'tales mentah',
}

# ── Karbo yang dilarang saat REMISI (SCD BERTAHAP) ─────────────────────
# Saat remisi: singkong & talas DIIZINKAN kembali secara bertahap
# Referensi: Olendzki et al. (2014) — fase 2 IBD-AID memperkenalkan
# kembali umbi bertekstur lunak berbasis pati sederhana (mudah dicerna
# di usus halus, tidak menjadi substrat bakteri pro-inflamasi di kolon)
SCD_REMISSION_KARBO_FORBIDDEN = {
    # Kentang tetap dilarang (resistant starch, substrat bakteri)
    'kentang', 'kentang goreng', 'kentang rebus', 'kentang kukus',
    'kentang panggang', 'perkedel kentang', 'kroket kentang',
    'sup kentang', 'kentang balado', 'keripik kentang', 'keripik gadung',
    # Singkong & talas TIDAK diizinkan saat remisi
    'singkong', 'singkong kukus', 'singkong goreng', 'singkong tape',
    'getuk singkong', 'opak singkong', 'kecimpring singkong goreng',
    'keripik singkong', 'kerimpik singkong berbumbu', 'ketela pohon kuning', 'ketela singkong segar', 'ketela pohon/singkong kukus', 'getuk lindri', 'getuk goreng',
    # Talas dan olahannya — dilarang saat flare aktif
    'talas', 'tales', 'talas bogor kukus', 'tales kukus', 'tales mentah',
}

# ── Minuman yang dilarang SCD (Gottschall 2012) ───────────────────────
SCD_FORBIDDEN_DRINKS = {
    'teh', 'teh manis', 'teh tawar', 'teh hijau', 'teh hitam',
    'teh botol', 'teh poci', 'es teh', 'es teh manis',
    'kopi', 'kopi hitam', 'kopi susu', 'kopi instan', 'es kopi',
    'bir', 'minuman bersoda', 'soda',
    'susu kedelai', 'sari kedelai', 'susu bubuk', 'susu kambing', 'susu sapi', 'susu kental manis', 'susu kerbau', 'susu skim bubuk', 'susu skim (tak berlemak)', 'susu skim segar', 'es krim', 'putu mayang', 'sari kedelai', 'sirup', 'minuman sirup', 'es sirup',
}

# ── Kacang yang dilarang SCD (Olendzki 2014) ─────────────────────────
SCD_FORBIDDEN_LEGUMES = {
    'buncis', 'buncis rebus', 'tumis buncis', 'tempe gembus', 
    'kedelai', 'tempe', 'tahu', 'tempe goreng', 'tempe kedelai murni goreng', 'tempe sayur', 'keripik tempe', 'kripik tempe goreng',
    'kacang tanah goreng', 'kacang tanah atom', 'kacang tanah kering', 'kacang tanah rebus', 'oncom kedele', 'keripik oncom', 'oncom', 'oncom goreng', 'oncom kacang hijau + singkong', 'oncom merah goreng','kacang tanah rebus berkulit', 'kacang tanah rempeyek', 'rempeyek kacang tolo','rempeyek kacang uci',
    'kembang tahu', 'kacang kedelai basah', 'kacang kedelai goreng', 'kacang kedelai rebus', 'kacang kedelai kukus', 'kacang kedelai kering', 'kacang kedelai segar', 'kacang hitam kering', 'kacang ijo', 'kacang merah', 'kacang merah kering', 'kacang merah segar', 'kacang merah tua kering', 'kacang komak segar', 'kacang arab', 'kacang atom', 'kacang sukro', 'kacang sukro putih', 'kacang telur',
}

# ── Sayuran yang dilarang SCD (Gottschall 2012) ───────────────────────
SCD_FORBIDDEN_VEGGIES = {
    'jagung kuning giling', 'jagung kuning muda', 'jagung kuning pipil baru',
    'jagung kuning pipil rebus', 'jagung kuning segar', 'jagung muda',
    'jagung muda rebus', 'jagung putih muda', 'jagung putih segar', 'jagung rebus',
}

# ── Kategori yang seluruhnya dieksklusi ──────────────────────────────
SCD_EXCLUDED_CATEGORIES = [
    "cemilan berat",
    "coklat dan permen",
    "lemak",
]

# ── Pengelompokan kategori dataset → slot menu ────────────────────────
CATEGORY_GROUPS = {
    "karbohidrat": ["karbohidrat"],
    "lauk":        ["lauk"],
    "sayur":       ["sayur"],
    "buah":        ["buah"],
    "cemilan":     ["cemilan"],
    "minuman":     ["minuman"],
}

# ── Struktur menu harian ──────────────────────────────────────────────
MEAL_STRUCTURE = {
    "🌅 Sarapan": {
        "seed": 0, "color": "#0f4c81", "bg": "#f0f6ff",
        "slots": [
            ("Karbohidrat", "karbohidrat", "🍠"),
            ("Lauk",        "lauk",        "🍳"),
            ("Minuman",     "minuman",     "🥤"),
        ]
    },
    "☀️ Makan Siang": {
        "seed": 100, "color": "#b45309", "bg": "#fffbeb",
        "slots": [
            ("Karbohidrat", "karbohidrat", "🍠"),
            ("Lauk",        "lauk",        "🍖"),
            ("Sayuran",     "sayur",       "🥦"),
            ("Minuman",     "minuman",     "🥤"),
        ]
    },
    "🍎 Camilan Sore": {
        "seed": 200, "color": "#6b21a8", "bg": "#faf5ff",
        "slots": [
            ("Buah Segar",  "buah",    "🍎"),
            ("Cemilan SCD", "cemilan", "🫙"),
        ]
    },
    "🌙 Makan Malam": {
        "seed": 300, "color": "#166534", "bg": "#f0fdf4",
        "slots": [
            ("Karbohidrat", "karbohidrat", "🍠"),
            ("Lauk",        "lauk",        "🐟"),
            ("Sayuran",     "sayur",       "🥬"),
        ]
    },
}

BADGE_CLASS = {
    "karbohidrat": "badge-karbo",
    "lauk":        "badge-lauk",
    "sayur":       "badge-sayur",
    "buah":        "badge-buah",
    "cemilan":     "badge-cemilan",
    "minuman":     "badge-minuman",
}


# ═══════════════════════════════════════════════════════════
#  MODUL 1: LOAD DATA
# ═══════════════════════════════════════════════════════════

@st.cache_data
def load_gastrointestinal_data():
    """
    Load dataset gastrointestinal dan buat label kondisi IBD secara domain-driven.

    Dataset asli (gastrointestinal_disease_dataset.csv) berisi data klinis pasien
    dengan kolom Disease_Class berisi gejala dominan (bukan tingkat keparahan IBD).
    Label IBD_Condition dibuat menggunakan threshold klinis berbasis referensi medis:

    Threshold biomarker (Referensi: ESPEN Guidelines & BSG IBD Guidelines):
    - CRP/ESR (C-Reactive Protein)  : penanda inflamasi sistemik
      Normal < 10 mg/L; IBD aktif > 10 mg/L; berat > 30 mg/L
    - Fecal Calprotectin            : penanda spesifik inflamasi mukosa usus
      Normal < 50 µg/g; borderline 50-250; IBD aktif > 250; berat > 400 µg/g

    Aturan klasifikasi:
    - Flare-Up Berat  : CRP > 30 AND FCP > 400 AND skor gejala ≥ 3
    - Flare-Up Ringan : CRP > 10 AND FCP > 250 AND skor gejala ≥ 2
    - Remission       : CRP ≤ 10 AND FCP ≤ 250 AND skor gejala ≥ 1
    - Healthy         : Semua di bawah threshold (tidak ada tanda IBD aktif)

    Skor gejala = jumlah gejala positif dari 5 gejala utama IBD:
    Abdominal_Pain + Rectal_Bleeding + Diarrhea + Weight_Loss + Appetite_Loss
    (masing-masing bernilai 0 atau 1)
    """
    df = pd.read_csv("gastrointestinal_disease_dataset.csv")

    def classify_ibd(row):
        crp = row['CRP_ESR']; fcp = row['Fecal_Calprotectin']
        s   = (row['Abdominal_Pain'] + row['Rectal_Bleeding'] +
               row['Diarrhea'] + row['Weight_Loss'] + row['Appetite_Loss'])
        if   crp > 30  and fcp > 400 and s >= 3:  return "Flare-Up Berat"
        elif crp > 10  and fcp > 250 and s >= 2:  return "Flare-Up Ringan"
        elif crp <= 10 and fcp <= 250 and s >= 1: return "Remission"
        else:                                      return "Healthy"

    df['IBD_Condition'] = df.apply(classify_ibd, axis=1)
    features = ['Age','BMI','CRP_ESR','Fecal_Calprotectin','Diarrhea',
                'Rectal_Bleeding','Abdominal_Pain','Weight_Loss',
                'Appetite_Loss','Stress_Level','Bowel_Movement_Frequency']
    return df[features + ['IBD_Condition']].dropna(), features, 'IBD_Condition'


@st.cache_data
def load_food_data():
    """
    Load dan bersihkan dataset makanan Indonesia (IndonesianFood.csv).

    Preprocessing yang dilakukan:
    - Strip whitespace pada nilai kolom kategoris (menghindari mismatch ' soft' vs 'soft')
    - Lowercase semua nilai kategoris untuk konsistensi pencocokan

    Kolom kategoris yang dinormalisasi:
    - fiber_level  : low / medium / high
    - spicy_level  : no / low / medium / high
    - texture      : soft / medium / hard
    - lactose_free : yes / no
    - category     : karbohidrat / lauk / sayur / buah / cemilan /
                     cemilan berat / minuman
    """
    df = pd.read_csv("IndonesianFood.csv")
    for c in ['fiber_level','spicy_level','texture','lactose_free','category','insoluble_fiber']:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip().str.lower()
    if 'notes' in df.columns:
        df['notes'] = df['notes'].astype(str).str.strip()
        df['notes'] = df['notes'].replace('nan', '')
    return df


# ═══════════════════════════════════════════════════════════
#  MODUL 2: DECISION TREE
# ═══════════════════════════════════════════════════════════

@st.cache_resource
def train_decision_tree(df_model, features, target):
    """
    Training model Decision Tree Classifier untuk klasifikasi kondisi IBD.

    Algoritma Decision Tree membangun pohon keputusan dengan memilih fitur
    terbaik pada setiap node berdasarkan kriteria Gini Impurity.

    Parameter model:
    - max_depth=5          : Membatasi kedalaman pohon maksimal 5 level
                             untuk mencegah overfitting. Pohon terlalu dalam
                             akan menghafal data latih (overfitting).
    - min_samples_split=20 : Node hanya akan di-split jika memiliki minimal
                             20 sampel. Mencegah split pada node dengan data
                             terlalu sedikit yang tidak representatif.
    - min_samples_leaf=10  : Setiap leaf node harus memiliki minimal 10 sampel.
                             Memastikan setiap keputusan didukung data cukup.
    - class_weight='balanced': Menyesuaikan bobot kelas secara otomatis
                             berbanding terbalik dengan frekuensi kelas.
                             Penting karena distribusi label IBD tidak seimbang
                             (Healthy >> Flare-Up Berat dalam dataset).
    - random_state=42      : Seed untuk reprodusibilitas hasil.

    Split data:
    - Rasio train:test = 80:20
    - Stratified split: proporsi tiap kelas dijaga sama di train & test set
      untuk evaluasi yang representatif.

    Fitur input (11 fitur):
    - Age, BMI                    : Demografis pasien
    - CRP_ESR, Fecal_Calprotectin : Penanda inflamasi (biomarker utama IBD)
    - Diarrhea, Rectal_Bleeding,  : Gejala klinis utama IBD
      Abdominal_Pain, Weight_Loss,
      Appetite_Loss
    - Stress_Level                : Faktor psikologis (stres memperburuk IBD)
    - Bowel_Movement_Frequency    : Frekuensi BAB (indikator aktivitas IBD)

    Output: 4 kelas kondisi IBD
    - Flare-Up Berat  : CRP>30, FCP>400, ≥3 gejala positif
    - Flare-Up Ringan : CRP>10, FCP>250, ≥2 gejala positif
    - Remission       : CRP≤10, FCP≤250, ≥1 gejala ringan
    - Healthy         : Tidak ada tanda inflamasi signifikan
    """
    X  = df_model[features].values
    y  = df_model[target].values
    le = LabelEncoder()
    ye = le.fit_transform(y)
    Xtr,Xte,ytr,yte = train_test_split(X, ye, test_size=0.2, random_state=42, stratify=ye)
    clf = DecisionTreeClassifier(max_depth=5, min_samples_split=20,
                                  min_samples_leaf=10, random_state=42, class_weight='balanced')
    clf.fit(Xtr, ytr)
    acc = accuracy_score(yte, clf.predict(Xte))
    return clf, le, round(acc*100, 2)


def predict_condition(model, le, data):
    """
    Prediksi kondisi IBD pasien menggunakan model Decision Tree yang sudah dilatih.

    Proses:
    1. Input data pasien diubah menjadi array numpy (1 baris, 11 kolom)
    2. Model memprediksi kelas dengan probabilitas tertinggi
    3. Label encoder mengubah indeks numerik kembali ke label teks
    4. predict_proba() menghasilkan probabilitas untuk semua 4 kelas

    Returns:
    - label (str)     : kondisi IBD terdeteksi
    - prob_dict (dict): probabilitas tiap kelas dalam persen, contoh:
      {'Flare-Up Berat': 2.3, 'Flare-Up Ringan': 5.1, 'Remission': 89.4, 'Healthy': 3.2}
    """
    X     = np.array(data).reshape(1, -1)
    idx   = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    label = le.inverse_transform([idx])[0]
    return label, {c: round(p * 100, 1) for c, p in zip(le.classes_, proba)}


# ═══════════════════════════════════════════════════════════
#  MODUL 3: FILTER SCD
# ═══════════════════════════════════════════════════════════

def filter_scd(df_food, condition, cat_key):
    """
    Filter makanan berdasarkan prinsip SCD dengan tiga level keketatan:
 
    SCD KETAT — Flare-Up Berat & Flare-Up Ringan (Gottschall, 2012):
    - Karbo: SEMUA umbi dilarang (kentang, ubi, singkong, talas)
    - Semua pati kompleks dihindari saat inflamasi aktif
    - Tekstur harus lunak, tidak pedas, serat rendah/sedang
 
    SCD BERTAHAP — Remission (Olendzki et al., 2014 — IBD-AID Phase I):
    - Karbo: ubi jalar DIIZINKAN
      (Sweet Potatoes diizinkan sejak Phase I IBD-AID — fase paling ketat)
    - Kentang TETAP dilarang (tidak ada di fase manapun IBD-AID)
    - Singkong & talas TETAP dilarang (tidak tercantum di IBD-AID)
    - Hanya tingkat kepedasan tinggi yang dieliminasi
 
    SCD FLEKSIBEL — Healthy:
    - Karbo: kentang & ubi boleh (tidak ada IBD aktif)
    - Grain tetap dilarang di semua kondisi
    """
    df = df_food.copy()

    # Step 1: Filter kategori dataset yang sesuai slot
    allowed_cats = CATEGORY_GROUPS.get(cat_key, [])
    if 'category' in df.columns and allowed_cats:
        df = df[df['category'].isin(allowed_cats)]

    # Step 2: Buang kategori yang seluruhnya dilarang SCD
    if 'category' in df.columns:
        df = df[~df['category'].isin(SCD_EXCLUDED_CATEGORIES)]

    # Step 3: Filter berdasarkan nama makanan
    if 'name' in df.columns:
        df = df.copy()
        df['_name_lower'] = df['name'].astype(str).str.strip().str.lower()

        # Grain selalu dilarang (semua kondisi)
        df = df[~df['_name_lower'].isin(SCD_GRAIN_ALWAYS)]
        # Minuman terlarang
        df = df[~df['_name_lower'].isin(SCD_FORBIDDEN_DRINKS)]
        # Legumes terlarang
        df = df[~df['_name_lower'].isin(SCD_FORBIDDEN_LEGUMES)]
        # Sayuran terlarang
        df = df[~df['_name_lower'].isin(SCD_FORBIDDEN_VEGGIES)]

        # Filter karbo berdasarkan level kondisi:
        if condition in ["Flare-Up Berat", "Flare-Up Ringan"]:
            df = df[~df['_name_lower'].isin(SCD_FLARE_KARBO_FORBIDDEN)]
        elif condition == "Remission":
            df = df[~df['_name_lower'].isin(SCD_REMISSION_KARBO_FORBIDDEN)]
        df = df.drop(columns=['_name_lower'])

    # Step 4: Filter tambahan berdasarkan kondisi IBD
    if condition in ["Flare-Up Berat", "Flare-Up Ringan"]:
        if 'texture' in df.columns:
            df = df[df['texture'].isin(['soft'])]
        if 'spicy_level' in df.columns:
            df = df[df['spicy_level'].isin(['no', 'low'])]
        if condition == "Flare-Up Berat":
            if 'fiber_level' in df.columns:
                df = df[df['fiber_level'].isin(['low'])]
        else:
            if 'fiber_level' in df.columns:
                df = df[df['fiber_level'].isin(['low', 'medium'])]
    elif condition == "Remission":
        if 'spicy_level' in df.columns:
            df = df[~df['spicy_level'].isin(['high'])]
    # Healthy: tidak ada filter tambahan

    return df.reset_index(drop=True)


# ═══════════════════════════════════════════════════════════
#  MODUL 4: TOPSIS
# ═══════════════════════════════════════════════════════════

def _compute_topsis(df, condition, top_n):
    """
    Implementasi TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution).

    Langkah-langkah TOPSIS:
    1. Normalisasi matriks keputusan  : r_ij = x_ij / sqrt(sum(x_ij^2))
    2. Pembobotan matriks             : v_ij = w_j * r_ij
    3. Tentukan solusi ideal positif (A+) dan negatif (A-)
       - Kriteria Benefit : A+ = max, A- = min
       - Kriteria Cost    : A+ = min, A- = max
    4. Hitung jarak Euclidean ke A+ dan A-
       - D+_i = sqrt(sum((v_ij - A+_j)^2))
       - D-_i = sqrt(sum((v_ij - A-_j)^2))
    5. Hitung skor preferensi Ci = D- / (D+ + D-)
       Range [0,1] — makin besar = makin dekat ke ideal positif

    Kriteria evaluasi dan jenisnya:
    ┌─────────────────────┬──────────┬─────────────────────────────────────────────┐
    │ Kriteria            │ Jenis    │ Justifikasi                                 │
    ├─────────────────────┼──────────┼─────────────────────────────────────────────┤
    │ calories            │ Benefit  │ IBD berisiko malnutrisi; kalori cukup       │
    │                     │          │ penting (ESPEN: 30-35 kkal/kgBB/hari)       │
    │ proteins            │ Benefit  │ ESPEN: 1.2-1.5 g/kgBB/hari saat IBD aktif  │
    │ fat                 │ Cost     │ Lemak tinggi memperburuk gejala GI          │
    │ fiber_num           │ Cost*    │ *Saat flare: serat tinggi memperparah       │
    │                     │          │  gejala. Saat remisi/sehat: Benefit         │
    │ spicy_num           │ Cost     │ Capsaicin memperburuk mukosa usus           │
    │ texture_num         │ Benefit  │ Tekstur lunak lebih mudah dicerna           │
    │ lactose_num         │ Benefit  │ SCD: bebas laktosa lebih aman untuk usus    │
    │ insoluble_fiber_num │ Cost     │ Serat tak larut mengiritasi mukosa usus     │
    └─────────────────────┴──────────┴─────────────────────────────────────────────┘

    Encoding nilai kategoris ke numerik:
    - fiber_level        : low=1, medium=2, high=3
    - spicy_level        : no=0, low=1, medium=2, high=3
    - texture            : hard=1, medium=2, soft=3
    - lactose_free       : no=0, yes=1
    - insoluble_fiber    : no=0, yes=1

    Bobot per kondisi IBD (total masing-masing = 1.00):
    ┌─────────────────────┬──────┬──────┬──────┬───────┐
    │ Kriteria            │ F.Bt │ F.Rn │ Rem  │ Hlthy │
    ├─────────────────────┼──────┼──────┼──────┼───────┤
    │ calories            │ 0.18 │ 0.16 │ 0.14 │ 0.12  │
    │ proteins            │ 0.25 │ 0.22 │ 0.20 │ 0.17  │
    │ fat                 │ 0.05 │ 0.08 │ 0.10 │ 0.11  │
    │ fiber_num           │ 0.05 │ 0.07 │ 0.09 │ 0.11  │
    │ spicy_num           │ 0.09 │ 0.09 │ 0.09 │ 0.09  │
    │ texture_num         │ 0.23 │ 0.18 │ 0.13 │ 0.13  │
    │ lactose_num         │ 0.09 │ 0.13 │ 0.18 │ 0.19  │
    │ insoluble_fiber_num │ 0.06 │ 0.07 │ 0.07 │ 0.08  │
    └─────────────────────┴──────┴──────┴──────┴───────┘

    Justifikasi bobot:
    - Protein mendapat bobot tertinggi saat flare karena ESPEN merekomendasikan
      asupan protein 1.2-1.5 g/kgBB/hari pada IBD aktif (vs 1.0 g saat remisi)
    - Texture mendapat bobot tertinggi kedua saat flare karena makanan lunak
      mengurangi iritasi mukosa usus yang sedang inflamasi aktif
    - Lactose_free bobotnya meningkat saat remisi/sehat karena prioritas bergeser
      dari "aman darurat" ke "kualitas nutrisi jangka panjang"
    - Fat & fiber bobot rendah saat flare karena memperburuk gejala GI;
      meningkat bertahap seiring kondisi membaik (remisi → sehat)
    - Insoluble_fiber selalu cost (serat tak larut tidak pernah diinginkan)
      dengan bobot kecil karena sudah sebagian ditangani filter SCD
    """
    if len(df) < 2:
        return df.head(top_n).copy()

    df = df.copy()
    df['fiber_num']           = df['fiber_level'].map({'low':1,'medium':2,'high':3}).fillna(1)
    df['spicy_num']           = df['spicy_level'].map({'no':0,'low':1,'medium':2,'high':3}).fillna(0)
    df['texture_num']         = df['texture'].map({'hard':1,'medium':2,'soft':3}).fillna(2)
    df['lactose_num']         = df['lactose_free'].map({'no':0,'yes':1}).fillna(0)
    df['insoluble_fiber_num'] = df['insoluble_fiber'].map({'no':0,'yes':1}).fillna(0) if 'insoluble_fiber' in df.columns else 0

    cols = ['calories','proteins','fat','fiber_num','spicy_num',
            'texture_num','lactose_num','insoluble_fiber_num']
    for c in cols:
        if c not in df.columns: df[c] = 0
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0)

    df = df.reset_index(drop=True)
    M  = df[cols].values.astype(float)

    # Step 1: Normalisasi vektor
    norms = np.sqrt((M**2).sum(0)); norms[norms==0] = 1
    N = M / norms

    # Step 2: Pembobotan
    #                              cal   pro   fat   fib   spy   tex   lac   inf
    W = {
    "Flare-Up Berat":  np.array([0.18, 0.25, 0.05, 0.05, 0.09, 0.23, 0.09, 0.06]),
    "Flare-Up Ringan": np.array([0.16, 0.22, 0.08, 0.07, 0.09, 0.18, 0.13, 0.07]),
    "Remission":       np.array([0.14, 0.20, 0.10, 0.09, 0.09, 0.13, 0.18, 0.07]),
    "Healthy":         np.array([0.12, 0.17, 0.11, 0.11, 0.09, 0.13, 0.19, 0.08]),
    }.get(condition, np.array([0.14, 0.20, 0.10, 0.09, 0.09, 0.13, 0.18, 0.07]))
    WN = N * W

    # Step 3: Solusi ideal
    fiber_benefit = condition in ["Remission", "Healthy"]
    is_benefit = [True, True, False, fiber_benefit, False, True, True, False]
    Ap = np.where(is_benefit, WN.max(0), WN.min(0))
    An = np.where(is_benefit, WN.min(0), WN.max(0))

    # Step 4: Jarak Euclidean
    Dp = np.sqrt(((WN-Ap)**2).sum(1))
    Dn = np.sqrt(((WN-An)**2).sum(1))

    # Step 5: Skor preferensi
    denom = Dp+Dn; denom[denom==0] = 1e-9
    Ci = Dn / denom

    df['TOPSIS_Score'] = Ci
    df['D_Plus']  = Dp
    df['D_Minus'] = Dn
    df['Rank']    = df['TOPSIS_Score'].rank(ascending=False, method='first').astype(int)
    return df.sort_values('Rank').head(top_n).reset_index(drop=True)


def run_topsis_best(df, condition, top_n=5):
    """
    Mode TERBAIK (Deterministik): TOPSIS dijalankan pada SEMUA makanan
    yang lolos filter SCD untuk kondisi tersebut.

    Karakteristik:
    - Hasilnya selalu sama untuk data dan kondisi yang sama
    - Menjamin makanan yang ditampilkan adalah top-N terbaik secara global
    - Cocok sebagai referensi makanan paling direkomendasikan
    """
    if df.empty: return pd.DataFrame()
    return _compute_topsis(df, condition, top_n)


def run_topsis_daily(df, condition, top_n=5, seed=0):
    """
    Mode MENU HARIAN (Variatif): Pool makanan di-shuffle secara acak
    sebelum TOPSIS dijalankan, dengan seed berbasis tanggal hari ini.

    Mekanisme variasi harian:
    - Seed = tanggal_hari_ini.toordinal() + seed_waktu_makan
    - Setiap waktu makan punya seed offset berbeda (Sarapan=0, Siang=100,
      Camilan=200, Malam=300) agar menu antar waktu makan tidak identik
    - Dalam satu hari yang sama, hasil selalu konsisten (seed tetap)
    - Hari berbeda → seed berbeda → pilihan makanan bervariasi

    Catatan: Randomisasi HANYA pada pemilihan pool kandidat,
    bukan pada algoritma TOPSIS itu sendiri. TOPSIS tetap deterministik
    dari pool yang terpilih.
    """
    if df.empty: return pd.DataFrame()
    if len(df) > top_n:
        today = datetime.date.today().toordinal()
        rng   = np.random.default_rng(seed=today + seed)
        idx   = rng.permutation(len(df))
        pool  = min(len(df), max(top_n * 4, 20))
        df    = df.iloc[idx[:pool]].reset_index(drop=True)
    return _compute_topsis(df, condition, top_n)


# ═══════════════════════════════════════════════════════════
#  MODUL 5: MENU HARIAN
# ═══════════════════════════════════════════════════════════

def build_meal_plan(df_food, condition, top_per_slot=3, mode="best"):
    """
    Membangun rencana menu harian lengkap untuk 4 waktu makan.

    Untuk setiap slot (misal: Karbo di Sarapan), fungsi ini:
    1. Memanggil filter_scd() untuk mendapatkan makanan SCD-compliant
    2. Memanggil run_topsis_best() atau run_topsis_daily() sesuai mode
    3. Menyimpan hasil dalam struktur dictionary bersarang

    Parameter:
    - df_food       : DataFrame makanan Indonesia (sudah dinormalisasi)
    - condition     : kondisi IBD hasil prediksi Decision Tree
    - top_per_slot  : jumlah pilihan makanan per slot (1-5)
    - mode          : "best" (deterministik) atau "daily" (variatif per hari)

    Returns:
    - plan (dict): struktur {waktu_makan: {cfg, slots: {slot_label: {data, cat_key}}}}
    """
    plan = {}
    for meal_time, cfg in MEAL_STRUCTURE.items():
        plan[meal_time] = {"cfg": cfg, "slots": {}}
        for slot_label, cat_key, emoji in cfg["slots"]:
            df_f = filter_scd(df_food, condition, cat_key)
            df_r = (run_topsis_best(df_f, condition, top_n=top_per_slot)
                    if mode == "best"
                    else run_topsis_daily(df_f, condition, top_n=top_per_slot, seed=cfg["seed"]))
            plan[meal_time]["slots"][f"{emoji} {slot_label}"] = {
                "data": df_r, "cat_key": cat_key
            }
    return plan


def render_meal_plan(plan, mode="best"):
    medals  = ["🥇","🥈","🥉","4️⃣","5️⃣"]
    is_best = (mode == "best")
    meals   = list(plan.items())

    for i in range(0, len(meals), 2):
        cols = st.columns(2, gap="medium")
        for ci, (meal_time, meal_data) in enumerate(meals[i:i+2]):
            cfg        = meal_data["cfg"]
            slots      = meal_data["slots"]
            card_class = "meal-card-wrap-best" if is_best else "meal-card-wrap"

            with cols[ci]:
                st.markdown(f"""
                <div class="{card_class}">
                <div class="meal-time-header"
                     style="color:{cfg['color']};background:{cfg['bg']};border-left-color:{cfg['color']}">
                    {meal_time}
                </div>""", unsafe_allow_html=True)

                for slot_label, slot_data in slots.items():
                    df      = slot_data["data"]
                    cat_key = slot_data["cat_key"]
                    badge   = BADGE_CLASS.get(cat_key, "badge-cemilan")

                    st.markdown(f'<span class="food-badge {badge}">{slot_label}</span>',
                                unsafe_allow_html=True)

                    if df.empty:
                        st.markdown(
                            '<div style="font-size:0.8rem;color:#94a3b8;padding:0.3rem 0.5rem;'
                            'font-style:italic">Tidak ada pilihan tersedia untuk kondisi ini</div>',
                            unsafe_allow_html=True)
                    else:
                        for j, (_, row) in enumerate(df.iterrows()):
                            name        = str(row.get('name','-')).strip()
                            cal         = row.get('calories', 0)
                            prot        = row.get('proteins', 0)
                            score       = row.get('TOPSIS_Score', 0)
                            notes       = str(row.get('notes', '')).strip()
                            has_notes   = notes and notes.lower() not in ('', 'nan', 'none')
                            medal       = medals[j] if j < len(medals) else f"#{j+1}"
                            dname       = name 
                            row_class   = "food-row-best" if is_best else "food-row"
                            score_class = "food-score-best" if is_best else "food-score"

                            st.markdown(f"""
                            <div class="{row_class}">
                                <span class="food-rank">{medal}</span>
                                <span class="food-name" title="{name}">{dname}</span>
                                <span class="food-meta">{cal:.0f} kkal&nbsp;·&nbsp;{prot:.1f}g pro</span>
                                <span class="{score_class}">{score:.4f}</span>
                            </div>""", unsafe_allow_html=True)

                            if has_notes:
                                st.markdown(f"""
                                <div style="font-size:0.72rem;color:#92400e;background:#fef9e7;
                                            border-left:3px solid #d97706;border-radius:0 6px 6px 0;
                                            padding:3px 8px;margin:-2px 0 4px 28px;line-height:1.5;
                                            font-style:italic;">
                                    ⚠️ {notes}
                                </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  MODUL 6: VISUALISASI
# ═══════════════════════════════════════════════════════════

def plot_probability_chart(prob_dict, condition):
    labels = list(prob_dict.keys())
    values = list(prob_dict.values())
    clr = {"Flare-Up Berat":"#ef4444","Flare-Up Ringan":"#f59e0b",
           "Remission":"#22c55e","Healthy":"#3b82f6"}
    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=[clr.get(l,"#94a3b8") for l in labels],
        marker_line_width=0,
        text=[f"{v:.1f}%" for v in values], textposition='outside',
        textfont=dict(size=12, color='#334155'),
    ))
    fig.update_layout(
        title=dict(text="Probabilitas Kondisi IBD", font=dict(size=13, color='#0f4c81')),
        yaxis=dict(range=[0,max(values)*1.3], gridcolor='rgba(128,128,128,0.15)', showgrid=True),
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        height=300, margin=dict(t=45,b=10,l=10,r=10),
        font=dict(family='Plus Jakarta Sans'),
    )
    return fig


def plot_nutrition_summary(plan):
    rows = []
    for meal_time, meal_data in plan.items():
        for slot_label, slot_data in meal_data["slots"].items():
            df = slot_data["data"]
            if not df.empty:
                r = df.iloc[0]
                rows.append({
                    "Makanan": str(r.get('name','-')).strip()[:18],
                    "Kalori":  r.get('calories', 0),
                    "Protein": r.get('proteins', 0),
                    "Lemak":   r.get('fat', 0),
                    "Karbo":   r.get('carbohydrate', 0),
                })
    if not rows: return None
    df_s = pd.DataFrame(rows)
    fig  = go.Figure()
    for nut, col in [("Protein","#22c55e"),("Lemak","#ef4444"),("Karbo","#f59e0b")]:
        fig.add_trace(go.Bar(name=nut, x=df_s['Makanan'], y=df_s[nut],
                             marker_color=col, text=df_s[nut].round(1), textposition='outside'))
    fig.add_trace(go.Scatter(name="Kalori", x=df_s['Makanan'], y=df_s['Kalori'],
                             mode='lines+markers', yaxis='y2',
                             line=dict(color='#3b82f6', width=2.5),
                             marker=dict(size=7, color='#3b82f6')))
    fig.update_layout(
        barmode='group',
        title=dict(text="Profil Nutrisi Pilihan Pertama Tiap Slot", font=dict(size=13, color='#0f4c81')),
        xaxis=dict(tickangle=-35, tickfont=dict(size=10)),
        yaxis=dict(title="Gram", gridcolor='rgba(128,128,128,0.2)'),
        yaxis2=dict(title="Kalori (kkal)", overlaying='y', side='right', showgrid=False),
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        height=400, margin=dict(t=55,b=110,l=10,r=60),
        font=dict(family='Plus Jakarta Sans'),
        legend=dict(orientation='h', y=1.12, x=0.5, xanchor='center'),
    )
    return fig


def render_topsis_detail(plan):
    for meal_time, meal_data in plan.items():
        st.markdown(f"**{meal_time}**")
        for slot_label, slot_data in meal_data["slots"].items():
            df = slot_data["data"]
            if not df.empty and 'TOPSIS_Score' in df.columns:
                show = [c for c in ['Rank','name','calories','proteins','fat',
                                    'carbohydrate','D_Plus','D_Minus','TOPSIS_Score']
                        if c in df.columns]
                with st.expander(slot_label):
                    st.dataframe(df[show].round(4), hide_index=True, width='stretch')


# ═══════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════

def main():
    st.markdown("""
    <div class="main-header">
        <h1>🥗 SPK Rekomendasi Diet IBD</h1>
        <p>Decision Tree · TOPSIS · Specific Carbohydrate Diet (SCD) · Makanan Indonesia</p>
    </div>""", unsafe_allow_html=True)

    with st.spinner("Memuat dataset dan melatih model..."):
        df_model, features, target = load_gastrointestinal_data()
        clf, le, accuracy          = train_decision_tree(df_model, features, target)
        df_food                    = load_food_data()

    # ── Sidebar ───────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 📊 Info Model")
        st.markdown(f"""
        <div class="sidebar-section">
        <b>Decision Tree</b><br>
        Akurasi: <span style="color:#15803d;font-weight:700">{accuracy}%</span><br>
        {len(df_model):,} pasien<br>
        {len(features)} fitur
        </div>
        <div class="sidebar-section">
        <b>TOPSIS</b><br>
        {len(df_food)} makanan total<br>
        8 kriteria<br>
        Diet SCD
        </div>""", unsafe_allow_html=True)

        st.markdown("### ℹ️ Kondisi IBD")
        st.markdown("""
        <div class="sidebar-section">
        🔴 <b>Flare Up Berat</b><br>CRP>30, FCP>400, ≥3 gejala<br><br>
        🟡 <b>Flare Up Ringan</b><br>CRP>10, FCP>250, ≥2 gejala<br><br>
        🟢 <b>Remission</b><br>Inflamasi rendah, ≥1 gejala ringan<br><br>
        🔵 <b>Healthy</b><br>Tidak ada tanda IBD aktif
        </div>""", unsafe_allow_html=True)

        st.markdown("### 🌿 Prinsip SCD")
        st.markdown("""
        <div class="sidebar-section">
        <b>🔴 Flare-Up (SCD Ketat — Gottschall, 2012):</b><br>
        ❌ Semua umbi (kentang, ubi, singkong, talas)<br><br>
        <b>🟢 Remisi (SCD Bertahap — Olendzki et al., 2014):</b><br>
        ✅ Ubi jalar (IBD-AID Phase I)<br>
        ❌ Kentang, singkong & talas tetap dilarang<br><br>
        <b>🔵 Healthy (SCD Fleksibel):</b><br>
        ✅ Semua umbi diizinkan<br><br>
        <b>❌ Selalu dilarang (semua kondisi):</b><br>
        Nasi, mie, roti, sagu, jagung, ketan<br>
        Teh, kopi, soda, susu biasa<br>
        Tempe, tahu, buncis
        </div>""", unsafe_allow_html=True)

        st.markdown("### 🔄 Mode Rekomendasi")
        st.markdown("""
        <div class="sidebar-section">
        🟢 <b>Terbaik</b>: TOPSIS semua data, deterministik<br><br>
        🟣 <b>Menu Harian</b>: Pool random per hari, konsisten dalam satu hari
        </div>""", unsafe_allow_html=True)

    # ── Input ─────────────────────────────────────────────────────────
    st.markdown('<p class="section-title">📋 Tahap 1 — Input Data Pasien</p>', unsafe_allow_html=True)
    with st.expander("🔽 Isi Data Pasien", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**🔬 Data Klinis**")
            age    = st.number_input("Usia (tahun)", 15, 90, 35)
            weight = st.number_input("Berat Badan (kg)", 20.0, 200.0, 60.0, step=0.5,
                                     help="Berat badan aktual dalam kg")
            height = st.number_input("Tinggi Badan (cm)", 100.0, 220.0, 165.0, step=0.5,
                                     help="Tinggi badan dalam cm")
            # Hitung BMI otomatis
            bmi = weight / ((height / 100) ** 2)
            bmi_status = (
                "Kurus" if bmi < 18.5 else
                "Normal" if bmi < 25.0 else
                "Overweight" if bmi < 30.0 else "Obesitas"
            )
            bmi_color = (
                "#b45309" if bmi < 18.5 else
                "#15803d" if bmi < 25.0 else
                "#b91c1c" if bmi < 30.0 else "#7e22ce"
            )
            st.markdown(f"""
            <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;
                        padding:0.6rem 0.9rem;margin:0.5rem 0 0.9rem 0;">
                <div style="font-size:0.75rem;color:#94a3b8;margin-bottom:2px;">
                    📐 BMI (otomatis)
                </div>
                <div style="display:flex;align-items:center;gap:8px;">
                    <span style="font-size:1.2rem;font-weight:700;color:#1e293b;">
                        {bmi:.1f}
                    </span>
                    <span style="background:{bmi_color}20;color:{bmi_color};
                                 font-size:0.75rem;font-weight:600;
                                 padding:2px 8px;border-radius:999px;">
                        {bmi_status}
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            crp = st.number_input("CRP/ESR (mg/L)", 0.0, 150.0, 15.0, step=0.5,
                                  help="Normal < 10 mg/L")
            fcp = st.number_input("Fecal Calprotectin (µg/g)", 0, 2000, 300, step=10,
                                  help=">250 = IBD aktif")
            bmf = st.number_input("Frekuensi BAB/hari", 0, 20, 3)
        with c2:
            st.markdown("**🩺 Gejala**")
            diarr = st.selectbox("Diare",                [0,1], format_func=lambda x:"Ya" if x else "Tidak")
            bleed = st.selectbox("Perdarahan Rektal",     [0,1], format_func=lambda x:"Ya" if x else "Tidak")
            pain  = st.selectbox("Nyeri Perut",           [0,1], format_func=lambda x:"Ya" if x else "Tidak")
            wloss = st.selectbox("Penurunan Berat Badan", [0,1], format_func=lambda x:"Ya" if x else "Tidak")
            aloss = st.selectbox("Penurunan Nafsu Makan", [0,1], format_func=lambda x:"Ya" if x else "Tidak")
        with c3:
            st.markdown("**⚙️ Pengaturan**")
            stress       = st.slider("Tingkat Stres", 0, 10, 5)
            top_per_slot = st.slider("Pilihan per Slot Menu", 1, 5, 3,
                                     help="Jumlah opsi tiap slot (🥇🥈🥉)")
            st.markdown("""
            <div style="font-size:0.8rem;color:#64748b;margin-top:0.8rem;line-height:1.9">
            CRP normal &lt; 10 mg/L<br>
            Fecal Calprotectin &lt; 50 µg/g<br>
            IBD aktif: FCP &gt; 250 µg/g<br>
            BMI normal: 18.5–24.9
            </div>""", unsafe_allow_html=True)

    _, cb, _ = st.columns([1,2,1])
    with cb:
        analyze = st.button("🔍 Analisis & Buat Rekomendasi Menu")

    # ── Hasil ─────────────────────────────────────────────────────────
    if analyze:
        condition, prob_dict = predict_condition(
            clf, le, [age,bmi,crp,fcp,diarr,bleed,pain,wloss,aloss,stress,bmf]
        )

        # ── Hitung kebutuhan nutrisi ESPEN berdasarkan kondisi & BB ──
        is_active_ibd = condition in ["Flare-Up Berat", "Flare-Up Ringan"]
        is_remission  = condition == "Remission"
        if is_active_ibd:
            kal_min, kal_max = round(30*weight), round(35*weight)
            pro_min, pro_max = round(1.2*weight,1), round(1.5*weight,1)
            espen_label = "IBD Aktif (Flare-Up)"
            espen_color = "#b91c1c"; espen_bg = "#fff1f0"
            kal_std = "30–35"; pro_std = "1.2–1.5"
        elif is_remission:
            kal_min, kal_max = round(25*weight), round(30*weight)
            pro_min, pro_max = round(1.0*weight,1), round(1.2*weight,1)
            espen_label = "Remisi IBD"
            espen_color = "#15803d"; espen_bg = "#f0fdf4"
            kal_std = "25–30"; pro_std = "1.0–1.2"
        else:
            kal_min, kal_max = round(25*weight), round(30*weight)
            pro_min, pro_max = round(0.8*weight,1), round(1.0*weight,1)
            espen_label = "Individu Sehat"
            espen_color = "#1d4ed8"; espen_bg = "#eff6ff"
            kal_std = "25–30"; pro_std = "0.8–1.0"

        # Tahap 2
        st.markdown('<p class="section-title">🩺 Tahap 2 — Hasil Analisis Kondisi</p>',
                    unsafe_allow_html=True)
        cl, cr = st.columns([1,1.6])
        with cl:
            css  = {"Flare-Up Berat":"flare-berat","Flare-Up Ringan":"flare-ringan",
                    "Remission":"remission","Healthy":"healthy"}.get(condition,"healthy")
            icon = {"Flare-Up Berat":"🔴","Flare-Up Ringan":"🟡",
                    "Remission":"🟢","Healthy":"🔵"}.get(condition,"⚪")
            st.markdown(f"""
            <div class="condition-card {css}">
                {icon}&nbsp; Kondisi Terdeteksi<br>
                <span style="font-size:1.5rem;letter-spacing:-0.5px">{condition}</span>
            </div>""", unsafe_allow_html=True)

            df_sum = pd.DataFrame({
                "Parameter": ["Usia","Berat Badan","Tinggi Badan","BMI",
                              "CRP/ESR","Fecal Calprotectin","Diare",
                              "Perdarahan","Nyeri Perut","BB Turun",
                              "Nafsu Makan","Stres","Freq. BAB"],
                "Nilai": [f"{age} th", f"{weight:.1f} kg", f"{height:.1f} cm",
                          f"{bmi:.1f} ({bmi_status})",
                          f"{crp:.1f} mg/L", f"{fcp} µg/g",
                          "Ya" if diarr else "Tidak",
                          "Ya" if bleed else "Tidak",
                          "Ya" if pain else "Tidak",
                          "Ya" if wloss else "Tidak",
                          "Ya" if aloss else "Tidak",
                          f"{stress}/10", f"{bmf}×/hari"]
            })
            st.dataframe(df_sum, hide_index=True, width='stretch')

            # Panel kebutuhan nutrisi ESPEN
            st.markdown(f"""
            <div style="background:{espen_bg};border-left:4px solid {espen_color};
                        border-radius:10px;padding:0.85rem 1rem;margin-top:0.8rem;
                        font-size:0.85rem;">
            <b style="color:{espen_color}">🧮 Kebutuhan Nutrisi Harian (ESPEN)</b><br>
            <span style="color:#64748b;font-size:0.78rem">
                {espen_label} · BB = {weight:.1f} kg
            </span><br><br>
            <table style="width:100%;font-size:0.84rem;border-collapse:collapse">
                <tr>
                    <td style="padding:4px 0;color:#475569">⚡ Energi</td>
                    <td style="font-weight:700;color:{espen_color};text-align:right">
                        {kal_min} – {kal_max} kkal/hari
                    </td>
                </tr>
                <tr>
                    <td style="padding:4px 0;color:#475569">🥩 Protein</td>
                    <td style="font-weight:700;color:{espen_color};text-align:right">
                        {pro_min} – {pro_max} g/hari
                    </td>
                </tr>
                <tr style="border-top:1px dashed #e2e8f0">
                    <td style="padding:4px 0;color:#94a3b8;font-size:0.76rem">
                        Standar Energi
                    </td>
                    <td style="color:#94a3b8;text-align:right;font-size:0.76rem">
                        {kal_std} kkal/kgBB/hari
                    </td>
                </tr>
                <tr>
                    <td style="padding:4px 0;color:#94a3b8;font-size:0.76rem">
                        Standar Protein
                    </td>
                    <td style="color:#94a3b8;text-align:right;font-size:0.76rem">
                        {pro_std} g/kgBB/hari
                    </td>
                </tr>
            </table>
            <div style="font-size:0.72rem;color:#94a3b8;margin-top:0.5rem">
            📚 ESPEN Guidelines on Clinical Nutrition in IBD (2017)
            </div>
            </div>""", unsafe_allow_html=True)

        with cr:
            st.plotly_chart(plot_probability_chart(prob_dict, condition), width='stretch', key="chart_prob")

        interp = {
            "Flare-Up Berat":  '<div class="warn-box">⚠️ <b>Flare-Up Berat</b>: Inflamasi aktif tinggi. SCD ketat — semua umbi dilarang. Fokus pada lauk protein lunak, serat rendah, tanpa pedas. Segera konsultasi dokter.</div>',
            "Flare-Up Ringan": '<div class="warn-box">⚡ <b>Flare-Up Ringan</b>: Gejala sedang. SCD ketat — semua umbi dilarang. Lauk bertekstur lunak, protein adekuat. Pantau gejala berkala.</div>',
            "Remission":       '<div class="info-box">✅ <b>Remisi</b>: Kondisi terkontrol. SCD bertahap — ubi jalar diizinkan kembali, kentang & ubi masih dilarang. Menu lebih bervariasi untuk perkuat nutrisi.</div>',
            "Healthy":         '<div class="info-box">🔵 <b>Sehat</b>: Tidak ada IBD aktif. SCD fleksibel — semua umbi diizinkan. Tetap hindari grain (nasi, mie, roti) dan minuman terlarang.</div>',
        }
        st.markdown(interp.get(condition,""), unsafe_allow_html=True)

        # Catatan SCD
        scd_notes = {
            "Flare-Up Berat": """
            <div class="scd-note-box">
            🔴 <b>Mode SCD Ketat (Gottschall, 2012)</b>:
            Semua umbi dilarang saat inflamasi aktif — singkong, talas, kentang, dan ubi jalar
            seluruhnya mengandung pati yang menjadi substrat bakteri pro-inflamasi di kolon.
            Grain (nasi, mie, roti, sagu, jagung, ketan), teh, kopi, tempe, tahu, dan buncis juga dilarang.
            </div>""",
            "Flare-Up Ringan": """
            <div class="scd-note-box">
            🔴 <b>Mode SCD Ketat (Gottschall, 2012)</b>:
            Semua umbi dilarang saat inflamasi aktif — singkong, talas, kentang, dan ubi jalar
            seluruhnya mengandung pati yang menjadi substrat bakteri pro-inflamasi di kolon.
            Grain (nasi, mie, roti, sagu, jagung, ketan), teh, kopi, tempe, tahu, dan buncis juga dilarang.
            </div>""",
            "Remission": """
            <div class="scd-note-box">
            🟢 <b>Mode SCD Bertahap (Olendzki et al., 2014 — fase bertahap IBD-AID)</b>:
            Ubi Jalar <b>diizinkan kembali</b> secara bertahap karena patinya lebih sederhana
            dan mudah dicerna di usus halus, sehingga tidak menjadi substrat bakteri pro-inflamasi di kolon.
            Singkong, talas, dan kentang tetap dilarang (resistant starch).
            Grain, teh, kopi, tempe, tahu, dan buncis tetap dilarang.
            </div>""",
            "Healthy": """
            <div class="scd-note-box">
            🔵 <b>Mode SCD Fleksibel (Healthy)</b>:
            Tidak ada indikasi IBD aktif — semua umbi (kentang, ubi, singkong, talas) diizinkan.
            Grain tetap dihindari (nasi, mie, roti, jagung, sagu, ketan).
            Teh, kopi, tempe, tahu, dan buncis juga tetap dibatasi sesuai prinsip SCD.
            </div>""",
        }
        st.markdown(scd_notes.get(condition,""), unsafe_allow_html=True)

        # Tahap 3
        st.markdown('<p class="section-title">🍽️ Tahap 3 — Rekomendasi Menu Harian</p>',
                    unsafe_allow_html=True)

        tab_best, tab_daily = st.tabs([
            "🟢 Makanan Terbaik (Deterministik)",
            "🟣 Menu Harian (Variatif per Hari)"
        ])

        with tab_best:
            st.markdown(f"""
            <div class="best-box">
            🟢 <b>Mode Terbaik</b>: TOPSIS dari <b>semua data SCD-compliant</b> kondisi
            <b>{condition}</b>. Hasil selalu sama — ini makanan skor TOPSIS tertinggi dari
            seluruh database. Menampilkan <b>{top_per_slot} pilihan</b> terbaik per slot.
            </div>""", unsafe_allow_html=True)
            with st.spinner("Menghitung TOPSIS..."):
                plan_best = build_meal_plan(df_food, condition, top_per_slot, mode="best")
            render_meal_plan(plan_best, mode="best")
            st.markdown("#### 📊 Analisis Lanjutan")
            t1, t2 = st.tabs(["📊 Profil Nutrisi","🔢 Detail Skor TOPSIS"])
            with t1:
                fig = plot_nutrition_summary(plan_best)
                if fig: st.plotly_chart(fig, width='stretch', key="chart_nutrisi_best")
            with t2:
                render_topsis_detail(plan_best)

        with tab_daily:
            today_str = datetime.date.today().strftime("%d %B %Y")
            st.markdown(f"""
            <div class="daily-box">
            🟣 <b>Menu Harian</b>: Pool SCD-compliant di-random (seed = <b>{today_str}</b>).
            Konsisten sepanjang hari ini, berbeda besok. Cocok untuk variasi menu harian.
            </div>""", unsafe_allow_html=True)
            with st.spinner("Menyusun menu harian..."):
                plan_daily = build_meal_plan(df_food, condition, top_per_slot, mode="daily")
            render_meal_plan(plan_daily, mode="daily")
            st.markdown("#### 📊 Analisis Lanjutan")
            t1, t2 = st.tabs(["📊 Profil Nutrisi","🔢 Detail Skor TOPSIS"])
            with t1:
                fig = plot_nutrition_summary(plan_daily)
                if fig: st.plotly_chart(fig, width='stretch', key="chart_nutrisi_daily")
            with t2:
                render_topsis_detail(plan_daily)

        st.markdown("---")
        st.markdown("""
        <div style="text-align:center;font-size:0.8rem;color:#94a3b8;padding:0.8rem 0">
        ⚕️ Sistem ini adalah alat bantu, <b>bukan pengganti konsultasi medis profesional</b>.
        Selalu konsultasikan kondisi Anda dengan dokter atau ahli gizi.<br><br>
        📚 Referensi: ESPEN Guidelines on Clinical Nutrition in IBD (2017) ·
        Gottschall, E. (2012) Breaking the Vicious Cycle · Olendzki et al. (2014)
        </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()