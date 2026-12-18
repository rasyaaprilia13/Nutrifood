import streamlit as st
import pandas as pd
import numpy as np
import html
from pathlib import Path

from model_cbf import proses_rekomendasi_cbf


# =========================================================
# 1. KONFIGURASI
# =========================================================

st.set_page_config(
    page_title="NutriFood | Rekomendasi Bahan Pangan",
    page_icon="🥑",
    layout="wide",
    initial_sidebar_state="collapsed"
)

FOLDER = Path(__file__).resolve().parent

FILE_NORMALISASI = FOLDER / "dataset_final_tkpi.csv"
FILE_MENTAH = FOLDER / "dataset_mentah_tkpi.csv"
FILE_CENTROID = FOLDER / "centroid_kmeans.npy"

ATRIBUT_GIZI = ["energi", "protein", "karbohidrat", "lemak"]

NAMA_GIZI = {
    "energi": "Energi",
    "protein": "Protein",
    "karbohidrat": "Karbohidrat",
    "lemak": "Lemak"
}

IKON_GIZI = {
    "energi": "⚡",
    "protein": "💪",
    "karbohidrat": "🌾",
    "lemak": "🥑"
}

SATUAN_GIZI = {
    "energi": "Kal",
    "protein": "g",
    "karbohidrat": "g",
    "lemak": "g"
}

# Pemetaan pilihan pengguna ke angka
NILAI_PRIORITAS = {
    "Tidak diprioritaskan": 0,
    "Rendah": 1,
    "Sedang": 3,
    "Tinggi": 5
}

NILAI_TARGET = {
    "Rendah": 0.25,
    "Sedang": 0.50,
    "Tinggi": 0.75,
    "Sangat Tinggi": 1.00
}

PILIHAN_PRIORITAS = list(NILAI_PRIORITAS.keys())
PILIHAN_TARGET = list(NILAI_TARGET.keys())

ALPHA = 0.5


# =========================================================
# 2. DESAIN TAMPILAN
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #FFFDF7;
    color: #344638;
}

.main .block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* HEADER */

.hero {
    background: linear-gradient(120deg, #315B3D, #668B56);
    border-radius: 25px;
    padding: 36px 38px;
    color: white;
    margin-bottom: 25px;
    position: relative;
    overflow: hidden;
}

.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.17);
    color: white;
    padding: 7px 14px;
    border-radius: 25px;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 13px;
}

.hero-title {
    color: white;
    font-size: 40px;
    font-weight: 850;
    letter-spacing: -1px;
    margin-bottom: 8px;
}

.hero-description {
    color: #F0F5E9;
    font-size: 15px;
    line-height: 1.8;
    max-width: 670px;
}

.hero-decoration {
    position: absolute;
    right: 38px;
    top: 20px;
    font-size: 100px;
    opacity: 0.23;
}

/* SECTION */

.section-label {
    color: #78936D;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.4px;
    margin-bottom: 6px;
}

.section-title {
    color: #315B3D;
    font-size: 24px;
    font-weight: 850;
    margin-bottom: 5px;
}

.section-subtitle {
    color: #849080;
    font-size: 13px;
    line-height: 1.8;
    margin-bottom: 18px;
}

/* INFORMATION */

.info-card {
    background: #EFF5E9;
    border: 1px solid #DFEAD7;
    border-radius: 17px;
    padding: 18px;
    min-height: 112px;
}

.info-card.orange {
    background: #FFF3E4;
    border-color: #F2E2C9;
}

.info-title {
    color: #315B3D;
    font-size: 15px;
    font-weight: 800;
    margin-bottom: 7px;
}

.info-text {
    color: #778574;
    font-size: 12px;
    line-height: 1.7;
}

/* INPUT (kartu berisi judul + pilihan di dalamnya) */

[class*="st-key-kartu-"] {
    background: white;
    border: 1px solid #E5EBDD;
    border-radius: 18px;
    padding: 20px;
    margin-bottom: 15px;
    box-shadow: 0 4px 15px rgba(49,91,61,0.04);
}

[class*="st-key-kartu-hijau"] {
    border-top: 4px solid #82A777;
}

[class*="st-key-kartu-oranye"] {
    border-top: 4px solid #E6B36D;
}

[class*="st-key-kartu-nonaktif"] {
    background: #F5F6F1;
    border-style: dashed;
}

.input-heading {
    color: #315B3D;
    font-size: 17px;
    font-weight: 850;
    margin-bottom: 5px;
}

.input-heading.muted {
    color: #899486;
}

.input-description {
    color: #899485;
    font-size: 12px;
    line-height: 1.7;
    margin-bottom: 12px;
}

/* SUMMARY */

.summary-card {
    background: linear-gradient(135deg, #EFF5E9, #F8F9F1);
    border: 1px solid #E1EAD9;
    border-radius: 17px;
    padding: 18px;
    text-align: center;
}

.summary-number {
    color: #315B3D;
    font-size: 28px;
    font-weight: 850;
}

.summary-label {
    color: #829080;
    font-size: 12px;
    margin-top: 4px;
}

/* KARTU HASIL REKOMENDASI */

[class*="st-key-hasil-kartu"] {
    background: white;
    border: 1px solid #E5EBDD;
    border-top: 4px solid #82A777;
    border-radius: 20px;
    padding: 22px 24px 14px;
    margin-bottom: 18px;
    box-shadow: 0 6px 20px rgba(49,91,61,0.06);
}

[class*="st-key-hasil-kartu-terbaik"] {
    background: linear-gradient(180deg, #FFFBF0 0%, #FFFFFF 38%);
    border-color: #F2E2C9;
    border-top: 4px solid #E6B36D;
    box-shadow: 0 8px 26px rgba(230,179,109,0.20);
}

.hk-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    flex-wrap: wrap;
}

.hk-badge {
    display: inline-block;
    background: #EAF3E3;
    color: #477044;
    padding: 6px 13px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 800;
    margin-bottom: 10px;
}

.hk-badge.gold {
    background: #FFF0D6;
    color: #A8691A;
}

.hk-name {
    color: #315B3D;
    font-size: 21px;
    font-weight: 850;
    line-height: 1.3;
    margin-bottom: 8px;
}

.hk-chip {
    display: inline-block;
    background: #F2F7EF;
    border: 1px solid #E1EAD9;
    color: #6E8467;
    padding: 4px 11px;
    border-radius: 14px;
    font-size: 11px;
    font-weight: 700;
}

.hk-score {
    background: linear-gradient(135deg, #315B3D, #668B56);
    color: white;
    border-radius: 16px;
    padding: 12px 20px;
    text-align: center;
    min-width: 120px;
}

.hk-score-value {
    font-size: 26px;
    font-weight: 850;
    line-height: 1.1;
}

.hk-score-label {
    font-size: 11px;
    color: #E3EDDB;
    margin-top: 3px;
}

.hk-subtitle {
    color: #78936D;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.2px;
    margin: 20px 0 10px;
}

.hk-bar-row {
    margin-bottom: 4px;
}

.hk-bar-top {
    display: flex;
    justify-content: space-between;
    color: #5F7359;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 6px;
}

.hk-track {
    background: #E8EFE2;
    border-radius: 10px;
    height: 9px;
    overflow: hidden;
}

.hk-fill {
    background: linear-gradient(90deg, #82A777, #315B3D);
    height: 100%;
    border-radius: 10px;
}

.hk-fill.orange {
    background: linear-gradient(90deg, #EBC386, #D99A3E);
}

.hk-nutrisi {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
}

.hk-nutrisi-item {
    background: #FAFBF7;
    border: 1px solid #E8EDE3;
    border-radius: 14px;
    padding: 13px 6px;
    text-align: center;
}

.hk-nutrisi-icon {
    font-size: 20px;
}

.hk-nutrisi-name {
    color: #899486;
    font-size: 11px;
    margin-top: 2px;
}

.hk-nutrisi-value {
    color: #405D40;
    font-size: 16px;
    font-weight: 800;
    margin-top: 4px;
}

.hk-nutrisi-unit {
    color: #899486;
    font-size: 11px;
    font-weight: 600;
}

@media (max-width: 640px) {
    .hk-nutrisi {
        grid-template-columns: repeat(2, 1fr);
    }
}

/* BUTTON */

div.stButton > button {
    background: #426B48;
    color: white;
    border: none;
    border-radius: 12px;
    min-height: 46px;
    font-weight: 750;
}

div.stButton > button:hover {
    background: #315B3D;
    color: white;
    border: none;
}

div.stDownloadButton > button {
    background: #426B48;
    color: white;
    border-radius: 12px;
    border: none;
    font-weight: 750;
}

hr {
    border-color: #E7EDE1;
    margin-top: 25px;
    margin-bottom: 25px;
}

.footer {
    text-align: center;
    color: #9AA494;
    font-size: 12px;
    padding: 25px 0 10px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. FUNGSI BANTU TAMPILAN
# =========================================================

def label_seksi(teks):
    st.markdown(
        f'<div class="section-label">{teks}</div>',
        unsafe_allow_html=True
    )


def judul_seksi(teks):
    st.markdown(
        f'<div class="section-title">{teks}</div>',
        unsafe_allow_html=True
    )


def subjudul_seksi(teks):
    st.markdown(
        f'<div class="section-subtitle">{teks}</div>',
        unsafe_allow_html=True
    )


def kartu_ringkasan(kolom, angka, label):
    with kolom:
        st.markdown(
            f"""
            <div class="summary-card">
                <div class="summary-number">{angka}</div>
                <div class="summary-label">{label}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


# =========================================================
# 4. MEMUAT DATA
# =========================================================

@st.cache_data
def muat_dataset():

    if not FILE_NORMALISASI.exists():
        raise FileNotFoundError("dataset_final_tkpi.csv tidak ditemukan.")

    if not FILE_MENTAH.exists():
        raise FileNotFoundError("dataset_mentah_tkpi.csv tidak ditemukan.")

    data_final = pd.read_csv(FILE_NORMALISASI)
    data_mentah = pd.read_csv(FILE_MENTAH)

    return data_final, data_mentah


@st.cache_resource
def muat_centroid():

    if not FILE_CENTROID.exists():
        raise FileNotFoundError("centroid_kmeans.npy tidak ditemukan.")

    centroid = np.load(FILE_CENTROID)

    if centroid.shape != (3, 4):
        raise ValueError("Ukuran centroid tidak sesuai. Seharusnya (3, 4).")

    return centroid


try:
    data_final, data_mentah = muat_dataset()
    centroid = muat_centroid()

except Exception as e:
    st.error(f"Gagal memuat data: {e}")
    st.stop()


# =========================================================
# 5. VALIDASI DATA
# =========================================================

kolom_final = ["kode", "nama_bahan", "energi", "protein", "karbohidrat", "lemak"]

kolom_mentah = [
    "KODE", "NAMA BAHAN", "ENERGI (Kal)",
    "PROTEIN (g)", "KH (g)", "LEMAK (g)"
]

if not all(k in data_final.columns for k in kolom_final):
    st.error("Kolom dataset normalisasi tidak sesuai.")
    st.stop()

if not all(k in data_mentah.columns for k in kolom_mentah):
    st.error("Kolom dataset mentah tidak sesuai.")
    st.stop()

data_final = data_final.copy()
data_mentah = data_mentah.copy()

data_final["kode"] = data_final["kode"].astype(str).str.strip()
data_mentah["KODE"] = data_mentah["KODE"].astype(str).str.strip()

for atribut in ATRIBUT_GIZI:
    data_final[atribut] = pd.to_numeric(data_final[atribut], errors="coerce")

if data_final[ATRIBUT_GIZI].isna().any().any():
    st.error("Terdapat nilai nutrisi kosong pada dataset.")
    st.stop()

if data_final["kode"].duplicated().any():
    st.error("Terdapat kode bahan pangan duplikat.")
    st.stop()

if data_mentah["KODE"].duplicated().any():
    st.error("Terdapat kode bahan pangan duplikat pada dataset mentah.")
    st.stop()


# =========================================================
# 6. CLUSTERING MENGGUNAKAN CENTROID
# =========================================================

profil_item = data_final[ATRIBUT_GIZI].copy()

X = profil_item.to_numpy(dtype=float)

jarak = np.linalg.norm(
    X[:, np.newaxis, :] - centroid[np.newaxis, :, :],
    axis=2
)

hasil_cluster_3 = data_final.copy()
hasil_cluster_3["cluster"] = np.argmin(jarak, axis=1) + 1


# =========================================================
# 7. HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">🥗 SMART FOOD RECOMMENDATION</div>
    <div class="hero-title">NutriFood</div>
    <div class="hero-description">
        Temukan bahan pangan yang sesuai dengan kebutuhan nutrisimu.
        Pilih tingkat prioritas dan target kandungan gizi yang kamu inginkan,
        lalu dapatkan rekomendasi bahan pangan berdasarkan kesesuaian nutrisinya.
    </div>
    <div class="hero-decoration">🥑</div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 8. INFORMASI DATA
# =========================================================

label_seksi("KENALI NUTRIFOOD")

c1, c2, c3 = st.columns(3)

kartu_ringkasan(c1, f"{len(data_final):,}", "🍎 Data Bahan Pangan")
kartu_ringkasan(c2, "3", "🌿 Kelompok Bahan Pangan")
kartu_ringkasan(c3, "4", "🥑 Kandungan Gizi")

st.divider()


# =========================================================
# 9. PETUNJUK PENGISIAN
# =========================================================

label_seksi("MULAI DARI KEBUTUHANMU")
judul_seksi("Atur Kebutuhan Nutrisimu 🥗")
subjudul_seksi(
    "Tentukan nutrisi yang ingin kamu prioritaskan dan target "
    "kandungannya. Tidak harus memilih semua nutrisi."
)

c1, c2 = st.columns(2)

with c1:
    st.markdown("""
    <div class="info-card">
        <div class="info-title">🎯 Tingkat Prioritas</div>
        <div class="info-text">
            Menunjukkan seberapa penting nutrisi tersebut
            dalam rekomendasi. Semakin tinggi prioritas,
            semakin besar pengaruhnya pada perhitungan.
        </div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="info-card orange">
        <div class="info-title">📊 Target Kandungan</div>
        <div class="info-text">
            Menunjukkan tingkat kandungan nutrisi yang ingin
            didekati. Pilih Rendah, Sedang, Tinggi, atau
            Sangat Tinggi.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 10. INPUT PRIORITAS NUTRISI
# =========================================================

st.markdown("")
judul_seksi("1. Pilih Prioritas Nutrisi")
subjudul_seksi(
    'Pilih tingkat kepentingan setiap nutrisi. '
    'Pilih "Tidak diprioritaskan" jika nutrisi tersebut '
    'tidak menjadi fokus rekomendasimu.'
)


def input_prioritas(atribut, warna):

    with st.container(key=f"kartu-{warna}-prioritas-{atribut}"):

        st.markdown(
            f"""
            <div class="input-heading">
                {IKON_GIZI[atribut]} {NAMA_GIZI[atribut]}
            </div>
            <div class="input-description">
                Tentukan tingkat prioritas {NAMA_GIZI[atribut].lower()}.
            </div>
            """,
            unsafe_allow_html=True
        )

        return st.selectbox(
            f"Prioritas {NAMA_GIZI[atribut]}",
            PILIHAN_PRIORITAS,
            index=0,
            key=f"prioritas_{atribut}"
        )


c1, c2 = st.columns(2)

with c1:
    prioritas_energi = input_prioritas("energi", "hijau")
    prioritas_karbo = input_prioritas("karbohidrat", "oranye")

with c2:
    prioritas_protein = input_prioritas("protein", "hijau")
    prioritas_lemak = input_prioritas("lemak", "oranye")


label_prioritas = {
    "energi": prioritas_energi,
    "protein": prioritas_protein,
    "karbohidrat": prioritas_karbo,
    "lemak": prioritas_lemak
}

# Mengubah kategori menjadi angka untuk model CBF
preferensi = {a: NILAI_PRIORITAS[label_prioritas[a]] for a in ATRIBUT_GIZI}


# =========================================================
# 11. INPUT TARGET NUTRISI
# =========================================================

st.divider()

judul_seksi("2. Tentukan Target Kandungan Gizi 📌")
subjudul_seksi(
    "Target hanya ditampilkan untuk nutrisi yang kamu prioritaskan. "
    "Pilih tingkat kandungan yang ingin didekati oleh rekomendasi."
)


def input_target(atribut, prioritas):

    if prioritas == "Tidak diprioritaskan":

        with st.container(key=f"kartu-nonaktif-target-{atribut}"):
            st.markdown(
                f"""
                <div class="input-heading muted">
                    {IKON_GIZI[atribut]} {NAMA_GIZI[atribut]}
                </div>
                <div class="input-description" style="margin-bottom:0;">
                    Nutrisi ini tidak diprioritaskan.
                    Target tidak perlu diisi.
                </div>
                """,
                unsafe_allow_html=True
            )

        return "Rendah", 0.0

    with st.container(key=f"kartu-netral-target-{atribut}"):

        st.markdown(
            f"""
            <div class="input-heading">
                {IKON_GIZI[atribut]} Target {NAMA_GIZI[atribut]}
            </div>
            <div class="input-description">
                Pilih tingkat target kandungan {NAMA_GIZI[atribut].lower()}
                yang kamu inginkan.
            </div>
            """,
            unsafe_allow_html=True
        )

        pilihan = st.selectbox(
            f"Target {NAMA_GIZI[atribut]}",
            PILIHAN_TARGET,
            index=1,
            key=f"target_{atribut}"
        )

    return pilihan, NILAI_TARGET[pilihan]


c1, c2 = st.columns(2)

with c1:
    target_energi_label, target_energi = input_target("energi", prioritas_energi)
    target_karbo_label, target_karbo = input_target("karbohidrat", prioritas_karbo)

with c2:
    target_protein_label, target_protein = input_target("protein", prioritas_protein)
    target_lemak_label, target_lemak = input_target("lemak", prioritas_lemak)


label_target = {
    "energi": target_energi_label,
    "protein": target_protein_label,
    "karbohidrat": target_karbo_label,
    "lemak": target_lemak_label
}

# Mengubah pilihan target menjadi angka untuk model CBF
target_nutrisi = {
    "energi": target_energi,
    "protein": target_protein,
    "karbohidrat": target_karbo,
    "lemak": target_lemak
}


# =========================================================
# 12. RINGKASAN INPUT
# =========================================================

st.divider()

judul_seksi("3. Ringkasan Pilihanmu 📝")

data_ringkasan = [
    {
        "Kandungan Gizi": NAMA_GIZI[a],
        "Prioritas": label_prioritas[a],
        "Target": (
            label_target[a]
            if label_prioritas[a] != "Tidak diprioritaskan"
            else "-"
        )
    }
    for a in ATRIBUT_GIZI
]

st.dataframe(
    pd.DataFrame(data_ringkasan),
    use_container_width=True,
    hide_index=True
)


# =========================================================
# 13. PENGATURAN HASIL & TOMBOL
# =========================================================

c1, c2 = st.columns([1, 2])

with c1:
    jumlah_rekomendasi = st.selectbox(
        "Jumlah rekomendasi",
        [5, 10, 15, 20, 30, 50],
        index=1
    )

with c2:
    st.markdown(
        """
        <div style="padding-top:29px; color:#829080; font-size:12px;">
            Pilih jumlah bahan pangan yang ingin ditampilkan
            berdasarkan skor kesesuaian tertinggi.
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("")

if st.button(
    "🥗 Temukan Rekomendasi Bahan Pangan",
    use_container_width=True
):
    st.session_state["tampilkan_hasil"] = True


# =========================================================
# 14. PROSES CBF & HASIL
# =========================================================

if st.session_state.get("tampilkan_hasil"):

    if sum(preferensi.values()) == 0:

        st.warning("Pilih minimal satu nutrisi sebagai prioritas.")

    else:

        try:

            with st.spinner("Sedang mencari bahan pangan yang sesuai..."):

                hasil = proses_rekomendasi_cbf(
                    hasil_cluster_3=hasil_cluster_3,
                    profil_item=profil_item,
                    atribut_gizi=ATRIBUT_GIZI,
                    preferensi=preferensi,
                    target_nutrisi=target_nutrisi,
                    alpha=ALPHA
                )

                tabel_skor_cluster = hasil["tabel_skor_cluster"]
                cluster_terpilih = hasil["cluster_terpilih"]
                kandidat_cbf = hasil["kandidat_cbf"]
                hasil_rekomendasi = hasil["hasil_rekomendasi"]
                bobot_normal = hasil["bobot_normal"]

            # Gabungkan kandungan nutrisi asli
            hasil_rekomendasi = pd.merge(
                hasil_rekomendasi,
                data_mentah,
                left_on="kode",
                right_on="KODE",
                how="left",
                validate="one_to_one"
            )

            hasil_tampil = hasil_rekomendasi.head(jumlah_rekomendasi)

            # =========================================
            # HASIL ANALISIS
            # =========================================

            st.divider()

            label_seksi("HASIL ANALISIS")
            judul_seksi("Hasil Rekomendasimu 🎉")
            subjudul_seksi(
                "Berikut bahan pangan yang paling sesuai "
                "dengan tingkat prioritas dan target nutrisi pilihanmu."
            )

            c1, c2, c3 = st.columns(3)

            kartu_ringkasan(c1, len(cluster_terpilih), "🌿 Cluster Terpilih")
            kartu_ringkasan(c2, f"{len(kandidat_cbf):,}", "🍎 Kandidat Bahan Pangan")
            kartu_ringkasan(c3, len(hasil_tampil), "🥗 Rekomendasi Ditampilkan")

            # =========================================
            # 4. PROFIL PENGGUNA
            # =========================================

            st.markdown("")
            judul_seksi("4. Profil Kebutuhan Nutrisi")

            tabel_profil = pd.DataFrame({
                "Nutrisi": [NAMA_GIZI[a] for a in ATRIBUT_GIZI],
                "Prioritas": [label_prioritas[a] for a in ATRIBUT_GIZI],
                "Bobot Normal": bobot_normal.round(4),
                "Target": [
                    label_target[a]
                    if label_prioritas[a] != "Tidak diprioritaskan"
                    else "-"
                    for a in ATRIBUT_GIZI
                ]
            })

            st.dataframe(
                tabel_profil,
                use_container_width=True,
                hide_index=True
            )

            # =========================================
            # 5. KELOMPOK BAHAN PANGAN TERPILIH
            # =========================================

            st.markdown("")
            judul_seksi("5. Kelompok Bahan Pangan Terpilih")
            subjudul_seksi(
                "Sistem memilih dua cluster dengan skor kesesuaian "
                "tertinggi terhadap target nutrisi."
            )

            tabel_cluster = tabel_skor_cluster.copy()

            tabel_cluster["Status"] = tabel_cluster["cluster"].apply(
                lambda x: "✓ Terpilih" if x in cluster_terpilih else "Tidak terpilih"
            )

            tabel_cluster["Skor Kesesuaian (%)"] = (
                tabel_cluster["skor_kesesuaian"] * 100
            ).round(2)

            tabel_cluster = tabel_cluster[
                ["cluster", "jarak_target", "Skor Kesesuaian (%)", "Status"]
            ].rename(
                columns={"cluster": "Cluster", "jarak_target": "Jarak Target"}
            )

            st.dataframe(
                tabel_cluster,
                use_container_width=True,
                hide_index=True
            )

            # =========================================
            # 6. KARTU REKOMENDASI BAHAN PANGAN
            # =========================================

            st.divider()

            judul_seksi("6. Rekomendasi Bahan Pangan 🍽️")
            subjudul_seksi(
                "Bahan pangan diurutkan berdasarkan Hybrid Score "
                "tertinggi sesuai prioritas dan target nutrisi pilihanmu."
            )

            for _, baris in hasil_tampil.iterrows():

                nama = html.escape(str(baris["NAMA BAHAN"]))
                peringkat = int(baris["peringkat"])
                cluster = int(baris["cluster"])

                skor_akhir = float(baris["skor_akhir"])
                similarity = float(baris["similarity"])
                skor_kandungan = float(baris["skor_kandungan"])

                persen_sim = min(max(similarity, 0.0), 1.0) * 100
                persen_kand = min(max(skor_kandungan, 0.0), 1.0) * 100

                terbaik = peringkat == 1

                badge = (
                    '<span class="hk-badge gold">🏆 Rekomendasi Terbaik</span>'
                    if terbaik
                    else f'<span class="hk-badge">🍃 Rekomendasi #{peringkat}</span>'
                )

                nilai_gizi = {
                    "energi": baris["ENERGI (Kal)"],
                    "protein": baris["PROTEIN (g)"],
                    "karbohidrat": baris["KH (g)"],
                    "lemak": baris["LEMAK (g)"]
                }

                tile_gizi = "".join(
                    '<div class="hk-nutrisi-item">'
                    f'<div class="hk-nutrisi-icon">{IKON_GIZI[a]}</div>'
                    f'<div class="hk-nutrisi-name">{NAMA_GIZI[a]}</div>'
                    f'<div class="hk-nutrisi-value">{nilai_gizi[a]} '
                    f'<span class="hk-nutrisi-unit">{SATUAN_GIZI[a]}</span></div>'
                    '</div>'
                    for a in ATRIBUT_GIZI
                )

                kunci = (
                    f"hasil-kartu-terbaik-{peringkat}"
                    if terbaik
                    else f"hasil-kartu-{peringkat}"
                )

                with st.container(key=kunci):

                    st.markdown(
                        '<div class="hk-head">'
                        '<div>'
                        f'{badge}'
                        f'<div class="hk-name">{nama}</div>'
                        f'<span class="hk-chip">🌿 Kelompok bahan pangan · Cluster {cluster}</span>'
                        '</div>'
                        '<div class="hk-score">'
                        f'<div class="hk-score-value">{skor_akhir * 100:.2f}%</div>'
                        '<div class="hk-score-label">Hybrid Score</div>'
                        '</div>'
                        '</div>'

                        '<div class="hk-subtitle">📊 HASIL PENILAIAN KESESUAIAN</div>'
                        '<div class="hk-bar-row">'
                        '<div class="hk-bar-top"><span>Cosine Similarity</span>'
                        f'<span>{persen_sim:.2f}%</span></div>'
                        f'<div class="hk-track"><div class="hk-fill" style="width:{persen_sim:.2f}%"></div></div>'
                        '</div>'
                        '<div class="hk-bar-row" style="margin-top:12px;">'
                        '<div class="hk-bar-top"><span>Nutrient Closeness</span>'
                        f'<span>{persen_kand:.2f}%</span></div>'
                        f'<div class="hk-track"><div class="hk-fill orange" style="width:{persen_kand:.2f}%"></div></div>'
                        '</div>'

                        '<div class="hk-subtitle">🥑 KANDUNGAN GIZI PER 100 GRAM</div>'
                        f'<div class="hk-nutrisi">{tile_gizi}</div>'
                        '<div style="height:12px"></div>',
                        unsafe_allow_html=True
                    )

                    with st.expander("Lihat rincian penilaian"):

                        st.write(
                            "**Hybrid Score** merupakan gabungan "
                            "Cosine Similarity dan Nutrient Closeness."
                        )
                        st.write(f"- Cosine Similarity: {similarity * 100:.2f}%")
                        st.write(f"- Nutrient Closeness: {skor_kandungan * 100:.2f}%")
                        st.write(f"- Alpha: {ALPHA}")
                        st.write(f"- Hybrid Score: {skor_akhir * 100:.2f}%")

            # =========================================
            # 7. TABEL HASIL REKOMENDASI
            # =========================================

            st.divider()

            judul_seksi("7. Tabel Hasil Rekomendasi 📋")
            subjudul_seksi(
                "Perbandingan nilai nutrisi dan skor kesesuaian "
                "dari bahan pangan yang direkomendasikan."
            )

            tabel_lengkap = hasil_tampil[
                [
                    "peringkat", "NAMA BAHAN", "cluster",
                    "ENERGI (Kal)", "PROTEIN (g)", "KH (g)", "LEMAK (g)",
                    "similarity", "skor_kandungan", "skor_akhir"
                ]
            ].copy()

            tabel_lengkap = tabel_lengkap.rename(
                columns={
                    "peringkat": "Peringkat",
                    "NAMA BAHAN": "Nama Bahan Pangan",
                    "cluster": "Cluster",
                    "ENERGI (Kal)": "Energi (Kal)",
                    "PROTEIN (g)": "Protein (g)",
                    "KH (g)": "Karbohidrat (g)",
                    "LEMAK (g)": "Lemak (g)",
                    "similarity": "Cosine Similarity (%)",
                    "skor_kandungan": "Nutrient Closeness (%)",
                    "skor_akhir": "Hybrid Score (%)"
                }
            )

            kolom_persen = [
                "Cosine Similarity (%)",
                "Nutrient Closeness (%)",
                "Hybrid Score (%)"
            ]

            tabel_lengkap[kolom_persen] = (
                tabel_lengkap[kolom_persen] * 100
            ).round(2)

            st.dataframe(
                tabel_lengkap,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Peringkat": st.column_config.NumberColumn(
                        "Peringkat",
                        format="%d"
                    ),
                    "Hybrid Score (%)": st.column_config.ProgressColumn(
                        "Hybrid Score",
                        min_value=0,
                        max_value=100,
                        format="%.2f%%"
                    )
                }
            )

            # =========================================
            # 8. UNDUH HASIL
            # =========================================

            st.divider()

            judul_seksi("8. Simpan Hasil Rekomendasi 📥")
            subjudul_seksi(
                "Unduh seluruh hasil perhitungan untuk disimpan "
                "atau digunakan kembali."
            )

            file_csv = hasil_rekomendasi.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                "📥 Unduh Hasil Rekomendasi (CSV)",
                data=file_csv,
                file_name="hasil_rekomendasi_nutrifood.csv",
                mime="text/csv",
                use_container_width=True
            )

        except Exception as e:

            st.error(
                f"Terjadi kesalahan saat memproses rekomendasi: {e}"
            )


# =========================================================
# 15. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <div style="font-size:22px; margin-bottom:5px;">
        🥑 NutriFood
    </div>
    Sistem Rekomendasi Bahan Pangan
    <br>
    Hybrid K-Means dan Content-Based Filtering
</div>
""", unsafe_allow_html=True)