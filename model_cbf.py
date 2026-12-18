
import numpy as np
import pandas as pd


def proses_rekomendasi_cbf(
    hasil_cluster_3,
    profil_item,
    atribut_gizi,
    preferensi,
    target_nutrisi,
    alpha=0.5
):
    """
    Proses Hybrid K-Means dan Content-Based Filtering.

    Rumus dan urutan perhitungan mengikuti notebook Colab:
    1. Normalisasi bobot prioritas.
    2. Membentuk target pengguna.
    3. Menghitung profil nutrisi setiap cluster.
    4. Menghitung Weighted Absolute Distance cluster.
    5. Memilih dua cluster terbaik.
    6. Menyaring kandidat berdasarkan cluster.
    7. Menghitung Weighted Cosine Similarity.
    8. Menghitung Nutrient Closeness.
    9. Menghitung Hybrid Score.
    10. Mengurutkan hasil rekomendasi.
    """

    # ==========================================
    # A. INPUT DAN VALIDASI
    # ==========================================

    hasil_cluster_3 = hasil_cluster_3.copy()
    profil_item = profil_item.copy()

    if not 0 <= alpha <= 1:
        raise ValueError("Alpha harus berada pada rentang 0-1.")

    if not atribut_gizi:
        raise ValueError("Atribut gizi tidak boleh kosong.")

    for atribut in atribut_gizi:

        if atribut not in preferensi:
            raise ValueError(
                f"Preferensi {atribut} tidak ditemukan."
            )

        if atribut not in target_nutrisi:
            raise ValueError(
                f"Target {atribut} tidak ditemukan."
            )

        nilai_bobot = float(preferensi[atribut])
        nilai_target = float(target_nutrisi[atribut])

        if not 0 <= nilai_bobot <= 5:
            raise ValueError(
                f"Bobot {atribut} harus berada pada rentang 0-5."
            )

        if not 0 <= nilai_target <= 1:
            raise ValueError(
                f"Target {atribut} harus berada pada rentang 0-1."
            )

    if "cluster" not in hasil_cluster_3.columns:
        raise ValueError(
            "Kolom cluster tidak ditemukan pada hasil clustering."
        )

    for kolom in atribut_gizi:

        if kolom not in profil_item.columns:
            raise ValueError(
                f"Atribut {kolom} tidak ditemukan pada profil_item."
            )

    if not hasil_cluster_3.index.isin(profil_item.index).all():
        raise ValueError(
            "Indeks hasil clustering tidak sesuai dengan profil_item."
        )

    # ==========================================
    # B. NORMALISASI BOBOT DAN TARGET PENGGUNA
    # ==========================================

    bobot = np.array(
        [preferensi[a] for a in atribut_gizi],
        dtype=float
    )

    if bobot.sum() == 0:
        raise ValueError(
            "Pilih minimal satu nutrisi sebagai prioritas."
        )

    bobot_normal = bobot / bobot.sum()

    target_pengguna = np.array(
        [target_nutrisi[a] for a in atribut_gizi],
        dtype=float
    )

    tabel_preferensi = pd.DataFrame({
        "Kandungan Gizi": atribut_gizi,
        "Bobot Preferensi": bobot,
        "Target Nutrisi": target_pengguna
    })

    profil_pengguna = pd.DataFrame({
        "Kandungan Gizi": atribut_gizi,
        "Bobot Awal": bobot,
        "Bobot Normal": bobot_normal,
        "Target Kandungan": target_pengguna
    })

    # ==========================================
    # C. EVALUASI KESESUAIAN CLUSTER
    # ==========================================

    profil_cluster = (
        profil_item
        .groupby(hasil_cluster_3["cluster"])[atribut_gizi]
        .mean()
    )

    selisih_cluster = np.abs(
        profil_cluster[atribut_gizi].values - target_pengguna
    )

    jarak_cluster = np.sum(
        selisih_cluster * bobot_normal,
        axis=1
    )

    skor_cluster = 1 - jarak_cluster

    tabel_skor_cluster = pd.DataFrame({
        "cluster": profil_cluster.index,
        "jarak_target": jarak_cluster,
        "skor_kesesuaian": skor_cluster
    })

    tabel_skor_cluster = (
        tabel_skor_cluster
        .sort_values(
            "skor_kesesuaian",
            ascending=False
        )
        .reset_index(drop=True)
    )

    # ==========================================
    # D. MEMILIH DUA CLUSTER TERBAIK
    # ==========================================

    jumlah_cluster_dipilih = min(
        2,
        len(tabel_skor_cluster)
    )

    cluster_terpilih = (
        tabel_skor_cluster
        .head(jumlah_cluster_dipilih)["cluster"]
        .tolist()
    )

    # ==========================================
    # E. PENYARINGAN KANDIDAT
    # ==========================================

    kandidat_cbf = hasil_cluster_3.loc[
        hasil_cluster_3["cluster"].isin(cluster_terpilih)
    ].copy()

    vektor_item = profil_item.loc[
        kandidat_cbf.index,
        atribut_gizi
    ].values

    if len(kandidat_cbf) == 0:
        raise ValueError(
            "Tidak ditemukan kandidat bahan pangan."
        )

    # ==========================================
    # F. WEIGHTED COSINE SIMILARITY
    # ==========================================

    if np.linalg.norm(
        target_pengguna * np.sqrt(bobot_normal)
    ) == 0:

        raise ValueError(
            "Minimal satu target nutrisi yang diprioritaskan "
            "harus lebih dari 0."
        )

    akar_bobot = np.sqrt(bobot_normal)

    item_berbobot = vektor_item * akar_bobot

    pengguna_berbobot = (
        target_pengguna * akar_bobot
    )

    dot_product = np.dot(
        item_berbobot,
        pengguna_berbobot
    )

    norm_item = np.linalg.norm(
        item_berbobot,
        axis=1
    )

    norm_pengguna = np.linalg.norm(
        pengguna_berbobot
    )

    skor_cosine = np.divide(
        dot_product,
        norm_item * norm_pengguna,
        out=np.zeros_like(dot_product, dtype=float),
        where=(norm_item * norm_pengguna) != 0
    )

    hasil_cbf = kandidat_cbf.copy()

    hasil_cbf["similarity"] = skor_cosine

    # ==========================================
    # G. NUTRIENT CLOSENESS
    # ==========================================

    selisih_item = np.abs(
        vektor_item - target_pengguna
    )

    jarak_item = np.sum(
        selisih_item * bobot_normal,
        axis=1
    )

    skor_kandungan = 1 - jarak_item

    hasil_cbf["skor_kandungan"] = skor_kandungan

    # ==========================================
    # H. HYBRID SCORE
    # ==========================================

    hasil_cbf["skor_akhir"] = (
        alpha * hasil_cbf["similarity"]
        + (1 - alpha) * hasil_cbf["skor_kandungan"]
    )

    # ==========================================
    # I. PERINGKAT REKOMENDASI
    # ==========================================

    hasil_peringkat = (
        hasil_cbf
        .sort_values(
            by="skor_akhir",
            ascending=False
        )
        .reset_index(drop=True)
    )

    hasil_peringkat.insert(
        0,
        "peringkat",
        range(1, len(hasil_peringkat) + 1)
    )

    kolom_hasil = [
        "peringkat",
        "kode",
        "nama_bahan",
        "cluster",
        "similarity",
        "skor_kandungan",
        "skor_akhir"
    ]

    kolom_hasil = [
        kolom for kolom in kolom_hasil
        if kolom in hasil_peringkat.columns
    ]

    # ==========================================
    # J. MEMBENTUK TABEL HASIL REKOMENDASI
    # ==========================================

    data_final = hasil_cluster_3[
        ["kode", "nama_bahan"] + atribut_gizi
    ].copy()

    hasil_rekomendasi = pd.merge(
        data_final,
        hasil_peringkat[
            [
                "kode",
                "peringkat",
                "cluster",
                "similarity",
                "skor_kandungan",
                "skor_akhir"
            ]
        ],
        on="kode",
        how="inner"
    )

    hasil_rekomendasi = (
        hasil_rekomendasi
        .sort_values(
            "skor_akhir",
            ascending=False
        )
        .reset_index(drop=True)
    )

    # ==========================================
    # K. OUTPUT
    # ==========================================

    return {
        "bobot": bobot,
        "bobot_normal": bobot_normal,
        "target_pengguna": target_pengguna,
        "tabel_preferensi": tabel_preferensi,
        "profil_pengguna": profil_pengguna,
        "profil_cluster": profil_cluster,
        "tabel_skor_cluster": tabel_skor_cluster,
        "cluster_terpilih": cluster_terpilih,
        "kandidat_cbf": kandidat_cbf,
        "vektor_item": vektor_item,
        "hasil_cbf": hasil_cbf,
        "hasil_peringkat": hasil_peringkat,
        "kolom_hasil": kolom_hasil,
        "hasil_rekomendasi": hasil_rekomendasi
    }
