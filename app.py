import ast
import re
import tempfile
from collections import Counter
from pathlib import Path

import gdown
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from wordcloud import WordCloud

matplotlib.use("Agg")

st.set_page_config(page_title="Dashboard Tokopedia 2025", layout="wide")

# --- KONSTANTA ---
GDRIVE_FILE_ID = "1B1jHhgwXJ62eIs9SzeoyCSpCwbbJcuHp"
DATA_LOKAL = ["dataset_bersih_tokopedia_2025.csv", "data/dataset_bersih_tokopedia_2025.csv"]
KOLOM_WAJIB = ["rating_average", "teks_asli", "teks_bersih", "sentimen"]
MAX_BARIS = 150_000      # batas baris agar muat di RAM Streamlit Cloud, isi 0 untuk semua
MAX_TITIK_STRIP = 2_000  # batas titik pada stripplot agar halaman tidak berat
MAX_BARIS_WC = 20_000    # batas baris untuk word cloud
TIDAK_TERDETEKSI = "Lainnya / Tidak Terdeteksi"
POLA_TOKO = re.compile(r"(?:belanja|berbelanja)\s+di\s+([^.,\n'\]]+)", re.IGNORECASE)


# --- LOAD DATA ---
def ekstrak_nama_toko(teks):
    match = POLA_TOKO.search(str(teks))
    if match:
        kata = match.group(1).strip().split()
        if len(kata) > 0:
            return " ".join(kata[:3])
    return TIDAK_TERDETEKSI


@st.cache_resource(show_spinner="Mengunduh dataset dari Google Drive (pertama kali bisa beberapa menit)...")
def unduh_gdrive(file_id):
    tujuan = Path(tempfile.gettempdir()) / "dataset_tokopedia_gdrive.csv"
    if not tujuan.exists() or tujuan.stat().st_size == 0:
        hasil = gdown.download(id=file_id, output=str(tujuan), quiet=True)
        if hasil is None:
            return None
    return str(tujuan)


def cari_path_data():
    for p in DATA_LOKAL:
        kandidat = Path(__file__).parent / p
        if kandidat.exists():
            return str(kandidat)
    return unduh_gdrive(GDRIVE_FILE_ID)


@st.cache_data(show_spinner="Memuat dataset...")
def load_data(path):
    potongan = []
    for ch in pd.read_csv(path, usecols=KOLOM_WAJIB, chunksize=100_000):
        ch["teks_asli"] = ch["teks_asli"].astype(str).str.slice(0, 300)
        ch["teks_bersih"] = ch["teks_bersih"].astype(str).str.slice(0, 300)
        potongan.append(ch)
    df = pd.concat(potongan, ignore_index=True)

    if MAX_BARIS and len(df) > MAX_BARIS:
        df = df.sample(n=MAX_BARIS, random_state=42).reset_index(drop=True)

    df["sentimen"] = df["sentimen"].astype(str).str.strip().str.lower()
    df["rating_average"] = pd.to_numeric(df["rating_average"], errors="coerce")
    df["rating_average"] = df["rating_average"].fillna(df["rating_average"].mean())
    df["nama_toko"] = df["teks_asli"].apply(ekstrak_nama_toko)
    return df


path_data = cari_path_data()
if path_data is None:
    st.error("Gagal mengunduh dataset dari Google Drive. Pastikan akses file: 'Siapa saja yang memiliki link'.")
    st.stop()

try:
    df_dash = load_data(path_data)
except Exception as e:
    st.error(f"Gagal memuat dataset: {e}")
    st.stop()

# --- STOPWORDS ---
stopwords_id = {
    "yang", "dan", "di", "dengan", "ini", "untuk", "pada", "juga", "ke", "dari",
    "telah", "saya", "kami", "kak", "terima", "kasih", "toko", "belanja", "berbelanja",
    "sudah", "ada", "adalah", "ia", "itu", "atau", "dalam", "oleh", "akan",
    "bisa", "karena", "unboxing", "video", "paket", "barang", "produk", "beli", "tidak",
    "ga", "gak", "yg", "bintang", "ulasan", "rating", "order", "pesan", "kirim", "nya", "aja",
}


def dapatkan_kata_bersih(dataframe, filter_sentimen):
    semua_kata = []
    df_filter = dataframe[dataframe["sentimen"] == filter_sentimen]
    if MAX_BARIS_WC and len(df_filter) > MAX_BARIS_WC:
        df_filter = df_filter.sample(n=MAX_BARIS_WC, random_state=42)
    for teks in df_filter["teks_bersih"]:
        teks_str = str(teks).strip()
        if not teks_str or teks_str.lower() == "nan":
            continue
        if teks_str.startswith("[") and teks_str.endswith("]"):
            try:
                kata_list = ast.literal_eval(teks_str)
                if isinstance(kata_list, list):
                    semua_kata.extend([str(k).strip().lower() for k in kata_list if str(k).strip() != ""])
                    continue
            except (ValueError, SyntaxError):
                pass
        bersih_teks = teks_str.replace("[", "").replace("]", "").replace("'", "").replace(",", " ")
        semua_kata.extend([k.strip().lower() for k in bersih_teks.split() if k.strip() != ""])
    return [kata for kata in semua_kata if kata not in stopwords_id and len(kata) > 2]


# --- SIDEBAR FILTERS ---
st.sidebar.title("Filter Global Dashboard")
toko_options = ["Semua Toko"] + sorted(
    df_dash[df_dash["nama_toko"] != TIDAK_TERDETEKSI]["nama_toko"].unique().tolist()
)
selected_toko = st.sidebar.selectbox("Pilih Toko:", toko_options)

sentimen_options = ["Semua Sentimen", "positif", "negatif", "netral"]
selected_sentimen = st.sidebar.selectbox("Pilih Sentimen:", sentimen_options)

min_ulasan = st.sidebar.slider("Minimum Ulasan Toko Terbaik:", 1, 30, 10)

# --- FILTER DATA ---
df_filtered = df_dash
if selected_toko != "Semua Toko":
    df_filtered = df_filtered[df_filtered["nama_toko"] == selected_toko]
if selected_sentimen != "Semua Sentimen":
    df_filtered = df_filtered[df_filtered["sentimen"] == selected_sentimen]

# --- HEADER DASHBOARD ---
st.title("📈 Dashboard Analisis Sentimen Tokopedia 2025")
st.markdown("---")

# --- KPI METRICS ---
total_reviews = len(df_filtered)
avg_rating = df_filtered["rating_average"].mean() if total_reviews > 0 else 0
pos_reviews = len(df_filtered[df_filtered["sentimen"] == "positif"])
pos_pct = (pos_reviews / total_reviews * 100) if total_reviews > 0 else 0

col1, col2, col3 = st.columns(3)
with col1:
    st.metric(label="TOTAL ULASAN", value=f"{total_reviews:,}")
with col2:
    st.metric(label="RATA-RATA RATING", value=f"⭐ {avg_rating:.2f} / 5.0")
with col3:
    st.metric(label="PERSENTASE SENTIMEN POSITIF", value=f"😊 {pos_pct:.1f}%")

st.markdown("---")

# --- PLOTS ---
col_left, col_right = st.columns(2)

with col_left:
    # Plot 1: Toko Terbaik
    df_valid_toko = df_dash[df_dash["nama_toko"] != TIDAK_TERDETEKSI]
    toko_counts = df_valid_toko["nama_toko"].value_counts()
    toko_filter_kpi = toko_counts[toko_counts >= min_ulasan].index
    df_best_toko = df_valid_toko[df_valid_toko["nama_toko"].isin(toko_filter_kpi)]

    if not df_best_toko.empty:
        try:
            toko_top = (
                df_best_toko.groupby("nama_toko")["rating_average"].mean().reset_index()
                .sort_values(by="rating_average", ascending=False).head(8)
            )
            fig1, ax1 = plt.subplots(figsize=(10, 5.5))
            sns.barplot(data=toko_top, x="rating_average", y="nama_toko", ax=ax1,
                        palette="Blues_r", hue="nama_toko", legend=False)
            ax1.set_title(f"Top 8 Toko Terbaik (Min {min_ulasan} Ulasan)", fontsize=14, fontweight="bold")
            ax1.set_xlim(4.5, 5.05)
            for i, v in enumerate(toko_top["rating_average"]):
                ax1.text(v + 0.005, i, f"{v:.2f}", va="center", fontweight="bold")
            st.pyplot(fig1)
            plt.close(fig1)
        except Exception as e:
            st.error(f"Gagal memuat visualisasi Toko Terbaik: {e}")
    else:
        st.warning("Data tidak mencukupi untuk visualisasi Toko Terbaik.")

with col_right:
    # Plot 2: Toko Bermasalah
    df_problematic = df_dash[(df_dash["sentimen"] == "negatif") & (df_dash["nama_toko"] != TIDAK_TERDETEKSI)]
    if not df_problematic.empty:
        try:
            toko_bad = df_problematic["nama_toko"].value_counts().reset_index().head(8)
            toko_bad.columns = ["nama_toko", "jumlah_negatif"]
            fig2, ax2 = plt.subplots(figsize=(10, 5.5))
            sns.barplot(data=toko_bad, x="jumlah_negatif", y="nama_toko", ax=ax2,
                        palette="flare", hue="nama_toko", legend=False)
            ax2.set_title("Top 8 Toko Bermasalah (Ulasan Negatif Terbanyak)", fontsize=14, fontweight="bold")
            for i, v in enumerate(toko_bad["jumlah_negatif"]):
                ax2.text(v + 0.1, i, f"{int(v)}", va="center", fontweight="bold")
            st.pyplot(fig2)
            plt.close(fig2)
        except Exception as e:
            st.error(f"Gagal memuat visualisasi Toko Bermasalah: {e}")
    else:
        st.info("Tidak ada ulasan negatif terdeteksi.")

col_bot1, col_bot2 = st.columns(2)

with col_bot1:
    # Plot 3: Word Cloud
    try:
        sentimen_wc = (
            "negatif" if selected_sentimen == "netral"
            else ("positif" if selected_sentimen == "Semua Sentimen" else selected_sentimen)
        )
        kata_bersih = dapatkan_kata_bersih(df_filtered, sentimen_wc)

        if kata_bersih:
            frekuensi_kata = Counter(kata_bersih)
            colormap_wc = "flare" if sentimen_wc == "negatif" else "viridis"
            wordcloud = WordCloud(width=600, height=350, background_color="white",
                                  colormap=colormap_wc, max_words=60).generate_from_frequencies(frekuensi_kata)
            fig3, ax3 = plt.subplots(figsize=(10, 6))
            ax3.imshow(wordcloud, interpolation="bilinear")
            ax3.set_title(f"Awan Kata Ulasan ({sentimen_wc.capitalize()})", fontsize=14, fontweight="bold")
            ax3.axis("off")
            st.pyplot(fig3)
            plt.close(fig3)
        else:
            st.info("Data ulasan tidak cukup untuk menampilkan Word Cloud.")
    except Exception as e:
        st.error(f"Gagal memuat Word Cloud: {e}")

with col_bot2:
    # Plot 4: Boxplot
    if not df_filtered.empty:
        try:
            fig4, ax4 = plt.subplots(figsize=(10, 6))
            sns.boxplot(data=df_filtered, x="sentimen", y="rating_average", ax=ax4,
                        palette="Set2", hue="sentimen", legend=False, width=0.4)
            df_titik = df_filtered
            if len(df_titik) > MAX_TITIK_STRIP:
                df_titik = df_titik.sample(n=MAX_TITIK_STRIP, random_state=42)
            sns.stripplot(data=df_titik, x="sentimen", y="rating_average", ax=ax4,
                          color="black", alpha=0.3, jitter=0.2, size=4)
            ax4.set_title("Korelasi Rating Bintang vs Sentimen", fontsize=14, fontweight="bold")
            ax4.set_ylim(2.8, 5.2)
            st.pyplot(fig4)
            plt.close(fig4)
        except Exception as e:
            st.error(f"Gagal memuat visualisasi Korelasi: {e}")
