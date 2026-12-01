import ast
import re
import tempfile
from collections import Counter
from pathlib import Path

import gdown
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
from matplotlib.colors import LinearSegmentedColormap
import streamlit as st
from wordcloud import WordCloud

matplotlib.use("Agg")

# Tiruan colormap "flare" milik seaborn (tanpa perlu memasang seaborn)
COLORMAP_FLARE = LinearSegmentedColormap.from_list(
    "flare_mirip",
    ["#edb081", "#e98d6b", "#e3685c", "#d14a61", "#b13c6c", "#8f3371", "#6c2b6d"],
)

st.set_page_config(page_title="Dashboard Tokopedia 2025", layout="wide")

# --- KONSTANTA ---
GDRIVE_FILE_ID = "1B1jHhgwXJ62eIs9SzeoyCSpCwbbJcuHp"
DATA_LOKAL = ["dataset_bersih_tokopedia_2025.csv", "data/dataset_bersih_tokopedia_2025.csv"]
KOLOM_WAJIB = ["rating_average", "teks_asli", "teks_bersih", "sentimen"]
# Kolom ulasan pembeli dicari otomatis dari nama-nama di bawah. Jika nama kolom di CSV kamu
# berbeda, tambahkan di sini (urutan = prioritas).
KOLOM_ULASAN_KANDIDAT = [
    "ulasan_pembeli", "review_pembeli", "ulasan", "review", "review_text", "teks_ulasan",
    "komentar", "comment", "isi_ulasan", "message", "teks_review", "content",
]
MAX_BARIS = 150_000      # batas baris agar muat di RAM Streamlit Cloud, isi 0 untuk semua
MAX_TITIK_STRIP = 2_000  # batas titik pada plot sebaran agar halaman tidak berat
MAX_BARIS_WC = 20_000    # batas baris untuk hitung frekuensi kata
MAX_CONTOH = 50          # batas ulasan yang ditampilkan saat grafik diklik
TIDAK_TERDETEKSI = "Lainnya / Tidak Terdeteksi"
POLA_TOKO = re.compile(r"(?:belanja|berbelanja)\s+di\s+([^.,\n'\]]+)", re.IGNORECASE)
WARNA_SENTIMEN = {"positif": "#2ca02c", "netral": "#7f7f7f", "negatif": "#d62728"}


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


@st.cache_data(show_spinner=False)
def baca_nama_kolom(path):
    return pd.read_csv(path, nrows=0).columns.tolist()


def tentukan_kolom_ulasan(semua_kolom):
    """Cari kolom ulasan pembeli (bukan balasan penjual) berdasarkan nama kolom."""
    peta = {k.strip().lower(): k for k in semua_kolom}
    for kandidat in KOLOM_ULASAN_KANDIDAT:
        if kandidat in peta and peta[kandidat] not in KOLOM_WAJIB:
            return peta[kandidat]
    return None


@st.cache_data(show_spinner="Memuat dataset...")
def load_data(path):
    kolom_ulasan = tentukan_kolom_ulasan(baca_nama_kolom(path))
    kolom_baca = KOLOM_WAJIB + ([kolom_ulasan] if kolom_ulasan else [])
    potongan = []
    for ch in pd.read_csv(path, usecols=kolom_baca, chunksize=100_000):
        ch["teks_asli"] = ch["teks_asli"].astype(str).str.slice(0, 300)
        ch["teks_bersih"] = ch["teks_bersih"].astype(str).str.slice(0, 300)
        if kolom_ulasan:
            ch["ulasan_pembeli"] = ch[kolom_ulasan].astype(str).str.slice(0, 300)
            if kolom_ulasan != "ulasan_pembeli":
                ch = ch.drop(columns=[kolom_ulasan])
        else:
            ch["ulasan_pembeli"] = ""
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


# --- HELPER INTERAKSI KLIK ---
def titik_terpilih(event):
    """Ambil daftar titik yang diklik dari event st.plotly_chart, aman bila kosong."""
    try:
        return event.selection["points"]
    except (AttributeError, KeyError, TypeError):
        return []


def tampilkan_ulasan(judul, dataframe):
    """Panel detail yang muncul setelah sebuah elemen grafik diklik."""
    with st.container(border=True):
        st.markdown(f"**{judul}**")
        if dataframe.empty:
            st.info("Tidak ada ulasan yang cocok.")
            return
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah ulasan", f"{len(dataframe):,}")
        c2.metric("Rata-rata rating", f"{dataframe['rating_average'].mean():.2f}")
        c3.metric("Sentimen dominan", dataframe["sentimen"].mode().iloc[0].capitalize())
        ada_pembeli = dataframe["ulasan_pembeli"].str.strip().ne("").any()
        kolom = ["sentimen", "rating_average"] + (["ulasan_pembeli"] if ada_pembeli else []) + ["teks_asli"]
        contoh = dataframe[kolom].head(MAX_CONTOH).rename(columns={
            "sentimen": "Sentimen", "rating_average": "Rating",
            "ulasan_pembeli": "Ulasan Pembeli", "teks_asli": "Balasan Penjual",
        })
        st.dataframe(contoh, use_container_width=True, hide_index=True)
        if not ada_pembeli:
            st.caption("Kolom ulasan pembeli tidak ditemukan di dataset, jadi hanya balasan penjual yang tersedia.")


def rapikan(fig, tinggi=420):
    fig.update_layout(
        height=tinggi,
        margin=dict(l=10, r=10, t=50, b=10),
        title_font=dict(size=16),
        coloraxis_showscale=False,
        showlegend=False,
    )
    return fig


# --- SIDEBAR FILTERS ---
st.sidebar.title("Filter Global Dashboard")
toko_options = ["Semua Toko"] + sorted(
    df_dash[df_dash["nama_toko"] != TIDAK_TERDETEKSI]["nama_toko"].unique().tolist()
)
selected_toko = st.sidebar.selectbox("Pilih Toko:", toko_options)

sentimen_options = ["Semua Sentimen", "positif", "negatif", "netral"]
selected_sentimen = st.sidebar.selectbox("Pilih Sentimen:", sentimen_options)

min_ulasan = st.sidebar.slider("Minimum Ulasan Toko Terbaik:", 1, 30, 10)
st.sidebar.caption("Klik batang atau titik pada grafik untuk melihat ulasan di baliknya.")
with st.sidebar.expander("Info kolom dataset"):
    kolom_csv = baca_nama_kolom(path_data)
    terdeteksi = tentukan_kolom_ulasan(kolom_csv)
    st.write("Kolom di CSV:", kolom_csv)
    st.write("Kolom ulasan pembeli terdeteksi:", terdeteksi or "tidak ada")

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

# --- PLOTS BARIS ATAS ---
col_left, col_right = st.columns(2)

with col_left:
    # Plot 1: Toko Terbaik (klik batang untuk melihat ulasan toko)
    df_valid_toko = df_dash[df_dash["nama_toko"] != TIDAK_TERDETEKSI]
    toko_counts = df_valid_toko["nama_toko"].value_counts()
    toko_filter_kpi = toko_counts[toko_counts >= min_ulasan].index
    df_best_toko = df_valid_toko[df_valid_toko["nama_toko"].isin(toko_filter_kpi)]

    if not df_best_toko.empty:
        try:
            toko_top = (
                df_best_toko.groupby("nama_toko")
                .agg(rating_average=("rating_average", "mean"), jumlah_ulasan=("rating_average", "size"))
                .reset_index()
                .sort_values(by="rating_average", ascending=False)
                .head(8)
            )
            fig1 = px.bar(
                toko_top.sort_values("rating_average"),
                x="rating_average", y="nama_toko", orientation="h",
                color="rating_average", color_continuous_scale="Blues",
                text=toko_top.sort_values("rating_average")["rating_average"].map("{:.2f}".format),
                hover_data={"jumlah_ulasan": True, "rating_average": ":.2f"},
                labels={"rating_average": "Rata-rata rating", "nama_toko": "Toko", "jumlah_ulasan": "Jumlah ulasan"},
                title=f"Top 8 Toko Terbaik (Min {min_ulasan} Ulasan)",
            )
            fig1.update_traces(textposition="outside", cliponaxis=False)
            fig1.update_xaxes(range=[4.5, 5.05])
            ev1 = st.plotly_chart(rapikan(fig1), key="plot_toko_terbaik",
                                  on_select="rerun", selection_mode="points",
                                  use_container_width=True)
            pts = titik_terpilih(ev1)
            if pts:
                toko = pts[0].get("y")
                tampilkan_ulasan(f"Ulasan toko: {toko}", df_dash[df_dash["nama_toko"] == toko])
        except Exception as e:
            st.error(f"Gagal memuat visualisasi Toko Terbaik: {e}")
    else:
        st.warning("Data tidak mencukupi untuk visualisasi Toko Terbaik.")

with col_right:
    # Plot 2: Toko Bermasalah (klik batang untuk melihat ulasan negatif toko)
    df_problematic = df_dash[(df_dash["sentimen"] == "negatif") & (df_dash["nama_toko"] != TIDAK_TERDETEKSI)]
    if not df_problematic.empty:
        try:
            toko_bad = df_problematic["nama_toko"].value_counts().reset_index().head(8)
            toko_bad.columns = ["nama_toko", "jumlah_negatif"]
            toko_bad = toko_bad.sort_values("jumlah_negatif")
            fig2 = px.bar(
                toko_bad, x="jumlah_negatif", y="nama_toko", orientation="h",
                color="jumlah_negatif", color_continuous_scale="Reds", text="jumlah_negatif",
                labels={"jumlah_negatif": "Jumlah ulasan negatif", "nama_toko": "Toko"},
                title="Top 8 Toko Bermasalah (Ulasan Negatif Terbanyak)",
            )
            fig2.update_traces(textposition="outside", cliponaxis=False)
            ev2 = st.plotly_chart(rapikan(fig2), key="plot_toko_bermasalah",
                                  on_select="rerun", selection_mode="points",
                                  use_container_width=True)
            pts = titik_terpilih(ev2)
            if pts:
                toko = pts[0].get("y")
                tampilkan_ulasan(
                    f"Ulasan negatif toko: {toko}",
                    df_problematic[df_problematic["nama_toko"] == toko],
                )
        except Exception as e:
            st.error(f"Gagal memuat visualisasi Toko Bermasalah: {e}")
    else:
        st.info("Tidak ada ulasan negatif terdeteksi.")

# --- PLOTS BARIS BAWAH ---
col_bot1, col_bot2 = st.columns(2)

with col_bot1:
    # Plot 3: Word Cloud (tetap seperti semula)
    try:
        sentimen_wc = (
            "negatif" if selected_sentimen == "netral"
            else ("positif" if selected_sentimen == "Semua Sentimen" else selected_sentimen)
        )
        kata_bersih = dapatkan_kata_bersih(df_filtered, sentimen_wc)

        if kata_bersih:
            frekuensi_kata = Counter(kata_bersih)
            colormap_wc = COLORMAP_FLARE if sentimen_wc == "negatif" else "viridis"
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
    # Plot 4: Boxplot + titik (klik titik untuk melihat ulasan dengan rating dan sentimen itu)
    if not df_filtered.empty:
        try:
            df_titik = df_filtered
            if len(df_titik) > MAX_TITIK_STRIP:
                df_titik = df_titik.sample(n=MAX_TITIK_STRIP, random_state=42)
            fig4 = px.box(
                df_titik, x="sentimen", y="rating_average", color="sentimen",
                color_discrete_map=WARNA_SENTIMEN, points="all",
                labels={"sentimen": "Sentimen", "rating_average": "Rating"},
                title="Korelasi Rating Bintang vs Sentimen",
                hover_data={"ulasan_pembeli" if df_titik["ulasan_pembeli"].str.strip().ne("").any() else "teks_asli": True},
            )
            fig4.update_traces(jitter=0.4, pointpos=0, marker=dict(size=5, opacity=0.4), boxpoints="all")
            fig4.update_yaxes(range=[2.8, 5.2])
            ev4 = st.plotly_chart(rapikan(fig4, 520), key="plot_boxplot",
                                  on_select="rerun", selection_mode="points",
                                  use_container_width=True)
            pts = titik_terpilih(ev4)
            if pts:
                sent = pts[0].get("x")
                rating = pts[0].get("y")
                df_sel = df_filtered[
                    (df_filtered["sentimen"] == sent)
                    & ((df_filtered["rating_average"] - float(rating)).abs() < 0.05)
                ]
                tampilkan_ulasan(f"Ulasan {sent} dengan rating sekitar {float(rating):.2f}", df_sel)
        except Exception as e:
            st.error(f"Gagal memuat visualisasi Korelasi: {e}")
