import ast
import io
import re
import tempfile
from collections import Counter
from pathlib import Path

import gdown
import pandas as pd
import plotly.express as px
import streamlit as st
from wordcloud import WordCloud

st.set_page_config(
    page_title="Dashboard Sentimen Tokopedia 2025",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# KONSTANTA
# ----------------------------------------------------------------------------
DATA_FILE = "dataset_bersih_tokopedia_2025.parquet"
DATA_FILE_CSV = "dataset_bersih_tokopedia_2025.csv"
MAX_BARIS = 150_000  # batasi baris agar muat di RAM Streamlit Cloud; isi 0 untuk memakai semua
# ID file Google Drive (bagian di antara /d/ dan /view pada link berbagi).
GDRIVE_FILE_ID = "1B1jHhgwXJ62eIs9SzeoyCSpCwbbJcuHp"
KOLOM_WAJIB = ["rating_average", "teks_asli", "teks_bersih", "sentimen"]
TOKO_TIDAK_TERDETEKSI = "Lainnya / Tidak Terdeteksi"
URUTAN_SENTIMEN = ["positif", "netral", "negatif"]
WARNA_SENTIMEN = {"positif": "#1D9E75", "netral": "#8A94A6", "negatif": "#E24B4A"}
POLA_TOKO = re.compile(r"(?:belanja|berbelanja)\s+di\s+([^.,\n'\]]+)", re.IGNORECASE)

STOPWORDS_ID = {
    "yang", "dan", "di", "dengan", "ini", "untuk", "pada", "juga", "ke", "dari",
    "telah", "saya", "kami", "kak", "terima", "kasih", "toko", "belanja", "berbelanja",
    "sudah", "ada", "adalah", "ia", "itu", "atau", "dalam", "oleh", "akan",
    "bisa", "karena", "unboxing", "video", "paket", "barang", "produk", "beli", "tidak",
    "ga", "gak", "yg", "bintang", "ulasan", "rating", "order", "pesan", "kirim", "nya", "aja",
}

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: rgba(128,128,128,0.07);
        border: 1px solid rgba(128,128,128,0.18);
        border-radius: 12px;
        padding: 14px 18px;
    }
    div[data-testid="stMetricLabel"] p {font-size: 0.78rem; letter-spacing: .04em;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# PEMUATAN & PERSIAPAN DATA
# ----------------------------------------------------------------------------
def ekstrak_nama_toko(teks) -> str:
    match = POLA_TOKO.search(str(teks))
    if match:
        kata = match.group(1).strip().split()
        if kata:
            return " ".join(kata[:3])
    return TOKO_TIDAK_TERDETEKSI


def ke_token(teks) -> list:
    """Ubah isi kolom teks_bersih (string biasa atau string list) menjadi list kata."""
    teks_str = str(teks).strip()
    if not teks_str or teks_str.lower() == "nan":
        return []
    if teks_str.startswith("[") and teks_str.endswith("]"):
        try:
            hasil = ast.literal_eval(teks_str)
            if isinstance(hasil, list):
                return [str(k).strip().lower() for k in hasil if str(k).strip()]
        except (ValueError, SyntaxError):
            pass
    bersih = teks_str.replace("[", " ").replace("]", " ").replace("'", " ").replace(",", " ")
    return [k.lower() for k in bersih.split() if k.strip()]


def saring_token(tokens: list) -> list:
    return [t for t in tokens if t not in STOPWORDS_ID and len(t) > 2]


@st.cache_data(show_spinner="Memuat dataset...")
def muat_data(path: str | None, mentah: bytes | None) -> pd.DataFrame:
    if mentah is None and str(path).endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        sumber = io.BytesIO(mentah) if mentah is not None else path
        potongan = []
        for ch in pd.read_csv(sumber, usecols=KOLOM_WAJIB, chunksize=100_000):
            ch["teks_asli"] = ch["teks_asli"].astype(str).str.slice(0, 300)
            ch["teks_bersih"] = ch["teks_bersih"].astype(str).str.slice(0, 300)
            potongan.append(ch)
        df = pd.concat(potongan, ignore_index=True)

    if MAX_BARIS and len(df) > MAX_BARIS:
        df = df.sample(n=MAX_BARIS, random_state=42).reset_index(drop=True)

    kurang = [k for k in KOLOM_WAJIB if k not in df.columns]
    if kurang:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(kurang)}")

    df["sentimen"] = df["sentimen"].astype(str).str.strip().str.lower()
    df["rating_average"] = pd.to_numeric(df["rating_average"], errors="coerce")
    df["rating_average"] = df["rating_average"].fillna(df["rating_average"].mean())
    df["nama_toko"] = df["teks_asli"].apply(ekstrak_nama_toko)
    df["token"] = df["teks_bersih"].apply(lambda t: saring_token(ke_token(t)))
    df = df.drop(columns=["teks_bersih"])
    return df


def cari_file_data() -> str | None:
    kandidat = []
    for nama in (DATA_FILE, DATA_FILE_CSV):
        kandidat += [Path(__file__).parent / nama, Path(__file__).parent / "data" / nama, Path(nama)]
    for p in kandidat:
        if p.exists():
            return str(p)
    return None


# ----------------------------------------------------------------------------
# SUMBER DATA (file di repo, atau unggah manual sebagai cadangan)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Mengunduh dataset dari Google Drive (pertama kali, bisa beberapa menit)...")
def unduh_gdrive(file_id: str) -> str | None:
    import tempfile

    import gdown

    tujuan = Path(tempfile.gettempdir()) / "dataset_tokopedia_gdrive.csv"
    if not tujuan.exists() or tujuan.stat().st_size == 0:
        hasil = gdown.download(id=file_id, output=str(tujuan), quiet=True)
        if hasil is None:
            return None
    return str(tujuan)


def ambil_id_drive() -> str:
    try:
        dari_secrets = st.secrets.get("GDRIVE_FILE_ID", "")
    except Exception:
        dari_secrets = ""
    kandidat = dari_secrets or GDRIVE_FILE_ID
    return "" if kandidat.startswith("ISI_ID") else kandidat


path_data = cari_file_data()
if path_data is None and ambil_id_drive():
    path_data = unduh_gdrive(ambil_id_drive())
    if path_data is None:
        st.sidebar.error(
            "Gagal mengunduh dari Google Drive. Pastikan akses file: 'Siapa saja yang memiliki link'."
        )
unggahan = None
if path_data is None:
    st.sidebar.warning(f"File `{DATA_FILE}` tidak ada di repositori.")
    unggahan = st.sidebar.file_uploader("Unggah dataset CSV", type="csv")
    if unggahan is None:
        st.title("📈 Dashboard Analisis Sentimen Tokopedia 2025")
        st.info(
            f"Letakkan `{DATA_FILE}` di folder yang sama dengan `app.py`, "
            "atau unggah file CSV melalui sidebar."
        )
        st.stop()

try:
    df_all = muat_data(path_data, unggahan.getvalue() if unggahan else None)
except Exception as e:
    st.error(f"Gagal memuat dataset: {e}")
    st.stop()

# ----------------------------------------------------------------------------
# SIDEBAR: FILTER
# ----------------------------------------------------------------------------
st.sidebar.title("🎛️ Filter Dashboard")

daftar_toko = sorted(df_all.loc[df_all["nama_toko"] != TOKO_TIDAK_TERDETEKSI, "nama_toko"].unique())
toko_pilihan = st.sidebar.selectbox("Toko", ["Semua Toko"] + daftar_toko)

sentimen_tersedia = [s for s in URUTAN_SENTIMEN if s in df_all["sentimen"].unique()]
sentimen_pilihan = st.sidebar.multiselect("Sentimen", sentimen_tersedia, default=sentimen_tersedia)

r_min, r_max = float(df_all["rating_average"].min()), float(df_all["rating_average"].max())
if r_min < r_max:
    rentang_rating = st.sidebar.slider("Rentang rating", r_min, r_max, (r_min, r_max), step=0.1)
else:
    rentang_rating = (r_min, r_max)

kata_kunci = st.sidebar.text_input("Cari kata dalam ulasan", placeholder="mis. cepat, rusak, ramah")

st.sidebar.markdown("---")
min_ulasan = st.sidebar.slider("Minimum ulasan per toko (peringkat)", 1, 30, 10)

# Data tanpa filter toko dipakai untuk peringkat antar toko, data dengan filter toko untuk sisanya.
df_scope = df_all[
    df_all["sentimen"].isin(sentimen_pilihan)
    & df_all["rating_average"].between(*rentang_rating)
]
if kata_kunci.strip():
    df_scope = df_scope[
        df_scope["teks_asli"].astype(str).str.contains(kata_kunci.strip(), case=False, regex=False)
    ]

df_f = df_scope if toko_pilihan == "Semua Toko" else df_scope[df_scope["nama_toko"] == toko_pilihan]

# ----------------------------------------------------------------------------
# HEADER & KPI
# ----------------------------------------------------------------------------
st.title("📈 Dashboard Analisis Sentimen Tokopedia 2025")
st.caption(
    f"Menampilkan {len(df_f):,} dari {len(df_all):,} ulasan "
    f"· Toko: {toko_pilihan} · Sentimen: {', '.join(sentimen_pilihan) or '-'}"
)

if df_f.empty:
    st.warning("Tidak ada data yang cocok dengan filter. Longgarkan filter di sidebar.")
    st.stop()


def persen(df: pd.DataFrame, label: str) -> float:
    return len(df[df["sentimen"] == label]) / len(df) * 100 if len(df) else 0.0


total = len(df_f)
toko_valid = df_f.loc[df_f["nama_toko"] != TOKO_TIDAK_TERDETEKSI, "nama_toko"].nunique()
pos_now, neg_now = persen(df_f, "positif"), persen(df_f, "negatif")
pos_all, neg_all = persen(df_all, "positif"), persen(df_all, "negatif")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("TOTAL ULASAN", f"{total:,}")
k2.metric("RATA-RATA RATING", f"⭐ {df_f['rating_average'].mean():.2f}")
k3.metric("SENTIMEN POSITIF", f"{pos_now:.1f}%", f"{pos_now - pos_all:+.1f} pt vs keseluruhan")
k4.metric(
    "SENTIMEN NEGATIF", f"{neg_now:.1f}%", f"{neg_now - neg_all:+.1f} pt vs keseluruhan",
    delta_color="inverse",
)
k5.metric("JUMLAH TOKO TERDETEKSI", f"{toko_valid:,}")

st.markdown("")

tab_ringkas, tab_toko, tab_teks, tab_data = st.tabs(
    ["📊 Ringkasan", "🏪 Analisis Toko", "💬 Analisis Teks", "🗂️ Data"]
)

TEMPLATE = "plotly_white"

# ----------------------------------------------------------------------------
# TAB 1: RINGKASAN
# ----------------------------------------------------------------------------
with tab_ringkas:
    c1, c2 = st.columns([1, 1.4])

    with c1:
        dist = df_f["sentimen"].value_counts().reindex(URUTAN_SENTIMEN).dropna().reset_index()
        dist.columns = ["sentimen", "jumlah"]
        fig = px.pie(
            dist, names="sentimen", values="jumlah", hole=0.58,
            color="sentimen", color_discrete_map=WARNA_SENTIMEN, template=TEMPLATE,
            title="Komposisi Sentimen",
        )
        fig.update_traces(textinfo="percent+label", sort=False)
        fig.update_layout(showlegend=False, margin=dict(t=60, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.histogram(
            df_f, x="rating_average", color="sentimen", nbins=20, barmode="stack",
            color_discrete_map=WARNA_SENTIMEN, category_orders={"sentimen": URUTAN_SENTIMEN},
            template=TEMPLATE, title="Sebaran Rating per Sentimen",
            labels={"rating_average": "Rating rata-rata", "count": "Jumlah ulasan"},
        )
        fig.update_layout(margin=dict(t=60, b=10, l=10, r=10), legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig = px.box(
            df_f, x="sentimen", y="rating_average", color="sentimen", points="all",
            color_discrete_map=WARNA_SENTIMEN, category_orders={"sentimen": URUTAN_SENTIMEN},
            template=TEMPLATE, title="Rating Bintang vs Sentimen",
            labels={"rating_average": "Rating rata-rata", "sentimen": ""},
        )
        fig.update_traces(marker=dict(opacity=0.35, size=4))
        fig.update_layout(showlegend=False, margin=dict(t=60, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        ringkas = (
            df_f.groupby("sentimen")["rating_average"]
            .agg(jumlah="count", rata_rata="mean", median="median", minimum="min", maksimum="max")
            .reindex(URUTAN_SENTIMEN).dropna().round(2).reset_index()
        )
        st.markdown("**Statistik rating per sentimen**")
        st.dataframe(ringkas, hide_index=True, use_container_width=True)
        dominan = dist.sort_values("jumlah", ascending=False).iloc[0]
        st.info(
            f"Sentimen dominan pada data terfilter adalah **{dominan['sentimen']}** "
            f"({dominan['jumlah'] / total * 100:.1f}% dari {total:,} ulasan)."
        )

# ----------------------------------------------------------------------------
# TAB 2: ANALISIS TOKO
# ----------------------------------------------------------------------------
with tab_toko:
    st.caption(
        "Peringkat antar toko memakai filter sentimen, rating, dan kata kunci, "
        "tetapi mengabaikan pilihan toko di sidebar."
    )
    valid = df_scope[df_scope["nama_toko"] != TOKO_TIDAK_TERDETEKSI]

    if valid.empty:
        st.warning("Tidak ada toko yang terdeteksi pada data terfilter.")
    else:
        agregat = valid.groupby("nama_toko").agg(
            ulasan=("sentimen", "size"),
            rating=("rating_average", "mean"),
            pos=("sentimen", lambda s: (s == "positif").mean() * 100),
            neg=("sentimen", lambda s: (s == "negatif").mean() * 100),
            jumlah_negatif=("sentimen", lambda s: (s == "negatif").sum()),
        ).reset_index()

        t1, t2 = st.columns(2)
        with t1:
            terbaik = agregat[agregat["ulasan"] >= min_ulasan].sort_values(
                ["rating", "ulasan"], ascending=False
            ).head(8)
            if terbaik.empty:
                st.warning(f"Tidak ada toko dengan minimal {min_ulasan} ulasan.")
            else:
                fig = px.bar(
                    terbaik.sort_values("rating"), x="rating", y="nama_toko", orientation="h",
                    text=terbaik.sort_values("rating")["rating"].round(2),
                    template=TEMPLATE, title=f"Top 8 Toko Terbaik (min {min_ulasan} ulasan)",
                    labels={"rating": "Rating rata-rata", "nama_toko": ""},
                    color_discrete_sequence=["#378ADD"],
                    hover_data={"ulasan": True, "rating": ":.2f"},
                )
                lo = max(0, terbaik["rating"].min() - 0.3)
                fig.update_xaxes(range=[lo, 5.05])
                fig.update_traces(textposition="outside")
                fig.update_layout(margin=dict(t=60, b=10, l=10, r=10))
                st.plotly_chart(fig, use_container_width=True)

        with t2:
            bermasalah = agregat[agregat["jumlah_negatif"] > 0].sort_values(
                "jumlah_negatif", ascending=False
            ).head(8)
            if bermasalah.empty:
                st.info("Tidak ada ulasan negatif pada data terfilter.")
            else:
                fig = px.bar(
                    bermasalah.sort_values("jumlah_negatif"), x="jumlah_negatif", y="nama_toko",
                    orientation="h", text="jumlah_negatif", template=TEMPLATE,
                    title="Top 8 Toko Bermasalah (ulasan negatif terbanyak)",
                    labels={"jumlah_negatif": "Ulasan negatif", "nama_toko": ""},
                    color_discrete_sequence=["#E24B4A"],
                )
                fig.update_traces(textposition="outside")
                fig.update_layout(margin=dict(t=60, b=10, l=10, r=10))
                st.plotly_chart(fig, use_container_width=True)

        fig = px.scatter(
            agregat, x="ulasan", y="rating", size="ulasan", color="pos",
            hover_name="nama_toko", template=TEMPLATE,
            color_continuous_scale="RdYlGn", range_color=(0, 100),
            title="Volume Ulasan vs Rating per Toko (warna = % positif)",
            labels={"ulasan": "Jumlah ulasan", "rating": "Rating rata-rata", "pos": "% positif"},
        )
        fig.update_layout(margin=dict(t=60, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Tabel perbandingan toko**")
        tabel = agregat[agregat["ulasan"] >= min_ulasan].sort_values("ulasan", ascending=False)
        st.dataframe(
            tabel[["nama_toko", "ulasan", "rating", "pos", "neg"]],
            hide_index=True, use_container_width=True,
            column_config={
                "nama_toko": "Toko",
                "ulasan": st.column_config.NumberColumn("Ulasan"),
                "rating": st.column_config.NumberColumn("Rating", format="%.2f"),
                "pos": st.column_config.ProgressColumn("% Positif", format="%.1f%%", min_value=0, max_value=100),
                "neg": st.column_config.ProgressColumn("% Negatif", format="%.1f%%", min_value=0, max_value=100),
            },
        )

# ----------------------------------------------------------------------------
# TAB 3: ANALISIS TEKS
# ----------------------------------------------------------------------------
with tab_teks:
    opsi_wc = ["Semua"] + [s for s in URUTAN_SENTIMEN if s in df_f["sentimen"].unique()]
    pilih_wc = st.radio("Sentimen untuk analisis kata", opsi_wc, horizontal=True)
    df_teks = df_f if pilih_wc == "Semua" else df_f[df_f["sentimen"] == pilih_wc]

    semua_kata = [t for toks in df_teks["token"] for t in toks]
    if not semua_kata:
        st.info("Data ulasan tidak cukup untuk analisis teks.")
    else:
        frek = Counter(semua_kata)
        warna_peta = {"negatif": "Reds", "positif": "Greens", "netral": "Greys"}.get(pilih_wc, "viridis")

        w1, w2 = st.columns([1.2, 1])
        with w1:
            st.markdown(f"**Awan kata ({pilih_wc})**")
            wc = WordCloud(
                width=900, height=480, background_color="white",
                colormap=warna_peta, max_words=80,
            ).generate_from_frequencies(frek)
            st.image(wc.to_array(), use_container_width=True)

        with w2:
            top = pd.DataFrame(frek.most_common(15), columns=["kata", "frekuensi"])
            fig = px.bar(
                top.sort_values("frekuensi"), x="frekuensi", y="kata", orientation="h",
                template=TEMPLATE, title="15 Kata Terbanyak",
                labels={"kata": "", "frekuensi": "Frekuensi"},
                color_discrete_sequence=[WARNA_SENTIMEN.get(pilih_wc, "#378ADD")],
            )
            fig.update_layout(margin=dict(t=50, b=10, l=10, r=10), height=480)
            st.plotly_chart(fig, use_container_width=True)

        bigram = Counter()
        for toks in df_teks["token"]:
            bigram.update(zip(toks, toks[1:]))
        if bigram:
            bg = pd.DataFrame(
                [(" ".join(k), v) for k, v in bigram.most_common(12)], columns=["frasa", "frekuensi"]
            )
            fig = px.bar(
                bg.sort_values("frekuensi"), x="frekuensi", y="frasa", orientation="h",
                template=TEMPLATE, title="12 Frasa Dua Kata Terbanyak",
                labels={"frasa": "", "frekuensi": "Frekuensi"},
                color_discrete_sequence=["#7F77DD"],
            )
            fig.update_layout(margin=dict(t=50, b=10, l=10, r=10))
            st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# TAB 4: DATA
# ----------------------------------------------------------------------------
with tab_data:
    kolom_tampil = [c for c in df_f.columns if c != "token"]
    st.dataframe(df_f[kolom_tampil], hide_index=True, use_container_width=True, height=480)
    st.download_button(
        "⬇️ Unduh data terfilter (CSV)",
        df_f[kolom_tampil].to_csv(index=False).encode("utf-8"),
        file_name="ulasan_tokopedia_terfilter.csv",
        mime="text/csv",
    )

st.markdown("---")
st.caption("Dashboard Analisis Sentimen Tokopedia 2025 · dibangun dengan Streamlit")
