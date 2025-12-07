import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ---------- KONFIGURASI HALAMAN ----------
st.set_page_config(
    page_title="Analisis Produk Penjualan",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- CSS TEMA CREAM & LAYOUT ----------
st.markdown("""
<style>
body, .main, .block-container {
    background: radial-gradient(circle at top, #e0f2fe 0, #eef2ff 45%, #f5f3ff 100%);
    font-family: 'Inter', sans-serif;
    color: #0f172a;
}
.main .block-container { padding-top: 1.5rem; }

/* Judul */
.app-title {
    font-size: 2.5rem;
    font-weight: 800;
    background: linear-gradient(120deg,#2563eb,#7c3aed);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem;
}
.app-subtitle {
    font-size: 1.05rem;
    color: #4b5563;
}

/* Card umum */
.card {
    background: #ffffff;
    border-radius: 18px;
    border: 1px solid rgba(129,140,248,0.35);
    padding: 1.4rem 1.6rem;
    box-shadow: 0 10px 30px rgba(148,163,184,0.45);
}

/* KPI */
.kpi-card {
    height: 120px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.kpi-label {
    font-size: 0.8rem;
    color: #6b7280;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 600;
}
.kpi-value {
    font-size: 1.7rem;
    font-weight: 700;
    color: #111827;
}
.kpi-primary { border-left: 5px solid #2563eb; }
.kpi-success { border-left: 5px solid #22c55e; }
.kpi-warning { border-left: 5px solid #eab308; }
.kpi-info    { border-left: 5px solid #7c3aed; }

/* Header */
.header-card {
    background: linear-gradient(135deg, rgba(191,219,254,0.9), rgba(221,214,254,0.95));
    border-radius: 18px;
    padding: 1.6rem 1.8rem;
    border: 1px solid rgba(129,140,248,0.7);
}

/* User */
.user-card-title {
    font-weight: 600;
    font-size: 0.95rem;
    color: #111827;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 0.25rem; }
.stTabs [data-baseweb="tab"] {
    background-color: #e5e7eb;
    border-radius: 12px 12px 0 0;
    padding: 0.5rem 1.1rem;
    color: #4b5563;
    font-weight: 600;
    border: 1px solid transparent;
}
.stTabs [data-baseweb="tab"]:hover {
    background-color: #c7d2fe;
}
.stTabs [aria-selected="true"][data-baseweb="tab"] {
    background: linear-gradient(120deg,#2563eb,#7c3aed);
    color: #f9fafb;
    border-color: rgba(79,70,229,0.8);
}

/* Tabel */
.dataframe td, .dataframe th {
    font-size: 0.85rem !important;
}
.dataframe {
    color: #111827 !important;
}

/* Footer */
.footer {
    margin-top: 2.5rem;
    text-align: center;
    color: #4b5563;
    font-size: 0.85rem;
}
</style>
""", unsafe_allow_html=True)


# ---------- LOAD DATA ----------
@st.cache_data
def load_data():
    df = pd.read_csv("Data2.csv")
    df["Tanggal"] = pd.to_datetime(df["Tanggal"], format="%d-%b")
    df["Penjualan Bersih"] = pd.to_numeric(df["Penjualan Bersih"], errors="coerce")
    df["Harga Satuan"] = pd.to_numeric(df["Harga Satuan"], errors="coerce")
    df["Qty"] = pd.to_numeric(df["Qty"], errors="coerce")
    return df

df = load_data()

# ---------- CLUSTERING ----------
def perform_clustering(df):
    features = ["Qty", "Harga Satuan", "Penjualan Bersih"]
    X = df[features].fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)

    # Pemetaan manual: 0=Best Seller, 1=Popular, 2=Slow Moving
    label_map = {
        0: "Best Seller",
        1: "Popular",
        2: "Slow Moving"
    }

    df_res = df.copy()
    df_res["Cluster_ID"] = clusters
    df_res["Cluster_Label"] = df_res["Cluster_ID"].map(label_map)

    sil = silhouette_score(X_scaled, clusters)
    return df_res, sil

df_clustered, sil_score = perform_clustering(df)

# ---------- SESSION USER ----------
if "username" not in st.session_state:
    st.session_state.username = ""

# ---------- HEADER ----------
col_header_left, col_header_right = st.columns([3, 2])

with col_header_left:
    st.markdown(
        """
        <div class="header-card">
            <div class="app-title">Analisis Produk Penjualan</div>
            <div class="app-subtitle">
                Aplikasi analisis produk penjualan dalam sistem pendukung keputusan untuk segmentasi produk penjualan Best Seller, Popular, dan Slow Moving.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_header_right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="user-card-title">👤 Nama Pengguna</div>', unsafe_allow_html=True)
    username = st.text_input(
        "",
        value=st.session_state.username,
        placeholder="Masukkan nama Anda di sini",
        label_visibility="collapsed",
    )
    if username:
        st.session_state.username = username
        st.caption(f"Selamat datang, **{username}** 👋")
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("")

# ---------- KPI SECTION ----------
col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)

with col_kpi1:
    total_rev = df_clustered["Penjualan Bersih"].sum()
    st.markdown(
        f"""
        <div class="card kpi-card kpi-primary">
            <div class="kpi-label">Total Revenue</div>
            <div class="kpi-value">Rp {total_rev:,.0f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_kpi2:
    total_best = (df_clustered["Cluster_Label"] == "Best Seller").sum()
    st.markdown(
        f"""
        <div class="card kpi-card kpi-success">
            <div class="kpi-label">Produk Best Seller (Cluster 0)</div>
            <div class="kpi-value">{total_best}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_kpi3:
    total_popular = (df_clustered["Cluster_Label"] == "Popular").sum()
    st.markdown(
        f"""
        <div class="card kpi-card kpi-warning">
            <div class="kpi-label">Produk Populer (Cluster 1)</div>
            <div class="kpi-value">{total_popular}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_kpi4:
    total_slow = (df_clustered["Cluster_Label"] == "Slow Moving").sum()
    st.markdown(
        f"""
        <div class="card kpi-card kpi-info">
            <div class="kpi-label">Slow Moving (Cluster 2)</div>
            <div class="kpi-value">{total_slow}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("")

# ---------- TABS ----------
tab_dash, tab_search, tab_cluster, tab_insight = st.tabs(
    ["📊 Dashboard", "🔍 Pencarian Produk", "🎯 Detail Cluster", "💼 Insight Bisnis"]
)

# TAB 1: DASHBOARD
with tab_dash:
    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown("#### Distribusi Penjualan per Cluster")
        fig_pie = px.pie(
    df_clustered,
    names="Cluster_Label",
    values="Penjualan Bersih",
    color="Cluster_ID",
    color_discrete_map={
        0: "#2563eb",   # biru – Best Seller
        1: "#22c55e",   # hijau – Popular
        2: "#a855f7",   # ungu – Slow Moving
        },
        hole=0.45,
        )
        fig_pie.update_layout(
            margin=dict(l=0, r=0, t=30, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend_title_text="Cluster Produk",
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        st.markdown("#### Top Produk berdasarkan Penjualan Bersih")
        top_products = (
            df_clustered.groupby("Nama Produk")["Penjualan Bersih"]
            .sum()
            .sort_values(ascending=False)
        )
        fig_bar = px.bar(
            x=top_products.index,
            y=top_products.values,
            labels={"x": "Nama Produk", "y": "Penjualan Bersih"},
            color=top_products.values,
            color_continuous_scale=["#bfdbfe", "#7c3aed"],  # biru muda → ungu
        )
        fig_bar.update_layout(
            xaxis_tickangle=35,
            margin=dict(l=0, r=0, t=30, b=60),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

# TAB 2: PENCARIAN PRODUK
with tab_search:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### Pencarian Produk Berdasarkan Kategori & Nama Produk")

    daftar_produk = sorted(df_clustered["Nama Produk"].unique())
    produk_dipilih = st.selectbox(
        "Pilih produk",
        options=["(Semua produk)"] + daftar_produk,
        index=0,
    )

    kategori = st.selectbox(
        "Pilih kategori cluster",
        ["(Semua kategori)", "Best Seller 🥇", "Popular 🥈", "Slow Moving 🥉"],
        index=0,
    )

    filtered = df_clustered.copy()

    if produk_dipilih != "(Semua produk)":
        filtered = filtered[filtered["Nama Produk"] == produk_dipilih]

    if kategori == "Best Seller 🥇":
        filtered = filtered[filtered["Cluster_Label"] == "Best Seller"]
    elif kategori == "Popular 🥈":
        filtered = filtered[filtered["Cluster_Label"] == "Popular"]
    elif kategori == "Slow Moving 🥉":
        filtered = filtered[filtered["Cluster_Label"] == "Slow Moving"]

    # --- PERBAIKAN PENTING ---
    st.dataframe(
    filtered
    .sort_values("Cluster_ID", ascending=True)[  # urut sesuai 0,1,2
        ["Nama Produk", "Harga Satuan", "Cluster_Label"]
    ],
    use_container_width=True,
    hide_index=True,
)


    st.caption(
        f"Menampilkan {len(filtered)} baris data untuk pilihan produk dan kategori di atas."
    )

    st.markdown("</div>", unsafe_allow_html=True)


# TAB 3: DETAIL CLUSTER + DISKON
with tab_cluster:
    st.markdown("#### Detail Cluster & Diskon Produk")

    for cid, label in sorted(
        df_clustered[["Cluster_ID", "Cluster_Label"]].drop_duplicates().values,
        key=lambda x: x[0],
    ):
        cdata = df_clustered[df_clustered["Cluster_ID"] == cid]

        total_trx = len(cdata)
        total_sales = cdata["Penjualan Bersih"].sum()
        avg_diskon = cdata["Diskon"].mean() if "Diskon" in cdata.columns else 0

        st.markdown(
            f"""
            <div class="card" style="margin-bottom:0.7rem;">
              <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                  <div style="font-weight:700; font-size:1.05rem; color:#3b2f2f;">
                    Cluster {cid} – {label}
                  </div>
                  <div style="font-size:0.85rem; color:#8b7355; margin-top:0.15rem;">
                    {total_trx} transaksi • Total penjualan Rp {total_sales:,.0f} • Rata-rata diskon {avg_diskon:.2%}
                  </div>
                </div>
                <div style="font-size:2rem;">
                  {"🥇" if cid == 0 else "🥈" if cid == 1 else "🥉"}
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        kolom_tampil = [
            "Tanggal", "Nama Pelanggan", "Nama Produk",
            "Qty", "Harga Satuan", "Diskon", "Penjualan Bersih"
        ]
        kolom_tampil = [k for k in kolom_tampil if k in cdata.columns]

        st.dataframe(
            cdata[kolom_tampil].sort_values("Penjualan Bersih", ascending=False),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("")

# TAB 4: INSIGHT BISNIS
with tab_insight:
    nama = st.session_state.username or "Tim Penjualan"
    st.markdown(
        f"""
        <div class="card">
          <h4>Rekomendasi Strategi untuk {nama}</h4>
          <ul>
            <li><b>Best Seller (Cluster 0)</b>: Posisi permintaan tertinggi dengan QTY besar dan penjualan bersih yang dominan, sehingga menjadi penyumbang utama pendapatan perusahaan dan menunjukkan bahwa produk tetap laku meskipun tanpa pemberian diskon yang agresif.</li>
            <li><b>Popular (Cluster 1)</b>: Posisi pada tingkat menengah dengan QTY dan penjualan bersih, namun sering didorong oleh diskon yang relatif tinggi, sehingga produk dalam kelompok ini cenderung terjual baik ketika diberikan promosi harga.</li>
            <li><b>Slow Moving (Cluster 2)</b>:  posisi terendah dengan QTY dan penjualan bersih yang kecil serta jarang mendapat diskon, mengindikasikan minat beli yang rendah dan kontribusi yang minimal terhadap pendapatan.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------- FOOTER ----------
st.markdown(
    """
    <div class="footer">
      Aplikasi Clustering Berbasis Web
      Untuk Segmentasi Produk Penjualan dengan 3 Kategori
    </div>
    """,
    unsafe_allow_html=True,
)
