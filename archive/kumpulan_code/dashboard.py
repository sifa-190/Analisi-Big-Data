import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# ----------------------------------------------------------------------
# Library opsional. Kalau belum terpasang, dashboard tetap jalan dan
# bagian terkait menampilkan petunjuk instalasi.
# ----------------------------------------------------------------------
try:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

try:
    import geopandas as gpd
    GEOPANDAS_OK = True
except ImportError:
    GEOPANDAS_OK = False

try:
    import pyspark
    from pyspark.sql import SparkSession
    PYSPARK_OK = True
except ImportError:
    PYSPARK_OK = False

# ======================================================================
# KONFIGURASI
# ======================================================================
FOLDER = Path(__file__).resolve().parent.parent
CSV_FILE = FOLDER / "yellow_tripdata_2019-2020_final.csv"
PARQUET_FILE = FOLDER / "trips_clean.parquet"
TAXI_ZONES_DIR = FOLDER / "taxi_zones"      # folder shapefile batas zona

HARI = {1: "Senin", 2: "Selasa", 3: "Rabu", 4: "Kamis", 5: "Jumat", 6: "Sabtu", 7: "Minggu"}
PAYMENT = {1: "Kartu kredit", 2: "Tunai", 3: "No charge", 4: "Dispute", 5: "Unknown", 6: "Void"}

# Beban kerja untuk benchmark big data: semuanya agregasi (COUNT/SUM) supaya
# hasil per partisi bisa digabung dengan benar, dan bisa dijalankan di DuckDB maupun Spark.
WORKLOADS = {
    "Agregasi per zona jemput": "PU_Zone",
    "Agregasi per jam": "hour(tpep_pickup_datetime)",
    "Agregasi per hari": "CAST(tpep_pickup_datetime AS DATE)",
    "Agregasi per rute (asal → tujuan)": "concat(PU_Zone, ' -> ', DO_Zone)",
}

st.set_page_config(page_title="Dashboard Taxi NYC", page_icon="🚕", layout="wide")

# ======================================================================
# TEMA: warna, CSS, dan template Plotly
# ======================================================================
WARNA = dict(primary="#4F46E5", accent="#F59E0B", ink="#0F172A", muted="#64748B", garis="#E6EAF2")
COLORWAY = ["#4F46E5", "#F59E0B", "#10B981", "#EF4444", "#06B6D4", "#8B5CF6", "#EC4899", "#84CC16"]
SKALA_HANGAT = [[0, "#FFFBEB"], [0.5, "#FBBF24"], [1, "#B45309"]]
SKALA_INDIGO = [[0, "#EEF2FF"], [0.5, "#818CF8"], [1, "#3730A3"]]

pio.templates["taxi"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, sans-serif", color=WARNA["ink"], size=13),
    colorway=COLORWAY,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    title=dict(font=dict(size=16), x=0.01, xanchor="left"),
    xaxis=dict(gridcolor="#EEF2F7", zeroline=False, linecolor=WARNA["garis"]),
    yaxis=dict(gridcolor="#EEF2F7", zeroline=False, linecolor=WARNA["garis"]),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=12, r=12, t=64, b=12),
    hoverlabel=dict(font_family="Inter"),
))
pio.templates.default = "taxi"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stMarkdown, p, label, h1, h2, h3, h4, button, input, textarea {
    font-family: 'Inter', sans-serif;
}
.stApp { background: #F6F8FC; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1400px; }

/* Sidebar */
section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E6EAF2; }
.side-brand { display:flex; align-items:center; gap:10px; margin-bottom:4px; }
.side-brand .logo { width:40px; height:40px; border-radius:12px; display:flex; align-items:center;
    justify-content:center; font-size:22px; background:linear-gradient(135deg,#FDE68A,#F59E0B); }
.side-brand .nama { font-weight:800; font-size:1.05rem; color:#0F172A; line-height:1.1; }
.side-brand .sub { font-size:.75rem; color:#64748B; }
.side-label { font-size:.72rem; font-weight:700; letter-spacing:.08em; color:#94A3B8;
    text-transform:uppercase; margin:18px 0 -6px 0; }

/* Hero */
.hero { background: linear-gradient(120deg,#312E81 0%,#4F46E5 55%,#7C3AED 100%);
    border-radius: 22px; padding: 28px 32px; color:#fff; margin-bottom: 18px;
    box-shadow: 0 10px 30px rgba(79,70,229,.25); position:relative; overflow:hidden; }
.hero::after { content:"🚕"; position:absolute; right:28px; top:10px; font-size:110px; opacity:.13; }
.hero .tag { display:inline-block; font-size:.75rem; font-weight:700; letter-spacing:.06em;
    background:rgba(255,255,255,.16); padding:5px 12px; border-radius:999px; margin-bottom:10px; }
.hero .judul { font-size:2rem; font-weight:800; line-height:1.15; margin-bottom:6px; }
.hero .desk { font-size:.95rem; opacity:.85; margin-bottom:14px; }
.chip { display:inline-block; font-size:.78rem; font-weight:600; background:rgba(255,255,255,.14);
    border:1px solid rgba(255,255,255,.22); padding:4px 11px; border-radius:999px; margin:0 6px 6px 0; }

/* Kartu metrik */
div[data-testid="stMetric"] { background:#fff; border:1px solid #E6EAF2; border-radius:16px;
    padding:16px 18px; box-shadow:0 1px 2px rgba(16,24,40,.04), 0 6px 16px rgba(16,24,40,.04); }
div[data-testid="stMetricLabel"] p { color:#64748B; font-size:.8rem; font-weight:600; }
div[data-testid="stMetricValue"] { font-weight:800; color:#0F172A; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap:6px; background:#fff; padding:6px; border-radius:14px;
    border:1px solid #E6EAF2; overflow-x:auto; }
.stTabs [data-baseweb="tab"] { height:40px; border-radius:10px; padding:0 14px; font-weight:600;
    color:#475569; white-space:nowrap; }
.stTabs [aria-selected="true"] { background:linear-gradient(135deg,#4F46E5,#7C3AED); }
.stTabs [aria-selected="true"] p { color:#fff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }

/* Grafik & tabel dalam kartu */
div[data-testid="stPlotlyChart"] { background:#fff; border:1px solid #E6EAF2; border-radius:16px;
    padding:6px; box-shadow:0 1px 2px rgba(16,24,40,.04), 0 6px 16px rgba(16,24,40,.03); }
div[data-testid="stDataFrame"] { border:1px solid #E6EAF2; border-radius:14px; overflow:hidden; }
div[data-testid="stForm"] { background:#fff; border:1px solid #E6EAF2; border-radius:16px; padding:18px; }
div[data-testid="stExpander"] { background:#fff; border-radius:14px; border:1px solid #E6EAF2; }

/* Judul seksi, kartu penjelasan, catatan */
.sec { margin: 18px 0 10px 0; }
.sec .t { font-size:1.15rem; font-weight:800; color:#0F172A; }
.sec .d { font-size:.88rem; color:#64748B; margin-top:2px; }
.kartu { background:#fff; border:1px solid #E6EAF2; border-radius:16px; padding:16px 18px; height:100%;
    box-shadow:0 1px 2px rgba(16,24,40,.04); }
.kartu .kj { font-weight:700; color:#0F172A; margin-bottom:4px; }
.kartu .ki { font-size:.86rem; color:#475569; line-height:1.5; }
.note { background:#EEF2FF; border:1px solid #C7D2FE; color:#3730A3; border-radius:14px;
    padding:12px 16px; font-size:.88rem; line-height:1.55; margin:10px 0; }
.note b { color:#312E81; }

/* Tombol */
.stButton > button, div[data-testid="stFormSubmitButton"] > button {
    border-radius:12px; font-weight:700; border:none; color:#fff;
    background:linear-gradient(135deg,#4F46E5,#7C3AED); padding:.55rem 1.2rem; }
.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover { filter:brightness(1.08); color:#fff; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ======================================================================
# HELPER TAMPILAN
# ======================================================================
def section(judul: str, deskripsi: str = ""):
    st.markdown(f'<div class="sec"><div class="t">{judul}</div><div class="d">{deskripsi}</div></div>',
                unsafe_allow_html=True)


def kartu(judul: str, isi: str):
    return f'<div class="kartu"><div class="kj">{judul}</div><div class="ki">{isi}</div></div>'


def catatan(teks: str):
    st.markdown(f'<div class="note">{teks}</div>', unsafe_allow_html=True)


def tampil(fig, tinggi=None):
    if tinggi:
        fig.update_layout(height=tinggi)
    st.plotly_chart(fig, use_container_width=True)


def tabel(df):
    st.dataframe(df, use_container_width=True)


# ======================================================================
# DATA: CSV (11 GB) dikonversi SEKALI ke Parquet yang sudah dibersihkan
# ======================================================================
@st.cache_resource(show_spinner=False)
def get_connection():
    con = duckdb.connect()
    if not PARQUET_FILE.exists():
        with st.spinner("Pertama kali: mengubah CSV ke Parquet (bisa 10-30 menit, hanya sekali)..."):
            con.execute(f"""
                COPY (
                    SELECT *,
                           date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0 AS durasi_menit
                    FROM read_csv('{CSV_FILE.as_posix()}', header=true,
                                  sample_size=200000, ignore_errors=true)
                    WHERE tpep_pickup_datetime >= '2019-01-01'
                      AND tpep_pickup_datetime <  '2020-07-01'
                      AND trip_distance > 0
                      AND total_amount > 0
                      AND date_diff('second', tpep_pickup_datetime, tpep_dropoff_datetime)
                          BETWEEN 60 AND 10800
                ) TO '{PARQUET_FILE.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
            """)
    con.execute(f"CREATE VIEW trips AS SELECT * FROM read_parquet('{PARQUET_FILE.as_posix()}')")
    return con


con = get_connection()


# Log waktu komputasi: setiap query/proses yang benar-benar dihitung dicatat di sini
@st.cache_resource(show_spinner=False)
def get_log():
    return []


LOG = get_log()


def catat(proses: str, detik: float, kategori: str = "Query SQL"):
    LOG.append({"jam": datetime.now().strftime("%H:%M:%S"), "kategori": kategori,
                "proses": proses, "detik": round(detik, 3)})
    del LOG[:-300]          # simpan 300 catatan terakhir saja


@st.cache_data(show_spinner=False)
def run(sql: str) -> pd.DataFrame:
    t0 = time.perf_counter()
    hasil = con.execute(sql).df()
    # hanya dicatat saat benar-benar dihitung (bukan saat diambil dari cache)
    judul = " ".join(sql.split())[:90]
    catat(judul, time.perf_counter() - t0, "Query SQL")
    return hasil


@st.cache_data(show_spinner=False)
def get_options():
    borough = run("SELECT DISTINCT PU_Borough FROM trips WHERE PU_Borough IS NOT NULL ORDER BY 1")
    return borough["PU_Borough"].tolist()


# ======================================================================
# PETA: baca shapefile zona -> GeoJSON, lalu gambar peta berwarna (choropleth)
# ======================================================================
@st.cache_data(show_spinner=False)
def muat_geojson():
    """Membaca batas zona taksi dari shapefile dan mengubahnya ke GeoJSON (lat/lon).
    Mengembalikan (geojson, pesan_error). Salah satunya selalu None."""
    if not GEOPANDAS_OK:
        return None, "Library geopandas belum terpasang. Jalankan: python -m pip install geopandas"
    daftar_shp = sorted(TAXI_ZONES_DIR.rglob("*.shp"))
    if not daftar_shp:
        return None, f"File .shp tidak ditemukan di folder: {TAXI_ZONES_DIR}"

    gdf = gpd.read_file(daftar_shp[0])
    if gdf.crs is None:                      # shapefile TLC memakai koordinat NY State Plane (EPSG:2263)
        gdf = gdf.set_crs(epsg=2263)
    gdf = gdf.to_crs(epsg=4326)              # ubah ke lat/lon supaya bisa digambar di peta web

    kolom_id = next((c for c in gdf.columns if c.lower() == "locationid"), None)
    if kolom_id is None:
        return None, "Kolom LocationID tidak ditemukan di shapefile."
    gdf["LocationID"] = gdf[kolom_id].astype(int)

    # Beberapa zona terdiri dari beberapa poligon -> gabungkan per LocationID
    gdf = gdf[["LocationID", "geometry"]].dissolve(by="LocationID").reset_index()
    gdf["geometry"] = gdf.geometry.simplify(0.0003)   # sederhanakan bentuk agar ringan
    return json.loads(gdf.to_json()), None


def gambar_peta(df, kolom_warna, judul, diskrit=False, label_warna=None):
    """Menggambar peta zona. df wajib punya kolom: location_id, zona, serta kolom_warna."""
    geojson, galat = muat_geojson()
    if galat:
        st.warning(f"Peta belum bisa ditampilkan. {galat}")
        return
    opsi = dict(
        geojson=geojson,
        locations="location_id",
        featureidkey="properties.LocationID",
        color=kolom_warna,
        hover_name="zona",
        opacity=0.78,
        zoom=9.6,
        center={"lat": 40.73, "lon": -73.95},
        title=judul,
        labels={kolom_warna: label_warna or kolom_warna},
    )
    if not diskrit:
        opsi["color_continuous_scale"] = SKALA_HANGAT
    # plotly baru memakai choropleth_map, versi lama choropleth_mapbox
    if hasattr(px, "choropleth_map"):
        fig = px.choropleth_map(df, map_style="carto-positron", **opsi)
    else:
        fig = px.choropleth_mapbox(df, mapbox_style="carto-positron", **opsi)
    fig.update_layout(margin=dict(l=0, r=0, t=50, b=0), height=620)
    tampil(fig)


# ======================================================================
# SIDEBAR: FILTER
# ======================================================================
st.sidebar.markdown(
    '<div class="side-brand"><div class="logo">🚕</div>'
    '<div><div class="nama">Taxi Insight</div><div class="sub">NYC Yellow Taxi 2019–2020</div></div></div>',
    unsafe_allow_html=True)

st.sidebar.markdown('<div class="side-label">Periode</div>', unsafe_allow_html=True)
rentang = st.sidebar.date_input(
    "Rentang tanggal",
    value=(date(2019, 1, 1), date(2020, 6, 30)),
    min_value=date(2019, 1, 1),
    max_value=date(2020, 6, 30),
)
if not isinstance(rentang, (tuple, list)) or len(rentang) != 2:
    st.info("Pilih tanggal awal dan akhir di sidebar.")
    st.stop()

st.sidebar.markdown('<div class="side-label">Wilayah</div>', unsafe_allow_html=True)
semua_borough = get_options()
borough_pilih = st.sidebar.multiselect("Borough pickup", semua_borough, default=semua_borough)

st.sidebar.markdown('<div class="side-label">Tampilan</div>', unsafe_allow_html=True)
top_n = st.sidebar.slider("Jumlah Top-N (zona/rute)", 5, 25, 10)

if not borough_pilih:
    st.warning("Pilih minimal satu borough.")
    st.stop()

mulai, akhir = rentang
akhir_eks = akhir + timedelta(days=1)
borough_sql = ", ".join("'" + b.replace("'", "''") + "'" for b in borough_pilih)
WHERE = (
    f"tpep_pickup_datetime >= '{mulai}' AND tpep_pickup_datetime < '{akhir_eks}' "
    f"AND PU_Borough IN ({borough_sql})"
)

# ======================================================================
# HEADER + KPI
# ======================================================================
chip_borough = "".join(f'<span class="chip">{b}</span>' for b in borough_pilih)
st.markdown(f"""
<div class="hero">
  <div class="tag">BIG DATA ANALYTICS • NYC TLC</div>
  <div class="judul">Dashboard Analisis Taksi Kuning NYC</div>
  <div class="desk">Eksplorasi pola order, pendapatan, lokasi, dan clustering zona dari jutaan perjalanan taksi.</div>
  <span class="chip">📅 {mulai} s/d {akhir}</span>{chip_borough}
</div>
""", unsafe_allow_html=True)

kpi = run(f"""
    SELECT COUNT(*) AS orders,
           SUM(total_amount) AS revenue,
           AVG(total_amount) AS avg_fare,
           AVG(trip_distance) AS avg_dist,
           SUM(total_amount) / SUM(durasi_menit) AS rev_per_min
    FROM trips WHERE {WHERE}
""").iloc[0]

if kpi["orders"] == 0 or pd.isna(kpi["orders"]):
    st.warning("Tidak ada data untuk filter ini.")
    st.stop()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total order", f"{int(kpi['orders']):,}")
c2.metric("Total pendapatan", f"${kpi['revenue']:,.0f}")
c3.metric("Rata-rata per trip", f"${kpi['avg_fare']:.2f}")
c4.metric("Rata-rata jarak", f"{kpi['avg_dist']:.2f} mil")
c5.metric("Pendapatan / menit", f"${kpi['rev_per_min']:.2f}")
st.write("")


# ======================================================================
# TAB WAKTU
# ======================================================================
def get_per_jam(where):
    return run(f"""
        SELECT hour(tpep_pickup_datetime) AS jam,
               COUNT(*) AS jml_order,
               AVG(total_amount) AS avg_pendapatan,
               SUM(total_amount) / SUM(durasi_menit) AS rev_per_min
        FROM trips WHERE {where} GROUP BY 1 ORDER BY 1
    """)


def tab_waktu(where):
    section("Pola waktu", "Kapan order paling ramai dan kapan paling menguntungkan.")
    heat = run(f"""
        SELECT isodow(tpep_pickup_datetime) AS d,
               hour(tpep_pickup_datetime)   AS jam,
               COUNT(*)                     AS jml_order,
               AVG(total_amount)            AS avg_pendapatan
        FROM trips WHERE {where} GROUP BY 1, 2
    """)
    heat["hari"] = heat["d"].map(HARI)
    urutan = list(HARI.values())

    kiri, kanan = st.columns(2)
    with kiri:
        pv = heat.pivot(index="hari", columns="jam", values="jml_order").reindex(urutan)
        fig = px.imshow(pv, aspect="auto", color_continuous_scale=SKALA_HANGAT,
                        labels=dict(x="Jam", y="Hari", color="Order"),
                        title="Jumlah order: jam × hari")
        tampil(fig)
    with kanan:
        pv2 = heat.pivot(index="hari", columns="jam", values="avg_pendapatan").reindex(urutan)
        fig = px.imshow(pv2, aspect="auto", color_continuous_scale=SKALA_INDIGO,
                        labels=dict(x="Jam", y="Hari", color="$ / trip"),
                        title="Rata-rata pendapatan per trip: jam × hari")
        tampil(fig)

    per_jam = get_per_jam(where)
    fig = go.Figure()
    fig.add_bar(x=per_jam["jam"], y=per_jam["jml_order"], name="Jumlah order",
                marker_color="#C7D2FE")
    fig.add_scatter(x=per_jam["jam"], y=per_jam["avg_pendapatan"], name="Rata-rata $/trip",
                    mode="lines+markers", yaxis="y2", line=dict(color="#F59E0B", width=3))
    fig.update_layout(title="Order vs rata-rata pendapatan per jam", xaxis_title="Jam",
                      yaxis=dict(title="Order"),
                      yaxis2=dict(title="$ / trip", overlaying="y", side="right", showgrid=False))
    tampil(fig)
    st.caption("Jam paling ramai belum tentu jam paling menguntungkan. "
               "Bandingkan batang (volume) dengan garis (nilai per trip).")


# ======================================================================
# TAB LOKASI
# ======================================================================
def tab_lokasi(where, top_n):
    section("Lokasi pickup", "Zona, borough, dan rute dengan order serta pendapatan terbesar.")
    kiri, kanan = st.columns(2)
    zona = run(f"""
        SELECT PU_Zone AS zona, PU_Borough AS borough,
               COUNT(*) AS jml_order, ROUND(SUM(total_amount)) AS total_pendapatan
        FROM trips WHERE {where} AND PU_Zone IS NOT NULL
        GROUP BY 1, 2 ORDER BY total_pendapatan DESC LIMIT {top_n}
    """)
    with kiri:
        fig = px.bar(zona.sort_values("total_pendapatan"), x="total_pendapatan", y="zona",
                     color="borough", orientation="h",
                     title=f"Top {top_n} zona pickup berdasarkan pendapatan")
        tampil(fig)
    with kanan:
        zona_o = run(f"""
            SELECT PU_Zone AS zona, PU_Borough AS borough, COUNT(*) AS jml_order
            FROM trips WHERE {where} AND PU_Zone IS NOT NULL
            GROUP BY 1, 2 ORDER BY jml_order DESC LIMIT {top_n}
        """)
        fig = px.bar(zona_o.sort_values("jml_order"), x="jml_order", y="zona",
                     color="borough", orientation="h",
                     title=f"Top {top_n} zona pickup berdasarkan jumlah order")
        tampil(fig)

    kiri, kanan = st.columns(2)
    with kiri:
        bor = run(f"""
            SELECT PU_Borough AS borough, COUNT(*) AS jml_order,
                   SUM(total_amount) AS pendapatan, AVG(total_amount) AS avg_fare
            FROM trips WHERE {where} GROUP BY 1 ORDER BY 2 DESC
        """)
        fig = px.pie(bor, names="borough", values="jml_order", hole=0.55,
                     title="Proporsi order per borough")
        tampil(fig)
    with kanan:
        rute = run(f"""
            SELECT PU_Zone || ' → ' || DO_Zone AS rute,
                   COUNT(*) AS jml_order, ROUND(AVG(total_amount), 2) AS avg_fare
            FROM trips WHERE {where} AND PU_Zone IS NOT NULL AND DO_Zone IS NOT NULL
            GROUP BY 1 ORDER BY jml_order DESC LIMIT {top_n}
        """)
        fig = px.bar(rute.sort_values("jml_order"), x="jml_order", y="rute",
                     orientation="h", hover_data=["avg_fare"],
                     title=f"Top {top_n} rute terpopuler")
        tampil(fig)

    with st.expander("Lihat tabel detail zona & borough"):
        tabel(zona)
        tabel(bor)


# ======================================================================
# TAB PENGHASILAN HARIAN
# ======================================================================
def tab_harian(where):
    section("Penghasilan harian", "Total uang yang dibayar penumpang per tanggal.")
    harian = run(f"""
        SELECT CAST(tpep_pickup_datetime AS DATE) AS tanggal,
               COUNT(*)          AS jml_order,
               SUM(total_amount) AS penghasilan,
               AVG(total_amount) AS avg_bayar
        FROM trips WHERE {where}
        GROUP BY 1 ORDER BY 1
    """)
    harian["tanggal"] = pd.to_datetime(harian["tanggal"])
    harian["rata2_7_hari"] = harian["penghasilan"].rolling(7, min_periods=1).mean()

    hari_max = harian.loc[harian["penghasilan"].idxmax()]
    hari_min = harian.loc[harian["penghasilan"].idxmin()]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rata-rata penghasilan / hari", f"${harian['penghasilan'].mean():,.0f}")
    k2.metric("Hari tertinggi", f"${hari_max['penghasilan']:,.0f}",
              hari_max["tanggal"].strftime("%d %b %Y"), delta_color="off")
    k3.metric("Hari terendah", f"${hari_min['penghasilan']:,.0f}",
              hari_min["tanggal"].strftime("%d %b %Y"), delta_color="off")
    k4.metric("Jumlah hari", f"{len(harian):,}")
    st.write("")

    fig = go.Figure()
    fig.add_scatter(x=harian["tanggal"], y=harian["penghasilan"], name="Penghasilan harian",
                    mode="lines", line=dict(width=1, color="#A5B4FC"))
    fig.add_scatter(x=harian["tanggal"], y=harian["rata2_7_hari"], name="Rata-rata 7 hari",
                    mode="lines", line=dict(width=3, color="#4F46E5"))
    fig.update_layout(title="Penghasilan per hari (dolar)", yaxis_title="Dolar",
                      hovermode="x unified")
    tampil(fig)

    kiri, kanan = st.columns(2)
    with kiri:
        harian["hari"] = (harian["tanggal"].dt.dayofweek + 1).map(HARI)
        per_nama_hari = (harian.groupby("hari")["penghasilan"].mean()
                         .reindex(list(HARI.values())).reset_index())
        fig = px.bar(per_nama_hari, x="hari", y="penghasilan",
                     title="Rata-rata penghasilan per hari dalam seminggu",
                     labels={"penghasilan": "Dolar", "hari": ""})
        tampil(fig)
    with kanan:
        fig = px.line(harian, x="tanggal", y="jml_order",
                      title="Jumlah order per hari", labels={"jml_order": "Order", "tanggal": ""})
        tampil(fig)

    st.caption("Penghasilan di sini adalah total uang yang dibayar penumpang (kolom total_amount, "
               "termasuk pajak dan tip kartu), bukan pendapatan bersih sopir. "
               "Penurunan tajam sejak Maret 2020 adalah dampak COVID-19.")
    with st.expander("Lihat tabel penghasilan per hari"):
        tabel(harian[["tanggal", "jml_order", "penghasilan", "avg_bayar"]]
              .sort_values("tanggal", ascending=False))


# ======================================================================
# TAB PETA
# ======================================================================
def tab_peta(where):
    section("Peta zona taksi", "Makin gelap warnanya, makin tinggi nilainya. Arahkan kursor untuk detail.")
    data_peta = run(f"""
        SELECT PULocationID AS location_id,
               PU_Zone AS zona, PU_Borough AS borough,
               COUNT(*)          AS jml_order,
               SUM(total_amount) AS total_pendapatan,
               AVG(total_amount) AS avg_bayar
        FROM trips WHERE {where} AND PU_Zone IS NOT NULL
        GROUP BY 1, 2, 3
    """)
    data_peta["location_id"] = data_peta["location_id"].astype(int)

    kiri, kanan = st.columns([3, 2])
    with kiri:
        pilihan = st.radio(
            "Warnai peta berdasarkan",
            ["Jumlah order", "Total pendapatan", "Rata-rata bayar per trip"],
            horizontal=True,
        )
    with kanan:
        pakai_log = st.checkbox("Pakai skala logaritma (zona sepi tetap terlihat)")
    kolom_peta = {"Jumlah order": "jml_order",
                  "Total pendapatan": "total_pendapatan",
                  "Rata-rata bayar per trip": "avg_bayar"}[pilihan]

    if pakai_log:
        data_peta["nilai_log"] = np.log10(data_peta[kolom_peta].clip(lower=1))
        gambar_peta(data_peta, "nilai_log", f"{pilihan} per zona jemput (skala log10)",
                    label_warna="log10")
    else:
        gambar_peta(data_peta, kolom_peta, f"{pilihan} per zona jemput")


# ======================================================================
# TAB CLUSTERING ZONA
# ======================================================================
def tab_cluster(where):
    section("Clustering zona (K-Means)", "Mengelompokkan zona yang karakternya mirip secara otomatis.")
    catatan("<b>Tujuan:</b> mengelompokkan zona taksi yang <i>karakternya mirip</i> tanpa label dari kita "
            "(<i>unsupervised learning</i>). <b>Algoritma:</b> K-Means. Setiap zona menjadi satu titik "
            "berdasarkan 6 ciri: jumlah order, rata-rata bayar, jarak, durasi, porsi order malam, dan porsi "
            "order akhir pekan.")

    if not SKLEARN_OK:
        st.error("Library scikit-learn belum terpasang. Jalankan: python -m pip install scikit-learn")
        return

    min_order = st.slider("Minimal jumlah order per zona (zona yang terlalu sepi diabaikan)",
                          100, 5000, 1000, step=100)

    # LANGKAH 1: tabel fitur. SATU BARIS = SATU ZONA JEMPUT.
    fitur_df = run(f"""
        SELECT PULocationID AS location_id,
               PU_Zone      AS zona,
               PU_Borough   AS borough,
               COUNT(*)            AS jml_order,
               AVG(total_amount)   AS avg_bayar,
               AVG(trip_distance)  AS avg_jarak,
               AVG(durasi_menit)   AS avg_durasi,
               AVG(CASE WHEN hour(tpep_pickup_datetime) >= 20
                         OR hour(tpep_pickup_datetime) < 6 THEN 1.0 ELSE 0.0 END) * 100 AS persen_malam,
               AVG(CASE WHEN isodow(tpep_pickup_datetime) >= 6 THEN 1.0 ELSE 0.0 END) * 100 AS persen_weekend
        FROM trips
        WHERE {where} AND PU_Zone IS NOT NULL
        GROUP BY 1, 2, 3
        HAVING COUNT(*) >= {min_order}
    """)
    fitur_df["location_id"] = fitur_df["location_id"].astype(int)

    if len(fitur_df) < 8:
        st.warning("Zona yang memenuhi syarat terlalu sedikit untuk di-cluster. "
                   "Turunkan 'minimal jumlah order' atau pilih lebih banyak borough di sidebar.")
        return

    FITUR = {
        "jml_order": "Jumlah order",
        "avg_bayar": "Rata-rata bayar ($)",
        "avg_jarak": "Rata-rata jarak (mil)",
        "avg_durasi": "Rata-rata durasi (menit)",
        "persen_malam": "% order malam",
        "persen_weekend": "% order akhir pekan",
    }
    kolom_fitur = list(FITUR.keys())

    # LANGKAH 2: siapkan data (log1p untuk jumlah order + StandardScaler)
    t_mulai = time.perf_counter()
    X = fitur_df[kolom_fitur].copy()
    X["jml_order"] = np.log1p(X["jml_order"])
    X_skala = StandardScaler().fit_transform(X)

    # LANGKAH 3: pilih jumlah cluster (k) lewat silhouette dan elbow (k = 2..8)
    hasil_k = []
    for k_uji in range(2, 9):
        km = KMeans(n_clusters=k_uji, n_init=10, random_state=42).fit(X_skala)
        hasil_k.append({"k": k_uji,
                        "silhouette": silhouette_score(X_skala, km.labels_),
                        "inertia": km.inertia_})
    hasil_k = pd.DataFrame(hasil_k)
    k_saran = int(hasil_k.loc[hasil_k["silhouette"].idxmax(), "k"])
    waktu_seleksi_k = time.perf_counter() - t_mulai

    kiri, kanan = st.columns(2)
    with kiri:
        fig = px.line(hasil_k, x="k", y="silhouette", markers=True,
                      title="Silhouette score (makin tinggi makin baik)")
        tampil(fig)
    with kanan:
        fig = px.line(hasil_k, x="k", y="inertia", markers=True,
                      title="Elbow / inertia (cari titik tekukan)")
        tampil(fig)
    st.caption(f"Saran jumlah cluster berdasarkan silhouette tertinggi: k = {k_saran}. "
               "Kamu bebas mengubahnya di bawah, pilih yang paling mudah ditafsirkan.")

    k = st.slider("Jumlah cluster (k)", 2, 8, k_saran)

    # LANGKAH 4: jalankan K-Means dengan k pilihan
    t_mulai = time.perf_counter()
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    label = model.fit_predict(X_skala)
    waktu_fit = time.perf_counter() - t_mulai
    fitur_df["cluster"] = ["Cluster " + str(i + 1) for i in label]

    catat(f"Seleksi k (silhouette & elbow) pada {len(fitur_df)} zona", waktu_seleksi_k, "Machine learning")
    catat(f"K-Means fit, k={k}", waktu_fit, "Machine learning")
    st.caption(f"⏱️ Waktu komputasi: seleksi k = {waktu_seleksi_k:.2f} detik, "
               f"K-Means (k={k}) = {waktu_fit:.3f} detik, untuk {len(fitur_df)} zona.")

    # LANGKAH 5: tafsirkan tiap cluster
    z_profil = pd.DataFrame(X_skala, columns=kolom_fitur).groupby(label).mean()

    def ciri_utama(idx):
        z = z_profil.loc[idx].sort_values(key=np.abs, ascending=False).head(2)
        return ", ".join(f"{FITUR[n]} {'tinggi' if v > 0 else 'rendah'}" for n, v in z.items())

    profil = fitur_df.groupby("cluster").agg(
        jumlah_zona=("zona", "count"),
        rata2_order=("jml_order", "mean"),
        rata2_bayar=("avg_bayar", "mean"),
        rata2_jarak=("avg_jarak", "mean"),
        rata2_durasi=("avg_durasi", "mean"),
        persen_malam=("persen_malam", "mean"),
        persen_weekend=("persen_weekend", "mean"),
    ).round(2)
    profil["ciri_utama"] = [ciri_utama(int(c.split()[1]) - 1) for c in profil.index]
    contoh = (fitur_df.sort_values("jml_order", ascending=False)
              .groupby("cluster")["zona"].apply(lambda s: ", ".join(s.head(3))))
    profil["contoh_zona"] = contoh

    section("Profil tiap cluster")
    tabel(profil)

    z_tampil = z_profil.copy()
    z_tampil.index = ["Cluster " + str(i + 1) for i in z_tampil.index]
    z_tampil.columns = [FITUR[c] for c in z_tampil.columns]
    fig = px.imshow(z_tampil, color_continuous_scale="RdBu_r", zmin=-2, zmax=2,
                    aspect="auto", text_auto=".1f",
                    title="Karakter tiap cluster (merah = di atas rata-rata, biru = di bawah)")
    tampil(fig)

    # LANGKAH 6: visualisasi PCA
    pca = PCA(n_components=2, random_state=42)
    koordinat = pca.fit_transform(X_skala)
    fitur_df["pc1"], fitur_df["pc2"] = koordinat[:, 0], koordinat[:, 1]
    urutan_cluster = sorted(fitur_df["cluster"].unique())

    kiri, kanan = st.columns(2)
    with kiri:
        fig = px.scatter(fitur_df, x="pc1", y="pc2", color="cluster",
                         hover_name="zona",
                         hover_data={"borough": True, "jml_order": ":,", "pc1": False, "pc2": False},
                         category_orders={"cluster": urutan_cluster},
                         title="Sebaran zona (hasil PCA 2 dimensi)",
                         labels={"pc1": "Sumbu 1", "pc2": "Sumbu 2"})
        tampil(fig)
        st.caption(f"Dua sumbu ini menjelaskan {pca.explained_variance_ratio_.sum() * 100:.0f}% "
                   "keragaman data.")
    with kanan:
        jml_per_cluster = fitur_df["cluster"].value_counts().reindex(urutan_cluster).reset_index()
        jml_per_cluster.columns = ["cluster", "jumlah_zona"]
        fig = px.bar(jml_per_cluster, x="cluster", y="jumlah_zona", color="cluster",
                     category_orders={"cluster": urutan_cluster},
                     title="Jumlah zona per cluster")
        tampil(fig)

    section("Peta hasil clustering")
    gambar_peta(fitur_df, "cluster", "Zona jemput berdasarkan cluster",
                diskrit=True, label_warna="Cluster")

    with st.expander("Lihat daftar zona per cluster"):
        tabel(fitur_df[["cluster", "zona", "borough"] + kolom_fitur]
              .sort_values(["cluster", "jml_order"], ascending=[True, False])
              .round(2))

    catatan("<b>Cara menjelaskan:</b> K-Means tidak diberi tahu mana zona bisnis atau permukiman. "
            "Algoritma hanya melihat kemiripan angka. Nama dan makna tiap cluster kita tafsirkan sendiri "
            "dari profilnya, lalu dipakai untuk strategi, misalnya cluster dengan order tinggi dan "
            "porsi malam tinggi perlu armada lebih banyak pada malam hari.")


# ======================================================================
# TAB PENDAPATAN & TIP
# ======================================================================
def tab_uang(where):
    section("Pendapatan & tip", "Nilai per menit perjalanan, kebiasaan tip, dan metode pembayaran.")
    per_jam = get_per_jam(where)
    kiri, kanan = st.columns(2)
    with kiri:
        fig = px.line(per_jam, x="jam", y="rev_per_min", markers=True,
                      title="Pendapatan per menit perjalanan, per jam",
                      labels={"rev_per_min": "$ / menit", "jam": "Jam"})
        tampil(fig)
    with kanan:
        tip = run(f"""
            SELECT hour(tpep_pickup_datetime) AS jam,
                   AVG(tip_amount / NULLIF(fare_amount, 0)) * 100 AS tip_persen
            FROM trips WHERE {where} AND payment_type = 1 AND fare_amount > 0
            GROUP BY 1 ORDER BY 1
        """)
        fig = px.line(tip, x="jam", y="tip_persen", markers=True,
                      title="Rata-rata tip (%) per jam, kartu kredit saja",
                      labels={"tip_persen": "Tip (%)", "jam": "Jam"})
        tampil(fig)

    bayar = run(f"""
        SELECT date_trunc('month', tpep_pickup_datetime) AS bulan,
               payment_type, COUNT(*) AS jml
        FROM trips WHERE {where} GROUP BY 1, 2 ORDER BY 1
    """)
    bayar["metode"] = bayar["payment_type"].map(PAYMENT).fillna("Lainnya")
    fig = px.bar(bayar, x="bulan", y="jml", color="metode", barmode="relative",
                 title="Komposisi metode pembayaran per bulan")
    fig.update_layout(barnorm="percent", yaxis_title="Persen")
    tampil(fig)
    st.caption("Tip tunai tidak tercatat di data, jadi analisis tip hanya memakai pembayaran kartu.")


# ======================================================================
# TAB EFISIENSI
# ======================================================================
def tab_ops(where):
    section("Efisiensi operasional", "Kecepatan (indikator kemacetan), pola antar zona, dan jumlah penumpang.")
    speed = run(f"""
        SELECT hour(tpep_pickup_datetime) AS jam,
               AVG(trip_distance / (durasi_menit / 60.0)) AS mph
        FROM trips
        WHERE {where} AND trip_distance / (durasi_menit / 60.0) < 80
        GROUP BY 1 ORDER BY 1
    """)
    kiri, kanan = st.columns(2)
    with kiri:
        fig = px.line(speed, x="jam", y="mph", markers=True,
                      title="Kecepatan rata-rata per jam (indikator kemacetan)",
                      labels={"mph": "Mil / jam", "jam": "Jam"})
        tampil(fig)
    with kanan:
        intra = run(f"""
            SELECT CASE WHEN PULocationID = DOLocationID THEN 'Dalam zona yang sama'
                        ELSE 'Antar zona' END AS jenis,
                   COUNT(*) AS jml
            FROM trips WHERE {where} GROUP BY 1
        """)
        fig = px.pie(intra, names="jenis", values="jml", hole=0.55,
                     title="Perjalanan dalam zona vs antar zona")
        tampil(fig)

    pax = run(f"""
        SELECT passenger_count AS penumpang, COUNT(*) AS jml
        FROM trips WHERE {where} AND passenger_count BETWEEN 1 AND 6
        GROUP BY 1 ORDER BY 1
    """)
    fig = px.bar(pax, x="penumpang", y="jml", title="Distribusi jumlah penumpang per trip")
    tampil(fig)


# ======================================================================
# TAB TREN BULANAN
# ======================================================================
def tab_tren(where):
    section("Tren bulanan", "Perkembangan order dan pendapatan dari bulan ke bulan.")
    bulanan = run(f"""
        SELECT date_trunc('month', tpep_pickup_datetime) AS bulan,
               COUNT(*) AS jml_order, SUM(total_amount) AS pendapatan
        FROM trips WHERE {where} GROUP BY 1 ORDER BY 1
    """)
    fig = go.Figure()
    fig.add_bar(x=bulanan["bulan"], y=bulanan["jml_order"], name="Jumlah order", marker_color="#C7D2FE")
    fig.add_scatter(x=bulanan["bulan"], y=bulanan["pendapatan"], name="Pendapatan ($)",
                    mode="lines+markers", yaxis="y2", line=dict(color="#F59E0B", width=3))
    fig.update_layout(title="Tren order dan pendapatan per bulan",
                      yaxis=dict(title="Order"),
                      yaxis2=dict(title="Pendapatan ($)", overlaying="y", side="right", showgrid=False))
    tampil(fig)
    st.caption("Perhatikan penurunan tajam sejak Maret 2020 (dampak COVID-19).")
    tabel(bulanan)


# ======================================================================
# BIG DATA: WORKER, PARTISI, DAN WAKTU KOMPUTASI
# ======================================================================
@st.cache_resource(show_spinner=False)
def _spark_holder():
    return {"spark": None, "workers": None}


def get_spark(workers: int):
    """Membuat (atau membuat ulang) SparkSession lokal dengan jumlah worker tertentu.
    Mode local[N] = N thread eksekutor di satu mesin. Mengganti N berarti memulai ulang sesi."""
    h = _spark_holder()
    if h["spark"] is not None and h["workers"] != workers:
        h["spark"].stop()
        h["spark"] = None
    if h["spark"] is None:
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        spark = (SparkSession.builder
                 .master(f"local[{workers}]")
                 .appName("TaxiNYC-Benchmark")
                 .config("spark.ui.enabled", "false")
                 .config("spark.driver.memory", "4g")
                 .config("spark.sql.session.timeZone", "UTC")
                 .getOrCreate())
        spark.sparkContext.setLogLevel("ERROR")
        h["spark"], h["workers"] = spark, workers
    return h["spark"]


def bench_spark(key_sql, where, workers, partisi, batas):
    """Satu kali jalan di PySpark: baca Parquet -> filter -> repartition(partisi) -> agregasi -> collect."""
    spark = get_spark(workers)
    spark.conf.set("spark.sql.shuffle.partitions", str(partisi))
    spark.read.parquet(PARQUET_FILE.as_posix()).createOrReplaceTempView("trips_src")
    base = spark.sql(f"""
        SELECT PULocationID, PU_Zone, DO_Zone, tpep_pickup_datetime, total_amount, trip_distance
        FROM trips_src WHERE {where}
    """).repartition(partisi)
    base.createOrReplaceTempView("trips_p")
    hasil = spark.sql(f"""
        SELECT {key_sql} AS k, COUNT(*) AS n, SUM(total_amount) AS rev, SUM(trip_distance) AS dist
        FROM trips_p GROUP BY 1
    """).collect()                      # collect() = action, memaksa Spark benar-benar menghitung
    return len(hasil)


def bench_duckdb(key_sql, where, workers, partisi, batas):
    """Satu kali jalan di DuckDB dengan pola yang sama seperti Spark:
    data dibagi menjadi `partisi` potongan berdasarkan rentang waktu, lalu dihitung oleh
    sebanyak `workers` thread, dan hasil parsial digabung. Tiap query memakai 1 thread
    sehingga paralelisme murni berasal dari jumlah worker."""
    t_awal, t_akhir = batas
    fmt = "%Y-%m-%d %H:%M:%S.%f"
    default_threads = con.execute("SELECT current_setting('threads')").fetchone()[0]
    con.execute("SET threads=1")

    def kerjakan(i):
        a = t_awal + (t_akhir - t_awal) * i / partisi
        b = t_awal + (t_akhir - t_awal) * (i + 1) / partisi
        irisan = f"tpep_pickup_datetime >= '{a.strftime(fmt)}' AND tpep_pickup_datetime < '{b.strftime(fmt)}'"
        if i == partisi - 1:
            irisan = f"tpep_pickup_datetime >= '{a.strftime(fmt)}'"
        cur = con.cursor()
        return cur.execute(f"""
            SELECT {key_sql} AS k, COUNT(*) AS n, SUM(total_amount) AS rev, SUM(trip_distance) AS dist
            FROM trips WHERE {where} AND {irisan} GROUP BY 1
        """).df()

    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            bagian = list(ex.map(kerjakan, range(partisi)))
    finally:
        con.execute(f"SET threads={default_threads}")
    gabungan = pd.concat(bagian).groupby("k", as_index=False).sum()
    return len(gabungan)


def tab_bigdata(where, n_baris, mulai, akhir_eks):
    section("Big Data: worker, partisi & waktu komputasi",
            "Mengukur seberapa cepat data besar diproses jika jumlah worker dan jumlah partisi diubah.")

    k1, k2, k3 = st.columns(3)
    k1.markdown(kartu("👷 Worker", "Unit pemroses yang bekerja <b>paralel</b> (thread/core). "
                      "Makin banyak worker, makin banyak potongan data yang dikerjakan bersamaan, "
                      "selama CPU masih tersedia."), unsafe_allow_html=True)
    k2.markdown(kartu("🧩 Partisi", "Potongan data yang dikerjakan sebagai satu tugas (<i>task</i>). "
                      "Partisi terlalu sedikit membuat worker menganggur, terlalu banyak membuat "
                      "<b>overhead</b> penjadwalan."), unsafe_allow_html=True)
    k3.markdown(kartu("⏱️ Waktu komputasi", "Lama proses dari baca data, filter, bagi partisi, hitung, "
                      "sampai hasil digabung. Dicatat dengan <code>time.perf_counter()</code>."),
                unsafe_allow_html=True)
    st.write("")
    catatan("<b>Rumus kasar:</b> paralelisme efektif = <b>min(jumlah worker, jumlah partisi)</b>. "
            "Contoh: 8 worker tetapi hanya 2 partisi berarti hanya 2 worker yang bekerja.")

    cpu = os.cpu_count() or 4
    ukuran_mb = PARQUET_FILE.stat().st_size / 1e6 if PARQUET_FILE.exists() else 0
    i1, i2, i3, i4 = st.columns(4)
    i1.metric("CPU core tersedia", f"{cpu}")
    i2.metric("Ukuran data (Parquet)", f"{ukuran_mb:,.0f} MB")
    i3.metric("Baris sesuai filter", f"{n_baris:,}")
    i4.metric("PySpark", pyspark.__version__ if PYSPARK_OK else "belum terpasang")
    st.write("")

    # ---------------- Pengaturan benchmark ----------------
    section("1. Atur eksperimen", "Benchmark memakai filter tanggal dan borough di sidebar.")
    engines = (["PySpark (local cluster)"] if PYSPARK_OK else []) + ["DuckDB (thread pool)"]
    opsi_worker = sorted({w for w in [1, 2, 4, 8, 16, cpu] if w <= max(cpu * 2, 2)})
    default_worker = sorted({w for w in [1, 2, 4, min(8, cpu)] if w in opsi_worker})
    opsi_partisi = [1, 2, 4, 8, 16, 32, 64]

    with st.form("form_bench"):
        a, b = st.columns(2)
        engine = a.selectbox("Engine", engines)
        beban_pilih = b.multiselect("Beban kerja", list(WORKLOADS.keys()),
                                    default=[list(WORKLOADS.keys())[0]])
        c, d = st.columns(2)
        workers_pilih = c.multiselect("Jumlah worker", opsi_worker, default=default_worker)
        partisi_pilih = d.multiselect("Jumlah partisi", opsi_partisi, default=[1, 4, 16])
        e, f = st.columns(2)
        ulangan = e.slider("Ulangi tiap konfigurasi (rata-rata)", 1, 3, 1)
        warmup = f.checkbox("Pemanasan (warm-up) sebelum mengukur", value=True,
                            help="Satu kali jalan yang tidak dihitung, supaya efek start-up dan cache tidak mengotori hasil.")
        kirim = st.form_submit_button("▶ Jalankan benchmark")

    if not PYSPARK_OK:
        st.caption("PySpark belum terpasang, jadi hanya DuckDB yang tersedia. "
                   "Untuk Spark: python -m pip install pyspark (butuh Java JDK 17 atau lebih baru).")

    if kirim:
        if not (workers_pilih and partisi_pilih and beban_pilih):
            st.warning("Pilih minimal satu nilai untuk worker, partisi, dan beban kerja.")
        else:
            fungsi = bench_spark if engine.startswith("PySpark") else bench_duckdb
            batas = (pd.Timestamp(mulai), pd.Timestamp(akhir_eks))
            total = len(workers_pilih) * len(partisi_pilih) * len(beban_pilih) * ulangan
            bar = st.progress(0.0, text="Menyiapkan benchmark...")
            baru, selesai = [], 0
            try:
                for w in sorted(workers_pilih):
                    if warmup:
                        bar.progress(min(selesai / total, 1.0), text=f"Pemanasan ({w} worker)...")
                        fungsi(WORKLOADS[beban_pilih[0]], where, w, min(partisi_pilih), batas)
                    for p in sorted(partisi_pilih):
                        for nama in beban_pilih:
                            waktu = []
                            for _ in range(ulangan):
                                bar.progress(min(selesai / total, 1.0),
                                             text=f"{nama} | {w} worker | {p} partisi")
                                t0 = time.perf_counter()
                                fungsi(WORKLOADS[nama], where, w, p, batas)
                                waktu.append(time.perf_counter() - t0)
                                selesai += 1
                            baru.append({"engine": engine, "beban": nama, "workers": w, "partisi": p,
                                         "detik": float(np.mean(waktu)), "tercepat": float(np.min(waktu)),
                                         "baris_data": n_baris,
                                         "dicatat": datetime.now().strftime("%H:%M:%S")})
                bar.empty()
                st.success(f"Selesai: {len(baru)} konfigurasi diukur.")
            except Exception as err:
                bar.empty()
                st.error(f"Benchmark berhenti karena error: {err}")
            st.session_state.setdefault("bench_hasil", []).extend(baru)

    # ---------------- Hasil ----------------
    section("2. Hasil pengukuran")
    df = pd.DataFrame(st.session_state.get("bench_hasil", []))
    if df.empty:
        st.info("Belum ada hasil. Atur eksperimen di atas lalu tekan **Jalankan benchmark**.")
    else:
        df = df.drop_duplicates(["engine", "beban", "workers", "partisi"], keep="last")
        f1, f2, f3 = st.columns([2, 3, 1])
        eng_lihat = f1.selectbox("Engine ditampilkan", sorted(df["engine"].unique()))
        beban_lihat = f2.selectbox("Beban kerja ditampilkan", sorted(df["beban"].unique()))
        if f3.button("🗑 Hapus hasil"):
            st.session_state["bench_hasil"] = []
            st.rerun()

        d = (df[(df["engine"] == eng_lihat) & (df["beban"] == beban_lihat)]
             .sort_values(["workers", "partisi"]).reset_index(drop=True))
        dasar = d.iloc[0]
        d["speedup"] = dasar["detik"] / d["detik"]
        d["efisiensi_persen"] = d["speedup"] / (d["workers"] / dasar["workers"]) * 100
        terbaik = d.loc[d["detik"].idxmin()]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Konfigurasi tercepat", f"{int(terbaik['workers'])} worker, {int(terbaik['partisi'])} partisi")
        m2.metric("Waktu tercepat", f"{terbaik['detik']:.2f} detik")
        m3.metric(f"Waktu dasar ({int(dasar['workers'])}w, {int(dasar['partisi'])}p)", f"{dasar['detik']:.2f} detik")
        m4.metric("Percepatan maksimum", f"{terbaik['speedup']:.2f}×")
        st.write("")

        d["partisi_label"] = d["partisi"].astype(str) + " partisi"
        kiri, kanan = st.columns(2)
        with kiri:
            fig = px.line(d, x="workers", y="detik", color="partisi_label", markers=True,
                          title="Waktu komputasi vs jumlah worker",
                          labels={"detik": "Detik", "workers": "Jumlah worker", "partisi_label": ""})
            fig.update_xaxes(type="category")
            tampil(fig)
        with kanan:
            ideal = d.groupby("workers", as_index=False).size()[["workers"]]
            ideal["ideal"] = ideal["workers"] / dasar["workers"]
            fig = px.line(d, x="workers", y="speedup", color="partisi_label", markers=True,
                          title="Percepatan (speedup) vs jumlah worker",
                          labels={"speedup": "Speedup (×)", "workers": "Jumlah worker", "partisi_label": ""})
            fig.add_scatter(x=ideal["workers"], y=ideal["ideal"], name="Ideal (linear)",
                            mode="lines", line=dict(dash="dash", color="#94A3B8"))
            fig.update_xaxes(type="category")
            tampil(fig)

        pv = d.pivot(index="partisi", columns="workers", values="detik")
        fig = px.imshow(pv, text_auto=".2f", aspect="auto", color_continuous_scale=SKALA_INDIGO[::-1],
                        labels=dict(x="Jumlah worker", y="Jumlah partisi", color="Detik"),
                        title="Peta waktu komputasi (detik): partisi × worker, makin gelap makin cepat")
        fig.update_xaxes(type="category")
        fig.update_yaxes(type="category")
        tampil(fig)

        catatan(f"<b>Kesimpulan otomatis:</b> konfigurasi tercepat untuk <i>{beban_lihat}</i> adalah "
                f"<b>{int(terbaik['workers'])} worker dengan {int(terbaik['partisi'])} partisi</b> "
                f"({terbaik['detik']:.2f} detik), sekitar <b>{terbaik['speedup']:.2f}×</b> lebih cepat dari "
                f"konfigurasi dasar. Jika penambahan worker tidak mempercepat proses lagi, penyebabnya bisa "
                f"jumlah partisi yang terlalu sedikit, overhead penjadwalan, atau CPU/disk yang sudah jenuh.")

        tabel_hasil = d[["engine", "beban", "workers", "partisi", "detik", "tercepat",
                         "speedup", "efisiensi_persen", "baris_data", "dicatat"]].round(3)
        with st.expander("Lihat tabel hasil lengkap"):
            tabel(tabel_hasil)
        st.download_button("⬇ Unduh hasil (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_benchmark_bigdata.csv", mime="text/csv")

    # ---------------- Log waktu komputasi dashboard ----------------
    section("3. Log waktu komputasi dashboard",
            "Setiap query SQL dan proses machine learning yang benar-benar dihitung dicatat di sini "
            "(hasil yang diambil dari cache tidak dicatat ulang).")
    if not LOG:
        st.caption("Belum ada catatan.")
    else:
        log_df = pd.DataFrame(LOG)
        l1, l2, l3 = st.columns(3)
        l1.metric("Jumlah proses tercatat", f"{len(log_df):,}")
        l2.metric("Total waktu komputasi", f"{log_df['detik'].sum():.1f} detik")
        l3.metric("Proses terlama", f"{log_df['detik'].max():.2f} detik")
        st.write("")
        terlama = log_df.sort_values("detik", ascending=False).head(10).sort_values("detik")
        fig = px.bar(terlama, x="detik", y="proses", color="kategori", orientation="h",
                     title="10 proses dengan waktu komputasi terlama", labels={"detik": "Detik", "proses": ""})
        fig.update_yaxes(tickfont=dict(size=10))
        tampil(fig, 420)
        with st.expander("Lihat seluruh log"):
            tabel(log_df.iloc[::-1])


# ======================================================================
# SUSUN TAB
# ======================================================================
tabs = st.tabs(["⏰ Waktu", "📍 Lokasi", "💵 Penghasilan Harian", "🗺️ Peta",
                "🤖 Clustering Zona", "💰 Pendapatan & Tip", "🚦 Efisiensi",
                "📈 Tren Bulanan", "⚡ Big Data"])

with tabs[0]:
    tab_waktu(WHERE)
with tabs[1]:
    tab_lokasi(WHERE, top_n)
with tabs[2]:
    tab_harian(WHERE)
with tabs[3]:
    tab_peta(WHERE)
with tabs[4]:
    tab_cluster(WHERE)
with tabs[5]:
    tab_uang(WHERE)
with tabs[6]:
    tab_ops(WHERE)
with tabs[7]:
    tab_tren(WHERE)
with tabs[8]:
    tab_bigdata(WHERE, int(kpi["orders"]), mulai, akhir_eks)