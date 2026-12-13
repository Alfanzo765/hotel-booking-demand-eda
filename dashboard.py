from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Hotel Booking Demand — Analytics Dashboard",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean editorial styling
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 18px 20px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.8rem;
            color: #475569;
            margin-top: 4px;
        }
        .insight-box {
            background: #F8FAFC;
            border-left: 4px solid #1E3A5F;
            border-radius: 0 10px 10px 0;
            padding: 16px 20px;
            margin-top: 12px;
            color: #1E293B;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
MONTH_MAP = {m: i + 1 for i, m in enumerate(MONTH_ORDER)}
DATA_URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv"

PALETTE = {
    "primary": "#1E3A5F",
    "secondary": "#2E86AB",
    "accent": "#E05A47",
    "warning": "#F2A541",
    "success": "#2A9D8F",
    "muted": "#94A3B8",
}


def clean_dataframe(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["children"] = df["children"].fillna(0).astype(int)
    df["country"] = df["country"].fillna("Unknown")
    df["agent"] = df["agent"].fillna(0).astype(int)
    df["company"] = df["company"].fillna(0).astype(int)
    df = df.drop_duplicates().copy()
    df = df[(df["adults"] + df["children"] + df["babies"]) > 0].copy()
    df = df[(df["adr"] >= 0) & (df["adr"] <= 1000)].copy()
    df["meal"] = df["meal"].replace("Undefined", "SC")
    df["arrival_month_num"] = df["arrival_date_month"].map(MONTH_MAP)
    df["arrival_date_month"] = pd.Categorical(df["arrival_date_month"], categories=MONTH_ORDER, ordered=True)
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["estimated_revenue"] = df["adr"] * df["total_nights"]
    df["lead_time_group"] = pd.cut(
        df["lead_time"],
        bins=[-1, 7, 30, 90, 180, 1000],
        labels=["0-7 hari", "8-30 hari", "31-90 hari", "91-180 hari", ">180 hari"],
    )
    return df


@st.cache_data(show_spinner="Memuat dan menyiapkan dataset Hotel Booking Demand...")
def load_data() -> pd.DataFrame:
    clean_path = Path("data/hotel_bookings_clean.csv")
    raw_path = Path("data/hotel_bookings.csv")
    if clean_path.exists():
        df = pd.read_csv(clean_path)
        df["arrival_date_month"] = pd.Categorical(df["arrival_date_month"], categories=MONTH_ORDER, ordered=True)
        df["lead_time_group"] = pd.Categorical(
            df["lead_time_group"],
            categories=["0-7 hari", "8-30 hari", "31-90 hari", "91-180 hari", ">180 hari"],
            ordered=True,
        )
        return df
    if raw_path.exists():
        return clean_dataframe(pd.read_csv(raw_path))
    return clean_dataframe(pd.read_csv(DATA_URL))


@st.cache_resource(show_spinner="Melatih model Random Forest pra-kedatangan...")
def train_cancellation_model(df: pd.DataFrame):
    num_features = [
        "lead_time", "arrival_month_num", "stays_in_weekend_nights", "stays_in_week_nights",
        "adults", "children", "babies", "is_repeated_guest", "previous_cancellations",
        "previous_bookings_not_canceled", "booking_changes", "days_in_waiting_list",
        "adr", "required_car_parking_spaces", "total_of_special_requests",
    ]
    cat_features = [
        "hotel", "meal", "market_segment", "distribution_channel", "deposit_type", "customer_type",
    ]
    X = df[num_features + cat_features]
    y = df["is_canceled"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_features),
    ])
    pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(
            n_estimators=120, max_depth=16, min_samples_leaf=5, random_state=42, n_jobs=-1
        )),
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    prob = pipe.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, pred)
    auc = roc_auc_score(y_test, prob)

    feat_names = num_features + list(
        pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(cat_features)
    )
    imp_df = (
        pd.DataFrame({"Feature": feat_names, "Importance": pipe.named_steps["clf"].feature_importances_ * 100})
        .sort_values("Importance", ascending=False)
        .head(10)
    )
    return pipe, acc, auc, imp_df


df_all = load_data()

# --- SIDEBAR FILTERS ---
with st.sidebar:
    st.markdown("## 🎛️ Filter Analisis")
    st.caption("Filter diterapkan secara dinamis ke seluruh KPI dan visualisasi.")

    selected_hotels = st.multiselect(
        "Tipe Hotel",
        options=sorted(df_all["hotel"].unique().tolist()),
        default=sorted(df_all["hotel"].unique().tolist()),
    )
    selected_years = st.multiselect(
        "Tahun Kedatangan",
        options=sorted(df_all["arrival_date_year"].unique().tolist()),
        default=sorted(df_all["arrival_date_year"].unique().tolist()),
    )
    all_segments = df_all["market_segment"].value_counts().index.tolist()
    selected_segments = st.multiselect(
        "Segmen Pasar",
        options=all_segments,
        default=all_segments,
    )
    selected_deposits = st.multiselect(
        "Tipe Deposit",
        options=sorted(df_all["deposit_type"].unique().tolist()),
        default=sorted(df_all["deposit_type"].unique().tolist()),
    )
    max_lt = int(df_all["lead_time"].max())
    lead_range = st.slider("Rentang Lead Time (hari)", 0, max_lt, (0, max_lt))

    st.divider()
    st.markdown("**Penyusun:** Alfanzo Galih Arbi Permadi")
    st.caption("Sumber: Hotel Booking Demand (Antonio et al., 2019 / Kaggle)")

mask = (
    df_all["hotel"].isin(selected_hotels)
    & df_all["arrival_date_year"].isin(selected_years)
    & df_all["market_segment"].isin(selected_segments)
    & df_all["deposit_type"].isin(selected_deposits)
    & df_all["lead_time"].between(lead_range[0], lead_range[1])
)
df = df_all[mask].copy()

# --- HEADER ---
st.markdown("# 🏨 Hotel Booking Demand — Exploratory Analytics & Cancellation Risk")
st.markdown(
    "Dashboard interaktif untuk mengeksplorasi pola musiman reservasi, faktor pendorong pembatalan kamar, "
    "dinamika tarif harian (**ADR**), serta simulasi risiko pembatalan pra-kedatangan berbasis **Random Forest**."
)

if df.empty:
    st.warning("Tidak ada data yang cocok dengan kombinasi filter saat ini. Silakan perlonggar filter di sidebar.")
    st.stop()

# --- KPI ROW ---
total_bookings = len(df)
cancel_rate = df["is_canceled"].mean() * 100
mean_adr = df["adr"].mean()
lost_rev = df.loc[df["is_canceled"] == 1, "estimated_revenue"].sum()
realized_rev = df.loc[df["is_canceled"] == 0, "estimated_revenue"].sum()

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Total Pemesanan Unik</div>
            <div class="kpi-value">{total_bookings:,}</div>
            <div class="kpi-sub">Rata-rata menginap {df['total_nights'].mean():.2f} malam</div>
        </div>""",
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Tingkat Pembatalan</div>
            <div class="kpi-value" style="color:#E05A47;">{cancel_rate:.2f}%</div>
            <div class="kpi-sub">{int(df['is_canceled'].sum()):,} pesanan dibatalkan</div>
        </div>""",
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Rata-Rata ADR</div>
            <div class="kpi-value">€{mean_adr:,.2f}</div>
            <div class="kpi-sub">Median €{df['adr'].median():,.2f} / malam</div>
        </div>""",
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Potensi Pendapatan Hilang</div>
            <div class="kpi-value" style="color:#1E3A5F;">€{lost_rev / 1e6:,.2f}M</div>
            <div class="kpi-sub">Terealisasi: €{realized_rev / 1e6:,.2f}M</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.markdown("")

# --- TABS ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Tren Musiman & Tipe Hotel",
    "⚠️ Faktor Pendorong Pembatalan",
    "🌍 Tarif ADR & Pasar Geografis",
    "🤖 Simulator Risiko (ML) & Insight",
])

with tab1:
    col_left, col_right = st.columns([1.35, 1])

    monthly = (
        df.groupby("arrival_date_month", observed=False)
        .agg(bookings=("is_canceled", "count"), cancel_rate=("is_canceled", lambda x: x.mean() * 100))
        .reset_index()
    )

    fig_month = make_subplots(specs=[[{"secondary_y": True}]])
    fig_month.add_trace(
        go.Bar(
            x=monthly["arrival_date_month"].astype(str),
            y=monthly["bookings"],
            name="Jumlah Pemesanan",
            marker_color=PALETTE["secondary"],
            opacity=0.85,
        ),
        secondary_y=False,
    )
    fig_month.add_trace(
        go.Scatter(
            x=monthly["arrival_date_month"].astype(str),
            y=monthly["cancel_rate"],
            name="Cancellation Rate (%)",
            mode="lines+markers",
            line=dict(color=PALETTE["accent"], width=3),
            marker=dict(size=7),
        ),
        secondary_y=True,
    )
    fig_month.update_layout(
        title=dict(text="Tren Bulanan Volume Pemesanan & Tingkat Pembatalan", y=0.96),
        height=430,
        margin=dict(l=20, r=20, t=80, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        template="plotly_white",
    )
    fig_month.update_yaxes(title_text="Jumlah Pemesanan", secondary_y=False)
    fig_month.update_yaxes(title_text="Cancellation Rate (%)", secondary_y=True)
    col_left.plotly_chart(fig_month, use_container_width=True)

    hotel_df = (
        df.groupby("hotel")
        .agg(
            bookings=("is_canceled", "count"),
            cancel_rate=("is_canceled", lambda x: x.mean() * 100),
            mean_adr=("adr", "mean"),
        )
        .reset_index()
    )
    fig_hotel = px.bar(
        hotel_df,
        x="hotel",
        y="bookings",
        color="hotel",
        text=hotel_df.apply(lambda r: f"{r['bookings']:,}<br>({r['cancel_rate']:.1f}% batal)", axis=1),
        color_discrete_map={"City Hotel": PALETTE["primary"], "Resort Hotel": PALETTE["success"]},
        title="Perbandingan Volume & Pembatalan per Tipe Hotel",
        template="plotly_white",
    )
    fig_hotel.update_traces(textposition="outside")
    fig_hotel.update_layout(height=420, showlegend=False, yaxis_title="Jumlah Pemesanan", xaxis_title="")
    col_right.plotly_chart(fig_hotel, use_container_width=True)

    st.markdown(
        """<div class="insight-box">
        <strong>Insight Utama:</strong> Permintaan dan pembatalan memuncak bersamaan pada musim panas (<strong>Juli–Agustus</strong>).
        <strong>City Hotel</strong> menyumbang mayoritas volume (61,1%) dengan tingkat pembatalan lebih tinggi (30,1%) dibandingkan
        <strong>Resort Hotel</strong> (23,5%), namun Resort Hotel mencatat durasi menginap rata-rata lebih lama (4,39 vs 3,14 malam).
        </div>""",
        unsafe_allow_html=True,
    )

with tab2:
    r1c1, r1c2 = st.columns(2)

    lt_df = (
        df.groupby("lead_time_group", observed=False)
        .agg(bookings=("is_canceled", "count"), cancel_rate=("is_canceled", lambda x: x.mean() * 100))
        .reset_index()
    )
    fig_lt = px.bar(
        lt_df,
        x="lead_time_group",
        y="cancel_rate",
        text=lt_df["cancel_rate"].map(lambda v: f"{v:.1f}%"),
        color="cancel_rate",
        color_continuous_scale="YlOrRd",
        title="Tingkat Pembatalan Berdasarkan Kelompok Lead Time",
        template="plotly_white",
    )
    fig_lt.update_traces(textposition="outside")
    fig_lt.update_layout(height=380, coloraxis_showscale=False, xaxis_title="Lead Time", yaxis_title="Cancellation Rate (%)")
    r1c1.plotly_chart(fig_lt, use_container_width=True)

    seg_df = (
        df.groupby("market_segment")
        .agg(bookings=("is_canceled", "count"), cancel_rate=("is_canceled", lambda x: x.mean() * 100))
        .reset_index()
    )
    seg_df = seg_df[seg_df["bookings"] >= 50].sort_values("cancel_rate", ascending=True)
    fig_seg = px.bar(
        seg_df,
        y="market_segment",
        x="cancel_rate",
        orientation="h",
        text=seg_df.apply(lambda r: f"{r['cancel_rate']:.1f}% (n={r['bookings']:,})", axis=1),
        color="cancel_rate",
        color_continuous_scale="Tealrose",
        title="Tingkat Pembatalan Menurut Segmen Pasar",
        template="plotly_white",
    )
    fig_seg.update_traces(textposition="outside")
    fig_seg.update_layout(height=380, coloraxis_showscale=False, xaxis_title="Cancellation Rate (%)", yaxis_title="")
    r1c2.plotly_chart(fig_seg, use_container_width=True)

    r2c1, r2c2 = st.columns(2)
    req_df = (
        df.groupby("total_of_special_requests")
        .agg(bookings=("is_canceled", "count"), cancel_rate=("is_canceled", lambda x: x.mean() * 100))
        .reset_index()
    )
    fig_req = px.area(
        req_df,
        x="total_of_special_requests",
        y="cancel_rate",
        markers=True,
        title="Penurunan Pembatalan Seiring Jumlah Permintaan Khusus",
        template="plotly_white",
        color_discrete_sequence=[PALETTE["success"]],
    )
    fig_req.update_layout(height=360, xaxis_title="Jumlah Special Requests", yaxis_title="Cancellation Rate (%)")
    r2c1.plotly_chart(fig_req, use_container_width=True)

    dep_df = (
        df.groupby("deposit_type")
        .agg(bookings=("is_canceled", "count"), cancel_rate=("is_canceled", lambda x: x.mean() * 100))
        .reset_index()
    )
    fig_dep = px.bar(
        dep_df,
        x="deposit_type",
        y="cancel_rate",
        text=dep_df.apply(lambda r: f"{r['cancel_rate']:.1f}%<br>(n={r['bookings']:,})", axis=1),
        color="deposit_type",
        color_discrete_map={
            "No Deposit": PALETTE["secondary"],
            "Refundable": PALETTE["success"],
            "Non Refund": PALETTE["accent"],
        },
        title="Tingkat Pembatalan Menurut Tipe Deposit",
        template="plotly_white",
    )
    fig_dep.update_traces(textposition="outside")
    fig_dep.update_layout(height=360, showlegend=False, xaxis_title="Tipe Deposit", yaxis_title="Cancellation Rate (%)")
    r2c2.plotly_chart(fig_dep, use_container_width=True)

with tab3:
    t3c1, t3c2 = st.columns(2)

    adr_month = (
        df.groupby(["arrival_date_month", "hotel"], observed=False)["adr"]
        .mean()
        .reset_index()
    )
    fig_adr = px.line(
        adr_month,
        x="arrival_date_month",
        y="adr",
        color="hotel",
        markers=True,
        color_discrete_map={"City Hotel": PALETTE["primary"], "Resort Hotel": PALETTE["success"]},
        title="Musiman Tarif Harian Rata-Rata (ADR): City vs Resort",
        template="plotly_white",
    )
    fig_adr.update_layout(height=420, xaxis_title="Bulan Kedatangan", yaxis_title="Rata-rata ADR (EUR)")
    t3c1.plotly_chart(fig_adr, use_container_width=True)

    top_c = (
        df.groupby("country")
        .agg(bookings=("is_canceled", "count"), cancel_rate=("is_canceled", lambda x: x.mean() * 100))
        .sort_values("bookings", ascending=False)
        .head(10)
        .reset_index()
        .iloc[::-1]
    )
    fig_country = px.bar(
        top_c,
        y="country",
        x="bookings",
        orientation="h",
        color="cancel_rate",
        color_continuous_scale="RdYlGn_r",
        text=top_c.apply(lambda r: f"{r['bookings']:,} ({r['cancel_rate']:.1f}%)", axis=1),
        title="Top 10 Negara Asal Tamu (Warna = Cancellation Rate)",
        template="plotly_white",
    )
    fig_country.update_traces(textposition="outside")
    fig_country.update_layout(height=420, xaxis_title="Jumlah Pemesanan", yaxis_title="Kode Negara")
    t3c2.plotly_chart(fig_country, use_container_width=True)

    st.markdown(
        """<div class="insight-box">
        <strong>Insight Tarif & Pasar:</strong> Tarif <strong>Resort Hotel</strong> menunjukkan fluktuasi musiman hingga <strong>3,8x</strong>
        (terendah ~€49 di November, melonjak hingga ~€188 di Agustus), sedangkan <strong>City Hotel</strong> lebih stabil sepanjang tahun (€85–€128).
        Tamu asal <strong>Portugal (PRT)</strong> mendominasi volume (31,4%) tetapi memiliki tingkat pembatalan tinggi (35,8%), berbeda tajam
        dengan wisatawan <strong>Inggris, Prancis, Jerman, dan Belanda</strong> (<20%).
        </div>""",
        unsafe_allow_html=True,
    )

with tab4:
    pipe, acc, auc, imp_df = train_cancellation_model(df_all)

    mcol1, mcol2 = st.columns([1.05, 1.15])
    with mcol1:
        st.markdown("### 🔮 Simulator Prediksi Risiko Pembatalan")
        st.caption(f"Model: Random Forest Pra-Kedatangan (Test Accuracy: {acc*100:.2f}% | ROC-AUC: {auc:.4f})")

        s1, s2 = st.columns(2)
        in_hotel = s1.selectbox("Tipe Hotel", ["City Hotel", "Resort Hotel"])
        in_segment = s2.selectbox("Segmen Pasar", ["Online TA", "Offline TA/TO", "Direct", "Groups", "Corporate"])
        in_lead = s1.slider("Lead Time (hari)", 0, 400, 95)
        in_adr = s2.slider("Tarif Harian / ADR (EUR)", 20, 350, 120)
        in_req = s1.slider("Jumlah Special Requests", 0, 5, 0)
        in_prev_cancel = s2.slider("Riwayat Pembatalan Sebelumnya", 0, 5, 0)
        in_deposit = s1.selectbox("Tipe Deposit", ["No Deposit", "Non Refund", "Refundable"])
        in_parking = s2.selectbox("Butuh Parkir Mobil?", [0, 1])
        in_month = st.selectbox("Bulan Kedatangan", MONTH_ORDER, index=7)

        sample = pd.DataFrame([{
            "lead_time": in_lead,
            "arrival_month_num": MONTH_MAP[in_month],
            "stays_in_weekend_nights": 1,
            "stays_in_week_nights": 2,
            "adults": 2,
            "children": 0,
            "babies": 0,
            "is_repeated_guest": 0,
            "previous_cancellations": in_prev_cancel,
            "previous_bookings_not_canceled": 0,
            "booking_changes": 0,
            "days_in_waiting_list": 0,
            "adr": float(in_adr),
            "required_car_parking_spaces": in_parking,
            "total_of_special_requests": in_req,
            "hotel": in_hotel,
            "meal": "BB",
            "market_segment": in_segment,
            "distribution_channel": "TA/TO" if "TA" in in_segment else "Direct",
            "deposit_type": in_deposit,
            "customer_type": "Transient",
        }])
        prob_cancel = float(pipe.predict_proba(sample)[0, 1]) * 100

        if prob_cancel < 25:
            tier, badge_color, action = "RENDAH", PALETTE["success"], "Pesanan stabil; cukup kirim pengingat standar H-2."
        elif prob_cancel < 50:
            tier, badge_color, action = "SEDANG", PALETTE["warning"], "Kirim email konfirmasi H-7 dan tawarkan upsell fasilitas."
        elif prob_cancel < 75:
            tier, badge_color, action = "TINGGI", "#E76F51", "Wajib konfirmasi ulang H-14 & pertimbangkan jaminan kartu/deposit parsial."
        else:
            tier, badge_color, action = "SANGAT TINGGI", PALETTE["accent"], "Prioritas proteksi: terapkan verifikasi pembayaran & siapkan controlled overbooking."

        st.markdown(
            f"""<div class="kpi-card" style="border-left: 6px solid {badge_color}; margin-top: 10px;">
                <div class="kpi-label">Estimasi Probabilitas Pembatalan</div>
                <div class="kpi-value" style="color:{badge_color};">{prob_cancel:.1f}% — RISIKO {tier}</div>
                <div class="kpi-sub"><strong>Rekomendasi:</strong> {action}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    with mcol2:
        st.markdown("### 📊 Top 10 Prediktor Pembatalan (Feature Importance)")
        fig_imp = px.bar(
            imp_df.iloc[::-1],
            x="Importance",
            y="Feature",
            orientation="h",
            text=imp_df.iloc[::-1]["Importance"].map(lambda v: f"{v:.1f}%"),
            color="Importance",
            color_continuous_scale="Blues",
            template="plotly_white",
        )
        fig_imp.update_traces(textposition="outside")
        fig_imp.update_xaxes(range=[0, float(imp_df["Importance"].max()) * 1.25])
        fig_imp.update_layout(height=420, coloraxis_showscale=False, xaxis_title="Kontribusi Fitur (%)", yaxis_title="")
        st.plotly_chart(fig_imp, use_container_width=True)

    st.divider()
    st.markdown("### 💡 Ringkasan Rekomendasi Bisnis")
    st.markdown(
        """
        1. **Segmentasi Konfirmasi Pra-Kedatangan:** Fokuskan konfirmasi ulang otomatis pada pesanan `Online TA` dengan `lead_time > 90 hari` dan `0 special requests`, karena segmen ini menyumbang risiko pembatalan tertinggi.
        2. **Insentif Kanal Direct:** Dorong konversi tamu dari `Online TA` (35,4% batal) ke saluran `Direct` (14,8% batal) melalui manfaat bernilai tambah seperti parkir gratis atau *flexible check-in*.
        3. **Optimasi Dynamic Pricing Musiman:** Maksimalkan *yield* **Resort Hotel** saat puncak musim panas Juli–Agustus (ADR ~€156–€188) dan luncurkan paket *off-season* korporat/keluarga di November–Februari (ADR <€55).
        4. **Operationalisasi Risk Tier:** Gunakan skor probabilitas model sebagai dasar *controlled overbooking* terukur pada kelompok risiko **Tinggi** dan **Sangat Tinggi** untuk memulihkan potensi pendapatan hilang sebesar **€11,48 juta**.
        """
    )
