
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Prediksi Harga Properti",
    page_icon="🏡",
    layout="wide"
)

st.title("🏡 Dashboard Prediksi Harga Properti")
st.write("Machine Learning Project - Real Estate Valuation Dataset")

# Membaca dataset
@st.cache_data
def load_data():
    return pd.read_excel("Real estate valuation data set.xlsx")

df = load_data()

target = "Y house price of unit area"
features = [
    "X1 transaction date",
    "X2 house age",
    "X3 distance to the nearest MRT station",
    "X4 number of convenience stores",
    "X5 latitude",
    "X6 longitude"
]

# Training model dan evaluasi
@st.cache_resource
def train_model(data):
    X = data[features]
    y = data[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    pred_lr = lr.predict(X_test_scaled)

    rf = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)

    final_rf = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )
    final_rf.fit(X, y)

    return final_rf, y_test, pred_lr, pred_rf

model, y_test, pred_lr, pred_rf = train_model(df)

# Navigasi
menu = st.sidebar.radio(
    "Menu Dashboard",
    ["Beranda", "Visualisasi Data", "Prediksi Harga", "Evaluasi Model"]
)

if menu == "Beranda":
    st.header("Ringkasan Dataset")

    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah Data", len(df))
    c2.metric("Jumlah Fitur", 6)
    c3.metric("Missing Values", int(df.isna().sum().sum()))

    st.subheader("Data Properti")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Distribusi Harga Properti")
    fig = px.histogram(df, x=target, nbins=25)
    st.plotly_chart(fig, use_container_width=True)

elif menu == "Visualisasi Data":
    st.header("Visualisasi Data")

    fig1 = px.scatter(
        df,
        x="X2 house age",
        y=target,
        title="Usia Rumah terhadap Harga Properti",
        labels={
            "X2 house age": "Usia Rumah",
            target: "Harga per Unit Area"
        }
    )
    st.plotly_chart(fig1, use_container_width=True)

    fig2 = px.scatter(
        df,
        x="X3 distance to the nearest MRT station",
        y=target,
        title="Jarak MRT terhadap Harga Properti",
        labels={
            "X3 distance to the nearest MRT station": "Jarak MRT",
            target: "Harga per Unit Area"
        }
    )
    st.plotly_chart(fig2, use_container_width=True)

elif menu == "Prediksi Harga":
    st.header("Prediksi Harga Properti")
    st.write("Masukkan karakteristik properti berikut:")

    with st.form("form_prediksi"):
        transaction = st.number_input(
            "Tanggal Transaksi",
            float(df[features[0]].min()),
            float(df[features[0]].max()),
            float(df[features[0]].median())
        )

        age = st.number_input(
            "Usia Rumah (tahun)",
            float(df[features[1]].min()),
            float(df[features[1]].max()),
            float(df[features[1]].median())
        )

        distance = st.number_input(
            "Jarak ke MRT",
            float(df[features[2]].min()),
            float(df[features[2]].max()),
            float(df[features[2]].median())
        )

        stores = st.number_input(
            "Jumlah Convenience Store",
            int(df[features[3]].min()),
            int(df[features[3]].max()),
            int(df[features[3]].median())
        )

        latitude = st.number_input(
            "Latitude",
            float(df[features[4]].min()),
            float(df[features[4]].max()),
            float(df[features[4]].median()),
            format="%.5f"
        )

        longitude = st.number_input(
            "Longitude",
            float(df[features[5]].min()),
            float(df[features[5]].max()),
            float(df[features[5]].median()),
            format="%.5f"
        )

        submit = st.form_submit_button("Prediksi Harga")

    if submit:
        input_data = pd.DataFrame([[
            transaction, age, distance,
            stores, latitude, longitude
        ]], columns=features)

        hasil = model.predict(input_data)[0]

        st.success("Prediksi berhasil!")
        st.metric(
            "Estimasi Harga per Unit Area",
            f"{hasil:.2f}"
        )
        st.caption(
            "Hasil merupakan estimasi model berdasarkan dataset, "
            "bukan penilaian harga properti resmi."
        )

elif menu == "Evaluasi Model":
    st.header("Evaluasi dan Perbandingan Model")

    metrics = pd.DataFrame({
        "Metrik": ["MAE", "MSE", "RMSE", "R2 Score"],
        "Linear Regression": [
            mean_absolute_error(y_test, pred_lr),
            mean_squared_error(y_test, pred_lr),
            np.sqrt(mean_squared_error(y_test, pred_lr)),
            r2_score(y_test, pred_lr)
        ],
        "Random Forest": [
            mean_absolute_error(y_test, pred_rf),
            mean_squared_error(y_test, pred_rf),
            np.sqrt(mean_squared_error(y_test, pred_rf)),
            r2_score(y_test, pred_rf)
        ]
    })

    st.dataframe(metrics.round(4), use_container_width=True)

    chart_data = metrics.melt(
        id_vars="Metrik",
        var_name="Model",
        value_name="Nilai"
    )

    fig = px.bar(
        chart_data,
        x="Metrik",
        y="Nilai",
        color="Model",
        barmode="group",
        title="Perbandingan Performa Model"
    )

    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.caption("Real Estate Valuation Dataset - UCI Machine Learning Repository")
