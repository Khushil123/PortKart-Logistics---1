import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(layout="wide")

st.title("🚀 PortKart Logistics Intelligence Dashboard")
st.markdown("### Data-driven decision making for port logistics")

uploaded_file = st.file_uploader("Upload Dataset", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    df = df.dropna()

    # KPI
    st.markdown("## 📊 Key Business Metrics")
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Clients", len(df))
    col2.metric("Avg Spend", int(df["monthly_spend_value"].mean()) if "monthly_spend_value" in df else 0)
    col3.metric("Avg Cost", int(df["total_cost"].mean()) if "total_cost" in df else 0)
    col4.metric("Conversion %", f"{df['will_choose_portkart'].mean()*100:.1f}%")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Overview",
        "🧩 Segmentation",
        "🤖 Models",
        "🔮 Prediction"
    ])

    with tab1:
        if "industry" in df.columns:
            st.plotly_chart(px.histogram(df, x="industry", color="will_choose_portkart"), use_container_width=True)

        if "distance_km" in df.columns and "total_cost" in df.columns:
            st.plotly_chart(px.scatter(df, x="distance_km", y="total_cost", color="will_choose_portkart"), use_container_width=True)

    le = LabelEncoder()
    for col in df.select_dtypes(include='object').columns:
        df[col] = le.fit_transform(df[col])

    X = df.drop("will_choose_portkart", axis=1)
    y = df["will_choose_portkart"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    with tab2:
        kmeans = KMeans(n_clusters=3)
        df["cluster"] = kmeans.fit_predict(X)
        st.plotly_chart(px.scatter(df, x="monthly_spend_value", y="total_cost", color="cluster"), use_container_width=True)

    with tab3:
        clf = RandomForestClassifier()
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{accuracy_score(y_test, preds):.2f}")
        col2.metric("Precision", f"{precision_score(y_test, preds, average='weighted'):.2f}")
        col3.metric("Recall", f"{recall_score(y_test, preds, average='weighted'):.2f}")
        col4.metric("F1", f"{f1_score(y_test, preds, average='weighted'):.2f}")

        if "monthly_spend_value" in df.columns:
            y_reg = df["monthly_spend_value"]
            X_reg = df.drop("monthly_spend_value", axis=1)

            Xr_train, Xr_test, yr_train, yr_test = train_test_split(X_reg, y_reg, test_size=0.2)

            reg = RandomForestRegressor()
            reg.fit(Xr_train, yr_train)
            st.write("Sample Spend Prediction:", reg.predict(Xr_test)[:5])

    with tab4:
        input_data = {}
        for col in X.columns:
            input_data[col] = st.number_input(col, value=0.0)

        if st.button("Predict"):
            pred = clf.predict(pd.DataFrame([input_data]))[0]
            st.success(f"Prediction: {pred}")
