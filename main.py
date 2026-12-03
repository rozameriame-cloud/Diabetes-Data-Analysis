
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==================================
# PAGE CONFIGURATION
# ==================================

st.set_page_config(
    page_title="Diabetes Analytics",
    page_icon="🩺",
    layout="wide"
)

# ==================================
# LOAD DATASET
# ==================================

@st.cache_data
def load_data():
    file_path = Path(__file__).parent / "diabetes.csv"
    return pd.read_csv(file_path)

try:
    df = load_data()
except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()

# ==================================
# SIDEBAR
# ==================================

st.sidebar.title("🩺 Diabetes Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home Dashboard",
        "Dataset Explorer",
        "Data Quality",
        "Statistical Analysis"
    ]
)

# ==================================
# HOME DASHBOARD
# ==================================

if page == "Home Dashboard":

    st.title("🩺 Diabetes Data Analysis")

    st.markdown(
        "An interactive platform for diabetes data analysis "
        "and machine learning education."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Observations", len(df))
    col2.metric("Total Variables", len(df.columns))
    col3.metric(
        "Diabetes Cases",
        int(df["Outcome"].sum())
    )

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

# ==================================
# DATASET EXPLORER
# ==================================

elif page == "Dataset Explorer":

    st.title("Dataset Explorer")

    st.write("Explore the diabetes dataset.")

    st.dataframe(df, use_container_width=True)

    st.subheader("Dataset Dimensions")
    st.write(f"Rows: {df.shape[0]}")
    st.write(f"Columns: {df.shape[1]}")

    st.subheader("Column Names")
    st.write(list(df.columns))

# ==================================
# DATA QUALITY
# ==================================

elif page == "Data Quality":

    st.title("Data Quality Assessment")

    missing = df.isnull().sum()

    quality_df = pd.DataFrame({
        "Missing Values": missing,
        "Data Type": df.dtypes.astype(str)
    })

    st.dataframe(quality_df)

    st.subheader("Duplicate Rows")
    st.write(int(df.duplicated().sum()))

    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)

# ==================================
# STATISTICAL ANALYSIS
# ==================================

elif page == "Statistical Analysis":

    st.title("Statistical Analysis")

    st.subheader("Descriptive Statistics")

    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Diabetes Distribution")

    counts = df["Outcome"].value_counts().sort_index()

    fig, ax = plt.subplots()

    ax.bar(
        ["Non-diabetic", "Diabetic"],
        [counts.get(0, 0), counts.get(1, 0)]
    )

    ax.set_ylabel("Number of observations")
    ax.set_title("Diabetes Class Distribution")

    st.pyplot(fig)

    st.subheader("Correlation Matrix")

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)

st.sidebar.divider()
st.sidebar.caption("Educational and research project")



