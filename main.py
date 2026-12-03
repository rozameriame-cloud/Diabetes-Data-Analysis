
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

# Check required columns
if "Outcome" not in df.columns:
    st.error("The dataset must contain an 'Outcome' column.")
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
        "Statistical Analysis",
        "Data Visualization"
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
    col3.metric("Diabetes Cases", int(df["Outcome"].sum()))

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

# ==================================
# DATA VISUALIZATION
# ==================================

elif page == "Data Visualization":

    st.title("Data Visualization")

    st.markdown(
        "Explore the distribution and relationships "
        "between diabetes-related variables."
    )

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    variables = [
        col for col in numeric_columns
        if col != "Outcome"
    ]

    st.subheader("1. Variable Distribution")

    selected_variable = st.selectbox(
        "Select a variable",
        variables
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.histplot(
        data=df,
        x=selected_variable,
        kde=True,
        ax=ax
    )

    ax.set_title(f"Distribution of {selected_variable}")
    ax.set_xlabel(selected_variable)
    ax.set_ylabel("Frequency")

    st.pyplot(fig)

    st.divider()

    st.subheader("2. Glucose and BMI Relationship")

    if "Glucose" in df.columns and "BMI" in df.columns:

        fig, ax = plt.subplots(figsize=(9, 5))

        sns.scatterplot(
            data=df,
            x="Glucose",
            y="BMI",
            hue="Outcome",
            palette="Set1",
            ax=ax
        )

        ax.set_title("Relationship between Glucose and BMI")

        st.pyplot(fig)

    else:
        st.warning("Glucose or BMI column not found.")

    st.divider()

    st.subheader("3. Comparison Between Diabetes Groups")

    selected_box_variable = st.selectbox(
        "Choose a variable for comparison",
        variables,
        key="box_variable"
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.boxplot(
        data=df,
        x="Outcome",
        y=selected_box_variable,
        ax=ax
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Non-diabetic", "Diabetic"])
    ax.set_title(f"{selected_box_variable} by Diabetes Status")

    st.pyplot(fig)

# ==================================
# FOOTER
# ==================================

st.sidebar.divider()
st.sidebar.caption("Educational and research project")





