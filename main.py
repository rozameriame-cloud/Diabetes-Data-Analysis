
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Diabetes Analytics",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Diabetes Data Analysis & Prediction")

st.markdown("""
### Welcome to Diabetes Analytics

An educational platform for:
- Diabetes data visualization
- Statistical analysis
- Machine learning
- Experimental prediction
""")

st.divider()

col1, col2, col3 = st.columns(3)

col1.metric("Project", "Diabetes Analytics")
col2.metric("Framework", "Streamlit")
col3.metric("Language", "Python")

st.success("Your application is ready for development!")
