import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ======================
# LOAD MODEL
# ======================
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

# FIX SKLEARN VERSION
if hasattr(model, "estimators_"):
    for est in model.estimators_:
        if not hasattr(est, "monotonic_cst"):
            est.monotonic_cst = None

# ======================
# CONFIG
# ======================
st.set_page_config(page_title="Depression Dashboard", layout="wide")

# ======================
# STYLE (DARK MODERN)
# ======================
st.markdown("""
<style>
body {
    background-color: #0f172a;
}

.main {
    background-color: #0f172a;
}

.block-container {
    padding-top: 2rem;
}

/* CARD */
.card {
    background: #1e293b;
    padding: 25px;
    border-radius: 16px;
    box-shadow: 0px 6px 20px rgba(0,0,0,0.4);
    margin-bottom: 20px;
}

/* TITLE */
.title {
    text-align: center;
    font-size: 56px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 10px;
    text-shadow: 0px 0px 20px rgba(99,102,241,0.7);
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #cbd5f5;
    margin-bottom: 30px;
}
/* SUBTITLE */
.subtitle {
    text-align: center;
    color: #94a3b8;
    margin-bottom: 30px;
}

/* LABEL */
label {
    color: #cbd5f5 !important;
}

/* BUTTON */
.stButton>button {
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
    color: white;
    border-radius: 12px;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
    border: none;
}

.stButton>button:hover {
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
}

/* RESULT */
.result-box {
    text-align: center;
    padding: 30px;
    border-radius: 15px;
    font-size: 26px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ======================
# HEADER
# ======================
st.markdown('<p class="title">🧠 Depression Risk </p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">AI-based mental health prediction system</p>', unsafe_allow_html=True)

st.divider()


# ======================
# INPUT LAYOUT (3 KOLOM)
# ======================
col1, col2, col3 = st.columns(3)

# ===== KOLOM 1 =====
with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("👤 Personal")

    age = st.number_input("Age", 10, 100)
    gender = st.selectbox("Gender", ["Male", "Female"])

    st.markdown('</div>', unsafe_allow_html=True)

# ===== KOLOM 2 =====
with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🧠 Lifestyle")

    sleep = st.selectbox("Sleep Duration", ["Less than 5 hours", "5-6 hours", "7-8 hours"])
    diet = st.selectbox("Dietary Habits", ["Healthy", "Moderate", "Unhealthy"])

    st.markdown('</div>', unsafe_allow_html=True)

# ===== KOLOM 3 =====
with col3:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("⚠️ Risk Factors")

    academic = st.slider("Academic Pressure", 0, 10)
    work = st.slider("Work Pressure", 0, 10)
    study_sat = st.slider("Study Satisfaction", 0, 5)
    job_sat = st.slider("Job Satisfaction", 0, 5)
    hours = st.slider("Work/Study Hours", 0, 24)
    financial = st.slider("Financial Stress", 0, 10)
    suicidal = st.selectbox("Suicidal Thoughts", ["Yes", "No"])
    family = st.selectbox("Family History", ["Yes", "No"])

    st.markdown('</div>', unsafe_allow_html=True)

# ======================
# PREPROCESS INPUT
# ======================
input_dict = {col: 0 for col in columns}

# NUMERIK
input_dict["Age"] = age
input_dict["Academic Pressure"] = academic
input_dict["Work Pressure"] = work
input_dict["Study Satisfaction"] = study_sat
input_dict["Job Satisfaction"] = job_sat
input_dict["Work/Study Hours"] = hours
input_dict["Financial Stress"] = financial

# ENCODING
if "Gender_Male" in input_dict and gender == "Male":
    input_dict["Gender_Male"] = 1

if sleep == "5-6 hours" and "Sleep Duration_5-6 hours" in input_dict:
    input_dict["Sleep Duration_5-6 hours"] = 1
elif sleep == "7-8 hours" and "Sleep Duration_7-8 hours" in input_dict:
    input_dict["Sleep Duration_7-8 hours"] = 1

if diet == "Healthy" and "Dietary Habits_Healthy" in input_dict:
    input_dict["Dietary Habits_Healthy"] = 1
elif diet == "Moderate" and "Dietary Habits_Moderate" in input_dict:
    input_dict["Dietary Habits_Moderate"] = 1

if suicidal == "Yes" and "Have you ever had suicidal thoughts ?_Yes" in input_dict:
    input_dict["Have you ever had suicidal thoughts ?_Yes"] = 1

if family == "Yes" and "Family History of Mental Illness_Yes" in input_dict:
    input_dict["Family History of Mental Illness_Yes"] = 1

# dataframe
input_df = pd.DataFrame([input_dict])
input_scaled = scaler.transform(input_df)

st.divider()

# ======================
# PREDICTION
# ======================
if st.button("🚀 Analyze Now", use_container_width=True):

    pred = model.predict(input_scaled)[0]
    prob = model.predict_proba(input_scaled)[0][1]

    st.markdown('<div class="card">', unsafe_allow_html=True)

    # STATUS
    if pred == 1:
        st.markdown('<div class="result-box" style="background:#7f1d1d;color:#fecaca;">⚠️ HIGH RISK</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="result-box" style="background:#064e3b;color:#bbf7d0;">✅ LOW RISK</div>', unsafe_allow_html=True)

    # METRICS
    colA, colB = st.columns(2)

    with colA:
        st.metric("Risk Score", f"{prob*100:.2f}%")

    with colB:
        st.metric("Confidence", f"{(1-abs(0.5-prob))*100:.2f}%")

    # PROGRESS
    st.progress(int(prob * 100))

    # CHART
    chart = pd.DataFrame({
        "Status": ["Safe", "Risk"],
        "Value": [1-prob, prob]
    })
    st.bar_chart(chart.set_index("Status"))

    # REKOMENDASI
    st.subheader("💡 Recommendation")

    if prob > 0.6:
        st.warning("High risk detected → consider professional help")
    elif prob > 0.3:
        st.info("Moderate risk → improve lifestyle & stress management")
    else:
        st.success("Low risk → maintain healthy habits")

    st.markdown('</div>', unsafe_allow_html=True)

    # DEBUG
    with st.expander("🔍 Detail Input"):
        st.dataframe(input_df)