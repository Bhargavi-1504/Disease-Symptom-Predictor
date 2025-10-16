
import os
import streamlit as st
import numpy as np
import pandas as pd
from utils import load_artifacts, symptoms_to_vector, load_knowledge

import os
import numpy as np
import pandas as pd
import streamlit as st
from utils import load_artifacts, symptoms_to_vector, load_knowledge

# -----------------------------
# 🩺 Page Config
# -----------------------------
st.set_page_config(
    page_title="Disease Symptom Predictor",
    page_icon="🩺",
    layout="centered"
)

# -----------------------------
# 🎨 Custom Background Styling
# -----------------------------
# 🎨 Custom Background Styling
st.markdown("""
    <style>
    /* 🌫 Dark Transparent Overlay Background */
    .stApp {
        background: 
            linear-gradient(rgba(0, 0, 0, 0.6), rgba(0, 0, 0, 0.6)),
            url("https://wallpaperaccess.com/full/186176.png");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        font-family: 'Segoe UI', sans-serif;
        color: white !important;
    }

    /* 🧠 Headings */
    h1, h2, h3, h4, h5, h6 {
        color: white !important;
        font-weight: 700 !important;
        text-shadow: 0 0 10px rgba(0,0,0,0.7);
    }

    /* 🧾 General text */
    p, li, label, span, div {
        color: white !important;
        font-size: 1.1rem !important;
    }

    /* 🧩 Input fields transparent dark */
    input, select, textarea {
        background-color: rgba(255, 255, 255, 0.1) !important;
        color: white !important;
        border: 1px solid rgba(255, 255, 255, 0.4) !important;
        border-radius: 8px !important;
    }

    input::placeholder {
        color: rgba(255,255,255,0.7) !important;
    }

    /* Dropdown and multiselect boxes */
    .stMultiSelect div[data-baseweb="select"] > div {
        background-color: rgba(255, 255, 255, 0.1) !important;
        color: white !important;
        border: 1px solid rgba(255, 255, 255, 0.4) !important;
    }

    /* 🖱 Buttons */
    div.stButton > button {
        background-color: rgba(255, 255, 255, 0.15);
        color: white;
        border: 1px solid rgba(255, 255, 255, 0.4);
        border-radius: 12px;
        padding: 0.8em 1.6em;
        font-weight: 700;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        backdrop-filter: blur(4px);
    }
    div.stButton > button:hover {
        background-color: rgba(255, 255, 255, 0.3);
        transform: scale(1.05);
        box-shadow: 0 4px 8px rgba(0,0,0,0.4);
    }

    /* 📊 Data Table */
    .stDataFrame {
        background-color: rgba(255,255,255,0.1);
        color: white;
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.4);
        font-size: 1.05rem;
    }

    /* ⚙ Expander */
    .streamlit-expanderHeader {
        color: white !important;
        font-weight: 600;
        font-size: 1.2rem !important;
    }

    /* 🔹 Divider line */
    hr, .stMarkdown > hr {
        border: none;
        border-top: 2px solid rgba(255,255,255,0.3);
        width: 45%;
        margin: 1.2rem auto;
    }

    /* 🧮 Slider label */
    .stSlider label {
        color: white !important;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)




# -----------------------------
# 🩺 App Title and Description
# -----------------------------
st.title("🩺 Disease Symptom Prediction")
st.caption("Select symptoms to get top predictions, descriptions, and precautions.")

# -----------------------------
# 📁 Path setup
# -----------------------------
here = os.path.dirname(__file__)
project_root = os.path.abspath(os.path.join(here, os.pardir))
artifacts_dir = os.path.join(project_root, "artifacts")
data_dir = os.path.join(project_root, "data")

# -----------------------------
# 🔍 Load model and data
# -----------------------------
model, le, mlb = load_artifacts(artifacts_dir)
all_symptoms = sorted(list(mlb.classes_))
desc_map, prec_map = load_knowledge(data_dir)

# -----------------------------
# 💡 How to use section
# -----------------------------
with st.expander("💡 How to use", expanded=False):
    st.markdown("""
    - Use the *dropdown* to pick one or more symptoms.  
    - Adjust *Top-K* to select how many predictions you want.  
    - Click *Predict* to see possible diseases.  
    - You’ll also see a short *description* and *precautions* for each predicted disease.
    """)

# -----------------------------
# 🧩 User inputs
# -----------------------------
selected = st.multiselect("🦠 Choose symptoms:", options=all_symptoms)
topk = st.slider("🔢 Top-K predictions", min_value=1, max_value=10, value=3)

# -----------------------------
# 🚀 Prediction
# -----------------------------
if st.button("🚀 Predict"):
    if not selected:
        st.warning("⚠️ Please select at least one symptom.")
    else:
        X = symptoms_to_vector(selected, mlb)
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
        else:
            probs = np.ones(len(le.classes_)) / len(le.classes_)

        # Get top-k predictions
        idx = np.argsort(probs)[::-1][:topk]
        labels = le.inverse_transform(idx)
        percents = (probs[idx] * 100)

        # Display results table
        results_df = pd.DataFrame({
            "Disease": labels,
            "Probability (%)": np.round(percents, 1)
        })
        st.subheader("🎯 Top Predictions")
        st.dataframe(results_df, hide_index=True, use_container_width=True)

        # 🩺 Show description & precautions for all predictions
        st.markdown("## 🧠 Disease Information")

        for i, disease in enumerate(labels, 1):
            st.markdown(f"### {i}. *{disease}* ({percents[i-1]:.1f}%)")

            # Description
            desc = desc_map.get(disease, "Description not available.")
            st.write(desc)

            # Precautions
            steps = prec_map.get(disease, [])
            if steps:
                st.markdown("**Precautions:**")
                for j, step in enumerate(steps, 1):
                    st.write(f"{j}. {step}")
            else:
                st.write("_No specific precautions listed._")

            # Divider
            st.markdown("<hr>", unsafe_allow_html=True)


