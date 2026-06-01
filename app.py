import streamlit as st
import pickle as pkl
import numpy as np

# =========================
# PAGE CONFIGURATION
# =========================
st.set_page_config(
    page_title="Laptop Price Calculator 🚀",
    page_icon="💻",
    layout="centered",
    initial_sidebar_state="expanded",
)

# =========================
# CUSTOM CSS
# =========================
st.markdown("""
<style>
.main {
    background-color: #f5f5f5;
    padding: 2rem;
    border-radius: 10px;
}

h1 {
    text-align: center;
    color: #4CAF50;
}

.stButton button {
    background-color: #4CAF50;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 0.5rem 1rem;
}

.stButton button:hover {
    background-color: #45a049;
}
</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL & DATA
# =========================
pipe = pkl.load(open("pipe.pkl", "rb"))
df = pkl.load(open("df.pkl", "rb"))

# =========================
# TITLE
# =========================
st.title("💻 Laptop Price Predictor")
st.markdown("### Predict the price of your laptop based on specifications")

# =========================
# SIDEBAR INPUTS
# =========================
st.sidebar.header("⚙️ Laptop Specifications")

company = st.sidebar.selectbox(
    "💼 Brand",
    sorted(df["Company"].unique())
)

laptop_type = st.sidebar.selectbox(
    "🖥️ Laptop Type",
    sorted(df["TypeName"].unique())
)

ram = st.sidebar.selectbox(
    "💾 RAM (GB)",
    [2, 4, 6, 8, 16, 24, 32, 64]
)

weight = st.sidebar.number_input(
    "⚖️ Weight (kg)",
    min_value=0.5,
    max_value=10.0,
    value=2.0,
    step=0.1
)

touchscreen = st.sidebar.radio(
    "📱 Touchscreen",
    ["Yes", "No"]
)

ips = st.sidebar.radio(
    "🖥️ IPS Display",
    ["Yes", "No"]
)

screen_size = st.sidebar.number_input(
    "📐 Screen Size (inches)",
    min_value=10.0,
    max_value=20.0,
    value=15.6,
    step=0.1
)

resolution = st.sidebar.selectbox(
    "🖼️ Screen Resolution",
    [
        "1920x1080",
        "1366x768",
        "1600x900",
        "3840x2160",
        "3200x1800",
        "2880x1800",
        "2560x1600",
        "2560x1440",
        "2304x1440"
    ]
)

cpu = st.sidebar.selectbox(
    "🧠 CPU Brand",
    sorted(df["CpuBrand"].unique())
)

hdd = st.sidebar.selectbox(
    "💽 HDD Storage (GB)",
    [0, 128, 256, 512, 1024, 2048]
)

ssd = st.sidebar.selectbox(
    "⚡ SSD Storage (GB)",
    [0, 128, 256, 512, 1024, 2048]
)

gpu = st.sidebar.selectbox(
    "🎮 GPU Brand",
    sorted(df["GpuBrand"].unique())
)

os = st.sidebar.selectbox(
    "💿 Operating System",
    sorted(df["os"].unique())
)

# =========================
# PREDICTION
# =========================
if st.sidebar.button("💰 Predict Price"):

    x_res = int(resolution.split("x")[0])
    y_res = int(resolution.split("x")[1])

    ppi = ((x_res ** 2 + y_res ** 2) ** 0.5) / screen_size

    touchscreen_val = 1 if touchscreen == "Yes" else 0
    ips_val = 1 if ips == "Yes" else 0

    query = np.array([
        company,
        laptop_type,
        ram,
        weight,
        touchscreen_val,
        ips_val,
        ppi,
        cpu,
        hdd,
        ssd,
        gpu,
        os
    ]).reshape(1, 12)

    prediction = pipe.predict(query)

    predicted_price = int(np.exp(prediction[0]))

    st.success("✅ Prediction Complete")

    st.markdown("---")
    st.markdown(
        f"""
        <div style="
            background-color:#e8f5e9;
            padding:20px;
            border-radius:10px;
            text-align:center;
            ">
            <h2 style="color:#2e7d32;">
                💻 Estimated Laptop Price
            </h2>
            <h1 style="color:#1b5e20;">
                ₹ {predicted_price:,}
            </h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.balloons()

# =========================
# FOOTER
# =========================
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center;color:gray;">
        Made with ❤️ using Streamlit | Deepanshu Suyal
    </div>
    """,
    unsafe_allow_html=True,
)