
import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="MotoValue AI | Premium Bike Valuation",
    page_icon="🏍️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =============== LOAD TRAINED MODEL ===============

@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        return pickle.load(file)

try:
    model_data = load_model()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

model = model_data["model"]
model_name = model_data["model_name"]
scaler = model_data["scaler"]
feature_columns = model_data["feature_columns"]
numeric_columns = model_data["numeric_columns"]
categorical_columns = model_data["categorical_columns"]
numeric_medians = model_data["numeric_medians"]
categorical_modes = model_data["categorical_modes"]

# =============== SESSION NAVIGATION ===============

if "page" not in st.session_state:
    st.session_state.page = "home"

if "prediction" not in st.session_state:
    st.session_state.prediction = None

# =============== IMAGE URLS ===============

HERO_IMAGE = "https://d29c80i09kxy2a.cloudfront.net/custom/motorcycle-model-photo/original/2020-kawasaki-ninja-h2-philippines-5e55e7fab9dd2.jpg"

BIKE_IMAGE = "https://motoridersuniverse.com/uploads/blogs/49/e4/960/9547985da2916f649c132daa4e.jpg"

# =============== PREMIUM CSS ===============

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;500;600;700;800;900&family=Inter:wght@300;400;500;600;700;800&display=swap');

:root {
    --red: #ed1c2e;
    --red2: #ff3949;
    --black: #08090d;
    --panel: #11141b;
    --muted: #9299a7;
    --white: #f6f7fb;
}

.stApp {
    background:
        radial-gradient(ellipse at 50% 0%, #211017 0%, #08090d 48%);
    color: var(--white);
    font-family: 'Inter', sans-serif;
}

header, footer, #MainMenu {
    visibility: hidden;
}

.block-container {
    max-width: 1380px;
    padding-top: 1.2rem;
    padding-bottom: 3rem;
}

.brand {
    font-family: 'Orbitron', sans-serif;
    font-size: 25px;
    font-weight: 800;
    letter-spacing: 1px;
    color: white;
}

.brand span {
    color: var(--red);
}

.navline {
    height: 1px;
    background: linear-gradient(90deg, transparent, #e9273d, #38313a, transparent);
    margin: 13px 0 23px;
}

.eyebrow {
    color: var(--red2);
    font-size: 11px;
    letter-spacing: 4px;
    font-weight: 800;
    text-transform: uppercase;
}

.hero {
    min-height: 570px;
    border: 1px solid #38252d;
    border-radius: 23px;
    overflow: hidden;
    display: flex;
    align-items: center;
    padding: 65px;
    background:
        linear-gradient(90deg,
            rgba(5,6,10,.98) 0%,
            rgba(5,6,10,.88) 37%,
            rgba(5,6,10,.30) 100%),
        url("https://d29c80i09kxy2a.cloudfront.net/custom/motorcycle-model-photo/original/2020-kawasaki-ninja-h2-philippines-5e55e7fab9dd2.jpg");
    background-position: center;
    background-size: cover;
    box-shadow: 0 20px 70px rgba(0,0,0,.35);
}

.hero-content {
    max-width: 650px;
}

.hero h1 {
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(38px, 5.5vw, 69px);
    font-weight: 900;
    line-height: 1.15;
    margin: 24px 0;
    color: white;
}

.hero h1 span {
    color: var(--red);
}

.hero p {
    color: #c4c7d0;
    font-size: 16px;
    line-height: 1.9;
    max-width: 540px;
}

.section-head {
    margin-top: 65px;
    margin-bottom: 23px;
}

.section-head h2 {
    font-family: 'Orbitron', sans-serif;
    font-size: 25px;
    color: white;
    font-weight: 800;
}

.section-head p {
    color: var(--muted);
    font-size: 14px;
}

.glass-card {
    background: linear-gradient(145deg, #191b23, #101116);
    border: 1px solid #30323d;
    border-radius: 18px;
    padding: 25px;
    min-height: 190px;
    transition: all .25s ease;
}

.glass-card:hover {
    border-color: var(--red);
    transform: translateY(-4px);
    box-shadow: 0 10px 35px rgba(237,28,46,.10);
}

.card-icon {
    color: var(--red);
    font-size: 27px;
}

.glass-card h3 {
    font-size: 17px;
    color: white;
    margin-top: 17px;
}

.glass-card p {
    color: #a1a5b0;
    font-size: 13px;
    line-height: 1.7;
}

.stat-card {
    background: #13151c;
    border: 1px solid #30323b;
    border-radius: 15px;
    padding: 23px 10px;
    text-align: center;
}

.stat-card h2 {
    font-family: 'Orbitron', sans-serif;
    color: var(--red);
    font-size: 22px;
}

.stat-card p {
    color: #999eaa;
    font-size: 11px;
    letter-spacing: 1px;
}

.page-title {
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(30px, 4vw, 45px);
    font-weight: 800;
    margin-top: 35px;
    line-height: 1.2;
}

.page-title span {
    color: var(--red);
}

.form-panel {
    background: linear-gradient(145deg, #171a22, #0e1015);
    border: 1px solid #3a3039;
    border-radius: 21px;
    padding: 30px;
}

.form-panel h3 {
    font-size: 21px;
    color: white;
}

label {
    color: #e2e3e9 !important;
    font-weight: 600 !important;
    font-size: 13px !important;
}

div[data-baseweb="input"] input,
div[data-baseweb="select"] > div {
    background: #20232c !important;
    color: white !important;
    border-color: #363a46 !important;
}

.stNumberInput button {
    background: #292d37 !important;
    color: white !important;
}

.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(100deg, #e51b30, #a90d20);
    color: white !important;
    border: 1px solid #ff4657;
    border-radius: 11px;
    min-height: 48px;
    font-weight: 800;
    letter-spacing: 1px;
    transition: .2s;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    border-color: white;
    box-shadow: 0 0 24px rgba(237,28,46,.30);
    transform: translateY(-2px);
}

.result-card {
    background: linear-gradient(130deg, #241219, #11131a);
    border: 1px solid var(--red);
    border-radius: 20px;
    padding: 35px;
    margin-top: 25px;
    text-align: center;
    box-shadow: 0 0 35px rgba(237,28,46,.10);
}

.result-card .amount {
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(30px, 5vw, 48px);
    font-weight: 900;
    color: white;
    margin: 18px 0;
}

.result-card .amount span {
    color: var(--red);
}

.result-card p {
    color: #aaaeb8;
}

.image-panel {
    border-radius: 20px;
    border: 1px solid #39313b;
    overflow: hidden;
    background: #111;
}

.image-panel img {
    width: 100%;
    height: 245px;
    object-fit: cover;
    display: block;
}

.image-caption {
    padding: 17px;
    color: white;
}

.image-caption p {
    color: #999eaa;
    font-size: 12px;
}

.footer {
    border-top: 1px solid #30303a;
    margin-top: 70px;
    padding-top: 28px;
    text-align: center;
    color: #858b98;
    font-size: 12px;
}

hr {
    border-color: #30303a;
}

@media(max-width: 700px) {
    .hero {
        padding: 25px;
        min-height: 490px;
    }
    .form-panel {
        padding: 17px;
    }
}
</style>
""", unsafe_allow_html=True)

# =============== NAVIGATION BAR ===============

n1, n2, n3, n4 = st.columns([2.5, 1, 1.2, 1.3])

with n1:
    st.markdown(
        '<div class="brand">MOTO<span>VALUE</span> AI</div>',
        unsafe_allow_html=True
    )

with n2:
    if st.button("⌂ HOME", use_container_width=True):
        st.session_state.page = "home"
        st.rerun()

with n3:
    if st.button("BIKE VALUATION", use_container_width=True):
        st.session_state.page = "valuation"
        st.rerun()

with n4:
    if st.button("GET STARTED ↗", use_container_width=True):
        st.session_state.page = "valuation"
        st.rerun()

st.markdown('<div class="navline"></div>', unsafe_allow_html=True)

# =================================================
# PAGE 1 - HOME
# =================================================

if st.session_state.page == "home":

    st.markdown("""
    <div class="hero">
        <div class="hero-content">
            <div class="eyebrow">/// INTELLIGENCE MEETS PERFORMANCE</div>

            <h1>
                KNOW YOUR BIKE'S
                <span>TRUE VALUE.</span>
            </h1>

            <p>
                Discover the estimated market value of your sports bike
                with the power of Machine Learning. Enter your bike
                specifications and experience smarter price estimation.
            </p>

            <div class="eyebrow">
                DATA. INTELLIGENCE. PERFORMANCE.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-head">
        <div class="eyebrow">WHY MOTOVALUE AI</div>
        <h2>BUILT FOR SMARTER DECISIONS</h2>
        <p>Technology that makes bike valuation simple and intelligent.</p>
    </div>
    """, unsafe_allow_html=True)

    a, b, c = st.columns(3)

    feature_data = [
        ("✦", "AI POWERED VALUATION",
         "Machine learning analyses bike specifications to estimate its market value."),
        ("◈", "SMART DATA PROCESSING",
         "Bike details are cleaned, encoded and prepared for intelligent prediction."),
        ("↗", "INSTANT PRICE ESTIMATE",
         "Get a quick estimated value in Pakistani Rupees through our application.")
    ]

    for col, item in zip([a, b, c], feature_data):
        with col:
            st.markdown(f"""
            <div class="glass-card">
                <div class="card-icon">{item[0]}</div>
                <h3>{item[1]}</h3>
                <p>{item[2]}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-head">
        <div class="eyebrow">OUR TECHNOLOGY</div>
        <h2>POWERED BY MACHINE LEARNING</h2>
        <p>A complete workflow from raw data to price prediction.</p>
    </div>
    """, unsafe_allow_html=True)

    s1, s2, s3, s4 = st.columns(4)

    stat_data = [
        ("PYTHON", "Programming"),
        ("PANDAS", "Data Processing"),
        ("KNN", "Selected Model"),
        ("STREAMLIT", "Web Interface")
    ]

    for col, item in zip([s1, s2, s3, s4], stat_data):
        with col:
            st.markdown(f"""
            <div class="stat-card">
                <h2>{item[0]}</h2>
                <p>{item[1]}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-head">
        <div class="eyebrow">THREE SIMPLE STEPS</div>
        <h2>HOW IT WORKS</h2>
        <p>From bike details to an estimated market price.</p>
    </div>
    """, unsafe_allow_html=True)

    x, y, z = st.columns(3)

    steps = [
        ("01", "ENTER BIKE DETAILS",
         "Provide the bike brand, model, manufacturing year, mileage and condition."),
        ("02", "AI ANALYSIS",
         "Our trained machine learning model processes the provided information."),
        ("03", "GET YOUR VALUATION",
         "View the estimated bike price in Pakistani Rupees.")
    ]

    for col, item in zip([x, y, z], steps):
        with col:
            st.markdown(f"""
            <div class="glass-card">
                <div class="eyebrow">STEP {item[0]}</div>
                <h3>{item[1]}</h3>
                <p>{item[2]}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("START YOUR BIKE VALUATION  →",
                 use_container_width=True):
        st.session_state.page = "valuation"
        st.rerun()

# =================================================
# PAGE 2 - VALUATION
# =================================================

elif st.session_state.page == "valuation":

    st.markdown('<div class="eyebrow">MOTOVALUE AI / VALUATION SYSTEM</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="page-title">
        BIKE <span>CONFIGURATION</span>
    </div>
    <p style="color:#9da2ad;">
        Enter your sports bike specifications to estimate its market price.
    </p>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.65, 1])

    with left:

        st.markdown("""
        <div class="form-panel">
            <div class="eyebrow">01 / YOUR MOTORCYCLE</div>
            <h3>Enter Bike Specifications</h3>
        </div>
        """, unsafe_allow_html=True)

        with st.form("motovalue_prediction"):

            c1, c2 = st.columns(2)

            with c1:
                brand = st.text_input("BIKE BRAND", "Honda")
                model_name = st.text_input("BIKE MODEL", "CBR")
                year = st.number_input(
                    "MANUFACTURING YEAR",
                    min_value=1950,
                    max_value=2035,
                    value=2022
                )
                engine_cc = st.number_input(
                    "ENGINE CAPACITY (CC)",
                    min_value=50,
                    max_value=3000,
                    value=600
                )

            with c2:
                mileage_km = st.number_input(
                    "MILEAGE (KM)",
                    min_value=0,
                    value=10000
                )
                city = st.text_input("CITY", "Lahore")
                condition = st.selectbox(
                    "BIKE CONDITION",
                    ["Excellent", "Good", "Average", "Poor"]
                )

            submitted = st.form_submit_button(
                "⚡ PREDICT BIKE PRICE",
                use_container_width=True
            )

    with right:

        st.markdown(f"""
        <div class="image-panel">
            <img src="{BIKE_IMAGE}">
            <div class="image-caption">
                <div class="eyebrow">MOTOVALUE AI</div>
                <h3>SMART BIKE VALUATION</h3>
                <p>Machine learning powered price estimation.</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <br>
        <div class="glass-card">
            <div class="eyebrow">PREDICTION PROCESS</div>
            <h3>01. Input Details</h3>
            <p>02. Data Processing</p>
            <p>03. Machine Learning</p>
            <p>04. Estimated Price</p>
        </div>
        """, unsafe_allow_html=True)

    # -------- PREDICTION LOGIC --------

    if submitted:

        if not brand.strip() or not model_name.strip() or not city.strip():
            st.error("Please complete all text fields.")
        else:

            input_data = pd.DataFrame([{
                "brand": brand,
                "model": model_name,
                "year": year,
                "engine_cc": engine_cc,
                "mileage_km": mileage_km,
                "city": city,
                "condition": condition
            }])

            for column in numeric_columns:
                input_data[column] = input_data[column].fillna(
                    numeric_medians[column]
                )

            for column in categorical_columns:
                input_data[column] = input_data[column].fillna(
                    categorical_modes[column]
                )

            input_data = pd.get_dummies(input_data)

            input_data = input_data.reindex(
                columns=feature_columns,
                fill_value=0
            )

            input_data = scaler.transform(input_data)

            prediction = model.predict(input_data)[0]

            st.session_state.prediction = prediction

    # -------- DISPLAY RESULT --------

    if st.session_state.prediction is not None:

        prediction = st.session_state.prediction

        st.markdown(f"""
        <div class="result-card">
            <div class="eyebrow">/// YOUR BIKE VALUATION</div>
            <p>ESTIMATED BIKE MARKET VALUE</p>
            <div class="amount">
                <span>PKR</span> {round(prediction):,}
            </div>
            <p>
                AI-powered estimate based on your bike specifications.
            </p>
            <div class="eyebrow">MOTOVALUE AI / SMART VALUATION</div>
        </div>
        """, unsafe_allow_html=True)

        st.caption(
            "Note: This is an estimated value based on the trained dataset, "
            "not a guaranteed market selling price."
        )

        if st.button("CLEAR RESULT"):
            st.session_state.prediction = None
            st.rerun()

# =============== FOOTER ===============

st.markdown("""
<div class="footer">
    <div class="brand">MOTO<span>VALUE</span> AI</div>
    <p>INTELLIGENCE MEETS PERFORMANCE</p>
    <p>Machine Learning Project | Pakistan</p>
</div>
""", unsafe_allow_html=True)

