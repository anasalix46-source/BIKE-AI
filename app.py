
import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="MotoValue AI | Smart Bike Valuation",
    page_icon="🏍️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- MODEL LOADING ----------------

@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        return pickle.load(file)

try:
    model_data = load_model()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()

model = model_data["model"]
scaler = model_data["scaler"]
feature_columns = model_data["feature_columns"]
numeric_columns = model_data["numeric_columns"]
categorical_columns = model_data["categorical_columns"]
numeric_medians = model_data["numeric_medians"]
categorical_modes = model_data["categorical_modes"]

# ---------------- PAGE NAVIGATION ----------------

if "page" not in st.session_state:
    st.session_state.page = "home"

# ---------------- DESIGN SYSTEM ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;600;700;800&family=Inter:wght@300;400;500;600;700;800&display=swap');

:root {
    --red: #ef3340;
    --red-dark: #b91f2b;
    --bg: #08090c;
    --panel: #111318;
    --muted: #969ba6;
    --white: #f5f6fa;
}

.stApp {
    background: var(--bg);
    color: var(--white);
    font-family: 'Inter', sans-serif;
}

header, footer {
    visibility: hidden;
}

.block-container {
    max-width: 1320px;
    padding-top: 1.2rem;
    padding-bottom: 4rem;
}

#MainMenu {
    visibility: hidden;
}

.brand {
    font-family: 'Orbitron', sans-serif;
    font-size: 24px;
    font-weight: 800;
    letter-spacing: 3px;
    color: white;
}

.brand span {
    color: var(--red);
}

.eyebrow {
    color: var(--red);
    letter-spacing: 5px;
    font-size: 11px;
    font-weight: 800;
    text-transform: uppercase;
}

.hero {
    position: relative;
    min-height: 550px;
    border: 1px solid #292c34;
    border-radius: 22px;
    overflow: hidden;
    display: flex;
    align-items: center;
    padding: 65px;
    margin-top: 25px;
    background:
    linear-gradient(90deg, rgba(5,6,9,.98) 0%,
    rgba(5,6,9,.85) 40%,
    rgba(5,6,9,.12) 100%),
    url("https://images.unsplash.com/photo-1558981806-ec527fa84c39?auto=format&fit=crop&w=1800&q=90");
    background-size: cover;
    background-position: center;
}

.hero-content {
    max-width: 650px;
}

.hero h1 {
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(38px, 5vw, 70px);
    line-height: 1.15;
    font-weight: 800;
    color: white;
    margin: 20px 0;
}

.hero h1 span {
    color: var(--red);
}

.hero p {
    color: #c0c3cc;
    font-size: 17px;
    line-height: 1.9;
    max-width: 560px;
}

.section-title {
    font-family: 'Orbitron', sans-serif;
    font-size: 27px;
    font-weight: 700;
    margin-top: 55px;
    margin-bottom: 8px;
}

.section-subtitle {
    color: var(--muted);
    font-size: 14px;
    margin-bottom: 25px;
}

.feature-card {
    background: linear-gradient(145deg, #171a21, #101116);
    border: 1px solid #292d37;
    border-radius: 17px;
    padding: 27px;
    min-height: 190px;
    transition: .2s ease;
}

.feature-card:hover {
    border-color: var(--red);
    transform: translateY(-3px);
}

.feature-icon {
    font-size: 28px;
    margin-bottom: 15px;
}

.feature-card h3 {
    color: white;
    font-size: 17px;
    font-weight: 700;
}

.feature-card p {
    color: #9da2ad;
    font-size: 13px;
    line-height: 1.7;
}

.stat-card {
    background: #12151b;
    border: 1px solid #282c35;
    border-radius: 14px;
    padding: 22px;
    text-align: center;
}

.stat-number {
    color: var(--red);
    font-family: 'Orbitron', sans-serif;
    font-size: 25px;
    font-weight: 700;
}

.stat-label {
    color: #9da2ad;
    font-size: 12px;
    margin-top: 7px;
}

.page-heading {
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(28px, 4vw, 43px);
    font-weight: 700;
    margin-top: 45px;
}

.panel {
    background: linear-gradient(145deg, #151820, #101116);
    border: 1px solid #2b303b;
    border-radius: 20px;
    padding: 30px;
}

.panel h3 {
    font-family: 'Inter', sans-serif;
    font-size: 21px;
    color: white;
}

label, .stMarkdown p {
    color: #d5d7df;
}

div[data-baseweb="input"] input,
div[data-baseweb="select"] > div {
    background-color: #20232c !important;
    color: white !important;
    border-color: #343945 !important;
}

.stNumberInput button {
    background: #292d37 !important;
    color: white !important;
}

.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(90deg, #ef3340, #b91f2b);
    color: white !important;
    border: 1px solid #ff5963;
    border-radius: 10px;
    min-height: 48px;
    font-weight: 800;
    letter-spacing: 1px;
    transition: .2s ease;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    border-color: white;
    transform: translateY(-2px);
}

.result-card {
    background: linear-gradient(130deg, #211419, #121318);
    border: 1px solid #ef3340;
    border-radius: 20px;
    padding: 35px;
    text-align: center;
    margin-top: 28px;
}

.result-label {
    color: #c5aeb0;
    letter-spacing: 3px;
    font-size: 12px;
    font-weight: 700;
}

.result-price {
    color: white;
    font-family: 'Orbitron', sans-serif;
    font-size: clamp(30px, 5vw, 49px);
    font-weight: 800;
    margin: 15px 0;
}

.result-price span {
    color: var(--red);
}

.footer {
    border-top: 1px solid #292c34;
    margin-top: 65px;
    padding-top: 25px;
    color: #777d88;
    text-align: center;
    font-size: 12px;
}

hr {
    border-color: #292c34;
}

@media(max-width: 700px) {
    .hero {
        padding: 28px;
        min-height: 480px;
    }
    .panel {
        padding: 18px;
    }
}
</style>
""", unsafe_allow_html=True)

# ---------------- NAVIGATION BAR ----------------

nav1, nav2, nav3 = st.columns([2.4, 1, 1])

with nav1:
    st.markdown(
        '<div class="brand"><span>MOTO</span>VALUE AI</div>',
        unsafe_allow_html=True
    )

with nav2:
    if st.button("HOME", use_container_width=True):
        st.session_state.page = "home"
        st.rerun()

with nav3:
    if st.button("VALUATION ↗", use_container_width=True):
        st.session_state.page = "valuation"
        st.rerun()

st.markdown("---")

# ==================================================
# PAGE 01 - HOME
# ==================================================

if st.session_state.page == "home":

    st.markdown("""
    <div class="hero">
        <div class="hero-content">
            <div class="eyebrow">INTELLIGENCE MEETS PERFORMANCE</div>
            <h1>KNOW YOUR BIKE'S <span>TRUE VALUE.</span></h1>
            <p>
                Discover the estimated market value of your sports bike
                with machine learning. Enter your bike specifications
                and experience smarter price estimation.
            </p>
            <div class="eyebrow">
                DATA. INTELLIGENCE. PERFORMANCE.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">ENGINEERED FOR SMARTER VALUATION</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">A smarter way to estimate sports bike prices in Pakistan.</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    cards = [
        ("01", "AI POWERED", "Machine learning models analyse bike details to estimate market value."),
        ("02", "SMART ANALYSIS", "Bike year, engine capacity, mileage and condition help drive predictions."),
        ("03", "INSTANT RESULTS", "Get an estimated price through a simple and modern interface.")
    ]

    for col, card in zip([c1, c2, c3], cards):
        with col:
            st.markdown(f"""
            <div class="feature-card">
                <div class="eyebrow">{card[0]} / MOTOVALUE</div>
                <h3>{card[1]}</h3>
                <p>{card[2]}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">THE TECHNOLOGY</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Built with Python and machine learning.</div>',
        unsafe_allow_html=True
    )

    s1, s2, s3, s4 = st.columns(4)

    stats = [
        ("PYTHON", "Core Language"),
        ("PANDAS", "Data Processing"),
        ("KNN", "Selected Model"),
        ("STREAMLIT", "Web Application")
    ]

    for col, item in zip([s1, s2, s3, s4], stats):
        with col:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-number">{item[0]}</div>
                <div class="stat-label">{item[1]}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">HOW IT WORKS</div>',
                unsafe_allow_html=True)

    h1, h2, h3 = st.columns(3)

    with h1:
        st.markdown("""
        <div class="feature-card">
            <div class="eyebrow">STEP 01</div>
            <h3>ENTER DETAILS</h3>
            <p>Provide your bike's brand, model, year, engine and other specifications.</p>
        </div>
        """, unsafe_allow_html=True)

    with h2:
        st.markdown("""
        <div class="feature-card">
            <div class="eyebrow">STEP 02</div>
            <h3>AI ANALYSIS</h3>
            <p>The trained machine learning model processes your bike information.</p>
        </div>
        """, unsafe_allow_html=True)

    with h3:
        st.markdown("""
        <div class="feature-card">
            <div class="eyebrow">STEP 03</div>
            <h3>GET VALUATION</h3>
            <p>Receive an estimated bike price in Pakistani Rupees.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("START YOUR BIKE VALUATION  →", use_container_width=True):
        st.session_state.page = "valuation"
        st.rerun()

# ==================================================
# PAGE 02 - BIKE VALUATION
# ==================================================

elif st.session_state.page == "valuation":

    st.markdown('<div class="eyebrow">MOTOVALUE AI / VALUATION SYSTEM</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="page-heading">BIKE CONFIGURATION</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="section-subtitle">Enter your sports bike specifications to estimate its market price.</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### YOUR BIKE DETAILS")
    st.caption("Complete the fields below to generate your valuation.")

    with st.form("bike_prediction_form"):

        left, right = st.columns(2)

        with left:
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

        with right:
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
            "⚡  CALCULATE ESTIMATED PRICE",
            use_container_width=True
        )

    st.markdown('</div>', unsafe_allow_html=True)

    if submitted:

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

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">YOUR ESTIMATED BIKE MARKET VALUE</div>
            <div class="result-price">
                <span>PKR</span> {round(prediction):,}
            </div>
            <p style="color:#b5a7aa;">
                AI-powered estimate based on your bike specifications.
            </p>
            <div class="eyebrow">MOTOVALUE AI / SMART VALUATION</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("← BACK TO HOME", use_container_width=True):
        st.session_state.page = "home"
        st.rerun()

# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    <div class="brand"><span>MOTO</span>VALUE AI</div>
    <p>SMARTER INSIGHTS. BETTER BIKE VALUATION.</p>
    <p>Machine Learning Project | Pakistan</p>
</div>
""", unsafe_allow_html=True)



