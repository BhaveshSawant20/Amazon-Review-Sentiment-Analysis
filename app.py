
import streamlit as st
import joblib
import re
import html
from pathlib import Path

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="ReviewSense | AI Sentiment",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = Path(__file__).parent / "amazon_review_sentiment_model.joblib"


# ==========================================================
# CUSTOM DESIGN SYSTEM
# ==========================================================

st.markdown("""
<style>

/* ---------- GLOBAL ---------- */

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f4f6fb;
    color: #172033;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* ---------- SIDEBAR ---------- */

[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #263247;
}

[data-testid="stSidebar"] * {
    color: #e5e7eb !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #aebbd0 !important;
}

[data-testid="stSidebar"] .stRadio label {
    color: #e5e7eb !important;
    font-weight: 600;
}

.sidebar-brand {
    font-family: 'Manrope', sans-serif;
    font-size: 27px;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -1px;
}

.sidebar-subtitle {
    color: #94a3b8;
    font-size: 12px;
    margin-top: -5px;
}

.sidebar-section {
    color: #64748b;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin-top: 28px;
    margin-bottom: 10px;
}

.sidebar-info {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 15px;
    margin-top: 20px;
}

.sidebar-info-title {
    color: #ffffff;
    font-weight: 700;
    font-size: 13px;
    margin-bottom: 8px;
}

.sidebar-info-text {
    color: #aebbd0;
    font-size: 12px;
    line-height: 1.8;
}

/* ---------- HEADER ---------- */

.top-label {
    color: #5265d5;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.main-heading {
    color: #111827;
    font-family: 'Manrope', sans-serif;
    font-size: 37px;
    font-weight: 800;
    letter-spacing: -1.5px;
    line-height: 1.2;
    margin-bottom: 8px;
}

.main-description {
    color: #526078;
    font-size: 15px;
    line-height: 1.7;
    margin-bottom: 25px;
}

/* ---------- CARDS ---------- */

.white-card {
    background: #ffffff;
    border: 1px solid #e1e6ef;
    border-radius: 17px;
    padding: 23px;
    box-shadow: 0 5px 18px rgba(25, 39, 65, 0.045);
}

.card-title {
    color: #172033;
    font-size: 17px;
    font-weight: 800;
    margin-bottom: 5px;
}

.card-description {
    color: #667085;
    font-size: 13px;
    line-height: 1.6;
}

/* ---------- INPUTS ---------- */

.stTextArea textarea {
    background: #ffffff !important;
    color: #172033 !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 12px !important;
    font-size: 15px !important;
    line-height: 1.7 !important;
    padding: 15px !important;
}

.stTextArea textarea::placeholder {
    color: #8490a3 !important;
    opacity: 1 !important;
}

.stTextArea textarea:focus {
    border: 1px solid #5968df !important;
    box-shadow: 0 0 0 3px rgba(89, 104, 223, 0.13) !important;
}

.stTextArea label,
.stTextInput label {
    color: #263247 !important;
    font-weight: 700 !important;
}

/* ---------- BUTTONS ---------- */

.stButton > button {
    background: #4f5ed7;
    color: #ffffff !important;
    border: none;
    border-radius: 10px;
    padding: 11px 18px;
    font-size: 14px;
    font-weight: 700;
    min-height: 45px;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background: #3949c4;
    color: #ffffff !important;
    border: none;
    transform: translateY(-1px);
    box-shadow: 0 5px 14px rgba(79, 94, 215, 0.2);
}

/* ---------- RESULT ---------- */

.result-positive {
    background: #eaf8f0;
    border: 1px solid #a7e3bd;
    border-radius: 16px;
    padding: 23px;
}

.result-negative {
    background: #fff0ef;
    border: 1px solid #f2b9b4;
    border-radius: 16px;
    padding: 23px;
}

.result-label {
    font-size: 27px;
    font-weight: 800;
    margin-bottom: 5px;
}

.result-positive .result-label {
    color: #087443;
}

.result-negative .result-label {
    color: #bd342c;
}

.result-subtitle {
    color: #475569;
    font-size: 13px;
}

.result-number {
    font-size: 35px;
    font-weight: 800;
    color: #172033;
    margin-top: 10px;
}

/* ---------- METRICS ---------- */

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e1e6ef;
    border-radius: 13px;
    padding: 17px;
}

[data-testid="stMetricLabel"] {
    color: #526078 !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #172033 !important;
    font-weight: 800 !important;
}

/* ---------- TABS ---------- */

.stTabs [data-baseweb="tab-list"] {
    background: #e9edf5;
    padding: 5px;
    border-radius: 12px;
    gap: 5px;
}

.stTabs [data-baseweb="tab"] {
    color: #526078;
    font-weight: 700;
    border-radius: 9px;
    padding: 10px 18px;
}

.stTabs [aria-selected="true"] {
    background: #ffffff !important;
    color: #3949c4 !important;
}

/* ---------- TEXT ---------- */

h1, h2, h3, h4 {
    color: #172033 !important;
    font-family: 'Manrope', sans-serif !important;
}

p, li {
    color: #475569;
}

.small-label {
    color: #64748b;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.info-box {
    background: #ffffff;
    border: 1px solid #e1e6ef;
    border-radius: 13px;
    padding: 17px;
    height: 100%;
}

.info-box h4 {
    color: #172033 !important;
    font-size: 15px;
    margin-bottom: 8px;
}

.info-box p {
    color: #526078;
    font-size: 13px;
    line-height: 1.6;
}

/* ---------- FOOTER ---------- */

.footer {
    border-top: 1px solid #e1e6ef;
    margin-top: 50px;
    padding-top: 20px;
    color: #778398;
    font-size: 12px;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# LOAD MODEL
# ==========================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# ==========================================================
# PREPROCESSING
# Must match training notebook
# ==========================================================

def clean_text(text):
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ==========================================================
# PREDICTION
# ==========================================================

def predict_sentiment(review, model):

    cleaned_review = clean_text(review)

    if not cleaned_review:
        raise ValueError("Please enter a valid review.")

    prediction = int(model.predict([cleaned_review])[0])

    probabilities = model.predict_proba([cleaned_review])[0]
    classes = list(model.classes_)

    negative_probability = float(probabilities[classes.index(0)])
    positive_probability = float(probabilities[classes.index(1)])

    confidence = max(positive_probability, negative_probability)

    return {
        "sentiment": "Positive" if prediction == 1 else "Negative",
        "confidence": confidence,
        "positive": positive_probability,
        "negative": negative_probability
    }


# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.markdown(
        '<div class="sidebar-brand">✦ ReviewSense</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sidebar-subtitle">AI-powered review intelligence</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown(
        '<div class="sidebar-section">WORKSPACE</div>',
        unsafe_allow_html=True
    )

    page = st.radio(
        "Navigation",
        [
            "Analyze Review",
            "Sample Reviews",
            "Model Information"
        ],
        label_visibility="collapsed"
    )

    st.markdown(
        '<div class="sidebar-section">MODEL DETAILS</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="sidebar-info">
        <div class="sidebar-info-title">Machine Learning Model</div>
        <div class="sidebar-info-text">
            Algorithm: Logistic Regression<br>
            Features: TF-IDF<br>
            Task: Binary Classification<br>
            Framework: Scikit-learn
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.caption("CODOMAX · MACHINE LEARNING PROJECT")


# ==========================================================
# MODEL CHECK
# ==========================================================

if not MODEL_PATH.exists():

    st.error(
        "Model file not found. Place "
        "amazon_review_sentiment_model.joblib "
        "in the same folder as app.py."
    )

    st.stop()

try:
    model = load_model()

except Exception as error:

    st.error(f"Model loading failed: {error}")

    st.info(
        "Check that the local scikit-learn version matches "
        "the version used in Google Colab."
    )

    st.stop()


# ==========================================================
# COMMON HEADER
# ==========================================================

st.markdown(
    '<div class="top-label">CUSTOMER EXPERIENCE ANALYTICS</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-heading">Understand what customers really think.</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="main-description">Analyze product reviews using Natural Language Processing and Machine Learning. Discover whether customer feedback is positive or negative.</div>',
    unsafe_allow_html=True
)


# ==========================================================
# PAGE 1: ANALYZE REVIEW
# ==========================================================

if page == "Analyze Review":

    left, right = st.columns([1.5, 1], gap="large")

    with left:

        st.markdown("""
        <div class="white-card">
            <div class="card-title">✍️ Enter a product review</div>
            <div class="card-description">
                Paste a customer review below. Our trained model
                will analyze its sentiment.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.write("")

        with st.form("review_form"):

            review = st.text_area(
                "Review text",
                placeholder="Example: The product quality is excellent. It arrived on time and works perfectly. Very happy with my purchase!",
                height=190
            )

            submitted = st.form_submit_button(
                "✦  Analyze Sentiment",
                use_container_width=True
            )

        if submitted:

            if not review.strip():

                st.warning("Please enter a review first.")

            else:

                try:

                    with st.spinner("Analyzing customer sentiment..."):
                        result = predict_sentiment(review, model)

                    st.session_state["last_result"] = result
                    st.session_state["last_review"] = review

                except Exception as error:

                    st.error(f"Prediction failed: {error}")

    with right:

        st.markdown("""
        <div class="white-card">
            <div class="card-title">How it works</div>
            <div class="card-description">
                Your review passes through five simple stages.
            </div>
            <br>
            <div class="info-box">
                <h4>01 · Text Processing</h4>
                <p>Clean and normalize the submitted review.</p>
            </div>
            <br>
            <div class="info-box">
                <h4>02 · Feature Extraction</h4>
                <p>Convert text into numerical TF-IDF features.</p>
            </div>
            <br>
            <div class="info-box">
                <h4>03 · Classification</h4>
                <p>Logistic Regression predicts the sentiment.</p>
            </div>
            <br>
            <div class="info-box">
                <h4>04 · Results</h4>
                <p>Display sentiment and predicted probabilities.</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # RESULT SECTION

    if "last_result" in st.session_state:

        result = st.session_state["last_result"]

        st.write("")
        st.divider()

        st.markdown("### Analysis Results")

        if result["sentiment"] == "Positive":

            st.markdown(f"""
            <div class="result-positive">
                <div class="small-label">PREDICTED SENTIMENT</div>
                <div class="result-label">● Positive Review</div>
                <div class="result-subtitle">
                    The model classified this review as positive.
                </div>
                <div class="result-number">
                    {result['confidence'] * 100:.2f}%
                </div>
                <div class="result-subtitle">Prediction confidence</div>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div class="result-negative">
                <div class="small-label">PREDICTED SENTIMENT</div>
                <div class="result-label">● Negative Review</div>
                <div class="result-subtitle">
                    The model classified this review as negative.
                </div>
                <div class="result-number">
                    {result['confidence'] * 100:.2f}%
                </div>
                <div class="result-subtitle">Prediction confidence</div>
            </div>
            """, unsafe_allow_html=True)

        st.write("")

        metric1, metric2 = st.columns(2)

        with metric1:
            st.metric(
                "Positive probability",
                f"{result['positive'] * 100:.2f}%"
            )

        with metric2:
            st.metric(
                "Negative probability",
                f"{result['negative'] * 100:.2f}%"
            )

        st.write("")

        st.markdown("#### Sentiment probability breakdown")

        st.progress(
            result["positive"],
            text=f"Positive · {result['positive'] * 100:.2f}%"
        )

        st.progress(
            result["negative"],
            text=f"Negative · {result['negative'] * 100:.2f}%"
        )

        st.caption(
            "Probabilities are model estimates, not guarantees of correctness."
        )


# ==========================================================
# PAGE 2: SAMPLE REVIEWS
# ==========================================================

elif page == "Sample Reviews":

    st.markdown("### Test the model")

    st.markdown(
        '<div class="main-description">Explore how the model classifies different customer experiences.</div>',
        unsafe_allow_html=True
    )

    examples = [
        (
            "Excellent quality",
            "The product is amazing. Excellent quality, great value "
            "for money and I absolutely love it!",
            "Positive"
        ),
        (
            "Poor experience",
            "Very disappointed with this purchase. The product "
            "stopped working after one day.",
            "Negative"
        ),
        (
            "Happy customer",
            "I am very happy with this purchase. The quality is "
            "fantastic and delivery was quick.",
            "Positive"
        ),
        (
            "Damaged product",
            "Terrible quality. The product arrived damaged and "
            "customer service was disappointing.",
            "Negative"
        )
    ]

    for i in range(0, len(examples), 2):

        columns = st.columns(2, gap="large")

        for j in range(2):

            title, review_text, expected = examples[i + j]

            with columns[j]:

                with st.container(border=True):

                    st.markdown(f"#### {title}")

                    st.write(review_text)

                    st.caption(f"Expected example sentiment: {expected}")

                    if st.button(
                        "Analyze this review →",
                        key=f"example_{i+j}",
                        use_container_width=True
                    ):

                        try:

                            result = predict_sentiment(review_text, model)

                            if result["sentiment"] == "Positive":
                                st.success(
                                    f"Positive · {result['confidence'] * 100:.2f}% confidence"
                                )
                            else:
                                st.error(
                                    f"Negative · {result['confidence'] * 100:.2f}% confidence"
                                )

                        except Exception as error:

                            st.error(str(error))


# ==========================================================
# PAGE 3: MODEL INFORMATION
# ==========================================================

elif page == "Model Information":

    st.markdown("### Behind the intelligence")

    st.markdown("""
    This project uses Natural Language Processing and supervised
    Machine Learning to identify the sentiment expressed in
    Amazon Fine Food Reviews.
    """)

    st.write("")

    columns = st.columns(3)

    information = [
        ("01", "Dataset", "Amazon Fine Food Reviews"),
        ("02", "Vectorization", "TF-IDF with unigrams and bigrams"),
        ("03", "Classifier", "Logistic Regression")
    ]

    for column, (number, title, description) in zip(columns, information):

        with column:

            st.markdown(f"""
            <div class="info-box">
                <div class="small-label">{number}</div>
                <h4>{title}</h4>
                <p>{description}</p>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    st.markdown("### Model workflow")

    workflow = [
        ("01", "Data Collection", "Load the Amazon Fine Food Reviews dataset."),
        ("02", "Data Preparation", "Remove unnecessary content and clean review text."),
        ("03", "Sentiment Labels", "Use 1–2 star ratings as negative and 4–5 as positive; exclude 3-star reviews."),
        ("04", "Feature Engineering", "Use TF-IDF to transform text into numerical features."),
        ("05", "Model Training", "Train a Logistic Regression classifier."),
        ("06", "Evaluation", "Evaluate using accuracy, precision, recall, F1-score and a confusion matrix.")
    ]

    for number, title, description in workflow:

        st.markdown(f"""
        <div class="info-box" style="margin-bottom: 12px;">
            <div class="small-label">STEP {number}</div>
            <h4>{title}</h4>
            <p>{description}</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### Technology stack")

    st.write(
        "Python · Pandas · NumPy · Scikit-learn · TF-IDF · "
        "Logistic Regression · Streamlit · Joblib"
    )

    st.warning(
        "Dataset limitation: the model was trained on historical "
        "Amazon Fine Food Reviews. Its performance may differ on "
        "reviews from other product categories or modern customer data. "
        "The rating-derived labels are proxy sentiment labels."
    )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("""
<div class="footer">
    <b>ReviewSense</b> &nbsp;·&nbsp; AI-Powered Sentiment Analysis
    <br><br>
    Built with Python, Scikit-learn and Streamlit
</div>
""", unsafe_allow_html=True)
