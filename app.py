from pathlib import Path
from datetime import datetime
import pickle
import re
import string

import nltk
import pandas as pd
import plotly.express as px
import streamlit as st

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


# ========================= PAGE CONFIG =========================

st.set_page_config(
    page_title="TRUTHLENS AI | News Intelligence",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ========================= FILE PATHS =========================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "rf_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"


# ========================= MODEL METRICS =========================

MODEL_METRICS = {
    "Accuracy": 99.65,
    "Precision": 99.60,
    "Recall": 99.67,
    "F1-score": 99.64
}


# ========================= LOAD MODEL =========================

@st.cache_resource(show_spinner="Loading Random Forest model...")
def load_artifacts():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(f"Vectorizer not found: {VECTORIZER_PATH}")

    with open(MODEL_PATH, "rb") as f:
        classifier = pickle.load(f)

    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    if not hasattr(classifier, "predict"):
        raise TypeError("Invalid classification model.")

    if not hasattr(classifier, "predict_proba"):
        raise TypeError("Model does not support predict_proba().")

    if not hasattr(classifier, "classes_"):
        raise TypeError("Model class labels are missing.")

    if not hasattr(vectorizer, "transform"):
        raise TypeError("Invalid TF-IDF vectorizer.")

    labels = {int(x) for x in classifier.classes_}

    if labels != {0, 1}:
        raise ValueError("Model must contain classes 0 and 1.")

    return classifier, vectorizer


# ========================= LOAD LANGUAGE RESOURCES =========================

@st.cache_resource(show_spinner="Preparing language resources...")
def load_stop_words():

    for package in ("stopwords", "punkt", "punkt_tab"):
        success = nltk.download(package, quiet=True)

        if not success:
            raise RuntimeError(f"Could not download NLTK resource: {package}")

    return set(stopwords.words("english"))


try:
    model, vectorizer = load_artifacts()
    STOP_WORDS = load_stop_words()

except Exception as exc:

    st.error("TRUTHLENS could not load its model or language resources.")
    st.code(str(exc))

    st.info(
        "Check that app.py is beside a models folder containing "
        "rf_model.pkl and tfidf_vectorizer.pkl. "
        "Check your internet connection for the first NLTK download."
    )

    st.stop()


# ========================= TEXT PREPROCESSING =========================

def clean_text(text: str) -> str:

    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Remove numbers
    text = re.sub(r"\d+", "", text)

    # Tokenize the text
    tokens = word_tokenize(text)

    # Remove stopwords
    tokens = [
        word for word in tokens
        if word not in STOP_WORDS
    ]

    return " ".join(tokens)


# ========================= NEWS ANALYSIS =========================

def analyze_article(article: str) -> dict:

    cleaned = clean_text(article)

    if not cleaned.strip():
        raise ValueError(
            "No usable words found. Please enter another article."
        )

    # Convert text into TF-IDF features
    matrix = vectorizer.transform([cleaned])

    if matrix.nnz == 0:
        raise ValueError(
            "The model could not recognise the article's words. "
            "Try a longer article."
        )

    # Random Forest prediction
    predicted = int(model.predict(matrix)[0])

    # Get prediction probabilities
    probabilities = model.predict_proba(matrix)[0]

    class_index = {
        int(label): i
        for i, label in enumerate(model.classes_)
    }

    fake_p = float(probabilities[class_index[0]]) * 100
    real_p = float(probabilities[class_index[1]]) * 100

    # Article statistics
    words = re.findall(r"\b[\w'-]+\b", article)

    unique_words = set(
        word.lower() for word in words
    )

    return {
        "prediction": "REAL NEWS" if predicted == 1 else "FAKE NEWS",

        "is_real": predicted == 1,

        "confidence": real_p if predicted == 1 else fake_p,

        "real_probability": real_p,

        "fake_probability": fake_p,

        "word_count": len(words),

        "character_count": len(article),

        "unique_words": len(unique_words),

        "reading_time": max(1, round(len(words) / 200)) if words else 0,

        "cleaned_text": cleaned
    }


# ========================= DESIGN =========================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    color-scheme: dark;
}

.stApp {
    background:
    radial-gradient(circle at 8% 0%, #172c50 0, transparent 28%),
    radial-gradient(circle at 92% 8%, #30204d 0, transparent 25%),
    #080d19;

    color: #edf3ff;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#111d33,#0b1221);
    border-right: 1px solid #263650;
}

.block-container {
    max-width: 1250px;
    padding-top: 1.8rem;
    padding-bottom: 3rem;
}

.hero {
    padding: 2.4rem;
    border-radius: 25px;
    border: 1px solid #344766;

    background: linear-gradient(
        120deg,
        rgba(25,52,91,.96),
        rgba(45,34,82,.93)
    );

    box-shadow: 0 18px 55px #0005;
    margin-bottom: 1.3rem;
}

.eyebrow {
    color: #9cc8ff;
    font-size: .75rem;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero h1 {
    font-family: 'Space Grotesk', sans-serif;
    color: #fff;
    font-size: clamp(2.3rem,5vw,3.8rem);
    letter-spacing: -1.8px;
    margin: .5rem 0;
}

.hero p {
    color: #c8d5e8;
    font-size: 1.03rem;
    max-width: 760px;
    margin: 0;
}

.pill {
    display: inline-block;
    margin: 17px 7px 0 0;
    padding: 7px 12px;
    border: 1px solid #59749a;
    border-radius: 30px;
    color: #dceaff;
    background: #ffffff0d;
    font-size: .78rem;
}

.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    color: #f5f8ff;
    margin: .5rem 0;
}

.subtle {
    color: #9eafc8;
    font-size: .9rem;
}

[data-testid="stMetric"] {
    background: #ffffff09;
    border: 1px solid #ffffff18;
    border-radius: 15px;
    padding: 14px 16px;
}

.stTextArea textarea {
    background: #0e1728 !important;
    color: #f4f7ff !important;
    border: 1px solid #3b506e !important;
    border-radius: 14px !important;
    line-height: 1.65 !important;
}

.stTextArea textarea:focus {
    border-color: #72aaff !important;
    box-shadow: 0 0 0 1px #72aaff !important;
}

.stButton>button,
[data-testid="stFormSubmitButton"]>button,
.stDownloadButton>button {
    border-radius: 12px;
    min-height: 2.8rem;
    font-weight: 700;
    border: 1px solid #405879;
    transition: .2s;
}

.stButton>button:hover,
.stDownloadButton>button:hover {
    border-color: #8bbcff;
    transform: translateY(-1px);
}

[data-testid="stFormSubmitButton"]>button {
    background: linear-gradient(90deg,#2563eb,#7651d5);
    color: white;
    border: 0;
}

.result-card {
    padding: 1.35rem 1.5rem;
    border-radius: 18px;
    margin: .6rem 0 1rem;
    border: 1px solid;
}

.real {
    background: #0b3a3140;
    border-color: #34d39988;
}

.fake {
    background: #4a1d2940;
    border-color: #fb718588;
}

.result-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.8rem;
    font-weight: 700;
    margin: 0;
}

.real .result-name {
    color: #6ee7b7;
}

.fake .result-name {
    color: #fda4af;
}

.result-caption {
    color: #c4d0e2;
    margin: .25rem 0 0;
}

.info-panel {
    padding: 1rem 1.2rem;
    border-radius: 14px;
    background: #ffffff08;
    border: 1px solid #ffffff17;
}

.footer {
    color: #8293ad;
    text-align: center;
    font-size: .82rem;
    padding-top: 1.5rem;
}

</style>
""", unsafe_allow_html=True)


# ========================= SESSION STATE =========================

for key, default in {
    "article_text": "",
    "latest": None,
    "history": []
}.items():

    if key not in st.session_state:
        st.session_state[key] = default


# ========================= SIDEBAR =========================

with st.sidebar:

    st.markdown("# 🧭 TRUTHLENS AI")

    st.caption("INTELLIGENT NEWS VERIFICATION")

    st.markdown("---")

    st.markdown("### ⚙️ Model Architecture")

    st.write("**Algorithm** · Random Forest")

    st.write("**Text features** · TF-IDF")

    st.write("**Language** · English")

    st.write("**Classes** · Real / Fake")

    st.markdown("---")

    st.markdown("### 🏆 Model Performance")

    for name, value in MODEL_METRICS.items():

        st.metric(name, f"{value:.2f}%")

    st.caption(
        "Verify these metrics against the evaluation of "
        "the exact saved Random Forest model."
    )

    st.markdown("---")

    st.markdown("### 👩‍💻 Project Credits")

    st.write("**Developer:** Jashanpreet Kaur")

    st.write("**Institute:** SIET Nilokheri")

    st.markdown("---")

    st.caption(
        "This is an academic ML classifier, "
        "not an independent fact-checking service."
    )


# ========================= HERO SECTION =========================

 
# ========================= HERO SECTION =========================

with st.container(border=True):

    st.caption("✦  NATURAL LANGUAGE PROCESSING  |  MACHINE LEARNING")

    st.title("🧭 TRUTHLENS AI")

    st.subheader("Look Beyond the Headlines.")

    st.write(
        "An intelligent news classification system that uses "
        "Machine Learning and Natural Language Processing "
        "to analyse news articles and identify patterns "
        "associated with real and fake news."
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("🔍 **Smart Analysis**")
        st.caption("Intelligent text processing")

    with col2:
        st.markdown("⚡ **Instant Prediction**")
        st.caption("Fast ML classification")

    with col3:
        st.markdown("📊 **Probability Insights**")
        st.caption("Real vs Fake analysis")

st.write("")

# ========================= TOP DASHBOARD =========================

h1, h2, h3, h4 = st.columns(4)

h1.metric(
    "Detection engine",
    "ONLINE",
    help="The saved model and vectorizer loaded successfully."
)

h2.metric("ML Algorithm", "Random Forest")

h3.metric("Feature Method", "TF-IDF")

h4.metric(
    "Analyses this session",
    len(st.session_state.history)
)


# ========================= TABS =========================

analyze_tab, history_tab, model_tab = st.tabs([
    "🔎 NEWS ANALYZER",
    "🗂️ SESSION HISTORY",
    "🧠 ABOUT THE MODEL"
])


# ========================= NEWS ANALYZER =========================

with analyze_tab:

    st.markdown(
        '<div class="section-title">Analyze a news article</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtle">Paste the article text below. '
        'A complete article generally gives the model more text '
        'to evaluate than a headline alone.</div>',
        unsafe_allow_html=True
    )

    example_a, example_b, clear = st.columns([1, 1, 0.8])

    with example_a:

        if st.button("📄 Insert sample article A", use_container_width=True):

            st.session_state.article_text = (
                "The national weather department published its weekly "
                "bulletin on Monday. The report summarises rainfall "
                "observations, temperature patterns and information "
                "collected from monitoring stations. Officials said "
                "the data would be available through the department's "
                "public website."
            )

            st.session_state.latest = None

    with example_b:

        if st.button("🧪 Insert sample article B", use_container_width=True):

            st.session_state.article_text = (
                "A viral post claims that researchers have discovered "
                "a secret sound that can stop human ageing completely. "
                "The post does not identify the researchers, name a "
                "university, link to a scientific paper or provide "
                "verifiable evidence for the extraordinary claim."
            )

            st.session_state.latest = None

    with clear:

        if st.button("✕ Clear", use_container_width=True):

            st.session_state.article_text = ""
            st.session_state.latest = None

    with st.form("analysis_form"):

        article = st.text_area(
            "ARTICLE CONTENT",
            key="article_text",
            height=260,
            placeholder="Paste the headline and full news article here...",
            help="Avoid entering personal information."
        )

        wc = len(re.findall(r"\b[\w'-]+\b", article))

        st.caption(
            f"{wc:,} words · {len(article):,} characters · "
            f"Approx. {max(1, round(wc/200)) if wc else 0} min reading time"
        )

        submitted = st.form_submit_button(
            "✦ ANALYZE WITH TRUTHLENS",
            use_container_width=True
        )

    if submitted:

        if len(article.strip()) < 40:

            st.warning(
                "Please enter a longer article "
                "(at least 40 characters) for analysis."
            )

            st.session_state.latest = None

        else:

            try:

                with st.spinner(
                    "Extracting text features and generating prediction..."
                ):

                    result = analyze_article(article)

                result["timestamp"] = datetime.now().strftime(
                    "%d %b %Y, %I:%M:%S %p"
                )

                result["article_preview"] = (
                    article.strip().replace("\n", " ")[:180]
                )

                st.session_state.latest = result

                st.session_state.history.insert(0, result.copy())

                st.session_state.history = (
                    st.session_state.history[:30]
                )

            except Exception as exc:

                st.session_state.latest = None

                st.error(
                    "Analysis failed. Check the article text "
                    "and model resources."
                )

                st.code(str(exc))

    # ========================= DISPLAY RESULTS =========================

    result = st.session_state.latest

    if result:

        st.markdown("---")

        st.markdown(
            '<div class="section-title">Analysis Report</div>',
            unsafe_allow_html=True
        )

        result_class = "real" if result["is_real"] else "fake"

        icon = "🟢" if result["is_real"] else "🔴"

        explanation = (
            "The model found language patterns more closely "
            "associated with its REAL class."
            if result["is_real"]
            else
            "The model found language patterns more closely "
            "associated with its FAKE class."
        )

        st.markdown(
            f"""
            <div class="result-card {result_class}">
                <p class="result-name">
                    {icon} {result["prediction"]}
                </p>

                <p class="result-caption">
                    {explanation}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Prediction score",
            f"{result['confidence']:.2f}%"
        )

        c2.metric(
            "Real probability",
            f"{result['real_probability']:.2f}%"
        )

        c3.metric(
            "Fake probability",
            f"{result['fake_probability']:.2f}%"
        )

        c4.metric(
            "Words analysed",
            f"{result['word_count']:,}"
        )

        # Probability chart

        chart_data = pd.DataFrame({
            "Class": ["Real news", "Fake news"],
            "Probability": [
                result["real_probability"],
                result["fake_probability"]
            ]
        })

        fig = px.bar(
            chart_data,
            x="Class",
            y="Probability",
            color="Class",
            text=chart_data["Probability"].map(
                lambda x: f"{x:.1f}%"
            ),
            color_discrete_map={
                "Real news": "#34d399",
                "Fake news": "#fb7185"
            },
            range_y=[0, 110]
        )

        fig.update_layout(
            template="plotly_dark",
            height=330,
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=25, b=10),
            yaxis_title="Model probability (%)",
            xaxis_title=""
        )

        fig.update_traces(textposition="outside")

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False}
        )

        # Article insights

        st.markdown("#### Article Insights")

        a, b, c, d = st.columns(4)

        a.metric(
            "Characters",
            f"{result['character_count']:,}"
        )

        b.metric(
            "Unique words",
            f"{result['unique_words']:,}"
        )

        c.metric(
            "Reading time",
            f"{result['reading_time']} min"
        )

        diversity = (
            result["unique_words"] / result["word_count"] * 100
            if result["word_count"]
            else 0
        )

        d.metric(
            "Vocabulary variety",
            f"{diversity:.1f}%"
        )

        st.warning(
            "Important: A high model probability is not proof that "
            "a story is true or false. The classifier detects patterns "
            "learned from its training dataset. It does not independently "
            "verify sources, dates, authors or claims. Check important "
            "stories against reliable independent sources."
        )

        with st.expander("View the cleaned text used by the model"):

            st.write(result["cleaned_text"])


# ========================= SESSION HISTORY =========================

with history_tab:

    st.markdown(
        '<div class="section-title">Your recent analyses</div>',
        unsafe_allow_html=True
    )

    history = st.session_state.history

    if not history:

        st.info(
            "No analyses yet. Run your first article "
            "from the News Analyzer tab."
        )

    else:

        history_df = pd.DataFrame([
            {
                "Time": x["timestamp"],
                "Prediction": x["prediction"],
                "Score (%)": round(x["confidence"], 2),
                "Words": x["word_count"],
                "Article preview": x["article_preview"]
            }
            for x in history
        ])

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇ Download history as CSV",
            history_df.to_csv(index=False).encode("utf-8"),
            file_name="truthlens_analysis_history.csv",
            mime="text/csv"
        )

        if st.button("Clear session history"):

            st.session_state.history = []
            st.session_state.latest = None

            st.rerun()


# ========================= ABOUT THE MODEL =========================

with model_tab:

    st.markdown(
        '<div class="section-title">How TRUTHLENS works</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-panel">

        <b>1. Input Article</b><br>
        <span class="subtle">
        The user provides a news headline or article.
        </span>

        <br><br>

        <b>2. Text Preprocessing</b><br>
        <span class="subtle">
        Text is lowercased, URLs, punctuation and digits are removed.
        Tokens are created and English stopwords are filtered.
        </span>

        <br><br>

        <b>3. TF-IDF Feature Extraction</b><br>
        <span class="subtle">
        The text is converted into numerical features that
        represent the importance of words in the article.
        </span>

        <br><br>

        <b>4. Random Forest Classification</b><br>
        <span class="subtle">
        The trained Random Forest classifier predicts one
        of two classes: 0 = Fake News, 1 = Real News.
        </span>

        <br><br>

        <b>5. Prediction Probabilities</b><br>
        <span class="subtle">
        The interface displays the model's estimated
        probabilities for both classes.
        </span>

    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Reported Evaluation Metrics")

    metrics_df = pd.DataFrame({
        "Metric": list(MODEL_METRICS.keys()),
        "Value (%)": list(MODEL_METRICS.values())
    })

    st.dataframe(
        metrics_df,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Verify these values against the evaluation results "
        "for the exact Random Forest model saved in rf_model.pkl."
    )


# ========================= FOOTER =========================

st.markdown("""
<div class="footer">

    TRUTHLENS AI · Developed by Jashanpreet Kaur
    · State Institute of Engineering and Technology, Nilokheri

    <br>

    Academic Machine Learning Project
    · Predictions should be independently verified

</div>
""", unsafe_allow_html=True)
