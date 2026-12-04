import re
import nltk
import joblib
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="IMDb Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)

# ---------------- LOAD NLTK RESOURCES ----------------
@st.cache_resource
def load_nltk_resources():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    return set(stopwords.words("english")), WordNetLemmatizer()

stop_words, lemmatizer = load_nltk_resources()

# Match the preprocessing used when training the uploaded model.
def preprocess_text(review):
    review = review.lower()
    review = re.sub(r"[^a-zA-Z\s]", "", review)
    words = review.split()
    words = [word for word in words if word not in stop_words]
    words = [lemmatizer.lemmatize(word) for word in words]
    return " ".join(words)

# ---------------- LOAD TRAINED FILES ----------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("sentiment_model(1).pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

try:
    model, tfidf = load_artifacts()
except FileNotFoundError as e:
    st.error(
        f"Could not find {e.filename}. Keep app.py, sentiment_model(1).pkl, "
        "and tfidf_vectorizer.pkl in the same folder."
    )
    st.stop()
except Exception as e:
    st.error(f"Could not load the model files: {e}")
    st.stop()

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827 0%, #182b45 55%, #243b55 100%);
    color: #f8fafc;
}
.main .block-container {
    max-width: 850px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}
.hero {
    padding: 28px 30px;
    border: 1px solid rgba(255,255,255,.15);
    border-radius: 22px;
    background: rgba(255,255,255,.08);
    text-align: center;
    margin-bottom: 22px;
}
.hero h1 {
    color: #ffffff;
    font-size: 2.25rem;
    margin-bottom: 8px;
}
.hero p {
    color: #cbd5e1;
    font-size: 1.02rem;
    margin: 0;
}
.stTextArea textarea {
    background: #f8fafc !important;
    color: #111827 !important;
    border-radius: 12px !important;
}
.stButton > button {
    width: 100%;
    border: 0;
    border-radius: 12px;
    padding: 0.75rem 1rem;
    color: white;
    font-weight: 700;
    background: linear-gradient(90deg, #7c3aed, #2563eb);
}
.stButton > button:hover {
    border: 0;
    color: white;
    filter: brightness(1.12);
}
.result {
    padding: 20px;
    border-radius: 16px;
    background: rgba(255,255,255,.09);
    border: 1px solid rgba(255,255,255,.16);
    margin-top: 18px;
}
.footer {
    text-align: center;
    color: #94a3b8;
    font-size: .85rem;
    margin-top: 35px;
}
label, .stMarkdown, p {
    color: #e2e8f0;
}
</style>
""", unsafe_allow_html=True)

# ---------------- APP UI ----------------
st.markdown("""
<div class="hero">
    <h1>🎬 IMDb Sentiment Analyzer</h1>
    <p>Discover whether a movie review expresses a positive or negative opinion.</p>
</div>
""", unsafe_allow_html=True)

st.write("### Enter your movie review")
review = st.text_area(
    "Movie review",
    placeholder="Example: The movie was fantastic. The acting and story were excellent!",
    height=170,
    label_visibility="collapsed"
)

if st.button("Analyze Sentiment"):
    if not review.strip():
        st.warning("Please enter a movie review first.")
    else:
        cleaned_review = preprocess_text(review)
        if not cleaned_review.strip():
            st.warning("Please enter a review containing meaningful words.")
        else:
            review_vector = tfidf.transform([cleaned_review])
            prediction = model.predict(review_vector)[0]

            # The uploaded classifier uses the labels 'negative' and 'positive'.
            sentiment = str(prediction).lower()
            if sentiment == "positive":
                st.markdown(
                    '<div class="result"><h2>😊 Positive Review</h2>'
                    '<p>The model predicts that this review expresses a positive sentiment.</p></div>',
                    unsafe_allow_html=True
                )
            elif sentiment == "negative":
                st.markdown(
                    '<div class="result"><h2>☹️ Negative Review</h2>'
                    '<p>The model predicts that this review expresses a negative sentiment.</p></div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f'<div class="result"><h2>Prediction: {prediction}</h2></div>',
                    unsafe_allow_html=True
                )

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(review_vector)[0]
                classes = model.classes_
                confidence = max(probabilities) * 100
                st.metric("Model confidence", f"{confidence:.2f}%")
                st.caption("Confidence is the model's predicted probability, not a guarantee.")

st.markdown(
    '<div class="footer">Built with Python • Scikit-learn • TF-IDF • Streamlit</div>',
    unsafe_allow_html=True
)
