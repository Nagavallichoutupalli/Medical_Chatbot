import streamlit as st
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Download NLTK resources (only first time)
nltk.download("punkt", quiet=True)
nltk.download("stopwords", quiet=True)

#2 Dataset loading

df = pd.read_csv("clean_medical_dataset.csv")
total_records = len(df)

# -----------------------------
# 3.NLTK Text Preprocessing
# -----------------------------
stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    text = text.lower()
    words = word_tokenize(text)
    words = [word for word in words if word.isalnum() and word not in stop_words]
    return " ".join(words)

# -----------------------------
# 4.Feature Selection
# -----------------------------

questions = df["short_question"]
answers = df["short_answer"]

# Text Preprocessing
questions = questions.astype(str).apply(preprocess_text)
answers = answers.astype(str)


#5.Data Encoding (TF-IDF)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions)


# 6.Data Preparation
input_questions = questions
output_answers = answers

# -----------------------------
# UI Design
# -----------------------------
st.markdown("""
<style>
.main{
    background-color:#f5f9ff;
}

h1{
    color:#0066cc;
    text-align:center;
}
</style>
""", unsafe_allow_html=True)

st.markdown("### 👨‍⚕️ Welcome to AI-Powered Medical Assistant")
st.title("🩺 AI Medical Assistant")
st.subheader("Medical Question Answering System using NLP")

st.info("""
👋 Welcome to AI Medical Assistant

Ask questions about:
✔ Cancer
✔ Diabetes
✔ Thyroid
✔ Hepatitis
✔ Vitamin Deficiency
✔ Skin Diseases
✔ General Medical Queries
""")

st.warning(
    "⚠️ This chatbot provides informational responses only and is not a substitute for professional medical advice."
)


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:

    st.header("🏥 Medical Assistant")

    st.metric("Medical Records", total_records)

    st.markdown("---")

    st.subheader("About Project")

    st.write(
        "This chatbot uses NLTK for text preprocessing, TF-IDF Vectorization, and Cosine Similarity to retrieve the most relevant medical answers."
    )

    st.info("""
Supported Topics

• Diabetes
• Cancer
• Thyroid
• Hepatitis
• Skin Diseases
• General Medical Queries
""")

    st.success("""
💡 Daily Health Tip

Drink enough water.

Exercise regularly.

Get enough sleep.
""")

# -----------------------------
# Sample Questions
# -----------------------------
st.markdown("### Sample Questions")

st.write("""
• What is thyroid disease?

• What causes skin rash?

• Tell me about hepatitis B vaccine

• What is vitamin D?

• What are symptoms of diabetes?
""")

# -----------------------------
# User Input
# -----------------------------
user_input = st.text_input("Enter your medical question:")

bad_phrases = [
    "what is",
    "tell me about",
    "define",
    "explain",
    "information about"
]

# -----------------------------
# Similarity Matching & Response Retrieval
# -----------------------------

if user_input:

    if len(user_input.split()) < 3:
        st.error("Please ask a complete medical question.")
        st.stop()

    if user_input.lower().strip() in bad_phrases:
        st.error("Please enter a complete medical question.")
        st.stop()

    with st.spinner("🔍 Analyzing medical query..."):

        processed_input = preprocess_text(user_input)
        user_vector = vectorizer.transform([processed_input])
        similarity = cosine_similarity(user_vector, X)
        max_score = similarity.max()

    if max_score < 0.40:
        st.error("Sorry, I couldn't find a relevant answer.")

    else:

        index = similarity.argmax()
        st.success(answers.iloc[index])
        st.info("💡 If symptoms persist, please consult a healthcare professional.")

    st.markdown("---")
    st.caption("AI & Machine Learning Internship Project")


