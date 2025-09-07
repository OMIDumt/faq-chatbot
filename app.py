# app.py
import streamlit as st
import json
from transformers import AutoTokenizer, AutoModel
import torch
from sklearn.metrics.pairwise import cosine_similarity

# Load model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)

# Load FAQ data
with open("faq_data.json", "r") as f:
    faq_data = json.load(f)

faq_questions = [item["question"] for item in faq_data]
faq_answers = [item["answer"] for item in faq_data]

# Function to encode text
def encode(texts):
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        embeddings = model(**inputs).last_hidden_state.mean(dim=1)
    return embeddings

# Precompute FAQ embeddings
faq_embeddings = encode(faq_questions)

# Find best match
def get_answer(user_query):
    query_embedding = encode([user_query])
    similarities = cosine_similarity(query_embedding, faq_embeddings)[0]
    best_idx = similarities.argmax()
    return faq_answers[best_idx], faq_questions[best_idx], similarities[best_idx]

# Streamlit app
st.title("🤖 FAQ Chatbot")
st.write("Ask me anything about our services!")

user_query = st.text_input("Your question:")

if user_query:
    answer, matched_q, score = get_answer(user_query)
    st.markdown(f"**Answer:** {answer}")
    st.markdown(f"_(Matched FAQ: '{matched_q}' with score {score:.2f})_")
