import logging
# Suppress Streamlit context warnings
logging.getLogger('streamlit').setLevel(logging.ERROR)
logging.getLogger('streamlit.runtime.scriptrunner').setLevel(logging.ERROR)

import os
import streamlit as st
import torch
from transformers import DistilBertTokenizer, DistilBertModel
import torch.nn as nn
import numpy as np
import pickle
from gtts import gTTS
import tempfile

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

@st.cache_resource
# Cache heavy resources: model, tokenizer, binarizer
def load_model(model_path: str, mlb_path: str):
    class GenreClassifier(nn.Module):
        def __init__(self, n_classes: int, dropout: float = 0.3):
            super().__init__()
            self.distilbert = DistilBertModel.from_pretrained(
                'distilbert-base-uncased', local_files_only=True
            )
            self.pre_classifier = nn.Linear(768, 768)
            self.dropout = nn.Dropout(dropout)
            self.classifier = nn.Linear(768, n_classes)
            self.relu = nn.ReLU()

        def forward(self, input_ids, attention_mask):
            outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
            pooled = outputs.last_hidden_state[:, 0]
            x = self.relu(self.pre_classifier(pooled))
            x = self.dropout(x)
            return self.classifier(x)

    # Load multi-label binarizer
    with open(mlb_path, 'rb') as f:
        mlb = pickle.load(f)

    # Load tokenizer from standard Hugging Face cache
    tokenizer = DistilBertTokenizer.from_pretrained(
        'distilbert-base-uncased', local_files_only=True
    )

    # Initialize and load model weights
    model = GenreClassifier(n_classes=len(mlb.classes_)).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    return model, tokenizer, mlb

# Load resources once
model, tokenizer, mlb = load_model(
    model_path='best_genre_classifier.pth',
    mlb_path='genre_mlb.pkl'
)

# Genre prediction helper
def predict_genre(summary: str, model: nn.Module, tokenizer, mlb, threshold: float = 0.5):
    encoding = tokenizer(
        summary,
        add_special_tokens=True,
        max_length=256,
        return_attention_mask=True,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    input_ids = encoding['input_ids'].to(DEVICE)
    attention_mask = encoding['attention_mask'].to(DEVICE)
    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probs = torch.sigmoid(logits).cpu().numpy()[0]
    indices = np.where(probs >= threshold)[0]
    genres = mlb.classes_[indices]
    return genres, probs[indices]

# Streamlit UI configuration
st.set_page_config(page_title="🎬 Movie Summary Audio & Genre Classifier")
st.title("🎬 Movie Summary Audio & Genre Classifier")

summary = st.text_area("Enter the movie summary:", height=200)
action = st.selectbox("Choose an action:", ["Convert Summary to Audio", "Predict Genre"])

if summary:
    if action == "Convert Summary to Audio":
        lang = st.selectbox("Select language for audio:", ['en', 'es', 'fr', 'de', 'it'])
        if st.button("Generate & Play Audio"):
            tts = gTTS(text=summary, lang=lang)
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp:
                tts.save(tmp.name)
                st.audio(tmp.name)
            os.remove(tmp.name)
    else:
        threshold = st.slider("Probability threshold", 0.0, 1.0, 0.5)
        if st.button("Classify Genres"):
            genres, probs = predict_genre(summary, model, tokenizer, mlb, threshold)
            if not len(genres):
                st.warning("No genres predicted. Try lowering the threshold.")
            else:
                st.markdown("**Predicted Genres:**")
                for g, p in zip(genres, probs):
                    st.write(f"- {g}: {p:.2f}")

# Sidebar instructions
st.sidebar.markdown("---")
st.sidebar.header("Instructions")
st.sidebar.write("1. Enter or paste a movie summary.")
st.sidebar.write("2. Select audio conversion to listen to text in your language.")
st.sidebar.write("3. Select genre prediction to classify the movie.")
