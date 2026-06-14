# 🎬 Filmception

An AI-powered multilingual movie summary translator and genre classifier.

Built as part of **CS Artificial Intelligence – Spring 2025 Semester Project** at FAST-NUCES, Department of Cyber Security.

---

## 📖 About

Filmception is an interactive, menu-driven system that processes movie summaries to:
- Translate them into multiple languages (Arabic, Urdu, Korean)
- Convert translated summaries into audio for playback
- Predict movie genres using a trained machine learning model

---

## ✨ Features

### 🧹 Data Preprocessing
- Deep cleaning of movie summaries (lowercasing, punctuation removal, stopword removal)
- Tokenization and lemmatization
- Genre extraction from CMU Movie Summary metadata
- Multi-label genre formatting (a movie can belong to multiple genres)
- Final cleaned dataset generation with Movie ID, summary, and genres

### 🌍 Text Translation & Audio Conversion
- Translates movie summaries into **Arabic**, **Urdu**, and **Korean**
- Converts translated summaries to audio using Text-to-Speech (TTS)
- 50+ movie summaries translated, converted, and saved as audio files
- Menu-based audio playback by language selection

### 🤖 Genre Prediction Model
- Multi-label classification model trained on the CMU Movie Summary dataset
- Feature extraction using TF-IDF / word embeddings
- Model architectures explored: Logistic Regression, Random Forest, LSTM / Transformer-based
- Evaluation metrics: Accuracy, Precision, Recall, F1-Score
- Confusion matrix visualization for training and test sets

### 🖥️ Interactive Menu System
- User inputs a movie summary
- Option 1: Translate and convert to audio in selected language
- Option 2: Predict genre(s) of the movie based on the summary
- Smooth user experience with error handling

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python |
| Translation | Google Translate / MarianMT (Hugging Face) |
| Text-to-Speech | gTTS / pyttsx3 |
| ML Models | Scikit-learn, PyTorch |
| Feature Extraction | TF-IDF, Word Embeddings |
| Dataset | CMU Movie Summary Dataset (Kaggle) |

---

## 🗂️ Project Structure

```
Filmception/
│
├── main.py                        # Main menu-based interactive system
├── app.py                         # Application entry point
├── application.py                 # Core application logic
│
├── summary_extraction_cleaning.py # Data preprocessing and cleaning
├── metadata_extraction.py         # Genre extraction from metadata
├── train_test_split.py            # Train/test split logic
│
├── text_translation.py            # Translation into Arabic, Urdu, Korean
├── audio_translation.py           # Text-to-Speech audio conversion
│
├── genre_prediction.py            # Genre prediction using ML model
├── model_training.ipynb           # Model training notebook
├── merged_script.py               # Combined pipeline script
│
├── confusion_matrices.png         # Confusion matrix visualization
├── training_history.png           # Model training history plot
│
└── .gitignore
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.8+
- pip

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/tasmiahali88/Filmception.git
   cd Filmception
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset**
   - Download from [Kaggle - CMU Movie Summary Dataset](https://www.kaggle.com/datasets/msafi04/movies-genre-dataset-cmu-moviesummary)
   - Place `plot_summaries.txt` and `movie.metadata.tsv` in the project folder

4. **Run the system**
   ```bash
   python main.py
   ```

---

## 📊 Model Evaluation

The genre prediction model was evaluated using:
- **Accuracy** — overall classification accuracy
- **Precision, Recall, F1-Score** — per-genre performance
- **Confusion Matrix** — for both training and test sets

---

## 📁 Dataset

**CMU Movie Summary Dataset** — available on Kaggle:
[https://www.kaggle.com/datasets/msafi04/movies-genre-dataset-cmu-moviesummary](https://www.kaggle.com/datasets/msafi04/movies-genre-dataset-cmu-moviesummary)

> Note: Large data files (CSVs, model weights, audio files) are not included in this repository due to size constraints. Please download the dataset separately and run the preprocessing scripts to generate them.

---

## 👥 Group Members

This project was done in pairs as part of the AI course semester project.

---

## ⚠️ Note

This project was developed for academic purposes at **National University of Computing and Emerging Sciences (FAST-NUCES)**, Department of Cyber Security, as part of the Artificial Intelligence course (Spring 2025).
