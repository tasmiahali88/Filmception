import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from skmultilearn.model_selection import iterative_train_test_split

# 1. Load data
df = pd.read_csv('final_cleaned_movie_data.csv')

# 2. Binarize genres
mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(df['genre_list'].str.split('|'))

# 3. Filter out rare genres (appear < 20 times)
label_counts = np.sum(Y, axis=0)
keep_indices = np.where(label_counts >= 20)[0]
Y = Y[:, keep_indices]
mlb.classes_ = mlb.classes_[keep_indices]  # update class labels

# 4. TF-IDF features
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2), min_df=5)
X = vectorizer.fit_transform(df['cleaned_summary'])

# 5. Iterative train-test split (preserves label distribution)
X = X.astype(np.float32)  # required by scikit-multilearn
X_train, Y_train, X_test, Y_test = iterative_train_test_split(X, Y, test_size=0.2)

# 6. Train baseline model
model = OneVsRestClassifier(LogisticRegression(max_iter=1000))
model.fit(X_train, Y_train)

# 7. Predict & evaluate
Y_pred = model.predict(X_test)
precision, recall, f1, _ = precision_recall_fscore_support(Y_test, Y_pred, average='micro')
accuracy = accuracy_score(Y_test, Y_pred)
print(f"Accuracy: {accuracy:.3f}, Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")
