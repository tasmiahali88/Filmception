import pandas as pd
from skmultilearn.model_selection import iterative_train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

# Load the cleaned dataset
df = pd.read_csv('final_cleaned_movie_data.csv')

# Separate features and labels
X = df[['movie_id', 'cleaned_summary']]  # Features
y = df['genre_list'].apply(eval)         # Convert genre string to list

# Binarize genres (multi-label binarization)
mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(y)

# Convert cleaned_summary to numpy array for stratified splitting
X_array = X.values

# Perform iterative stratified split (80% train, 20% test)
X_train, y_train, X_test, y_test = iterative_train_test_split(X_array, Y, test_size=0.2)

# Convert back to DataFrames
train_df = pd.DataFrame(X_train, columns=['movie_id', 'cleaned_summary'])
train_df['genre_list'] = mlb.inverse_transform(y_train)

test_df = pd.DataFrame(X_test, columns=['movie_id', 'cleaned_summary'])
test_df['genre_list'] = mlb.inverse_transform(y_test)

# Save to CSV
train_df.to_csv('train_data.csv', index=False)
test_df.to_csv('test_data.csv', index=False)

print("Train-test split complete. Files saved as 'train_data.csv' and 'test_data.csv'.")
