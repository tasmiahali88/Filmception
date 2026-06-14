import pandas as pd

# Load the cleaned summaries and genres
summaries = pd.read_csv('cleaned_plot_summaries.csv')
genres = pd.read_csv('movie_genres.csv')

# Convert movie_id columns to string for consistent merge
summaries['movie_id'] = summaries['movie_id'].astype(str)
genres['movie_id'] = genres['movie_id'].astype(str)

# Merge on movie_id
merged = pd.merge(summaries, genres, on='movie_id')

# Drop rows with empty genre lists (optional)
merged = merged[merged['genre_list'].map(len) > 0]

# Save final cleaned dataset
merged.to_csv('final_cleaned_movie_data.csv', index=False)

print("Final merged dataset created as 'final_cleaned_movie_data.csv'.")
