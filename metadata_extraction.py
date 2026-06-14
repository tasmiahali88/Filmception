import pandas as pd
import ast

# Load the TSV file
metadata = pd.read_csv('movie.metadata.tsv', sep='\t', header=None)

# Assign column names (based on CMU Movie Summary Corpus documentation)
metadata.columns = [
    'movie_id', 'freebase_id', 'movie_name', 'release_date',
    'revenue', 'runtime', 'languages', 'countries', 'genres'
]

# Extract only movie_id and genres
genre_data = metadata[['movie_id', 'genres']].copy()

# Convert the genres string to a dictionary (safe eval)
def extract_genres(genre_str):
    try:
        genre_dict = ast.literal_eval(genre_str)
        return list(genre_dict.values())  # Extract genre names
    except:
        return []  # Return empty list if parsing fails

# Apply extraction
genre_data['genre_list'] = genre_data['genres'].apply(extract_genres)

# Drop the original raw genre string
genre_data = genre_data.drop(columns='genres')

# Save extracted genre list
genre_data.to_csv('movie_genres.csv', index=False)

print("Genre extraction complete. Output saved to 'movie_genres.csv'.")
