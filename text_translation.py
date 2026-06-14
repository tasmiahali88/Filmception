import pandas as pd
from transformers import MarianMTModel, MarianTokenizer
from tqdm import tqdm

# 🌐 Map each language to its correct Hugging Face MarianMT model
model_map = {
    'arabic': 'Helsinki-NLP/opus-mt-en-ar',       # English → Arabic :contentReference[oaicite:0]{index=0}
    'urdu':   'Helsinki-NLP/opus-mt-en-ur',       # English → Urdu :contentReference[oaicite:1]{index=1}
    'korean': 'Helsinki-NLP/opus-mt-tc-big-en-ko' # English → Korean :contentReference[oaicite:2]{index=2}
}

def load_model(model_name):
    """
    Load MarianMT tokenizer and model from Hugging Face.
    No authentication/token needed for these public models.
    """
    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model     = MarianMTModel.from_pretrained(model_name)
    return model, tokenizer

def translate_marian(text, model, tokenizer):
    """
    Translate `text` using the provided `model` and `tokenizer`.
    """
    batch = tokenizer([text], return_tensors="pt", padding=True, truncation=True)
    gen   = model.generate(**batch, max_length=512)
    return tokenizer.decode(gen[0], skip_special_tokens=True)

# 📥 Load your pre-cleaned dataset (must contain column 'cleaned_summary')
df = pd.read_csv('final_cleaned_movie_data.csv')
if 'cleaned_summary' not in df.columns:
    raise KeyError("Dataset must have a 'cleaned_summary' column.")

# ➕ Prepare output columns
for lang in model_map:
    df[f'summary_{lang}'] = ''

# 🔄 Preload all models/tokenizers once
models, tokenizers = {}, {}
for lang, hf_model in model_map.items():
    print(f"Loading {lang.title()} model: {hf_model}")
    models[lang], tokenizers[lang] = load_model(hf_model)

# 🏃‍♂️ Translate only the first 50 summaries
for idx in tqdm(range(min(50, len(df))), desc="Translating"):
    text = df.at[idx, 'cleaned_summary']
    if not isinstance(text, str) or not text.strip():
        continue
    for lang in model_map:
        try:
            df.at[idx, f'summary_{lang}'] = translate_marian(
                text, models[lang], tokenizers[lang]
            )
        except Exception as e:
            print(f"Error at row {idx} for {lang}: {e}")
            df.at[idx, f'summary_{lang}'] = "Translation Failed"

# Save to new CSV
out_file = 'translated_movie_data_marian.csv'
df.to_csv(out_file, index=False)
print(f"✔ Translations done. Saved to '{out_file}'.")
