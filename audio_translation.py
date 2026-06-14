import os
import pandas as pd
from gtts import gTTS
from tqdm import tqdm

# Load translated DataFrame
df = pd.read_csv('translated_summaries_fixed.csv')

# Map columns → ISO language codes
LANG_COL_MAP = {
    'english': ('cleaned_summary', 'en'),
    'arabic':  ('summary_arabic',    'ar'),
    'urdu':    ('summary_urdu',      'ur'),
    'korean':  ('summary_korean',    'ko'),
}

# Create language folders under 'audio/'
for lang in LANG_COL_MAP:
    os.makedirs(f"audio/{lang}", exist_ok=True)

# Generate MP3s for only the first 50 summaries
for lang, (col, code) in LANG_COL_MAP.items():
    desc = f"Audio → {lang}"
    # Use .head(50) to restrict to first 50 rows
    for idx, text in tqdm(df[col].head(50).items(), desc=desc):
        if not isinstance(text, str) or not text.strip():
            continue
        out_file = f"audio/{lang}/{idx}.mp3"
        if os.path.exists(out_file):
            continue  # skip if already done
        try:
            tts = gTTS(text, lang=code)
            tts.save(out_file)  # saves as MP3
        except Exception as e:
            print(f"⚠️ Failed {lang}#{idx}: {e}")

print("✅ Audio files generated for the first 50 summaries.")
