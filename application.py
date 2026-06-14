import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import difflib
import os
import pygame
import threading

# Load the translations
translations_df = pd.read_csv("translated_summaries_fixed.csv")

# Clean summaries
translations_df["cleaned_plot_summaries"] = translations_df["cleaned_summary"].str.strip().str.lower()

# Supported languages
LANGUAGES = ["English", "Urdu", "Punjabi", "Pashto", "Sindhi"]
AUDIO_PATH = "audio_files"

# Initialize pygame mixer for audio
pygame.mixer.init()

class Application(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Genre Prediction and Translation App")
        self.geometry("900x600")
        self.resizable(False, False)

        self.create_widgets()
        self.current_audio_thread = None

    def create_widgets(self):
        self.input_label = tk.Label(self, text="Enter Summary:", font=("Helvetica", 14))
        self.input_label.pack(pady=10)

        self.summary_entry = tk.Text(self, height=5, width=80, font=("Helvetica", 12))
        self.summary_entry.pack()

        self.predict_button = tk.Button(self, text="Predict Genre", command=self.predict_genre, font=("Helvetica", 12))
        self.predict_button.pack(pady=10)

        self.genre_label = tk.Label(self, text="Predicted Genre: ", font=("Helvetica", 14, "bold"))
        self.genre_label.pack(pady=10)

        self.translation_label = tk.Label(self, text="Translations:", font=("Helvetica", 14))
        self.translation_label.pack(pady=10)

        self.translation_tabs = ttk.Notebook(self)
        self.translation_tabs.pack(pady=10, expand=True)

        self.translation_textboxes = {}
        self.audio_buttons = {}

        for lang in LANGUAGES:
            frame = ttk.Frame(self.translation_tabs)
            self.translation_tabs.add(frame, text=lang)

            text_widget = tk.Text(frame, height=10, width=80, font=("Helvetica", 12), wrap=tk.WORD)
            text_widget.pack(padx=10, pady=10)
            self.translation_textboxes[lang] = text_widget

            audio_button = tk.Button(frame, text=f"Play {lang} Audio", command=lambda l=lang: self.play_audio(l))
            audio_button.pack(pady=5)
            self.audio_buttons[lang] = audio_button

        self.status_var = tk.StringVar()
        self.status_label = tk.Label(self, textvariable=self.status_var, font=("Helvetica", 10), fg="green")
        self.status_label.pack(pady=5)

    def predict_genre(self):
        summary = self.summary_entry.get("1.0", tk.END).strip().lower()
        if not summary:
            messagebox.showwarning("Input Error", "Please enter a summary.")
            return

        matches = difflib.get_close_matches(summary, translations_df['cleaned_summary'], n=1, cutoff=0.1)
        if matches:
            closest_match = translations_df[translations_df['cleaned_summary'] == matches[0]].iloc[0]
            predicted_genre = closest_match['genre']
        else:
            predicted_genre = "Unknown"

        self.genre_label.config(text=f"Predicted Genre: {predicted_genre}")
        self.display_translation(summary)

    def display_translation(self, summary):
        matches = difflib.get_close_matches(summary, translations_df['cleaned_summary'], n=1, cutoff=0.1)
        if matches:
            closest_match = translations_df[translations_df['cleaned_summary'] == matches[0]].iloc[0]
        else:
            closest_match = None

        for lang in LANGUAGES:
            column_name = f"{lang.lower()}_translation"
            if closest_match is not None and column_name in closest_match:
                translation = closest_match[column_name]
            else:
                translation = "Translation not available."

            self.translation_textboxes[lang].delete("1.0", tk.END)
            self.translation_textboxes[lang].insert(tk.END, translation)

    def play_audio(self, language):
        summary = self.summary_entry.get("1.0", tk.END).strip().lower()
        if not summary:
            messagebox.showwarning("Input Error", "Please enter a summary.")
            return

        matches = difflib.get_close_matches(summary, translations_df['cleaned_summary'], n=1, cutoff=0.1)
        if matches:
            closest_idx = translations_df[translations_df['cleaned_summary'] == matches[0]].index[0]
        else:
            closest_idx = None

        if closest_idx is not None:
            audio_file = f"{AUDIO_PATH}/{language}/{closest_idx}.mp3"
            if os.path.exists(audio_file):
                self.stop_audio()

                def play_sound():
                    pygame.mixer.music.load(audio_file)
                    pygame.mixer.music.play()

                threading.Thread(target=play_sound, daemon=True).start()
                self.status_var.set(f"Playing {language} audio...")
            else:
                messagebox.showerror("Error", f"Audio file not found: {audio_file}")
        else:
            messagebox.showerror("Error", "No matching summary found for audio.")

    def stop_audio(self):
        pygame.mixer.music.stop()

if __name__ == "__main__":
    app = Application()
    app.mainloop()
