import tkinter as tk
from tkinter import messagebox
import os
import sys

# Check required libraries
required_libraries = [
    "pandas", "torch", "transformers", "pygame", "numpy"
]

# Function to check if required libraries are installed
def check_libraries():
    missing_libraries = []
    for lib in required_libraries:
        try:
            __import__(lib)
        except ImportError:
            missing_libraries.append(lib)
    
    if missing_libraries:
        return False, missing_libraries
    return True, []

# Function to attempt installing missing libraries
def install_libraries(libraries):
    import subprocess
    import sys
    
    messagebox.showinfo(
        "Installing Dependencies", 
        f"Attempting to install missing libraries: {', '.join(libraries)}\n"
        "This may take a few minutes. Please wait..."
    )
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install"] + libraries)
        return True
    except subprocess.CalledProcessError:
        return False

# Check for required files
def check_required_files():
    required_files = [
        "best_genre_classifier.pth",
        "genre_mlb.pkl",
        "translated_summaries_fixed.csv"
    ]
    
    required_folders = [
        "tokenizer",
        "audio"
    ]
    
    missing_files = [f for f in required_files if not os.path.exists(f)]
    missing_folders = [f for f in required_folders if not os.path.exists(f)]
    
    return missing_files, missing_folders

def main():
    # Check required libraries
    libraries_ok, missing_libs = check_libraries()
    
    if not libraries_ok:
        response = messagebox.askyesno(
            "Missing Dependencies", 
            f"The following libraries are required but not installed:\n"
            f"{', '.join(missing_libs)}\n\n"
            "Would you like to install them now?"
        )
        
        if response:
            success = install_libraries(missing_libs)
            if not success:
                messagebox.showerror(
                    "Installation Failed",
                    "Failed to install required libraries. Please install them manually:\n"
                    f"pip install {' '.join(missing_libs)}"
                )
                return
        else:
            messagebox.showerror(
                "Missing Dependencies",
                "Cannot continue without required libraries."
            )
            return
    
    # Check required files
    missing_files, missing_folders = check_required_files()
    
    if missing_files or missing_folders:
        warning_message = "The following required files/folders are missing:\n"
        
        if missing_files:
            warning_message += f"\nFiles: {', '.join(missing_files)}"
        
        if missing_folders:
            warning_message += f"\nFolders: {', '.join(missing_folders)}"
        
        warning_message += "\n\nSome functionality may be limited."
        
        messagebox.showwarning("Missing Files", warning_message)
    
    # Now we can import our GUI class from the main module
    try:
        from application import FilmceptionApp
        
        root = tk.Tk()
        app = FilmceptionApp(root)
        root.mainloop()
    except Exception as e:
        messagebox.showerror("Error", f"An error occurred while starting the application:\n{e}")

if __name__ == "__main__":
    main()