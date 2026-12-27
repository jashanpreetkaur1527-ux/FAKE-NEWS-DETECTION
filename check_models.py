import pickle
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

files = [
    BASE_DIR / "models" / "rf_model.pkl",
    BASE_DIR / "models" / "tfidf_vectorizer.pkl"
]

for file in files:

    print("\nChecking:", file.name)

    if not file.exists():
        print("File not found!")
        continue

    print("File size:", file.stat().st_size, "bytes")

    try:
        with open(file, "rb") as f:
            obj = pickle.load(f)

        print("Successfully loaded!")
        print("Object type:", type(obj))

    except Exception as e:
        print("ERROR:", e)