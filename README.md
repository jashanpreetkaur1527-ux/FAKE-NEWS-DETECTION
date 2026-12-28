<div align="center">

# 🧭 TruthLens AI

### Look beyond the headlines.

An intelligent fake news detection system that uses **Machine Learning** and **Natural Language Processing** to classify a news article as **REAL** or **FAKE**, with a probability.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-0A66C2)
![Project](https://img.shields.io/badge/Academic-ML%20Project-6E56CF)

</div>

---

## 📖 Table of Contents

- [About the Project](#-about-the-project)
- [Features](#-features)
- [Screenshots](#-screenshots)
- [How It Works](#-how-it-works)
- [Dataset](#-dataset)
- [Model and Results](#-model-and-results)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 📌 About the Project

Fake news spreads faster than people can verify it. **TruthLens AI** is a machine learning project that reads the text of a news article and estimates whether its language patterns look like **real** or **fake** news.

The model is trained on about **45,000 labelled news articles**. Text is cleaned with an NLP pipeline, converted into numbers with **TF-IDF**, and classified by a **Random Forest** model. The trained model is served through an interactive **Streamlit** web app, so anyone can paste an article and get a prediction instantly.

> ⚠️ **Disclaimer:** TruthLens AI is an academic ML classifier, not an independent fact-checking service. It estimates from language patterns and cannot verify whether a claim is true. Always verify important news from trusted sources.

---

## ✨ Features

- 📰 **News analyzer:** paste a headline and full article to get a REAL or FAKE prediction.
- 📊 **Probability insights:** see how confident the model is, not just the label.
- ⚡ **Instant prediction:** the trained model and vectorizer are saved, so results appear in seconds.
- 🧪 **Sample articles:** two built-in sample articles and a Clear button for quick testing.
- 🔢 **Live text statistics:** word count, character count and approximate reading time.
- 🗂️ **Session history:** a tab to review the analyses made in the current session.
- 🧠 **About the model:** a tab explaining how the classifier works.
- 🏆 **Model performance panel:** accuracy, precision, recall and F1-score shown in the sidebar.
- 🌙 **Modern dark interface:** custom-styled Streamlit layout.

---

## 📸 Screenshots

<p align="center">
  <img src="screenshots.pdf" alt="TruthLens AI home screen showing model architecture, performance metrics and the news analyzer" width="520">
</p>

<!--
After you take new screenshots, save them in the screenshots/ folder and uncomment these lines:

<p align="center">
  <img src="screenshots/result_fake.png" alt="TruthLens AI predicting a FAKE article" width="45%">
  <img src="screenshots/result_real.png" alt="TruthLens AI predicting a REAL article" width="45%">
</p>
-->

---

## ⚙️ How It Works

The project has two stages: **training** (done once in the notebook) and **prediction** (done by the app every time).

### 1. Training pipeline (`demo.ipynb`)

```mermaid
flowchart LR
    A["Fake.csv + True.csv"] --> B["Merge, label and shuffle"]
    B --> C["Text preprocessing"]
    C --> D["TF-IDF features"]
    D --> E["Train/test split (80/20)"]
    E --> F["Train and compare 4 models"]
    F --> G["Evaluate on test set"]
    G --> H["Save Random Forest model and vectorizer"]
```

### 2. Prediction pipeline (`app.py`)

```mermaid
flowchart LR
    U["User pastes a news article"] --> P["Same text preprocessing"]
    P --> V["Saved TF-IDF vectorizer"]
    V --> M["Saved Random Forest model"]
    M --> R["REAL or FAKE with probability"]
```

### Text preprocessing

Raw news text is cleaned step by step before it reaches the model:

1. Convert to lowercase
2. Remove URLs
3. Remove punctuation
4. Remove digits
5. Tokenize into words (NLTK)
6. Remove English stop-words (NLTK)
7. Join the remaining words back into one clean string

### Feature extraction (TF-IDF)

Computers cannot read words, so the cleaned text is converted into numbers using **TF-IDF** (Term Frequency × Inverse Document Frequency). A word gets a high score when it appears often in one article but is rare across all articles.

| Setting | Value |
|---|---|
| `max_features` | 3000 |
| `min_df` | 5 |
| `ngram_range` | (1, 2): single words and two-word phrases |

---

## 🗃️ Dataset

| File | Articles | Label |
|---|---|---|
| `Fake.csv` | 23,481 | 0 (Fake) |
| `True.csv` | 21,417 | 1 (Real) |
| **Total** | **44,898** | |

- **Columns:** `title`, `text`, `subject`, `date`. A `label` column is added during preprocessing.
- The two classes are fairly balanced (about 52.3% fake and 47.7% real).
- The model is trained on the `text` column only.
- The data is split **80% training (35,918 articles) and 20% testing (8,980 articles)** with `random_state=42`.
- Place both CSV files inside the `data/` folder.

<!-- TODO: add the dataset source / credit link here -->

---

## 🏆 Model and Results

Four classifiers were trained and compared on the same TF-IDF features. All scores are measured on the held-out test set of 8,980 articles.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | 97.37% | 97.02% | 97.47% | 97.24% |
| K-Nearest Neighbors | 71.65% | 91.52% | 44.50% | 59.88% |
| **Random Forest (used in the app)** | **99.65%** | **99.60%** | **99.67%** | **99.64%** |
| Neural Network (MLP) | 98.98% | 98.97% | 98.88% | 98.92% |

**Random Forest** scored highest and is the model used by the Streamlit app.

---

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| Language | Python |
| Data handling | Pandas, NumPy |
| NLP | NLTK (tokenization, stop-words), TF-IDF |
| Machine learning | scikit-learn (Random Forest, Logistic Regression, KNN, MLP) |
| Visualization | Matplotlib, Seaborn |
| Experiment | Gensim (Word2Vec, tried in the notebook only) |
| Model saving | Pickle |
| Web app | Streamlit |
| Development | Jupyter Notebook |

---

## 📁 Project Structure

```
Fake_News_Project/
├── app.py              # Streamlit web application (TruthLens AI)
├── demo.ipynb          # Notebook: EDA, preprocessing, TF-IDF, training and evaluation
├── check_models.py     # Helper script for checking the saved model files
├── data/               # Fake.csv and True.csv
├── models/             # Saved model and TF-IDF vectorizer (pickle files)
├── screenshots/        # Images used in this README
├── requirements.txt    # Python dependencies
└── .gitignore
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.x
- `pip`

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repository-name>.git
cd <your-repository-name>

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the NLTK data used for text cleaning
python -m nltk.downloader punkt punkt_tab stopwords
```

### Prepare the data and model

1. Put `Fake.csv` and `True.csv` inside the `data/` folder.
2. If the `models/` folder does not already contain the saved model and vectorizer, open `demo.ipynb` and run all cells. This trains the models and saves the files into `models/`.

> 💡 The saved model must be loaded with the **same scikit-learn version** that created it. If you get an unpickling error, reinstall the versions listed in `requirements.txt` or re-run the notebook.

### Run the app

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

### Using the app

1. Open the **News Analyzer** tab.
2. Paste a full news article (headline and body), or click one of the **Insert sample article** buttons.
3. Click **Analyze with TruthLens**.
4. Read the REAL / FAKE result and its probability.
5. Check the **Session History** tab to review earlier analyses.

---

## ⚠️ Limitations

- The model learns the **writing patterns** of its training data, not the truth of a claim. A real article written in a very different style can be misclassified, which I observed during manual testing.
- Trained on **English** news only, and the dataset is dominated by political and world news.
- Full articles work better than short headlines, because the model has more text to evaluate.
- The preprocessing step removes digits, so numbers in an article are ignored.
- It does not check sources or facts, so predictions are estimates and not proof.

---

## 🔮 Future Improvements

- Try transformer models such as BERT for better language understanding.
- Test on newer and more varied news datasets, and add support for more languages.
- Highlight the words that influenced each prediction (explainability).
- Add source credibility or fact-check signals.
- Fit the TF-IDF vectorizer on the training split only, using a scikit-learn `Pipeline`, for stricter evaluation.
- Deploy the app online, for example on Streamlit Community Cloud.

---

## 👩‍💻 Author

**Jashanpreet Kaur**
B.Tech Computer Science and Engineering (AI & ML)
State Institute of Engineering and Technology (SIET), Nilokheri

 

---

<div align="center">

If you found this project useful, please consider giving it a ⭐

</div>
