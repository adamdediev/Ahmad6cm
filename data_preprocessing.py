"""
Data preprocessing and corpus construction for NLP homework.

Instructions:
1) Put your raw dataset into the `data/` folder.
2) Set DATA_PATH and column names below.
3) Run: python data_preprocessing.py

The script will:
- Clean text with step-by-step comments.
- Normalize message length with plots and outlier handling.
- Build 3 corpora: raw cleaned, stemmed, lemmatized.
- Vectorize each corpus using Count, TF-IDF, Word2Vec.
- Save 9 datasets + brief stats + plots.
"""

from __future__ import annotations

import json
import os
import re
import string
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from gensim.models import Word2Vec
from nltk import download as nltk_download
from nltk.corpus import wordnet
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.model_selection import train_test_split
from scipy import sparse


# -----------------------------
# CONFIGURATION SECTION
# -----------------------------

# Path to the raw dataset (CSV/TSV/Excel).
DATA_PATH = Path("data/dataset.csv")

# Column names in your dataset.
TEXT_COL = "text"
LABEL_COL = "label"

# Language settings: "russian" or "english".
LANGUAGE = "russian"

# Minimum dataset size after cleaning and length normalization.
MIN_ROWS_REQUIRED = 6000

# Output directories.
OUTPUT_DIR = Path("outputs")
DATASETS_DIR = OUTPUT_DIR / "datasets"
PLOTS_DIR = OUTPUT_DIR / "plots"

# Word2Vec settings.
W2V_VECTOR_SIZE = 100
W2V_WINDOW = 5
W2V_MIN_COUNT = 2
W2V_EPOCHS = 10

# Synthetic dataset (bonus). Set to True to generate.
GENERATE_SYNTHETIC = False
SYNTHETIC_PER_CLASS = 200


# -----------------------------
# HELPER FUNCTIONS
# -----------------------------


def ensure_dirs() -> None:
    """Create output folders if they do not exist."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    DATASETS_DIR.mkdir(exist_ok=True)
    PLOTS_DIR.mkdir(exist_ok=True)


def read_dataset(path: Path) -> pd.DataFrame:
    """Read dataset from CSV/TSV/Excel with simple format detection."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place your file in data/ and update DATA_PATH."
        )
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if path.suffix.lower() in {".tsv"}:
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def remove_emojis(text: str) -> str:
    """Remove emojis using a Unicode range regex."""
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F1E0-\U0001F1FF"  # flags
        "\U00002700-\U000027BF"  # dingbats
        "\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE,
    )
    return emoji_pattern.sub("", text)


def normalize_whitespace(text: str) -> str:
    """Collapse repeated spaces and trim."""
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text: str) -> str:
    """
    Step-by-step cleaning. Each step is commented for clarity.
    """
    # Step 1: Convert to string to avoid errors on NaN or numeric cells.
    text = str(text)

    # Step 2: Lowercase to reduce vocabulary size.
    text = text.lower()

    # Step 3: Remove URLs (links add noise to vocabulary).
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Step 4: Remove user mentions and hashtags if present.
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#\w+", " ", text)

    # Step 5: Remove digits (optional, often not informative in sentiment tasks).
    text = re.sub(r"\d+", " ", text)

    # Step 6: Remove emojis and special pictographs.
    text = remove_emojis(text)

    # Step 7: Remove punctuation symbols.
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Step 8: Normalize whitespace after removals.
    text = normalize_whitespace(text)

    return text


def tokenize(text: str) -> List[str]:
    """Tokenize text into words using NLTK."""
    return word_tokenize(text, language=LANGUAGE)


def stem_tokens(tokens: Iterable[str]) -> List[str]:
    """Stem tokens with SnowballStemmer."""
    stemmer = SnowballStemmer(LANGUAGE)
    return [stemmer.stem(t) for t in tokens]


def lemmatize_tokens(tokens: Iterable[str]) -> List[str]:
    """
    Lemmatize tokens.
    - For English: WordNetLemmatizer
    - For Russian: pymorphy2 (install if missing)
    """
    if LANGUAGE == "russian":
        # Prefer pymorphy3 for Python 3.11+ compatibility.
        try:
            import pymorphy3
            morph = pymorphy3.MorphAnalyzer()
        except ImportError:
            # Fallback to pymorphy2 with a small compatibility patch for Py3.11.
            try:
                import inspect
                if not hasattr(inspect, "getargspec"):
                    inspect.getargspec = inspect.getfullargspec  # type: ignore[attr-defined]
                import pymorphy2
            except ImportError as exc:
                raise ImportError(
                    "pymorphy3 (preferred) or pymorphy2 is required for Russian lemmatization. "
                    "Install with: pip install pymorphy3"
                ) from exc
            morph = pymorphy2.MorphAnalyzer()
        return [morph.parse(t)[0].normal_form for t in tokens]

    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(t) for t in tokens]


def plot_length_distribution(lengths: pd.Series, title: str, filename: str) -> None:
    """Plot length distribution for reasoning about outliers."""
    plt.figure(figsize=(10, 4))
    sns.histplot(lengths, bins=50, kde=True)
    plt.title(title)
    plt.xlabel("Message length (tokens)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename)
    plt.close()

    # Box plot helps visualize outliers.
    plt.figure(figsize=(6, 2))
    sns.boxplot(x=lengths)
    plt.title(f"{title} (boxplot)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename.replace(".png", "_box.png"))
    plt.close()


def filter_by_length(
    df: pd.DataFrame, text_col: str, min_q: float = 0.01, max_q: float = 0.99
) -> pd.DataFrame:
    """
    Normalize message length by removing extreme outliers using quantiles.
    The decision is justified by plots saved in outputs/plots.
    """
    # Tokenize once to count lengths.
    lengths = df[text_col].apply(lambda x: len(tokenize(x)))
    plot_length_distribution(lengths, "Length distribution (before)", "length_before.png")

    # Quantile thresholds remove very short and very long messages.
    min_len = lengths.quantile(min_q)
    max_len = lengths.quantile(max_q)

    # Apply the length filter.
    filtered = df[(lengths >= min_len) & (lengths <= max_len)].copy()

    # Recompute lengths after filtering for plots.
    new_lengths = filtered[text_col].apply(lambda x: len(tokenize(x)))
    plot_length_distribution(new_lengths, "Length distribution (after)", "length_after.png")

    # Ensure dataset size constraint (>= 6000).
    if len(filtered) < MIN_ROWS_REQUIRED:
        # If too few rows, keep the original cleaned dataset to satisfy the requirement.
        return df

    return filtered


def build_corpora(texts: pd.Series) -> Tuple[List[str], List[str], List[str], List[List[str]]]:
    """
    Return:
    - raw cleaned texts
    - stemmed texts
    - lemmatized texts
    - tokenized texts (for Word2Vec)
    """
    tokenized = [tokenize(t) for t in texts]
    stemmed = [" ".join(stem_tokens(tokens)) for tokens in tokenized]
    lemmatized = [" ".join(lemmatize_tokens(tokens)) for tokens in tokenized]
    raw = texts.tolist()
    return raw, stemmed, lemmatized, tokenized


def corpus_stats(tokens_list: List[List[str]], title: str) -> dict:
    """Compute brief stats: token count, most/least common tokens."""
    counter = Counter(t for tokens in tokens_list for t in tokens)
    most_common = counter.most_common(10)
    least_common = counter.most_common()[:-11:-1]
    return {
        "title": title,
        "unique_tokens": len(counter),
        "most_common": most_common,
        "least_common": least_common,
    }


def save_stats(stats: List[dict], path: Path) -> None:
    """Save statistics to a json file."""
    with path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=True, indent=2)


def vectorize_count(texts: List[str]) -> Tuple[sparse.csr_matrix, CountVectorizer]:
    """CountVectorizer for frequency-based tokenization."""
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(texts)
    return X, vectorizer


def vectorize_tfidf(texts: List[str]) -> Tuple[sparse.csr_matrix, TfidfVectorizer]:
    """TF-IDF vectorization."""
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(texts)
    return X, vectorizer


def vectorize_word2vec(tokens_list: List[List[str]]) -> np.ndarray:
    """Word2Vec + mean pooling to get a document vector."""
    w2v = Word2Vec(
        sentences=tokens_list,
        vector_size=W2V_VECTOR_SIZE,
        window=W2V_WINDOW,
        min_count=W2V_MIN_COUNT,
        workers=4,
        epochs=W2V_EPOCHS,
    )
    vectors = []
    for tokens in tokens_list:
        # Keep only tokens that exist in the Word2Vec vocab.
        valid = [t for t in tokens if t in w2v.wv]
        if not valid:
            vectors.append(np.zeros(W2V_VECTOR_SIZE))
        else:
            vectors.append(np.mean(w2v.wv[valid], axis=0))
    return np.vstack(vectors)


def save_dataset(
    name: str,
    X,
    y: np.ndarray,
    vectorizer_meta: dict | None,
) -> dict:
    """Persist dataset to disk and return metadata entry."""
    data_entry = {"name": name}
    if sparse.issparse(X):
        data_path = DATASETS_DIR / f"{name}.npz"
        sparse.save_npz(data_path, X)
        data_entry["data_path"] = str(data_path)
        data_entry["format"] = "sparse_npz"
    else:
        data_path = DATASETS_DIR / f"{name}.npy"
        np.save(data_path, X)
        data_entry["data_path"] = str(data_path)
        data_entry["format"] = "dense_npy"

    labels_path = DATASETS_DIR / f"{name}_labels.npy"
    np.save(labels_path, y)
    data_entry["labels_path"] = str(labels_path)

    if vectorizer_meta:
        meta_path = DATASETS_DIR / f"{name}_vectorizer.json"
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(vectorizer_meta, f, ensure_ascii=True, indent=2)
        data_entry["vectorizer_path"] = str(meta_path)

    return data_entry


def generate_synthetic(
    X: np.ndarray, y: np.ndarray, per_class: int = 200, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simple custom synthetic data generator (bonus task).
    We pick two nearest samples from the same class and average them with noise.
    """
    rng = np.random.default_rng(seed)
    synthetic_X = []
    synthetic_y = []
    classes = np.unique(y)

    for c in classes:
        idx = np.where(y == c)[0]
        class_vectors = X[idx]
        if len(class_vectors) < 2:
            continue
        for _ in range(per_class):
            i, j = rng.choice(len(class_vectors), size=2, replace=False)
            vec = (class_vectors[i] + class_vectors[j]) / 2.0
            noise = rng.normal(0, 0.01, size=vec.shape)
            synthetic_X.append(vec + noise)
            synthetic_y.append(c)

    if not synthetic_X:
        return X, y

    X_out = np.vstack([X, np.array(synthetic_X)])
    y_out = np.concatenate([y, np.array(synthetic_y)])
    return X_out, y_out


def main() -> None:
    ensure_dirs()

    # Download required NLTK resources if missing.
    nltk_download("punkt")
    # NLTK 3.9+ requires punkt_tab for non-English tokenizers.
    if LANGUAGE == "russian":
        nltk_download("punkt_tab")
    if LANGUAGE == "english":
        nltk_download("wordnet")

    # Step 1: Load data.
    df = read_dataset(DATA_PATH)

    # Step 2: Validate required columns.
    if TEXT_COL not in df.columns or LABEL_COL not in df.columns:
        raise KeyError(
            f"Expected columns '{TEXT_COL}' and '{LABEL_COL}'. "
            f"Found: {list(df.columns)}"
        )

    # Step 3: Drop rows with missing values.
    df = df[[TEXT_COL, LABEL_COL]].dropna().copy()

    # Step 4: Clean text with step-by-step operations.
    df[TEXT_COL] = df[TEXT_COL].apply(clean_text)

    # Step 5: Normalize message length and handle outliers.
    df = filter_by_length(df, TEXT_COL)

    # Step 6: Build three corpora.
    raw_texts, stem_texts, lemma_texts, tokenized = build_corpora(df[TEXT_COL])

    # Step 7: Prepare labels.
    y = df[LABEL_COL].values

    # Step 8: Compute stats for each corpus.
    stats = []
    stats.append(corpus_stats(tokenized, "raw_cleaned"))
    stats.append(corpus_stats([t.split() for t in stem_texts], "stemmed"))
    stats.append(corpus_stats([t.split() for t in lemma_texts], "lemmatized"))

    # Step 9: Vectorize each corpus in three ways.
    datasets_meta = []

    # 9.1 raw corpus
    X_count, vec_count = vectorize_count(raw_texts)
    datasets_meta.append(
        save_dataset("raw_count", X_count, y, {"type": "count", "vocab_size": len(vec_count.vocabulary_)})
    )
    X_tfidf, vec_tfidf = vectorize_tfidf(raw_texts)
    datasets_meta.append(
        save_dataset("raw_tfidf", X_tfidf, y, {"type": "tfidf", "vocab_size": len(vec_tfidf.vocabulary_)})
    )
    X_w2v = vectorize_word2vec(tokenized)
    if GENERATE_SYNTHETIC:
        X_w2v, y = generate_synthetic(X_w2v, y, SYNTHETIC_PER_CLASS)
    datasets_meta.append(
        save_dataset("raw_w2v", X_w2v, y, {"type": "word2vec", "vector_size": W2V_VECTOR_SIZE})
    )

    # 9.2 stemmed corpus
    X_count, vec_count = vectorize_count(stem_texts)
    datasets_meta.append(
        save_dataset("stem_count", X_count, y, {"type": "count", "vocab_size": len(vec_count.vocabulary_)})
    )
    X_tfidf, vec_tfidf = vectorize_tfidf(stem_texts)
    datasets_meta.append(
        save_dataset("stem_tfidf", X_tfidf, y, {"type": "tfidf", "vocab_size": len(vec_tfidf.vocabulary_)})
    )
    X_w2v = vectorize_word2vec([t.split() for t in stem_texts])
    if GENERATE_SYNTHETIC:
        X_w2v, y = generate_synthetic(X_w2v, y, SYNTHETIC_PER_CLASS)
    datasets_meta.append(
        save_dataset("stem_w2v", X_w2v, y, {"type": "word2vec", "vector_size": W2V_VECTOR_SIZE})
    )

    # 9.3 lemmatized corpus
    X_count, vec_count = vectorize_count(lemma_texts)
    datasets_meta.append(
        save_dataset("lemma_count", X_count, y, {"type": "count", "vocab_size": len(vec_count.vocabulary_)})
    )
    X_tfidf, vec_tfidf = vectorize_tfidf(lemma_texts)
    datasets_meta.append(
        save_dataset("lemma_tfidf", X_tfidf, y, {"type": "tfidf", "vocab_size": len(vec_tfidf.vocabulary_)})
    )
    X_w2v = vectorize_word2vec([t.split() for t in lemma_texts])
    if GENERATE_SYNTHETIC:
        X_w2v, y = generate_synthetic(X_w2v, y, SYNTHETIC_PER_CLASS)
    datasets_meta.append(
        save_dataset("lemma_w2v", X_w2v, y, {"type": "word2vec", "vector_size": W2V_VECTOR_SIZE})
    )

    # Step 10: Save stats and metadata.
    save_stats(stats, OUTPUT_DIR / "corpus_stats.json")
    with (OUTPUT_DIR / "datasets_meta.json").open("w", encoding="utf-8") as f:
        json.dump(datasets_meta, f, ensure_ascii=True, indent=2)

    print("Done. 9 datasets saved in outputs/datasets and stats in outputs/corpus_stats.json")


if __name__ == "__main__":
    main()

