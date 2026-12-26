"""Lightweight local summarization and passage retrieval."""
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .documents import Chunk, Page


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def summarize(pages: list[Page], count: int = 6) -> list[str]:
    """Rank sentences by TF-IDF centrality and penalize redundancy."""
    items = [s for p in pages for s in sentences(p.text)]
    items = list(dict.fromkeys(items))
    if len(items) <= count:
        return items
    # Bound the matrix work for long documents.
    items = items[:1500]
    try:
        matrix = TfidfVectorizer(stop_words="english", max_features=12000).fit_transform(items)
    except ValueError:
        return items[:count]
    centroid = np.asarray(matrix.mean(axis=0))
    relevance = cosine_similarity(matrix, centroid).ravel()
    selected = []
    remaining = set(range(len(items)))
    while remaining and len(selected) < count:
        def rank(i):
            redundancy = max((float(matrix[i].multiply(matrix[j]).sum()) for j in selected), default=0.0)
            return 0.75 * relevance[i] - 0.25 * redundancy
        best = max(remaining, key=rank)
        selected.append(best)
        remaining.remove(best)
    return [items[i] for i in sorted(selected)]


def retrieve(query: str, chunks: list[Chunk], k: int = 4) -> list[tuple[Chunk, float]]:
    if not query.strip() or not chunks:
        return []
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([c.text for c in chunks])
        scores = cosine_similarity(vectorizer.transform([query]), matrix).ravel()
    except ValueError:
        return []
    indices = np.argsort(-scores, kind="stable")[:k]
    return [(chunks[i], float(scores[i])) for i in indices if scores[i] > 0]


def extract_answer(query: str, matches: list[tuple[Chunk, float]], limit: int = 4):
    candidates = [(chunk.page, s) for chunk, _ in matches for s in sentences(chunk.text)]
    candidates = list(dict.fromkeys(candidates))
    if not candidates:
        return []
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([s for _, s in candidates])
        scores = cosine_similarity(vectorizer.transform([query]), matrix).ravel()
    except ValueError:
        return []
    return [candidates[i] for i in np.argsort(-scores, kind="stable")[:limit] if scores[i] > 0]
