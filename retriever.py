"""BM25 search over short text notes (standard library only)."""

from collections import Counter
from math import log
import json
from pathlib import Path
import re




def tokenize(text):
    return re.findall(r"\w+", text.lower().replace("ё", "е"))

def load_seed_notes(path=None):
    if path is None:
        path = Path(__file__).with_name("notes.json")
    with open(path, encoding="utf-8-sig") as file:
        messages = json.load(file)
    return {f"seed-{i:02d}": message for i, message in enumerate(messages, 1)}


def search(query, documents, k=3, k1=1.5, b=0.75):
    """Вернуть топ-к положительных результатов BM25"""
    if not documents or k <= 0:
        return []

    terms = sorted(set(tokenize(query)))
    if not terms:
        return []

    tokenized = {doc_id: tokenize(text) for doc_id, text in documents.items()}
    counts = {doc_id: Counter(tokens) for doc_id, tokens in tokenized.items()}
    lengths = {doc_id: len(tokens) for doc_id, tokens in tokenized.items()}
    n = len(documents)
    avg_len = sum(lengths.values()) / n or 1
    idf = {}

    for term in terms:
        df = sum(term in counter for counter in counts.values())
        idf[term] = log(1 + (n - df + 0.5) / (df + 0.5))

    results = []
    for doc_id, counter in counts.items():
        score = 0.0
        for term in terms:
            tf = counter[term]
            if tf:
                norm = k1 * (1 - b + b * lengths[doc_id] / avg_len)
                score += idf[term] * tf * (k1 + 1) / (tf + norm)
        if score > 0:
            results.append({"id": doc_id, "text": documents[doc_id], "score": score})

    return sorted(results, key=lambda hit: (-hit["score"], hit["id"]))[:k]
