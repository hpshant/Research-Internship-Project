"""Optional local transformer models. Imports are lazy for lightweight hosting."""
from functools import lru_cache

import numpy as np

from .documents import Chunk


@lru_cache(maxsize=1)
def embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def semantic_retrieve(query: str, chunks: list[Chunk], k: int = 4):
    model = embedding_model()
    vectors = model.encode([c.text for c in chunks], normalize_embeddings=True)
    query_vector = model.encode([query], normalize_embeddings=True)[0]
    scores = np.asarray(vectors) @ query_vector
    return [(chunks[i], float(scores[i])) for i in np.argsort(-scores)[:k] if scores[i] >= 0.35]


@lru_cache(maxsize=1)
def generation_model():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    model.eval()
    return tokenizer, model


def generate_answer(query: str, context: str) -> str:
    import torch
    tokenizer, model = generation_model()
    prompt = (
        "Answer the question using only the document excerpts. "
        "If the answer is absent, say so.\n"
        f"Question: {query}\nExcerpts: {context}\nAnswer:"
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=160, do_sample=False)
    return tokenizer.decode(output[0], skip_special_tokens=True)
