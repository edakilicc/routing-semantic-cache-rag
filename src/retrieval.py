"""Hybrid retriever: BM25 + MiniLM dense, merged with Reciprocal Rank Fusion.

  r = HybridRetriever.for_dataset("hotpotqa")
  r.search("query", k=3)                  # hybrid (default)
  r.search("query", k=3, mode="bm25")     # or "dense"

Each paragraph is indexed as "title. text" for both BM25 and dense. Dense vectors are
computed once and cached in data/<name>/emb_<model>.npy (plus the doc id order).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.config import load_config
from src.data import Paragraph, load_corpus
from src.data.base import data_dir

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]


def doc_text(p: Paragraph) -> str:
    return f"{p.title}. {p.text}"


@lru_cache(maxsize=1)
def get_encoder():
    from sentence_transformers import SentenceTransformer

    cfg = load_config()["retrieval"]
    return SentenceTransformer(
        cfg["embedding_model"], revision=cfg["embedding_revision"], device="cpu"
    )


def embed(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """L2-normalized float32 embeddings (cosine similarity = dot product)."""
    return get_encoder().encode(
        texts, batch_size=batch_size, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    ).astype(np.float32)


def rrf_fuse(rankings: list[list[int]], k: int) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return scores


class HybridRetriever:
    def __init__(self, corpus: list[Paragraph], embeddings: np.ndarray, config: dict | None = None):
        if len(corpus) != len(embeddings):
            raise ValueError("corpus and embeddings differ in length")
        self.cfg = (config or load_config())["retrieval"]
        self.corpus = corpus
        self.emb = embeddings
        bm = self.cfg["bm25"]
        self.bm25 = BM25Okapi([tokenize(doc_text(p)) for p in corpus], k1=bm["k1"], b=bm["b"])

    @classmethod
    def for_dataset(cls, name: str) -> "HybridRetriever":
        corpus = load_corpus(name)
        r = cls(corpus, cached_embeddings(name, corpus))
        embed(["warm-up"])  # load the encoder now so it is not timed in the first search
        return r

    def _bm25_scores(self, query: str) -> np.ndarray:
        return self.bm25.get_scores(tokenize(query))

    def _dense_scores(self, query: str) -> np.ndarray:
        return self.emb @ embed([query])[0]

    @staticmethod
    def _top(scores: np.ndarray, n: int) -> list[int]:
        n = min(n, len(scores))
        idx = np.argpartition(-scores, n - 1)[:n]
        # stable tie-break by corpus index so results are deterministic
        return sorted(idx.tolist(), key=lambda i: (-scores[i], i))

    def search(self, query: str, k: int = 3, mode: str = "hybrid") -> list[dict]:
        """Top-k paragraphs. `score` is the mode's ranking score (BM25, cosine or RRF);
        `dense_sim` is always the absolute MiniLM cosine between query and paragraph."""
        dense = self._dense_scores(query)
        if mode == "bm25":
            s = self._bm25_scores(query)
            ranked = [(i, float(s[i])) for i in self._top(s, k)]
        elif mode == "dense":
            ranked = [(i, float(dense[i])) for i in self._top(dense, k)]
        elif mode == "hybrid":
            depth = self.cfg["rrf_depth"]
            fused = rrf_fuse(
                [self._top(self._bm25_scores(query), depth), self._top(dense, depth)],
                self.cfg["rrf_k"],
            )
            ranked = sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:k]
        else:
            raise ValueError(f"unknown mode {mode!r}")
        return [
            {"doc_id": self.corpus[i].doc_id, "title": self.corpus[i].title,
             "text": self.corpus[i].text, "score": round(score, 6),
             "dense_sim": round(float(dense[i]), 4)}
            for i, score in ranked
        ]


def cached_embeddings(name: str, corpus: list[Paragraph]) -> np.ndarray:
    model = load_config()["retrieval"]["embedding_model"].split("/")[-1]
    d = data_dir() / name
    emb_path, ids_path = d / f"emb_{model}.npy", d / f"emb_{model}_ids.txt"
    ids = [p.doc_id for p in corpus]
    if emb_path.exists() and ids_path.exists():
        if Path(ids_path).read_text(encoding="utf-8").split() == ids:
            return np.load(emb_path)
    emb = embed([doc_text(p) for p in corpus])
    np.save(emb_path, emb)
    Path(ids_path).write_text("\n".join(ids), encoding="utf-8")
    return emb
