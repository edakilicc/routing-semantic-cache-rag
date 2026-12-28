"""Dataset-independent data model and loader interface.

Every dataset adapter turns its raw files into RawExample objects (a question plus
the paragraphs that come with it). `prepare` (src/data/prepare.py) samples, splits
and writes them; `load_dataset(name)` reads the prepared files back.

Prepared files (each dataset has its OWN corpus; corpora are never merged, so adding
MuSiQue later cannot change the HotpotQA corpus used by the frozen rag-v1 runs):
  data/<name>/questions.jsonl   one Question per line (with split)
  data/<name>/corpus.jsonl      pooled, deduplicated paragraphs of all sampled questions
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator, Protocol

from src.config import ROOT, load_config
from src.logging_utils import read_jsonl


@dataclass
class Paragraph:
    doc_id: str
    title: str
    text: str
    sentences: list[str]
    version: int = 1
    user_group: str = "public"
    datasets: list[str] = field(default_factory=list)


@dataclass
class Question:
    qid: str
    dataset: str
    question: str
    answer: str
    qtype: str | None              # e.g. bridge / comparison
    level: str | None
    split: str | None              # router_train / val / test
    context_doc_ids: list[str]     # paragraphs that came with the question
    supporting_doc_ids: list[str]  # gold supporting paragraphs
    supporting_facts: list[list]   # [[doc_id, sentence_index], ...]; empty if the dataset
                                   # marks support only per paragraph (MuSiQue)
    answer_aliases: list[str] = field(default_factory=list)  # other accepted answers


@dataclass
class RawExample:
    """One question with its paragraphs, before doc ids are assigned."""
    qid: str
    question: str
    answer: str
    qtype: str | None
    level: str | None
    paragraphs: list[tuple[str, list[str]]]   # (title, sentences)
    supporting_facts: list[tuple[str, int]]   # (title, sentence_index)
    answer_aliases: list[str] = field(default_factory=list)
    # paragraph-level support (indices into `paragraphs`), for datasets without
    # sentence-level facts; when set, it is used instead of supporting_facts
    supporting_paragraph_idx: list[int] | None = None


class DatasetAdapter(Protocol):
    name: str

    def download(self) -> None: ...
    def iter_examples(self) -> Iterator[RawExample]: ...


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def make_doc_id(title: str, text: str) -> str:
    """Content-based id: identical (title, text) gets the same id in every dataset."""
    h = hashlib.sha1(f"{_norm(title)}\n{_norm(text)}".encode("utf-8")).hexdigest()
    return "d" + h[:12]


def data_dir() -> Path:
    return ROOT / load_config()["paths"]["data"]


def load_dataset(name: str) -> tuple[list[Question], dict[str, Paragraph]]:
    """Read a prepared dataset: its questions and its paragraphs keyed by doc_id."""
    d = data_dir() / name
    qpath = d / "questions.jsonl"
    if not qpath.exists():
        raise FileNotFoundError(f"{qpath} not found; run: python -m src.data.prepare {name}")
    questions = [Question(**r) for r in read_jsonl(qpath)]
    paragraphs = {p.doc_id: p for p in load_corpus(name)}
    return questions, paragraphs


def load_corpus(name: str) -> list[Paragraph]:
    """The dataset's own retrieval corpus, in a fixed order."""
    path = data_dir() / name / "corpus.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run: python -m src.data.prepare {name}")
    return [Paragraph(**r) for r in read_jsonl(path)]


def to_dict(obj) -> dict:
    return asdict(obj)


def check_frozen_data(name: str) -> None:
    """Stop if a data file of `name` differs from its SHA-256 in config.yaml frozen_data."""
    expected = (load_config().get("frozen_data") or {}).get(name)
    if not expected:
        return
    for fname, digest in expected.items():
        path = data_dir() / name / fname
        h = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        if h != digest:
            raise SystemExit(f"frozen data changed: {path} (sha256 {h}, expected {digest}); "
                             "see config.yaml frozen_data")
