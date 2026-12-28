"""MuSiQue-Ans adapter (answerable questions only).

Source: the official MuSiQue-Ans v1.0 dev set (musique_ans_v1.0_dev.jsonl, 2,417
questions), as mirrored in the Hugging Face dataset repo dgslibisey/MuSiQue, pinned to
a fixed commit (the same file, byte-identical in size, is in bdsaglam/musique).

Differences from HotpotQA, handled here so nothing MuSiQue-specific leaks out:
- each question comes with 20 paragraphs; support is marked per paragraph
  (`is_supporting`), not per sentence -> `supporting_paragraph_idx`;
- paragraphs are not sentence-split -> one "sentence" per paragraph;
- accepted alternative answers -> `answer_aliases` (scored as max over all, as in the
  official evaluation);
- question type = hop pattern from the id prefix (2hop, 3hop1, 3hop2, 4hop1, ...).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from src.data.base import RawExample, data_dir

REPO_ID = "dgslibisey/MuSiQue"
REVISION = "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"
FILENAME = "musique_ans_v1.0_dev.jsonl"
FILENAMES = {"validation": FILENAME, "train": "musique_ans_v1.0_train.jsonl"}  # train: PLAN.md 6.2 A2


class MuSiQue:
    name = "musique"

    def __init__(self, split: str = "validation"):
        self.split = split

    @property
    def raw_path(self) -> Path:
        return data_dir() / "raw" / "musique" / FILENAMES[self.split]

    def download(self) -> None:
        if self.raw_path.exists():
            return
        from huggingface_hub import hf_hub_download

        hf_hub_download(repo_id=REPO_ID, repo_type="dataset", revision=REVISION,
                        filename=FILENAMES[self.split], local_dir=self.raw_path.parent)

    def iter_meta(self) -> Iterator[dict]:
        for ex in self.iter_examples():
            yield {"qid": ex.qid, "question": ex.question, "qtype": ex.qtype, "level": None}

    def iter_examples(self, ids: set[str] | None = None) -> Iterator[RawExample]:
        with open(self.raw_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if not r.get("answerable", True):
                    continue
                if ids is not None and str(r["id"]) not in ids:
                    continue
                paras = sorted(r["paragraphs"], key=lambda p: p["idx"])
                yield RawExample(
                    qid=str(r["id"]), question=str(r["question"]), answer=str(r["answer"]),
                    qtype=str(r["id"]).split("__")[0], level=None,
                    paragraphs=[(str(p["title"]), [str(p["paragraph_text"])]) for p in paras],
                    supporting_facts=[],
                    answer_aliases=[str(a) for a in r.get("answer_aliases") or []],
                    supporting_paragraph_idx=[i for i, p in enumerate(paras) if p["is_supporting"]],
                )
