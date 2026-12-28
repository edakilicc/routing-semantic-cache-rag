"""HotpotQA (distractor setting) adapter.

Source: the official dev distractor set (hotpot_dev_distractor_v1.json, 7,405 questions)
as mirrored in the Hugging Face dataset repo hotpotqa/hotpot_qa, file
distractor/validation-00000-of-00001.parquet, pinned to a fixed commit.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pandas as pd

from src.data.base import RawExample, data_dir

REPO_ID = "hotpotqa/hotpot_qa"
REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
FILENAME = "distractor/validation-00000-of-00001.parquet"
# Phase 2 train pool (PLAN.md 6.2 A2): the official train distractor set, same repo/commit.
FILENAMES = {"validation": [FILENAME],
             "train": ["distractor/train-00000-of-00002.parquet",
                       "distractor/train-00001-of-00002.parquet"]}


class HotpotQA:
    name = "hotpotqa"

    def __init__(self, split: str = "validation"):
        self.split = split

    @property
    def raw_path(self) -> Path:
        return data_dir() / "raw" / "hotpotqa" / FILENAMES[self.split][0]

    def raw_paths(self) -> list[Path]:
        return [data_dir() / "raw" / "hotpotqa" / f for f in FILENAMES[self.split]]

    def download(self) -> None:
        from huggingface_hub import hf_hub_download
        for f, path in zip(FILENAMES[self.split], self.raw_paths()):
            if not path.exists():
                hf_hub_download(repo_id=REPO_ID, repo_type="dataset", revision=REVISION,
                                filename=f, local_dir=data_dir() / "raw" / "hotpotqa")

    def iter_meta(self) -> Iterator[dict]:
        """Light metadata (no paragraphs), read column-wise to keep RAM low."""
        import pyarrow.parquet as pq
        for path in self.raw_paths():
            t = pq.read_table(path, columns=["id", "question", "type", "level"])
            for qid, q, ty, lv in zip(*(t.column(c).to_pylist() for c in ("id", "question", "type", "level"))):
                yield {"qid": str(qid), "question": str(q), "qtype": str(ty), "level": str(lv)}

    def iter_examples(self, ids: set[str] | None = None) -> Iterator[RawExample]:
        import pyarrow.parquet as pq
        for path in self.raw_paths():
            pf = pq.ParquetFile(path)
            for rg in range(pf.num_row_groups):
                df = pf.read_row_group(rg).to_pandas()
                if ids is not None:
                    df = df[df["id"].astype(str).isin(ids)]
                yield from self._rows(df)

    def _rows(self, df: pd.DataFrame) -> Iterator[RawExample]:
        for row in df.itertuples(index=False):
            ctx, sf = row.context, row.supporting_facts
            paragraphs = [
                (str(t), [str(s) for s in sents])
                for t, sents in zip(ctx["title"], ctx["sentences"])
            ]
            facts = [(str(t), int(i)) for t, i in zip(sf["title"], sf["sent_id"])]
            yield RawExample(
                qid=str(row.id), question=str(row.question), answer=str(row.answer),
                qtype=str(row.type), level=str(row.level),
                paragraphs=paragraphs, supporting_facts=facts,
            )
