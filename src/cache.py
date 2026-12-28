"""Semantic answer cache with compatibility checks and admission policies (step 4.2,
PLAN.md decisions 5, 9 and 24).

Key = MiniLM embedding of the question text (unit-normalised, so cosine = dot product).
lookup(): entries with cosine >= tau_c are tried in order of similarity; the first that
passes the enabled checks is a hit. Checks (each can be switched off):
  entity_check   numbers must be equal as sets, and every named entity of either question
                 must occur in the other question's normalised text
  version_check  every supporting doc of the entry still has the version it had when stored
  group_check    the entry belongs to the asker's user group
  ordinal_check  (post-hoc, exploratory; default off) the ordinals of the two questions
                 (first/second/..., 1st/2nd/...) must be equal as sets
  verifier       (post-hoc, exploratory; default None) callable(entry, query_id) ->
                 (same: bool, cost_usd, latency_ms), asked after the other checks pass;
                 its cost and time are returned in the Lookup
Admission policies: cache_all, cache_strong_only, raca (decision 9: strong answers always;
small answers only if p_hat >= tau_adm; a strong answer replaces the nearest small-model
entry within tau_c; reuse rule `bypass()`).
"""
from __future__ import annotations

import re
import time
from functools import lru_cache
from dataclasses import dataclass, field

import numpy as np

from src.metrics import normalize_answer

POLICIES = ("cache_all", "cache_strong_only", "raca")
NUM = re.compile(r"\d+(?:[.,]\d+)*")


ORDINAL_WORDS = {w: i for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
    "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth "
    "twentieth".split(), start=1)}
ORDINAL_NUM = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b", re.I)


def ordinals(text: str) -> frozenset[int]:
    """Ordinal numbers in a question: words (first ... twentieth) and 1st/2nd/3rd/4th..."""
    words = re.findall(r"[a-z]+", text.lower())
    return frozenset([ORDINAL_WORDS[w] for w in words if w in ORDINAL_WORDS]
                     + [int(m) for m in ORDINAL_NUM.findall(text)])


def numbers(text: str) -> frozenset[str]:
    return frozenset(n.replace(",", "") for n in NUM.findall(text))


class EntityExtractor:
    """spaCy entities + numbers of a question (normalised). Loaded lazily."""
    _nlp = None

    def __call__(self, text: str) -> tuple[frozenset[str], frozenset[str]]:
        if EntityExtractor._nlp is None:
            import spacy
            EntityExtractor._nlp = spacy.load("en_core_web_sm")
        ents = {normalize_answer(e.text) for e in EntityExtractor._nlp(text).ents
                if e.label_ not in ("CARDINAL", "ORDINAL", "QUANTITY", "PERCENT", "MONEY")}
        return frozenset(e for e in ents if e), numbers(text)


@lru_cache(maxsize=None)
def entities_compatible(q_text: str, q_feat, e_text: str, e_feat) -> bool:
    (qe, qn), (ee, en) = q_feat, e_feat
    if qn != en:
        return False
    qt, et = f" {normalize_answer(q_text)} ", f" {normalize_answer(e_text)} "
    return all(f" {x} " in et for x in qe) and all(f" {x} " in qt for x in ee)


@dataclass
class Entry:
    question: str
    embedding: np.ndarray
    answer: str
    model_used: str                    # "small" | "strong"
    p_hat: float | None = None
    supporting_doc_ids: list[str] = field(default_factory=list)
    doc_versions: dict[str, int] = field(default_factory=dict)
    entities: tuple = (frozenset(), frozenset())
    user_group: str = "public"
    item_id: str | None = None         # replay bookkeeping (source item)
    meta: dict = field(default_factory=dict)


@dataclass
class Lookup:
    hit: bool
    entry: Entry | None
    sim: float
    index: int | None
    lookup_ms: float
    rejected_by: list[str] = field(default_factory=list)   # checks that blocked candidates
    verifier_cost: float = 0.0
    verifier_ms: float = 0.0


class SemanticCache:
    def __init__(self, tau_c: float, policy: str = "cache_all", tau_adm: float | None = None,
                 entity_check: bool = True, version_check: bool = True,
                 group_check: bool = True, doc_versions: dict[str, int] | None = None,
                 ordinal_check: bool = False, verifier=None):
        if policy not in POLICIES:
            raise ValueError(policy)
        if policy == "raca" and tau_adm is None:
            raise ValueError("raca needs tau_adm")
        self.tau_c, self.policy, self.tau_adm = tau_c, policy, tau_adm
        self.entity_check, self.version_check, self.group_check = (
            entity_check, version_check, group_check)
        self.doc_versions = doc_versions if doc_versions is not None else {}
        self.ordinal_check = ordinal_check
        self.verifier = verifier
        self.entries: list[Entry] = []
        self._emb = np.zeros((0, 0), dtype=np.float32)

    def __len__(self):
        return len(self.entries)

    # ---------------- lookup ----------------
    def _version_ok(self, e: Entry) -> bool:
        return all(self.doc_versions.get(d, 1) == v for d, v in e.doc_versions.items())

    def lookup(self, question: str, embedding: np.ndarray, entities=None,
               user_group: str = "public", query_id=None) -> Lookup:
        t0 = time.perf_counter()
        if not self.entries:
            return Lookup(False, None, float("nan"), None, (time.perf_counter() - t0) * 1000)
        sims = self._emb @ embedding
        order = np.argsort(-sims, kind="stable")
        rejected = []
        v_cost = v_ms = 0.0
        best = float(sims[order[0]])
        for i in order:
            s = float(sims[i])
            if s < self.tau_c:
                break
            e = self.entries[i]
            if self.group_check and e.user_group != user_group:
                rejected.append("group")
                continue
            if self.version_check and not self._version_ok(e):
                rejected.append("version")
                continue
            if self.entity_check and not entities_compatible(question, entities, e.question,
                                                             e.entities):
                rejected.append("entity")
                continue
            if self.ordinal_check and ordinals(question) != ordinals(e.question):
                rejected.append("ordinal")
                continue
            if self.verifier is not None:
                same, c, ms = self.verifier(e, query_id)
                v_cost, v_ms = v_cost + c, v_ms + ms
                if not same:
                    rejected.append("verifier")
                    continue
            return Lookup(True, e, s, int(i), (time.perf_counter() - t0) * 1000, rejected,
                          v_cost, v_ms)
        return Lookup(False, None, best, None, (time.perf_counter() - t0) * 1000, rejected,
                      v_cost, v_ms)

    # ---------------- RACA reuse rule ----------------
    @staticmethod
    def bypass(entry: Entry, p_hat_q: float, tau_r: float) -> bool:
        """Decision 9: skip a small-model entry when the new question looks hard."""
        return entry.model_used == "small" and p_hat_q < tau_r

    # ---------------- admission ----------------
    def admits(self, model_used: str, p_hat: float | None) -> bool:
        if self.policy == "cache_all":
            return True
        if self.policy == "cache_strong_only":
            return model_used == "strong"
        return model_used == "strong" or (p_hat is not None and p_hat >= self.tau_adm)

    def add(self, entry: Entry) -> str:
        """Admit `entry` under the policy. Returns 'added', 'replaced' or 'refused'."""
        if not (entry.answer or "").strip() or not self.admits(entry.model_used, entry.p_hat):
            return "refused"
        emb = entry.embedding.astype(np.float32)
        if not entry.doc_versions:
            entry.doc_versions = {d: self.doc_versions.get(d, 1) for d in entry.supporting_doc_ids}
        if self.policy == "raca" and entry.model_used == "strong" and self.entries:
            sims = self._emb @ emb
            small = [i for i in np.argsort(-sims, kind="stable")
                     if sims[i] >= self.tau_c and self.entries[i].model_used == "small"]
            if small:                          # upgrade: strong replaces the nearest small entry
                i = int(small[0])
                self.entries[i] = entry
                self._emb[i] = emb
                return "replaced"
        self.entries.append(entry)
        self._emb = emb[None, :] if self._emb.size == 0 else np.vstack([self._emb, emb])
        return "added"
