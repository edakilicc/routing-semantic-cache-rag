"""Sample, split and write a dataset and its own corpus.

  python -m src.data.prepare hotpotqa --n 300
  # grow an existing sample without touching it (new questions only to the given splits):
  python -m src.data.prepare hotpotqa --n 500 --extend --new-splits router_train=100 test=100

Sampling uses random.Random(seed). The split is stratified by question type
(router_train / val / test = 40 / 30 / 30). The paragraphs of all sampled questions
are pooled into data/<name>/corpus.jsonl and deduplicated by content (title + text).
Corpora of different datasets are never merged.

--extend: random.Random(seed).sample(all, n) must start with the existing questions in
the same order (true for HotpotQA 300 -> 500); otherwise it stops. Existing questions,
their splits and the existing corpus order are kept byte-for-byte; the new questions are
split by type-stratified exact quotas (largest remainder), and their new paragraphs are
appended to the corpus.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict

from src.config import load_config
from src.data.base import (
    Paragraph, Question, RawExample, data_dir, make_doc_id, to_dict,
)
from src.data.hotpotqa import HotpotQA
from src.data.musique import MuSiQue
from src.logging_utils import append_jsonl, read_jsonl

ADAPTERS = {"hotpotqa": HotpotQA, "musique": MuSiQue}
SPLITS = (("router_train", 0.4), ("val", 0.3), ("test", 0.3))


def stratified_split(examples: list[RawExample], rng: random.Random) -> dict[str, str]:
    by_type: dict[str, list[RawExample]] = defaultdict(list)
    for ex in examples:
        by_type[ex.qtype or "none"].append(ex)
    assignment = {}
    for qtype in sorted(by_type):
        group = by_type[qtype][:]
        rng.shuffle(group)
        n = len(group)
        n_train = round(n * SPLITS[0][1])
        n_val = round(n * SPLITS[1][1])
        for i, ex in enumerate(group):
            assignment[ex.qid] = (
                "router_train" if i < n_train else "val" if i < n_train + n_val else "test"
            )
    return assignment


def quota_split(examples: list[RawExample], quotas: dict[str, int],
                rng: random.Random) -> dict[str, str]:
    """Exact split sizes, stratified by type: each type gets each split's share of it,
    rounded by largest remainder so that both type totals and split totals are exact."""
    total = sum(quotas.values())
    if total != len(examples):
        raise ValueError(f"quotas sum to {total}, but there are {len(examples)} new questions")
    by_type: dict[str, list[RawExample]] = defaultdict(list)
    for ex in examples:
        by_type[ex.qtype or "none"].append(ex)
    types = sorted(by_type)
    names = list(quotas)
    alloc = {t: {} for t in types}
    left = {t: len(by_type[t]) for t in types}
    for sp in names[:-1]:
        exact = {t: len(by_type[t]) * quotas[sp] / total for t in types}
        base = {t: min(int(exact[t]), left[t]) for t in types}
        rest = quotas[sp] - sum(base.values())
        order = sorted(types, key=lambda t: (-(exact[t] - int(exact[t])), t))
        for t in order:
            if rest == 0:
                break
            if base[t] < left[t]:
                base[t] += 1
                rest -= 1
        for t in types:
            alloc[t][sp] = base[t]
            left[t] -= base[t]
    for t in types:
        alloc[t][names[-1]] = left[t]
    assignment = {}
    for t in types:
        group = by_type[t][:]
        rng.shuffle(group)
        i = 0
        for sp in names:
            for ex in group[i:i + alloc[t][sp]]:
                assignment[ex.qid] = sp
            i += alloc[t][sp]
    return assignment


def convert(examples: list[RawExample], dataset: str, splits: dict[str, str]):
    questions: list[Question] = []
    paragraphs: dict[str, Paragraph] = {}
    for ex in examples:
        title_to_id = {}
        ctx_ids, para_ids = [], []
        for title, sents in ex.paragraphs:
            text = "".join(sents).strip()
            doc_id = make_doc_id(title, text)
            title_to_id.setdefault(title, doc_id)
            para_ids.append(doc_id)
            if doc_id not in ctx_ids:
                ctx_ids.append(doc_id)
            if doc_id not in paragraphs:
                paragraphs[doc_id] = Paragraph(
                    doc_id=doc_id, title=title, text=text, sentences=sents,
                    datasets=[dataset],
                )
        facts, sup_ids = [], []
        if ex.supporting_paragraph_idx is not None:   # paragraph-level support only
            sup_ids = list(dict.fromkeys(para_ids[i] for i in ex.supporting_paragraph_idx))
        for title, idx in ([] if ex.supporting_paragraph_idx is not None
                           else ex.supporting_facts):
            doc_id = title_to_id.get(title)
            if doc_id is None:   # supporting title missing from context (rare)
                continue
            facts.append([doc_id, idx])
            if doc_id not in sup_ids:
                sup_ids.append(doc_id)
        questions.append(Question(
            qid=ex.qid, dataset=dataset, question=ex.question, answer=ex.answer,
            qtype=ex.qtype, level=ex.level, split=splits[ex.qid],
            context_doc_ids=ctx_ids, supporting_doc_ids=sup_ids, supporting_facts=facts,
            answer_aliases=list(ex.answer_aliases),
        ))
    return questions, paragraphs


def write_jsonl(path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    for r in rows:
        append_jsonl(path, to_dict(r))


def prepare(name: str, n: int) -> None:
    cfg = load_config()
    adapter = ADAPTERS[name]()
    adapter.download()
    all_examples = list(adapter.iter_examples())
    rng = random.Random(cfg["seed"])
    sample = rng.sample(all_examples, n)
    splits = stratified_split(sample, random.Random(cfg["seed"]))
    questions, paragraphs = convert(sample, name, splits)

    out = data_dir() / name
    write_jsonl(out / "questions.jsonl", questions)
    write_jsonl(out / "corpus.jsonl", paragraphs.values())

    raw_paras = sum(len(ex.paragraphs) for ex in sample)
    missing_sup = sum(1 for q in questions if len(q.supporting_doc_ids) < 2)
    print(f"source questions: {len(all_examples)}  sampled: {len(questions)} (seed {cfg['seed']})")
    print("splits:", dict(Counter(q.split for q in questions)))
    print("types:", dict(Counter(q.qtype for q in questions)))
    print("type x split:", dict(Counter((q.qtype, q.split) for q in questions)))
    print(f"paragraphs: {raw_paras} raw -> {len(paragraphs)} unique "
          f"({raw_paras - len(paragraphs)} duplicates removed)")
    print(f"corpus (data/{name}/corpus.jsonl): {len(paragraphs)} paragraphs")
    print(f"questions with < 2 supporting paragraphs: {missing_sup}")


def extend(name: str, n: int, new_splits: dict[str, int]) -> None:
    cfg = load_config()
    out = data_dir() / name
    old_q = list(read_jsonl(out / "questions.jsonl"))
    old_c = list(read_jsonl(out / "corpus.jsonl"))
    adapter = ADAPTERS[name]()
    adapter.download()
    all_examples = list(adapter.iter_examples())
    sample = random.Random(cfg["seed"]).sample(all_examples, n)
    if [ex.qid for ex in sample[:len(old_q)]] != [q["qid"] for q in old_q]:
        raise SystemExit("the seeded sample of n does not start with the existing questions; "
                         "extending would change them")
    new = sample[len(old_q):]
    splits = {q["qid"]: q["split"] for q in old_q}
    splits.update(quota_split(new, new_splits, random.Random(cfg["seed"])))
    questions, paragraphs = convert(sample, name, splits)

    # existing questions and corpus must come out identical (same order, same content)
    norm = lambda r: json.dumps(r, sort_keys=True)
    # old records go through the current data model (fields added later get their defaults)
    if [norm(to_dict(q)) for q in questions[:len(old_q)]] != [norm(to_dict(Question(**q))) for q in old_q]:
        raise SystemExit("existing questions would change; stopping")
    if [norm(to_dict(p)) for p in list(paragraphs.values())[:len(old_c)]] != [norm(to_dict(Paragraph(**p))) for p in old_c]:
        raise SystemExit("existing corpus would change; stopping")

    write_jsonl(out / "questions.jsonl", questions)
    write_jsonl(out / "corpus.jsonl", paragraphs.values())
    newq = questions[len(old_q):]
    print(f"extended {name}: {len(old_q)} -> {len(questions)} questions (seed {cfg['seed']}); "
          f"existing questions and corpus unchanged")
    print("new questions, type x split:", dict(Counter((q.qtype, q.split) for q in newq)))
    print("all splits:", dict(Counter(q.split for q in questions)))
    print("all type x split:", dict(Counter((q.qtype, q.split) for q in questions)))
    print(f"corpus: {len(old_c)} -> {len(paragraphs)} paragraphs")
    print(f"new questions with < 2 supporting paragraphs: "
          f"{sum(1 for q in newq if len(q.supporting_doc_ids) < 2)}")


def used_qids(name: str) -> set[str]:
    """Every question id Phase 1 touched: its prepared questions (incl. the archive) and any
    qid / orig_qid in any log (pilots, A/B, smoke, chat, cache-eval)."""
    from src.config import ROOT
    used = set()
    for path in [data_dir() / name / "questions.jsonl",
                 *(data_dir() / "archive").glob("*/questions.jsonl")]:
        if path.exists():
            used |= {r["qid"] for r in read_jsonl(path)}
    for path in [*(ROOT / "logs").glob("*.jsonl"), *(ROOT / "logs" / "archive").rglob("*.jsonl")]:
        if path.name.startswith("p2_"):
            continue
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            for k in ("qid", "orig_qid"):
                if isinstance(r.get(k), str):
                    used.add(r[k])
    return used


NEAR_DUP_COS = 0.95


def near_duplicate_free(name: str, pool, n: int, seed: int):
    """Walk the pool in a seeded random order; skip a question whose MiniLM cosine to any
    Phase 1 text (questions + cache-eval items) or to an already accepted question is
    >= NEAR_DUP_COS (MuSiQue reuses sub-questions, giving near-identical questions)."""
    import numpy as np
    from src.retrieval import embed
    old = [r["question"] for r in read_jsonl(data_dir() / name / "questions.jsonl")]
    ce = data_dir() / name / "cache_eval.jsonl"
    if ce.exists():
        old += [r["question"] for r in read_jsonl(ce)]
    order = pool[:]
    random.Random(seed).shuffle(order)
    E = embed([ex.question for ex in order])
    old_max = (E @ embed(old).T).max(axis=1)
    acc, skipped = [], 0
    for i in range(len(order)):
        if old_max[i] >= NEAR_DUP_COS or (acc and float((E[acc] @ E[i]).max()) >= NEAR_DUP_COS):
            skipped += 1
            continue
        acc.append(i)
        if len(acc) == n:
            break
    if len(acc) < n:
        raise SystemExit(f"only {len(acc)} near-duplicate-free questions in the pool")
    return [order[i] for i in acc], skipped


def prepare_phase2(name: str, n_val: int, n_test: int) -> None:
    """PLAN.md 6.1: a new independent val/test sample = corpus part 0 of data/<name>_p2.
    Phase 1 questions and every qid seen in a Phase 1 log are excluded."""
    cfg = load_config()
    adapter = ADAPTERS[name]()
    adapter.download()
    all_examples = list(adapter.iter_examples())
    used = used_qids(name)
    pool = [ex for ex in all_examples if ex.qid not in used]
    sample, n_skipped = near_duplicate_free(name, pool, n_val + n_test, cfg["seed"])
    splits = quota_split(sample, {"val": n_val, "test": n_test}, random.Random(cfg["seed"]))
    out_name = f"{name}_p2"
    questions, paragraphs = convert(sample, out_name, splits)
    out = data_dir() / out_name
    if (out / "questions.jsonl").exists():
        raise SystemExit(f"{out} already exists; not overwriting")
    write_jsonl(out / "questions.jsonl", questions)
    write_jsonl(out / "corpus.jsonl", paragraphs.values())
    overlap = {q.qid for q in questions} & used
    assert not overlap
    manifest = {"source": type(adapter).__name__, "source_questions": len(all_examples),
                "excluded_phase1_qids": len(used),
                "excluded_in_source": len(all_examples) - len(pool), "pool": len(pool),
                "seed": cfg["seed"], "near_duplicate_cos": NEAR_DUP_COS,
                "skipped_near_duplicates": n_skipped, "splits": dict(Counter(q.split for q in questions)),
                "type_x_split": {f"{t}|{sp}": n for (t, sp), n in
                                 sorted(Counter((q.qtype, q.split) for q in questions).items())},
                "corpus_part": 0, "corpus_paragraphs": len(paragraphs),
                "raw_paragraphs": sum(len(ex.paragraphs) for ex in sample),
                "questions_lt2_support": sum(1 for q in questions if len(q.supporting_doc_ids) < 2)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest, indent=1))


TRAIN_PARTS = 6


def _stratum(name: str, qtype: str) -> str:
    # MuSiQue: hop count (2hop/3hop/4hop); fine types like 4hop2 are too rare in train
    # (127) to match val/test proportions. HotpotQA: bridge / comparison.
    return qtype[:4] if name == "musique" else qtype


def _quotas(name: str, n: int) -> dict[str, int]:
    ref = Counter(_stratum(name, r["qtype"]) for r in read_jsonl(data_dir() / f"{name}_p2" / "questions.jsonl"))
    tot = sum(ref.values())
    raw = {k: n * v / tot for k, v in ref.items()}
    q = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - q[k]), k))[: n - sum(q.values())]:
        q[k] += 1
    return q


def prepare_phase2_train(name: str, n: int) -> None:
    """PLAN.md 6.2 A2: Phase 2 router-train sample from the official train split, n questions,
    stratified like the Phase 2 val/test sample, in TRAIN_PARTS corpus parts of ~n/6
    questions (data/<name>_p2t1 .. _p2t6, split 'train'). HotpotQA: level 'hard' only (the
    dev distractor set is all 'hard'). Near-duplicate rule as for val/test: a question with
    MiniLM cosine >= NEAR_DUP_COS to any Phase 1 or Phase 2 text (questions + cache-eval
    items) or to an accepted train question is skipped."""
    import numpy as np
    from src.retrieval import embed
    cfg = load_config()
    seed = cfg["seed"]
    outs = [data_dir() / f"{name}_p2t{k}" for k in range(1, TRAIN_PARTS + 1)]
    if any((o / "questions.jsonl").exists() for o in outs):
        raise SystemExit("train parts already exist; not overwriting")
    adapter = ADAPTERS[name](split="train")
    adapter.download()
    meta = list(adapter.iter_meta())
    n_source = len(meta)
    if name == "hotpotqa":
        meta = [m for m in meta if m["level"] == "hard"]
    used = used_qids(name)
    ref_texts = []
    for d in (name, f"{name}_p2"):
        for f in ("questions.jsonl", "cache_eval.jsonl"):
            if (data_dir() / d / f).exists():
                ref_texts += [r["question"] for r in read_jsonl(data_dir() / d / f)]
    ref_ids = {r["qid"] for d in (name, f"{name}_p2") for r in read_jsonl(data_dir() / d / "questions.jsonl")}
    pool = [m for m in meta if m["qid"] not in used and m["qid"] not in ref_ids]
    quotas = _quotas(name, n)
    R = embed(ref_texts)
    by = defaultdict(list)
    for m in pool:
        by[_stratum(name, m["qtype"])].append(m)
    acc, acc_E, skipped = [], [], Counter()
    for st in sorted(quotas):
        group = sorted(by[st], key=lambda m: m["qid"])
        random.Random(seed).shuffle(group)
        taken, i = 0, 0
        while taken < quotas[st]:
            if i >= len(group):
                raise SystemExit(f"{name}: stratum {st} has only {taken} < {quotas[st]} usable questions")
            chunk = group[i:i + 1024]
            E = embed([m["question"] for m in chunk])
            ref_max = (E @ R.T).max(axis=1)
            for m, e, rm in zip(chunk, E, ref_max):
                if taken == quotas[st]:
                    break
                if rm >= NEAR_DUP_COS or (acc_E and float((np.stack(acc_E) @ e).max()) >= NEAR_DUP_COS):
                    skipped[st] += 1
                    continue
                acc.append(m)
                acc_E.append(e)
                taken += 1
            i += len(chunk)
    ids = {m["qid"] for m in acc}
    examples = {ex.qid: ex for ex in adapter.iter_examples(ids)}
    assert set(examples) == ids
    # parts: within each stratum, seeded order, dealt round-robin -> balanced parts
    order = []
    for st in sorted(quotas):
        g = sorted((m["qid"] for m in acc if _stratum(name, m["qtype"]) == st))
        random.Random(seed).shuffle(g)
        order += g
    parts = [order[k::TRAIN_PARTS] for k in range(TRAIN_PARTS)]
    summary = {"source": f"{type(adapter).__name__}(split='train')", "source_questions": n_source,
               "level_filter": "hard" if name == "hotpotqa" else None, "pool": len(pool),
               "excluded_logged_or_sampled": len(meta) - len(pool), "seed": seed,
               "near_duplicate_cos": NEAR_DUP_COS, "reference_texts": len(ref_texts),
               "stratum": "hop count" if name == "musique" else "type", "quotas": quotas,
               "skipped_near_duplicates": dict(skipped), "n": len(acc), "parts": {}}
    for k, (out, qids) in enumerate(zip(outs, parts), 1):
        exs = [examples[q] for q in qids]
        questions, paragraphs = convert(exs, out.name, {q: "train" for q in qids})
        write_jsonl(out / "questions.jsonl", questions)
        write_jsonl(out / "corpus.jsonl", paragraphs.values())
        man = {"phase2_train_part": k, "of": TRAIN_PARTS, "questions": len(questions),
               "qtype": dict(Counter(q.qtype for q in questions)), "corpus_paragraphs": len(paragraphs),
               "questions_lt2_support": sum(1 for q in questions if len(q.supporting_doc_ids) < 2)}
        (out / "manifest.json").write_text(json.dumps({**summary, "part": man}, indent=1), encoding="utf-8")
        summary["parts"][out.name] = man
    from src.config import ROOT
    (ROOT / "results" / f"p2_train_sample_{name}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=sorted(ADAPTERS))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--extend", action="store_true",
                    help="grow the existing prepared sample to n, keeping it unchanged")
    ap.add_argument("--new-splits", nargs="+", default=[],
                    help="with --extend: split=count for the new questions, e.g. router_train=100 test=100")
    ap.add_argument("--phase2", action="store_true",
                    help="PLAN.md 6.1: new independent val/test sample -> data/<dataset>_p2")
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--test", type=int, default=500)
    ap.add_argument("--phase2-train", type=int, default=None, metavar="N",
                    help="PLAN.md 6.2 A2: N train questions in 6 corpus parts -> data/<dataset>_p2t1..6")
    args = ap.parse_args()
    if args.phase2_train:
        prepare_phase2_train(args.dataset, args.phase2_train)
    elif args.phase2:
        prepare_phase2(args.dataset, args.val, args.test)
    elif args.extend:
        quotas = {k: int(v) for k, v in (x.split("=") for x in args.new_splits)}
        extend(args.dataset, args.n, quotas)
    else:
        prepare(args.dataset, args.n)
