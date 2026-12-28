"""Step 3.2: cache-evaluation questions (PLAN.md decision 21).

  python -m src.cache_eval generate --max-cost-usd 0.05   # select, paraphrase, edit, pair
  python -m src.cache_eval excel                          # review file for the manual check
  python -m src.cache_eval prelabel --max-cost-usd 0.05   # 20b pre-labels (decision 22)
  python -m src.cache_eval mark                           # review flags + sort (decision 22)
  python -m src.cache_eval finalize                       # agreement, final labels, cache_eval.jsonl
  python -m src.cache_eval diversity                      # paraphrase cosine / word-overlap report

Per dataset and per split (val, test): 30% of the questions (type-stratified, seed 42) are
originals. For each original: 2 paraphrases from the strong model (one call); for a seeded
third: one near-miss edit (one entity or number changed, answer should differ); and the
most similar other question of the same split (MiniLM cosine >= 0.60, different gold) as a
natural near-miss pair. Generation uses the fixed generation settings and its own prompts
(GEN_PROMPT_VERSION); every call is logged. No model answer or score is read here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter

import numpy as np

from src.config import ROOT, load_config
from src.cost import call_cost
from src.data import load_dataset
from src.data.prepare import quota_split
from src.llm import LLMClient
from src.logging_utils import append_jsonl, read_jsonl
from src.metrics import normalize_answer
from src.retrieval import embed

DATASETS = ("hotpotqa", "musique")
SPLITS = ("val", "test")
SHARE = 0.30
EDIT_SHARE = 1 / 3
PAIR_MIN_COS = 0.60

PARA_SYSTEM = (
    "You rewrite questions. Write 2 paraphrases of the question you are given. Each "
    "paraphrase must ask for exactly the same thing and have exactly the same correct "
    "answer. Keep all names, titles, dates and numbers. Change the wording and the sentence "
    "structure. Do not add or remove information and do not answer the question. Write only "
    "the two paraphrases, one per line, in this form:\n1. <paraphrase>\n2. <paraphrase>")
EDIT_SYSTEM = (
    "You create near-miss test questions. Change exactly one named entity (a person, place, "
    "work or organization) or one number or date in the question you are given into a "
    "different real one, so that the question stays natural and answerable but its correct "
    "answer is different. Keep every other word the same. Write only the new question.")
USER_TEMPLATE = "Question: {question}"
GEN_PROMPT_VERSION = hashlib.sha1("\n".join(
    [PARA_SYSTEM, EDIT_SYSTEM, USER_TEMPLATE]).encode("utf-8")).hexdigest()[:10]

OUT_DIR = ROOT / "data" / "cache_eval"
CANDIDATES = OUT_DIR / "candidates.jsonl"
GEN_LOG = ROOT / "logs" / "cache_eval_gen.jsonl"


def parse_paraphrases(text: str | None) -> list[str]:
    out = []
    for line in (text or "").splitlines():
        m = re.match(r"^\s*([12])[.)]\s*(.+?)\s*$", line)
        if m:
            out.append(m.group(2).strip().strip('"'))
    return out[:2]


def clean_single(text: str | None) -> str:
    lines = [l.strip().strip('"') for l in (text or "").splitlines() if l.strip()]
    if not lines:
        return ""
    return re.sub(r"^(new question|question)\s*:\s*", "", lines[0], flags=re.I).strip()


def select_originals(questions, split: str, seed: int):
    pool = sorted((q for q in questions if q.split == split), key=lambda q: q.qid)
    k = round(SHARE * len(pool))
    assign = quota_split(pool, {"selected": k, "rest": len(pool) - k}, random.Random(seed))
    sel = [q for q in pool if assign[q.qid] == "selected"]
    edit = set(random.Random(seed).sample([q.qid for q in sel], round(EDIT_SHARE * len(sel))))
    return pool, sel, edit


def natural_pairs(pool, sel) -> dict[str, dict]:
    emb = embed([q.question for q in pool])
    idx = {q.qid: i for i, q in enumerate(pool)}
    out = {}
    for q in sel:
        sims = emb @ emb[idx[q.qid]]
        sims[idx[q.qid]] = -1
        j = int(np.argmax(sims))
        p = pool[j]
        if sims[j] >= PAIR_MIN_COS and normalize_answer(p.answer) != normalize_answer(q.answer):
            out[q.qid] = {"partner_qid": p.qid, "question": p.question, "answer": p.answer,
                          "cosine": float(sims[j])}
    return out


def generate(max_cost: float):
    cfg = load_config()
    seed, strong = cfg["seed"], cfg["models"]["strong"]
    client = LLMClient(cfg)
    done = {(r["dataset"], r["orig_qid"], r["kind"]) for r in read_jsonl(CANDIDATES)} \
        if CANDIDATES.exists() else set()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    spent = 0.0
    for ds in DATASETS:
        questions, _ = load_dataset(ds)
        for split in SPLITS:
            pool, sel, edit = select_originals(questions, split, seed)
            pairs = natural_pairs(pool, sel)
            print(f"{ds}/{split}: {len(pool)} questions, {len(sel)} originals "
                  f"{dict(Counter(q.qtype for q in sel))}, {len(edit)} edits, "
                  f"{len(pairs)} natural pairs", flush=True)
            for q in sel:
                base = {"dataset": ds, "split": split, "orig_qid": q.qid, "qtype": q.qtype,
                        "orig_question": q.question, "orig_answer": q.answer,
                        "gen_prompt_version": GEN_PROMPT_VERSION}
                jobs = [("paraphrase", PARA_SYSTEM)] + ([("edit", EDIT_SYSTEM)] if q.qid in edit else [])
                for kind, system in jobs:
                    if (ds, q.qid, kind) in done:
                        continue
                    if spent >= max_cost:
                        raise SystemExit(f"STOP: spent {spent:.4f} USD >= {max_cost}")
                    msgs = [{"role": "system", "content": system},
                            {"role": "user", "content": USER_TEMPLATE.format(question=q.question)}]
                    r = client.chat(strong, msgs, log_path=GEN_LOG,
                                    log_extra={"task": f"cache_eval_{kind}", "dataset": ds,
                                               "orig_qid": q.qid,
                                               "gen_prompt_version": GEN_PROMPT_VERSION})
                    spent += call_cost(strong, r.input_tokens, r.output_tokens, r.reasoning_tokens,
                                       r.cached_input_tokens or 0, cfg)
                    if kind == "paraphrase":
                        cands = parse_paraphrases(r.content)
                    else:
                        cands = [clean_single(r.content)] if clean_single(r.content) else []
                    append_jsonl(CANDIDATES, {**base, "kind": kind, "candidates": cands,
                                              "raw": r.content, "error_code": r.error_code})
                if q.qid in pairs and (ds, q.qid, "pair") not in done:
                    append_jsonl(CANDIDATES, {**base, "kind": "pair", "pair": pairs[q.qid]})
    print(f"generation spend: {spent:.4f} USD; candidates -> {CANDIDATES}")


INSTRUCTIONS = [
    "CACHE TEST SORULARI – ELLE KONTROL YÖNERGESİ (PLAN.md Adım 3.2, karar 21)",
    "Her satırda 'karar' sütununa listeden birini seçin: OK, FIX veya REJECT. Başka sütunları değiştirmeyin (FIX ve yeni cevap sütunları hariç).",
    "PARAPHRASE (parafraz): Aday soru özgün soruyla AYNI şeyi soruyor ve cevabı AYNI mı? Tüm isimler, tarihler, sayılar korunmuş mu? Bilgi eklenmiş/çıkarılmış mı? Doğal İngilizce mi?",
    "   → Hepsi tamamsa OK. Küçük bir düzeltmeyle olur ise FIX seçin ve düzeltilmiş soruyu 'düzeltilmiş_soru' sütununa yazın. Anlam ya da cevap değişmişse REJECT.",
    "EDIT (düzenlenmiş near-miss): Tek bir varlık ya da sayı değiştirilmiş. Soru anlamlı ve cevaplanabilir mi, ve doğru cevabı özgün cevaptan GERÇEKTEN FARKLI mı?",
    "   → Evetse OK (ya da küçük düzeltmeyle FIX). Cevap aynı kalıyorsa ya da soru anlamsızsa REJECT. Yeni doğru cevabı biliyorsanız 'yeni_cevap' sütununa yazın (isteğe bağlı).",
    "   → Yeni cevabı boş bırakılan düzenlemeler yalnızca false-hit ölçümünde kullanılır (önbellek bunlara özgün cevabı verirse yanlış sayılır); EM hesabına girmez.",
    "PAIR (doğal near-miss çifti): Aday soru veri setindeki başka bir gerçek soru; gömme benzerliği yüksek ama altın cevabı farklı. İki sorunun cevabı GERÇEKTEN farklı mı?",
    "   → Farklıysa OK, aslında aynı şeyi soruyorlarsa ya da cevaplar eşdeğerse REJECT. Bu satırlarda FIX kullanılmaz.",
    "Emin değilseniz REJECT seçin ve 'not' sütununa kısa bir açıklama yazın. Boş bırakılan karar REJECT sayılır.",
    "Not: Bu dosya yalnızca soruları ve altın cevapları içerir; hiçbir model cevabı ya da skoru yoktur (test kuralı, karar 16).",
]
COLUMNS = [("satır_id", 9), ("veri_seti", 10), ("bölüm", 7), ("tür", 11), ("özgün_qid", 14),
           ("özgün_soru", 55), ("özgün_cevap", 20), ("aday_soru", 55), ("aday_cevap (pair)", 20),
           ("kosinüs", 8), ("karar", 9), ("düzeltilmiş_soru", 40), ("yeni_cevap (edit)", 18),
           ("not", 30)]


def build_excel():
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    cands = list(read_jsonl(CANDIDATES))
    rows = []
    for c in cands:
        if c["kind"] == "pair":
            items = [(c["pair"]["question"], c["pair"]["answer"], c["pair"]["cosine"])]
        else:
            items = [(t, "", None) for t in c["candidates"]]
        for t, ans, cos in items:
            rows.append([c["dataset"], c["split"], c["kind"], c["orig_qid"], c["orig_question"],
                         c["orig_answer"], t, ans, cos])
    if rows:   # cosine original vs candidate for generated rows
        need = [i for i, r in enumerate(rows) if r[8] is None]
        e1 = embed([rows[i][4] for i in need])
        e2 = embed([rows[i][6] for i in need])
        for k, i in enumerate(need):
            rows[i][8] = float(e1[k] @ e2[k])
    order = {"paraphrase": 0, "edit": 1, "pair": 2}
    rows.sort(key=lambda r: (DATASETS.index(r[0]), SPLITS.index(r[1]), r[3], order[r[2]]))

    wb = Workbook()
    ws = wb.active
    ws.title = "Kontrol"
    bold = Font(bold=True)
    for i, line in enumerate(INSTRUCTIONS, 1):
        ws.cell(row=i, column=1, value=line).font = Font(bold=(i == 1), size=12 if i == 1 else 10)
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=len(COLUMNS))
        ws.cell(row=i, column=1).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[i].height = 20 if i == 1 else 28
    hdr = len(INSTRUCTIONS) + 2
    for j, (name, width) in enumerate(COLUMNS, 1):
        cell = ws.cell(row=hdr, column=j, value=name)
        cell.font = bold
        cell.fill = PatternFill("solid", fgColor="E7E7E7")
        ws.column_dimensions[cell.column_letter].width = width
    fills = {"paraphrase": None, "edit": PatternFill("solid", fgColor="FFF4E5"),
             "pair": PatternFill("solid", fgColor="E8F3FF")}
    dv = DataValidation(type="list", formula1='"OK,FIX,REJECT"', allow_blank=True)
    ws.add_data_validation(dv)
    for n, r in enumerate(rows, 1):
        i = hdr + n
        vals = [n, *r[:8], round(r[8], 3), "", "", "", ""]
        for j, v in enumerate(vals, 1):
            cell = ws.cell(row=i, column=j, value=v)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if fills[r[2]]:
                cell.fill = fills[r[2]]
        dv.add(ws.cell(row=i, column=11))
    ws.freeze_panes = ws.cell(row=hdr + 1, column=1)
    ws.auto_filter.ref = f"A{hdr}:{ws.cell(row=hdr, column=len(COLUMNS)).column_letter}{hdr + len(rows)}"
    out = OUT_DIR / "cache_eval_review.xlsx"
    wb.save(out)
    print(f"{len(rows)} rows -> {out}", dict(Counter((r[0], r[2]) for r in rows)))


# ---------------- decision 22: LLM pre-labels + partial human review ----------------
REVIEW = OUT_DIR / "cache_eval_review.xlsx"
REVIEW_V0 = OUT_DIR / "cache_eval_review_v0.xlsx"
PRELABELS = OUT_DIR / "prelabels.jsonl"
PRELABEL_LOG = ROOT / "logs" / "cache_eval_prelabel.jsonl"
REVIEW_SHARE = 0.25

PRELABEL_SYSTEM = (
    "You check test questions for a question-answering benchmark. You get an original "
    "question with its correct answer, and a candidate question. The check depends on TYPE.\n"
    "- paraphrase: OK if the candidate asks exactly the same thing, keeps all names, dates and "
    "numbers, adds or removes no information, and has the same correct answer. FIX if it is "
    "almost right but needs a small wording correction. REJECT if the meaning or the answer "
    "changes.\n"
    "- edit: the candidate should change exactly one entity or number so that the correct "
    "answer is DIFFERENT from the original answer. OK if it is natural, answerable and its "
    "answer clearly differs. FIX if a small correction is needed. REJECT if the answer would "
    "stay the same or the question makes no sense.\n"
    "- pair: two different real questions. OK if their correct answers are really different. "
    "REJECT if they ask the same thing or the answers are equivalent. Do not use FIX.\n"
    "Reply with exactly two lines:\nLABEL: OK or FIX or REJECT\nREASON: <one short sentence>")
PRELABEL_USER = ("TYPE: {kind}\nORIGINAL QUESTION: {oq}\nORIGINAL ANSWER: {oa}\n"
                 "CANDIDATE QUESTION: {cq}{ca}")
PRELABEL_PROMPT_VERSION = hashlib.sha1(
    (PRELABEL_SYSTEM + PRELABEL_USER).encode("utf-8")).hexdigest()[:10]
LABELS = ("OK", "FIX", "REJECT")


def parse_prelabel(text: str | None) -> tuple[str, str]:
    lab = re.search(r"LABEL\s*:\s*\**\s*(OK|FIX|REJECT)\b", text or "", re.I)
    why = re.search(r"REASON\s*:\s*(.+)", text or "", re.I)
    return (lab.group(1).upper() if lab else "YOK"), (why.group(1).strip() if why else "")


def read_review(path=REVIEW) -> tuple[list[str], list[dict]]:
    from openpyxl import load_workbook
    ws = load_workbook(path)["Kontrol"]
    hdr_row = next(r for r in range(1, 40)
                   if "satır_id" in [c.value for c in ws[r]])
    names = [c.value for c in ws[hdr_row] if c.value is not None]
    sid = names.index("satır_id")
    rows = []
    for r in ws.iter_rows(min_row=hdr_row + 1, values_only=True):
        if r[sid] is None:
            continue
        rows.append({n: ("" if v is None else v) for n, v in zip(names, r)})
    return names, rows


def prelabel(max_cost: float):
    cfg = load_config()
    small = cfg["models"]["small"]
    gen_model = cfg["models"]["strong"]
    assert small != gen_model, "pre-labeller must differ from the generator"
    client = LLMClient(cfg)
    _, rows = read_review()
    done = {r["satır_id"] for r in read_jsonl(PRELABELS)} if PRELABELS.exists() else set()
    spent, n_new = 0.0, 0
    for row in rows:
        if row["satır_id"] in done:
            continue
        if spent >= max_cost:
            print(f"STOP: spent {spent:.4f} USD >= {max_cost}; remaining rows count as YOK")
            break
        ca = f"\nCANDIDATE ANSWER: {row['aday_cevap (pair)']}" if row["tür"] == "pair" else ""
        msgs = [{"role": "system", "content": PRELABEL_SYSTEM},
                {"role": "user", "content": PRELABEL_USER.format(
                    kind=row["tür"], oq=row["özgün_soru"], oa=row["özgün_cevap"],
                    cq=row["aday_soru"], ca=ca)}]
        r = client.chat(small, msgs, log_path=PRELABEL_LOG,
                        log_extra={"task": "cache_eval_prelabel", "row_id": row["satır_id"],
                                   "prompt_version": PRELABEL_PROMPT_VERSION})
        spent += call_cost(small, r.input_tokens, r.output_tokens, r.reasoning_tokens,
                           r.cached_input_tokens or 0, cfg)
        lab, why = parse_prelabel(r.content)
        append_jsonl(PRELABELS, {"satır_id": row["satır_id"], "label": lab, "reason": why,
                                 "raw": r.content, "error_code": r.error_code, "model": small,
                                 "prompt_version": PRELABEL_PROMPT_VERSION})
        n_new += 1
    labs = Counter(r["label"] for r in read_jsonl(PRELABELS))
    print(f"pre-labelled {n_new} rows now, spend {spent:.4f} USD; all labels: {dict(labs)}")


def mark():
    import shutil
    if not REVIEW_V0.exists():
        shutil.copy(REVIEW, REVIEW_V0)
    names, rows = read_review(REVIEW_V0)          # always rebuild from the untouched v0
    _, current = read_review(REVIEW)
    user_cols = ["karar", "düzeltilmiş_soru", "yeni_cevap (edit)", "not"]
    cur = {r["satır_id"]: r for r in current}
    pre = {r["satır_id"]: r for r in read_jsonl(PRELABELS)} if PRELABELS.exists() else {}
    for r in rows:
        for c in user_cols:                        # keep anything the user already entered
            r[c] = cur.get(r["satır_id"], {}).get(c, "")
        p = pre.get(r["satır_id"], {})
        r["LLM_önerisi"] = p.get("label", "YOK")
        r["LLM_gerekçe"] = p.get("reason", "")
    non_ok = [r["satır_id"] for r in rows if r["LLM_önerisi"] != "OK"]
    ok = sorted(r["satır_id"] for r in rows if r["LLM_önerisi"] == "OK")
    rnd = set(random.Random(load_config()["seed"]).sample(ok, round(REVIEW_SHARE * len(ok))))
    for r in rows:
        sid = r["satır_id"]
        r["örneklem"] = "llm_non_ok" if sid in non_ok else ("random_25" if sid in rnd else "")
        r["bakılacak"] = "EVET" if r["örneklem"] else "HAYIR"
    rows.sort(key=lambda r: (r["bakılacak"] != "EVET", r["satır_id"]))
    write_review(rows, REVIEW)
    print(f"review rows: {len(non_ok)} LLM non-OK + {len(rnd)} random 25% of {len(ok)} LLM-OK "
          f"= {len(non_ok) + len(rnd)} of {len(rows)}; LLM labels "
          f"{dict(Counter(r['LLM_önerisi'] for r in rows))}")


REVIEW_INSTRUCTIONS_EXTRA = [
    "BAKILACAK SATIRLAR (karar 22): 'bakılacak' = EVET olan satırlar en üstte. Yalnızca bunlara karar vermeniz yeterli; diğerlerinde LLM önerisi (OK) kullanılacak.",
    "LLM önerisi ve gerekçesi en sağdaki GİZLİ sütunlarda (LLM_önerisi, LLM_gerekçe). Uyum ölçümü yansız olsun diye kararınızı vermeden önce bunları açmamanızı öneririz (sütun başlıklarını seçip sağ tık → Göster).",
]
REVIEW_COLUMNS = [("bakılacak", 10)] + COLUMNS + [("örneklem", 11), ("LLM_önerisi", 12),
                                                  ("LLM_gerekçe", 45)]


def write_review(rows: list[dict], path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "Kontrol"
    lines = INSTRUCTIONS + REVIEW_INSTRUCTIONS_EXTRA
    for i, line in enumerate(lines, 1):
        ws.cell(row=i, column=1, value=line).font = Font(bold=(i == 1), size=12 if i == 1 else 10)
        ws.merge_cells(start_row=i, start_column=1, end_row=i, end_column=len(REVIEW_COLUMNS) - 3)
        ws.cell(row=i, column=1).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[i].height = 20 if i == 1 else 28
    hdr = len(lines) + 2
    for j, (name, width) in enumerate(REVIEW_COLUMNS, 1):
        cell = ws.cell(row=hdr, column=j, value=name)
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="E7E7E7")
        ws.column_dimensions[cell.column_letter].width = width
    for name in ("LLM_önerisi", "LLM_gerekçe"):
        col = ws.cell(row=hdr, column=[n for n, _ in REVIEW_COLUMNS].index(name) + 1).column_letter
        ws.column_dimensions[col].hidden = True
    fills = {"paraphrase": None, "edit": PatternFill("solid", fgColor="FFF4E5"),
             "pair": PatternFill("solid", fgColor="E8F3FF")}
    flag = PatternFill("solid", fgColor="FFE3E3")
    dv = DataValidation(type="list", formula1='"OK,FIX,REJECT"', allow_blank=True)
    ws.add_data_validation(dv)
    karar_col = [n for n, _ in REVIEW_COLUMNS].index("karar") + 1
    for n, r in enumerate(rows, 1):
        i = hdr + n
        for j, (name, _) in enumerate(REVIEW_COLUMNS, 1):
            cell = ws.cell(row=i, column=j, value=r.get(name, ""))
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if j == 1 and r["bakılacak"] == "EVET":
                cell.fill = flag
            elif fills[r["tür"]]:
                cell.fill = fills[r["tür"]]
        dv.add(ws.cell(row=i, column=karar_col))
    ws.freeze_panes = ws.cell(row=hdr + 1, column=2)
    last = ws.cell(row=hdr, column=len(REVIEW_COLUMNS)).column_letter
    ws.auto_filter.ref = f"A{hdr}:{last}{hdr + len(rows)}"
    wb.save(path)


# ---------------- after the review: agreement, final labels, cache_eval.jsonl ----------------
FINAL_LABELS = OUT_DIR / "final_labels.jsonl"
FIXED_COLS = ["veri_seti", "bölüm", "tür", "özgün_qid", "özgün_soru", "özgün_cevap", "aday_soru",
              "aday_cevap (pair)"]
TYPE_NAMES = {"paraphrase": "paraphrase", "edit": "near_miss_edit", "pair": "near_miss_pair"}


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    labs = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labs) / n ** 2
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def agreement_stats(a, b, n_boot=2000, seed=42):
    n = len(a)
    rng = np.random.default_rng(seed)
    ks, ps = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        aa, bb = [a[i] for i in idx], [b[i] for i in idx]
        ps.append(sum(x == y for x, y in zip(aa, bb)) / n)
        k = cohen_kappa(aa, bb)
        if k == k:
            ks.append(k)
    conf = Counter(zip(a, b))
    return {"n": n, "pct_agree": sum(x == y for x, y in zip(a, b)) / n,
            "pct_ci95": [float(np.percentile(ps, 2.5)), float(np.percentile(ps, 97.5))],
            "kappa": cohen_kappa(a, b),
            "kappa_ci95": ([float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))]
                           if ks else None),
            "confusion_llm_x_final": {f"{x}->{y}": c for (x, y), c in sorted(conf.items())}}


def finalize():
    import hashlib as _h
    _, rows = read_review(REVIEW)
    _, v0 = read_review(REVIEW_V0)
    v0 = {r["satır_id"]: r for r in v0}
    pre = {r["satır_id"]: r for r in read_jsonl(PRELABELS)}
    assert len(rows) == len(v0) == len(pre), "row counts differ"
    for r in rows:                                   # generated content must be untouched
        for c in FIXED_COLS:
            assert str(r[c]) == str(v0[r["satır_id"]][c]), f"row {r['satır_id']} column {c} changed"
        assert r["LLM_önerisi"] == pre[r["satır_id"]]["label"]

    final = []
    for r in rows:
        reviewed = r["bakılacak"] == "EVET"
        dec = str(r["karar"]).strip().upper()
        if reviewed:
            lab = dec if dec in LABELS else "REJECT"          # empty = REJECT (instructions)
        else:
            assert not dec, f"row {r['satır_id']} decided but not in the review set"
            lab = r["LLM_önerisi"]
        text = str(r["düzeltilmiş_soru"]).strip() if lab == "FIX" else r["aday_soru"]
        if lab == "FIX" and not text:
            lab = "REJECT"                                    # FIX without a corrected question
        final.append({"satır_id": r["satır_id"], "dataset": r["veri_seti"], "split": r["bölüm"],
                      "kind": r["tür"], "orig_qid": r["özgün_qid"], "orig_question": r["özgün_soru"],
                      "orig_answer": r["özgün_cevap"], "candidate": r["aday_soru"],
                      "candidate_answer": r["aday_cevap (pair)"], "question": text,
                      "new_answer": str(r["yeni_cevap (edit)"]).strip(), "llm_label": r["LLM_önerisi"],
                      "llm_reason": r["LLM_gerekçe"], "reviewed": reviewed, "sample": r["örneklem"],
                      "human_label": dec if reviewed else "", "final_label": lab,
                      "label_source": "human" if reviewed else "llm", "note": r["not"]})

    rev = [f for f in final if f["reviewed"]]
    rnd = [f for f in rev if f["sample"] == "random_25"]
    usable = lambda l: "USE" if l in ("OK", "FIX") else "REJECT"
    agree = {}
    for name, sub in (("all_reviewed", rev), ("random_25", rnd), ("llm_non_ok", [f for f in rev if f["sample"] == "llm_non_ok"])):
        a = [f["llm_label"] for f in sub]
        b = [f["final_label"] for f in sub]
        agree[name] = {"three_class": agreement_stats(a, b),
                       "binary_use_vs_reject": agreement_stats([usable(x) for x in a],
                                                               [usable(x) for x in b])}
    # unreviewed LLM-OK rows: estimated error from the random 25% (LLM said OK)
    wrong_ok = sum(f["final_label"] == "REJECT" for f in rnd)
    fix_ok = sum(f["final_label"] == "FIX" for f in rnd)
    agree["random_25_llm_ok_outcome"] = {"n": len(rnd), "final_OK": len(rnd) - wrong_ok - fix_ok,
                                         "final_FIX": fix_ok, "final_REJECT": wrong_ok}
    write_jsonl_all(FINAL_LABELS, final)

    # natural pairs: the partner question is a real dataset question with its own logs
    qs = {}
    for ds in DATASETS:
        qs.update({(ds, q.qid): q for q in load_dataset(ds)[0]})
    cands = {(c["dataset"], c["orig_qid"], c["kind"]): c for c in read_jsonl(CANDIDATES)}
    out_by_ds = {ds: [] for ds in DATASETS}
    k_by = Counter()
    keep = [f for f in final if f["final_label"] in ("OK", "FIX")]
    emb_o = embed([f["orig_question"] for f in keep])
    emb_c = embed([f["question"] for f in keep])
    for i, f in enumerate(keep):
        ds, oq = f["dataset"], qs[(f["dataset"], f["orig_qid"])]
        k_by[(ds, f["orig_qid"], f["kind"])] += 1
        rec = {"id": f"{f['orig_qid']}__{f['kind']}{k_by[(ds, f['orig_qid'], f['kind'])]}",
               "orig_id": f["orig_qid"], "type": TYPE_NAMES[f["kind"]], "dataset": ds,
               "split": f["split"], "question": f["question"], "orig_question": oq.question,
               "cosine_to_orig": round(float(emb_o[i] @ emb_c[i]), 4),
               "label": f["final_label"], "label_source": f["label_source"],
               "review_row": f["satır_id"]}
        if f["kind"] == "paraphrase":
            rec["gold"], rec["gold_aliases"] = oq.answer, list(oq.answer_aliases)
        elif f["kind"] == "edit":
            rec["gold"] = f["new_answer"] or None          # None: false-hit measurement only
            rec["gold_aliases"] = []
            rec["orig_gold"] = oq.answer
        else:
            c = cands[(ds, f["orig_qid"], "pair")]["pair"]
            p = qs[(ds, c["partner_qid"])]
            assert p.question == f["question"]
            rec["id"] = f"{f['orig_qid']}__pair_{p.qid}"
            rec["partner_qid"] = p.qid
            rec["gold"], rec["gold_aliases"] = p.answer, list(p.answer_aliases)
            rec["orig_gold"] = oq.answer
        rec["gen_prompt_version"] = (None if f["kind"] == "pair" else
                                     cands[(ds, f["orig_qid"], f["kind"])]["gen_prompt_version"])
        out_by_ds[ds].append(rec)
    summary = {"agreement": agree, "files": {}}
    for ds, recs in out_by_ds.items():
        path = ROOT / "data" / ds / "cache_eval.jsonl"
        write_jsonl_all(path, recs)
        summary["files"][ds] = {"path": f"data/{ds}/cache_eval.jsonl", "n": len(recs),
                                "sha256": _h.sha256(path.read_bytes()).hexdigest(),
                                "by_type_split": {f"{t}/{sp}": n for (t, sp), n in sorted(
                                    Counter((r["type"], r["split"]) for r in recs).items())},
                                "edits_with_gold": sum(r["type"] == "near_miss_edit" and bool(r["gold"]) for r in recs)}
    summary["final_labels"] = {f"{k}/{l}": n for (k, l), n in sorted(
        Counter((f["kind"], f["final_label"]) for f in final).items())}
    summary["by_source"] = {f"{s}/{l}": n for (s, l), n in sorted(
        Counter((f["label_source"], f["final_label"]) for f in final).items())}
    (ROOT / "results" / "cache_eval_labels.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def write_jsonl_all(path, recs):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


WORD = re.compile(r"[a-z0-9]+")


def words(t: str) -> set[str]:
    return set(WORD.findall(normalize_answer(t)))


def diversity():
    """Paraphrase diversity (final OK/FIX items): cosine to the original and word overlap.
    Uses only question text: no model answer, score or cache result is read."""
    pct = [0, 5, 10, 25, 50, 75, 90, 95, 100]
    out, csv_rows = {}, []
    allrecs = []
    for ds in DATASETS:
        allrecs += [r for r in read_jsonl(ROOT / "data" / ds / "cache_eval.jsonl")]
    groups = {}
    for r in allrecs:
        for key in ((r["dataset"], r["type"]), ("all", r["type"])):
            groups.setdefault(key, []).append(r)
    for (ds, t), recs in sorted(groups.items()):
        cos = np.array([r["cosine_to_orig"] for r in recs])
        jac = np.array([len(words(r["question"]) & words(r["orig_question"])) /
                        len(words(r["question"]) | words(r["orig_question"])) for r in recs])
        cov = np.array([len(words(r["question"]) & words(r["orig_question"])) /
                        len(words(r["question"])) for r in recs])
        same = sum(normalize_answer(r["question"]) == normalize_answer(r["orig_question"]) for r in recs)
        d = {"n": len(recs),
             "cosine": {"mean": cos.mean(), "sd": cos.std(ddof=1) if len(cos) > 1 else 0.0,
                        **{f"p{p}": float(np.percentile(cos, p)) for p in pct}},
             "cosine_share": {f">={x}": float((cos >= x).mean()) for x in (0.80, 0.85, 0.90, 0.95, 0.98)},
             "word_jaccard": {"mean": jac.mean(), **{f"p{p}": float(np.percentile(jac, p)) for p in pct}},
             "word_coverage_of_candidate": {"mean": cov.mean(), "p50": float(np.median(cov))},
             "identical_after_normalisation": same}
        out[f"{ds}/{t}"] = json.loads(json.dumps(d, default=float))
        csv_rows.append({"dataset": ds, "type": t, "n": len(recs), "cos_mean": cos.mean(),
                         **{f"cos_p{p}": np.percentile(cos, p) for p in pct},
                         "share_cos_ge_0.95": (cos >= 0.95).mean(), "jaccard_mean": jac.mean(),
                         **{f"jac_p{p}": np.percentile(jac, p) for p in (5, 25, 50, 75, 95)},
                         "identical": same})
    import csv
    with open(ROOT / "results" / "cache_eval_diversity.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0]))
        w.writeheader()
        for row in csv_rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    (ROOT / "results" / "cache_eval_diversity.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    for k, d in out.items():
        c, j = d["cosine"], d["word_jaccard"]
        print(f"{k:30s} n={d['n']:3d} cos mean {c['mean']:.3f} min {c['p0']:.3f} p5 {c['p5']:.3f} "
              f"p25 {c['p25']:.3f} p50 {c['p50']:.3f} p75 {c['p75']:.3f} p95 {c['p95']:.3f} "
              f"max {c['p100']:.3f} | >=.95 {d['cosine_share']['>=0.95']:.2f} | jac mean "
              f"{j['mean']:.3f} p50 {j['p50']:.3f} min {j['p0']:.3f} | same {d['identical_after_normalisation']}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--max-cost-usd", type=float, default=0.05)
    sub.add_parser("excel")
    pl = sub.add_parser("prelabel")
    pl.add_argument("--max-cost-usd", type=float, default=0.05)
    sub.add_parser("mark")
    sub.add_parser("finalize")
    sub.add_parser("diversity")
    args = ap.parse_args()
    if args.cmd == "generate":
        generate(args.max_cost_usd)
    elif args.cmd == "excel":
        build_excel()
    elif args.cmd == "prelabel":
        prelabel(args.max_cost_usd)
    elif args.cmd == "mark":
        mark()
    elif args.cmd == "finalize":
        finalize()
    else:
        diversity()


if __name__ == "__main__":
    main()
