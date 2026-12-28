"""Phase 2 derived items: paraphrases and near-miss edits (PLAN.md 6.0, 6.1).

  python -m src.cache_eval_p2 generate --max-cost-usd 0.35   # 120b: 2 paraphrases + 1 edit
  python -m src.cache_eval_p2 prelabel --max-cost-usd 0.35   # 20b pre-labels every row
  python -m src.cache_eval_p2 review                         # review list (Excel) for the user
  python -m src.cache_eval_p2 finalize                       # final labels -> data/<ds>_p2/cache_eval.jsonl

Per dataset (hotpotqa_p2, musique_p2): 400 originals (val 150, test 250; type-stratified,
seed 42). Each gets 2 paraphrases (Phase 1 prompt, unchanged) and 1 near-miss edit of an
assigned kind (entity, number/date, ordinal, relation; balanced, seeded); if the question
has nothing of that kind the model says NONE and an entity edit is asked instead.
Review list = every edit + every row the 20b pre-label did not call OK + a seeded 10% of
the OK paraphrases. Unreviewed rows keep the 20b label; reviewed rows take the human
decision (empty = REJECT). No model answer or score is read here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter

from src.budget import check_room
from src.cache_eval import (PARA_SYSTEM, PRELABEL_PROMPT_VERSION, PRELABEL_SYSTEM,
                            PRELABEL_USER, USER_TEMPLATE, agreement_stats, clean_single,
                            parse_paraphrases, parse_prelabel, read_review, write_jsonl_all)
from src.config import ROOT, load_config
from src.cost import call_cost
from src.data import load_dataset
from src.data.prepare import quota_split
from src.llm import LLMClient
from src.logging_utils import append_jsonl, read_jsonl
from src.retrieval import embed

DATASETS = ("hotpotqa_p2", "musique_p2")
N_ORIG = {"val": 150, "test": 250}
EDIT_KINDS = ("entity", "number_date", "ordinal", "relation")
REVIEW_OK_SHARE = 0.10

EDIT_TYPED_SYSTEM = (
    "You create near-miss test questions. Make exactly ONE change of the requested kind so "
    "that the question stays natural and answerable but its correct answer is different. "
    "Kinds: entity = replace one named entity (person, place, work or organization) with a "
    "different real one; number_date = change one number or date; ordinal = change one "
    "ordinal or superlative word (for example first/second/last, largest/smallest, "
    "earliest/latest); relation = change the relation that is asked about (for example "
    "father to mother, director to producer, born to died) and keep the entities. Keep every "
    "other word the same. If the question contains nothing of the requested kind, reply "
    "exactly NONE. Otherwise write only the new question.")
EDIT_USER = "Kind: {kind}\nQuestion: {question}"
GEN_PROMPT_VERSION = hashlib.sha1("\n".join(
    [PARA_SYSTEM, USER_TEMPLATE, EDIT_TYPED_SYSTEM, EDIT_USER]).encode()).hexdigest()[:10]

OUT = ROOT / "data" / "cache_eval_p2"
CANDIDATES = OUT / "candidates.jsonl"
PRELABELS = OUT / "prelabels.jsonl"
REVIEW = OUT / "review_p2.xlsx"
REVIEW_BLIND = OUT / "review_p2_blind.xlsx"   # blind copy for the human decision (no pre-label)
GEN_LOG = ROOT / "logs" / "p2_cache_eval_gen.jsonl"
PRELABEL_LOG = ROOT / "logs" / "p2_cache_eval_prelabel.jsonl"


def select(questions, seed):
    out = []
    for split, k in N_ORIG.items():
        pool = sorted((q for q in questions if q.split == split), key=lambda q: q.qid)
        a = quota_split(pool, {"selected": k, "rest": len(pool) - k}, random.Random(seed))
        sel = [q for q in pool if a[q.qid] == "selected"]
        kinds = [EDIT_KINDS[i % len(EDIT_KINDS)] for i in range(len(sel))]
        random.Random(seed).shuffle(kinds)
        out += [(q, kd) for q, kd in zip(sel, kinds)]
    return out


def _cost(model, r, cfg):
    return call_cost(model, r.input_tokens, r.output_tokens, r.reasoning_tokens,
                     r.cached_input_tokens or 0, cfg)


def generate(max_cost: float):
    cfg = load_config()
    check_room(max_cost, cfg)
    strong, seed = cfg["models"]["strong"], cfg["seed"]
    client = LLMClient(cfg)
    OUT.mkdir(parents=True, exist_ok=True)
    done = {(r["dataset"], r["orig_qid"], r["kind"]) for r in read_jsonl(CANDIDATES)} \
        if CANDIDATES.exists() else set()
    spent = 0.0
    for ds in DATASETS:
        qs, _ = load_dataset(ds)
        sel = select(qs, seed)
        print(f"{ds}: {len(sel)} originals {dict(Counter(q.split for q, _ in sel))}, "
              f"edit kinds {dict(Counter(k for _, k in sel))}", flush=True)
        for q, kind in sel:
            base = {"dataset": ds, "split": q.split, "orig_qid": q.qid, "qtype": q.qtype,
                    "orig_question": q.question, "orig_answer": q.answer,
                    "gen_prompt_version": GEN_PROMPT_VERSION}
            for job in ("paraphrase", "edit"):
                if (ds, q.qid, job) in done:
                    continue
                if spent >= max_cost:
                    raise SystemExit(f"STOP: spent {spent:.4f} USD >= {max_cost}")
                extra = {"task": f"p2_cache_eval_{job}", "dataset": ds, "orig_qid": q.qid,
                         "gen_prompt_version": GEN_PROMPT_VERSION}
                if job == "paraphrase":
                    msgs = [{"role": "system", "content": PARA_SYSTEM},
                            {"role": "user", "content": USER_TEMPLATE.format(question=q.question)}]
                    r = client.chat(strong, msgs, log_path=GEN_LOG, log_extra=extra)
                    spent += _cost(strong, r, cfg)
                    append_jsonl(CANDIDATES, {**base, "kind": "paraphrase",
                                              "candidates": parse_paraphrases(r.content),
                                              "raw": r.content, "error_code": r.error_code})
                    continue
                used_kind, text, raws = kind, "", []
                for k in (kind, "entity") if kind != "entity" else ("entity",):
                    msgs = [{"role": "system", "content": EDIT_TYPED_SYSTEM},
                            {"role": "user", "content": EDIT_USER.format(kind=k, question=q.question)}]
                    r = client.chat(strong, msgs, log_path=GEN_LOG,
                                    log_extra={**extra, "edit_kind": k})
                    spent += _cost(strong, r, cfg)
                    raws.append(r.content)
                    text = clean_single(r.content)
                    if text and text.strip().upper() != "NONE":
                        used_kind = k
                        break
                    text = ""
                append_jsonl(CANDIDATES, {**base, "kind": "edit", "edit_kind_assigned": kind,
                                          "edit_kind": used_kind if text else None,
                                          "candidates": [text] if text else [], "raw": raws,
                                          "error_code": r.error_code})
    n = Counter((c["dataset"], c["kind"], len(c["candidates"])) for c in read_jsonl(CANDIDATES))
    print(f"generation spend this run: {spent:.4f} USD; candidates: {dict(n)}")


def rows():
    """One row per candidate question, with a stable id."""
    out = []
    for c in read_jsonl(CANDIDATES):
        for i, text in enumerate(c["candidates"], 1):
            out.append({"row_id": f"{c['dataset']}|{c['orig_qid']}|{c['kind']}{i}",
                        "dataset": c["dataset"], "split": c["split"], "kind": c["kind"],
                        "edit_kind": c.get("edit_kind"), "orig_qid": c["orig_qid"],
                        "orig_question": c["orig_question"], "orig_answer": c["orig_answer"],
                        "candidate": text})
    return out


def prelabel(max_cost: float):
    cfg = load_config()
    check_room(max_cost, cfg)
    small = cfg["models"]["small"]
    client = LLMClient(cfg)
    done = {r["row_id"] for r in read_jsonl(PRELABELS)} if PRELABELS.exists() else set()
    spent, n = 0.0, 0
    for row in rows():
        if row["row_id"] in done:
            continue
        if spent >= max_cost:
            print(f"STOP: spent {spent:.4f} USD >= {max_cost}")
            break
        msgs = [{"role": "system", "content": PRELABEL_SYSTEM},
                {"role": "user", "content": PRELABEL_USER.format(
                    kind=row["kind"], oq=row["orig_question"], oa=row["orig_answer"],
                    cq=row["candidate"], ca="")}]
        r = client.chat(small, msgs, log_path=PRELABEL_LOG,
                        log_extra={"task": "p2_cache_eval_prelabel", "row_id": row["row_id"],
                                   "prompt_version": PRELABEL_PROMPT_VERSION})
        spent += _cost(small, r, cfg)
        lab, why = parse_prelabel(r.content)
        append_jsonl(PRELABELS, {"row_id": row["row_id"], "label": lab, "reason": why,
                                 "raw": r.content, "error_code": r.error_code, "model": small,
                                 "prompt_version": PRELABEL_PROMPT_VERSION})
        n += 1
    labs = Counter((r["row_id"].split("|")[2].rstrip("0123456789"), r["label"])
                   for r in read_jsonl(PRELABELS))
    print(f"pre-labelled {n} rows now, spend {spent:.4f} USD; labels: {dict(labs)}")


COLUMNS = [("satır_id", 34), ("veri_seti", 12), ("bölüm", 7), ("tür", 10), ("değişiklik", 12),
           ("kontrol_gerekçesi", 36), ("soru (aday)", 60), ("kaynak_soru", 60), ("kaynak_qid", 16),
           ("beklenen_cevap", 34), ("karar", 9), ("düzeltilmiş_soru", 40),
           ("yeni_cevap (düzenleme, isteğe bağlı)", 24), ("not", 24)]
INSTRUCTIONS = [
    "KONTROL LİSTESİ (Aşama 2, PLAN.md 6.0). Her satır için 'karar' sütununa OK, FIX ya da REJECT yazın.",
    "Parafraz: aynı şeyi soruyor, isim/tarih/sayı korunmuş, bilgi eklenmemiş/çıkarılmamış ve cevap 'beklenen_cevap' ile aynı → OK. Küçük bir düzeltme gerekiyorsa FIX ve 'düzeltilmiş_soru'ya düzeltilmiş hâli. Anlam ya da cevap değişiyorsa REJECT.",
    "Düzenleme: tek bir değişiklik var, soru doğal ve cevaplanabilir, cevabı kaynak sorununkinden FARKLI → OK. Cevap aynı kalıyorsa ya da soru anlamsızsa REJECT. Yeni cevabı biliyorsanız 'yeni_cevap' sütununa yazabilirsiniz (isteğe bağlı; yazılmazsa düzenleme yalnızca false hit ölçümünde kullanılır).",
    "Boş 'karar' = REJECT sayılır. 'soru (aday)', 'kaynak_soru', 'beklenen_cevap' sütunlarını değiştirmeyin.",
]


def review():
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    cfg = load_config()
    pre = {r["row_id"]: r for r in read_jsonl(PRELABELS)}
    allrows = rows()
    missing = [r["row_id"] for r in allrows if r["row_id"] not in pre]
    if missing:
        raise SystemExit(f"{len(missing)} rows without a pre-label; run prelabel first")
    ok_para = sorted(r["row_id"] for r in allrows if r["kind"] == "paraphrase"
                     and pre[r["row_id"]]["label"] == "OK")
    rnd = set(random.Random(cfg["seed"]).sample(ok_para, round(REVIEW_OK_SHARE * len(ok_para))))
    sel = []
    for r in allrows:
        p = pre[r["row_id"]]
        if r["kind"] == "edit":
            why, order = "düzenleme (hepsi kontrol edilir)", 0
            if p["label"] != "OK":
                why += f"; 20b: {p['label']} - {p['reason']}"
        elif p["label"] != "OK":
            why, order = f"şüpheli: 20b {p['label']} - {p['reason']}", 1
        elif r["row_id"] in rnd:
            why, order = "rastgele örneklem (%10, 20b OK)", 2
        else:
            continue
        exp = (r["orig_answer"] if r["kind"] == "paraphrase"
               else f"kaynaktan FARKLI olmalı (kaynak cevap: {r['orig_answer']})")
        sel.append((order, r["dataset"], r["row_id"], [
            r["row_id"], r["dataset"], r["split"], r["kind"], r["edit_kind"] or "",
            why, r["candidate"], r["orig_question"], r["orig_qid"], exp, "", "", "", ""]))
    sel.sort(key=lambda x: (x[0], x[1], x[2]))
    wb = Workbook()
    ws = wb.active
    ws.title = "Kontrol"
    for i, t in enumerate(INSTRUCTIONS, 1):
        ws.cell(row=i, column=1, value=t).font = Font(bold=(i == 1))
    hdr = len(INSTRUCTIONS) + 2
    for j, (name, width) in enumerate(COLUMNS, 1):
        c = ws.cell(row=hdr, column=j, value=name)
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDDDDD")
        ws.column_dimensions[c.column_letter].width = width
    dv = DataValidation(type="list", formula1='"OK,FIX,REJECT"', allow_blank=True)
    ws.add_data_validation(dv)
    for i, (_, _, _, vals) in enumerate(sel, hdr + 1):
        for j, v in enumerate(vals, 1):
            ws.cell(row=i, column=j, value=v).alignment = Alignment(wrap_text=True, vertical="top")
        dv.add(ws.cell(row=i, column=11))
    ws.freeze_panes = ws.cell(row=hdr + 1, column=1)
    REVIEW.parent.mkdir(parents=True, exist_ok=True)
    if REVIEW.exists():
        raise SystemExit(f"{REVIEW} exists; not overwriting the user's file")
    wb.save(REVIEW)
    print(f"review list: {len(sel)} rows "
          f"{dict(Counter((x[1], x[0]) for x in sel))} (0 edit, 1 suspicious, 2 random) -> {REVIEW}")

BLIND_INSTRUCTIONS = [
    "KÖR KONTROL LİSTESİ (Aşama 2, PLAN.md 6.0). Bu kopyada otomatik ön etiket ve seçim gerekçesi YOK; satırlar rastgele sıradadır (seed 42).",
] + INSTRUCTIONS[1:] + [
    "'kaynak_paragraflar' kaynak sorunun altın destek paragraflarıdır (cevabın dayandığı metin). Düzenlemelerin otomatik üretilmiş yeni cevabı yoktur; "
    "'yeni_cevap' yazarsanız dayandığı kanıtı (paragraf başlığı + kısa alıntı) 'yeni_cevap_kanıtı' sütununa yazın.",
]
BLIND_COLUMNS = [("satır_id", 34), ("veri_seti", 12), ("bölüm", 7), ("tür", 10), ("değişiklik", 12),
                 ("soru (aday)", 60), ("kaynak_soru", 60), ("kaynak_qid", 16), ("beklenen_cevap", 34),
                 ("kaynak_paragraflar", 90), ("karar", 9), ("düzeltilmiş_soru", 40),
                 ("yeni_cevap (düzenleme, isteğe bağlı)", 24), ("yeni_cevap_kanıtı", 40), ("not", 24)]


def blind():
    """Blind copy of the review list: same rows as review_p2.xlsx, without the 20b pre-label
    and the selection reason (which reveals it), shuffled (seed 42), plus the source
    question's gold supporting paragraphs. The original file is only read."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    cfg = load_config()
    if REVIEW_BLIND.exists():
        raise SystemExit(f"{REVIEW_BLIND} exists; not overwriting")
    _, rev = read_review(REVIEW)
    data = {ds: load_dataset(ds) for ds in DATASETS}
    qs = {(ds, q.qid): q for ds, (ql, _) in data.items() for q in ql}
    rev = sorted(rev, key=lambda r: r["satır_id"])
    random.Random(cfg["seed"]).shuffle(rev)
    wb = Workbook()
    ws = wb.active
    ws.title = "Kontrol"
    for i, t in enumerate(BLIND_INSTRUCTIONS, 1):
        ws.cell(row=i, column=1, value=t).font = Font(bold=(i == 1))
    hdr = len(BLIND_INSTRUCTIONS) + 2
    for j, (name, width) in enumerate(BLIND_COLUMNS, 1):
        c = ws.cell(row=hdr, column=j, value=name)
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDDDDD")
        ws.column_dimensions[c.column_letter].width = width
    dv = DataValidation(type="list", formula1='"OK,FIX,REJECT"', allow_blank=True)
    ws.add_data_validation(dv)
    kcol = [n for n, _ in BLIND_COLUMNS].index("karar") + 1
    for i, r in enumerate(rev, hdr + 1):
        ds = r["veri_seti"]
        q = qs[(ds, str(r["kaynak_qid"]))]
        paras = data[ds][1]
        src = "\n\n".join(f"[{paras[d].title}] {paras[d].text}" for d in q.supporting_doc_ids)
        vals = {**r, "kaynak_paragraflar": src[:32000], "yeni_cevap_kanıtı": ""}
        for j, (name, _) in enumerate(BLIND_COLUMNS, 1):
            ws.cell(row=i, column=j, value=vals.get(name, "")).alignment = Alignment(
                wrap_text=True, vertical="top")
        dv.add(ws.cell(row=i, column=kcol))
    ws.freeze_panes = ws.cell(row=hdr + 1, column=1)
    wb.save(REVIEW_BLIND)
    print(f"blind review list: {len(rev)} rows {dict(Counter((r['veri_seti'], r['tür']) for r in rev))} -> {REVIEW_BLIND}")


REVIEW_DONE = REVIEW                                   # filled list (blind columns), 993 rows
REVIEW_EXTRA_DONE = OUT / "review_p2_extra_done.xlsx"  # filled extra list, 400 rows


def selection_reasons() -> dict:
    """The review() selection (edit / suspicious / random 10 %), rebuilt from the pre-labels
    and the seed: the filled file has no reason column (it was filled in blind format)."""
    cfg = load_config()
    pre = {r["row_id"]: r for r in read_jsonl(PRELABELS)}
    allrows = rows()
    ok_para = sorted(r["row_id"] for r in allrows if r["kind"] == "paraphrase"
                     and pre[r["row_id"]]["label"] == "OK")
    rnd = set(random.Random(cfg["seed"]).sample(ok_para, round(REVIEW_OK_SHARE * len(ok_para))))
    why = {}
    for r in allrows:
        lab = pre[r["row_id"]]["label"]
        if r["kind"] == "edit":
            why[r["row_id"]] = "düzenleme"
        elif lab != "OK":
            why[r["row_id"]] = "şüpheli"
        elif r["row_id"] in rnd:
            why[r["row_id"]] = "rastgele"
    return why


def _decision(h, candidate):
    assert str(h["soru (aday)"]) == candidate, f"{h['satır_id']}: candidate changed"
    dec = str(h["karar"]).strip().upper()
    lab = dec if dec in ("OK", "FIX", "REJECT") else "REJECT"
    if str(h.get("not", "")).strip().upper().startswith(("BELIRSIZ", "BELİRSİZ")):
        lab = "REJECT"                  # user rule: BELIRSIZ stays REJECT
    text = str(h["düzeltilmiş_soru"]).strip() if lab == "FIX" else candidate
    if lab == "FIX" and not text:
        lab = "REJECT"
    return lab, text, str(h["yeni_cevap (düzenleme, isteğe bağlı)"]).strip(), \
        str(h.get("yeni_cevap_kanıtı", "")).strip()


def finalize(review_file=None):
    """Merge the two filled lists (main + targeted extra edits) into data/<ds>/cache_eval.jsonl.
    Method: LLM-assisted, human-approved review (PLAN.md 6.1)."""
    import hashlib as _h
    pre = {r["row_id"]: r for r in read_jsonl(PRELABELS)}
    why = selection_reasons()
    _, rev = read_review(review_file or REVIEW_DONE)
    rev = {r["satır_id"]: r for r in rev}
    assert set(rev) == set(why), "filled list rows differ from the rebuilt selection"
    _, rex = read_review(REVIEW_EXTRA_DONE)
    rex = {r["satır_id"]: r for r in rex}
    extra_rows = rows_extra()
    assert set(rex) == {r["row_id"] for r in extra_rows}, "extra list rows differ"
    qs = {}
    for ds in DATASETS:
        qs.update({(ds, q.qid): q for q in load_dataset(ds)[0]})
    final = []
    for r in rows():
        h = rev.get(r["row_id"])
        if h is not None:
            lab, text, new_ans, ev = _decision(h, r["candidate"])
            src = "human"
        else:
            lab, text, new_ans, ev, src = pre[r["row_id"]]["label"], r["candidate"], "", "", "llm"
            assert r["kind"] == "paraphrase" and lab == "OK"
        final.append({**r, "llm_label": pre[r["row_id"]]["label"], "final_label": lab,
                      "question": text, "new_answer": new_ans, "new_answer_evidence": ev,
                      "label_source": src, "reason": why.get(r["row_id"], ""),
                      "extra": False, "gen_prompt_version": GEN_PROMPT_VERSION})
    for r in extra_rows:
        lab, text, new_ans, ev = _decision(rex[r["row_id"]], r["candidate"])
        final.append({**r, "llm_label": None, "final_label": lab, "question": text,
                      "new_answer": new_ans, "new_answer_evidence": ev, "label_source": "human",
                      "reason": "ek düzenleme", "extra": True,
                      "gen_prompt_version": GEN_EXTRA_PROMPT_VERSION})
    keep = [f for f in final if f["final_label"] in ("OK", "FIX")]
    eo, ec = embed([f["orig_question"] for f in keep]), embed([f["question"] for f in keep])
    out = {ds: [] for ds in DATASETS}
    k_by = Counter()
    for i, f in enumerate(keep):
        q = qs[(f["dataset"], f["orig_qid"])]
        assert f["split"] == q.split
        k_by[(f["dataset"], f["orig_qid"], f["kind"])] += 1
        rec = {"id": f"{f['orig_qid']}__{f['kind']}{k_by[(f['dataset'], f['orig_qid'], f['kind'])]}",
               "orig_id": f["orig_qid"], "type": "paraphrase" if f["kind"] == "paraphrase" else "near_miss_edit",
               "dataset": f["dataset"], "split": f["split"], "question": f["question"],
               "orig_question": q.question, "cosine_to_orig": round(float(eo[i] @ ec[i]), 4),
               "label": f["final_label"], "label_source": f["label_source"],
               "edit_kind": f["edit_kind"], "extra": f["extra"], "review_row_id": f["row_id"],
               "gen_prompt_version": f["gen_prompt_version"]}
        if f["kind"] == "paraphrase":
            rec["gold"], rec["gold_aliases"] = q.answer, list(q.answer_aliases)
        else:
            rec["gold"], rec["gold_aliases"], rec["orig_gold"] = f["new_answer"] or None, [], q.answer
            rec["gold_evidence"] = f["new_answer_evidence"] or None
        out[f["dataset"]].append(rec)
    prel = [f for f in final if f["label_source"] == "human" and f["llm_label"] is not None]
    rnd = [f for f in prel if f["reason"] == "rastgele"]
    summary = {"method": "LLM-assisted, human-approved review (not independent of the LLM)",
               "rules": "BELIRSIZ -> REJECT; FIX uses the corrected question; edit valid only if "
                        "meaningful on its own and the old answer is wrong for it",
               "review_files": {"main": str(review_file or REVIEW_DONE), "extra": str(REVIEW_EXTRA_DONE)},
               "final_labels": {f"{d}/{k}/{l}": n for (d, k, l), n in sorted(
                   Counter((f["dataset"], f["kind"], f["final_label"]) for f in final).items())},
               "edits_kept_by_kind_split": {f"{d}/{e}/{sp}": n for (d, e, sp), n in sorted(
                   Counter((f["dataset"], f["edit_kind"], f["split"]) for f in keep
                           if f["kind"] == "edit").items())},
               "agreement_reviewed_prelabelled": agreement_stats(
                   [f["llm_label"] for f in prel], [f["final_label"] for f in prel]),
               "random_ok_outcome": dict(Counter(f["final_label"] for f in rnd)), "files": {}}
    for ds, recs in out.items():
        path = ROOT / "data" / ds / "cache_eval.jsonl"
        write_jsonl_all(path, recs)
        summary["files"][ds] = {"n": len(recs), "sha256": _h.sha256(path.read_bytes()).hexdigest(),
                                "by_type_split": {f"{t}/{sp}": n for (t, sp), n in sorted(
                                    Counter((r["type"], r["split"]) for r in recs).items())}}
    (ROOT / "results" / "p2_cache_eval_labels.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "agreement_reviewed_prelabelled"},
                     indent=1, ensure_ascii=False))


# ---- Targeted extra generation (PLAN.md 6.1, registered deviation, 16.12.2026) ----
CANDIDATES_EXTRA = OUT / "candidates_extra.jsonl"
REVIEW_EXTRA_BLIND = OUT / "review_p2_extra_blind.xlsx"
GEN_EXTRA_LOG = ROOT / "logs" / "p2_cache_eval_gen_extra.jsonl"
EXTRA_KINDS = ("ordinal", "number_date")
EDIT_TARGETED_SYSTEM = (
    "You create near-miss test questions. Make exactly ONE change of the requested kind and "
    "keep every other word the same. Kinds: ordinal = change one ordinal or superlative word "
    "(for example first to second, last to first, largest to smallest, earliest to latest, "
    "most to least); number_date = change one number, year or date (for example 1998 to "
    "2003, two to three, March to June). The new question must be meaningful on its own: no "
    "false premise, roles not mixed up, and answerable in principle. The correct answer to "
    "the original question must be WRONG for the new question. Do not use any other kind of "
    "change. If no such change is possible, reply exactly NONE. Otherwise write only the new "
    "question.")
GEN_EXTRA_PROMPT_VERSION = hashlib.sha1(
    "\n".join([EDIT_TARGETED_SYSTEM, EDIT_USER]).encode()).hexdigest()[:10]
_ORD_RE = (r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|"
           r"twelfth|\d+(st|nd|rd|th)|last|most|least|[a-z]{2,}est)\b")
_NUM_RE = (r"\b\d+\b|\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
           r"twenty|thirty|hundred|thousand|million|billion|January|February|March|April|May|"
           r"June|July|August|September|October|November|December)\b")
_NOT_SUPERLATIVE = {"interest", "forest", "contest", "west", "best", "test", "rest", "nest",
                    "guest", "quest", "honest", "request", "protest", "manifest", "harvest",
                    "suggest", "digest", "arrest", "invest", "chest", "crest", "pest", "vest",
                    "zest", "modest", "everest", "budapest", "bucharest", "midwest", "southwest",
                    "northwest", "earnest", "conquest", "inquest", "priest", "behest",
                    "attest", "detest", "unrest", "celest"}


def eligible(question: str, kind: str) -> bool:
    import re
    if kind == "number_date":
        return re.search(_NUM_RE, question, re.I) is not None
    for m in re.finditer(_ORD_RE, question, re.I):
        w = m.group(0).lower()
        if not w.endswith("est") or w in ("most", "least") or w not in _NOT_SUPERLATIVE:
            return True
    return False


def extra_jobs():
    done = {(c["dataset"], c["orig_qid"], c.get("edit_kind_assigned"))
            for c in read_jsonl(CANDIDATES) if c["kind"] == "edit"}
    jobs = []
    for ds in DATASETS:
        for q in sorted(load_dataset(ds)[0], key=lambda q: q.qid):
            for kind in EXTRA_KINDS:
                if (ds, q.qid, kind) not in done and eligible(q.question, kind):
                    jobs.append((ds, q, kind))
    return jobs


def generate_extra(max_cost: float, dry_run: bool = False):
    cfg = load_config()
    jobs = extra_jobs()
    print(f"extra jobs: {dict(Counter((ds, q.split, k) for ds, q, k in jobs))} "
          f"(total {len(jobs)})", flush=True)
    if dry_run:
        return
    check_room(max_cost, cfg)
    strong = cfg["models"]["strong"]
    client = LLMClient(cfg)
    done = {(r["dataset"], r["orig_qid"], r["edit_kind_assigned"])
            for r in read_jsonl(CANDIDATES_EXTRA)} if CANDIDATES_EXTRA.exists() else set()
    spent = 0.0
    for ds, q, kind in jobs:
        if (ds, q.qid, kind) in done:
            continue
        if spent >= max_cost:
            raise SystemExit(f"STOP: spent {spent:.4f} USD >= {max_cost}")
        msgs = [{"role": "system", "content": EDIT_TARGETED_SYSTEM},
                {"role": "user", "content": EDIT_USER.format(kind=kind, question=q.question)}]
        r = client.chat(strong, msgs, log_path=GEN_EXTRA_LOG, log_extra={
            "task": "p2_cache_eval_edit_extra", "dataset": ds, "orig_qid": q.qid,
            "edit_kind": kind, "gen_prompt_version": GEN_EXTRA_PROMPT_VERSION})
        spent += _cost(strong, r, cfg)
        text = clean_single(r.content)
        if not text or text.strip().upper() == "NONE":
            text = ""
        append_jsonl(CANDIDATES_EXTRA, {
            "dataset": ds, "split": q.split, "orig_qid": q.qid, "qtype": q.qtype,
            "orig_question": q.question, "orig_answer": q.answer, "kind": "edit",
            "extra": True, "edit_kind_assigned": kind, "edit_kind": kind if text else None,
            "candidates": [text] if text else [], "raw": r.content, "error_code": r.error_code,
            "gen_prompt_version": GEN_EXTRA_PROMPT_VERSION})
    n = Counter((c["dataset"], c["split"], c["edit_kind_assigned"], len(c["candidates"]))
                for c in read_jsonl(CANDIDATES_EXTRA))
    print(f"extra generation spend this run: {spent:.4f} USD; candidates: {dict(sorted(n.items()))}")


def rows_extra():
    import re
    out = []
    norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()
    for c in read_jsonl(CANDIDATES_EXTRA):
        for i, text in enumerate(c["candidates"], 1):
            if norm(text) == norm(c["orig_question"]):
                continue  # identical to the original: not a change
            out.append({"row_id": f"{c['dataset']}|{c['orig_qid']}|xedit_{c['edit_kind']}{i}",
                        "dataset": c["dataset"], "split": c["split"], "kind": "edit",
                        "edit_kind": c["edit_kind"], "orig_qid": c["orig_qid"],
                        "orig_question": c["orig_question"], "orig_answer": c["orig_answer"],
                        "candidate": text})
    return out


EXTRA_INSTRUCTIONS = [
    "KÖR KONTROL LİSTESİ, EK DÜZENLEMELER (Aşama 2, PLAN.md 6.1 kayıtlı sapma). Yalnızca sıra sayısı ve sayı/tarih düzenlemeleri; otomatik ön etiket yok; satırlar rastgele sıradadır (seed 42).",
    "Geçerli düzenleme (OK): tek bir değişiklik var; yeni soru kendi başına anlamlı (yanlış öncül yok, roller karışmamış, cevaplanabilir) ve kaynak cevap yeni soru için YANLIŞ. Yeni cevabı bulmak zorunlu değil. Değilse REJECT; küçük bir düzeltmeyle geçerli olacaksa FIX ve 'düzeltilmiş_soru'.",
    "Emin değilseniz 'not' sütununa BELIRSIZ yazın (REJECT sayılır). Boş 'karar' = REJECT. 'soru (aday)', 'kaynak_soru', 'beklenen_cevap' sütunlarını değiştirmeyin.",
    "'kaynak_paragraflar' kaynak sorunun altın destek paragraflarıdır. 'yeni_cevap' yazarsanız dayandığı kanıtı (paragraf başlığı + kısa alıntı) 'yeni_cevap_kanıtı' sütununa yazın.",
]


def review_extra():
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    cfg = load_config()
    if REVIEW_EXTRA_BLIND.exists():
        raise SystemExit(f"{REVIEW_EXTRA_BLIND} exists; not overwriting")
    data = {ds: load_dataset(ds) for ds in DATASETS}
    qs = {(ds, q.qid): q for ds, (ql, _) in data.items() for q in ql}
    rs = sorted(rows_extra(), key=lambda r: r["row_id"])
    random.Random(cfg["seed"]).shuffle(rs)
    wb = Workbook()
    ws = wb.active
    ws.title = "Kontrol"
    for i, t in enumerate(EXTRA_INSTRUCTIONS, 1):
        ws.cell(row=i, column=1, value=t).font = Font(bold=(i == 1))
    hdr = len(EXTRA_INSTRUCTIONS) + 2
    for j, (name, width) in enumerate(BLIND_COLUMNS, 1):
        c = ws.cell(row=hdr, column=j, value=name)
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="DDDDDD")
        ws.column_dimensions[c.column_letter].width = width
    dv = DataValidation(type="list", formula1='"OK,FIX,REJECT"', allow_blank=True)
    ws.add_data_validation(dv)
    kcol = [n for n, _ in BLIND_COLUMNS].index("karar") + 1
    for i, r in enumerate(rs, hdr + 1):
        q = qs[(r["dataset"], r["orig_qid"])]
        paras = data[r["dataset"]][1]
        src = "\n\n".join(f"[{paras[d].title}] {paras[d].text}" for d in q.supporting_doc_ids)
        vals = {"satır_id": r["row_id"], "veri_seti": r["dataset"], "bölüm": r["split"],
                "tür": "edit", "değişiklik": r["edit_kind"], "soru (aday)": r["candidate"],
                "kaynak_soru": r["orig_question"], "kaynak_qid": r["orig_qid"],
                "beklenen_cevap": f"kaynaktan FARKLI olmalı (kaynak cevap: {r['orig_answer']})",
                "kaynak_paragraflar": src[:32000]}
        for j, (name, _) in enumerate(BLIND_COLUMNS, 1):
            ws.cell(row=i, column=j, value=vals.get(name, "")).alignment = Alignment(
                wrap_text=True, vertical="top")
        dv.add(ws.cell(row=i, column=kcol))
    ws.freeze_panes = ws.cell(row=hdr + 1, column=1)
    wb.save(REVIEW_EXTRA_BLIND)
    print(f"extra blind review list: {len(rs)} rows "
          f"{dict(Counter((r['dataset'], r['split'], r['edit_kind']) for r in rs))} -> {REVIEW_EXTRA_BLIND}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["generate", "prelabel", "review", "blind", "finalize",
                                       "generate-extra", "review-extra"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-cost-usd", type=float, default=None)
    ap.add_argument("--review-file", default=None,
                    help="filled-in list for finalize (e.g. data/cache_eval_p2/review_p2_blind.xlsx)")
    a = ap.parse_args()
    {"generate": lambda: generate(a.max_cost_usd), "prelabel": lambda: prelabel(a.max_cost_usd),
     "review": review, "blind": blind,
     "generate-extra": lambda: generate_extra(a.max_cost_usd, a.dry_run), "review-extra": review_extra,
     "finalize": lambda: finalize(a.review_file and ROOT / a.review_file)}[a.what]()


if __name__ == "__main__":
    main()
