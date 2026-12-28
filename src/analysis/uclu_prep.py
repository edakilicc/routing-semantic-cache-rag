"""Adds to the val stream: Qwen4 R1 confidence, one local search per question (timed) and the runs' cited paragraphs.

    python -m src.analysis.uclu_prep <ds> <work dir>
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from src.analysis import racax_lib as X
from src.metrics import normalize_answer
from src.retrieval import HybridRetriever
from src.routing_v2 import FeatureExtractor


def main():
    ds, work = sys.argv[1], Path(sys.argv[2])
    z = X.load_stream(ds, work)
    r = {p: pickle.loads((X.RES / "routers" / f"p2_router_{ds}{p}_r1.pkl").read_bytes())["model"] for p in ("", "_qwen4")}
    fx, ret = FeatureExtractor(f"{ds}_p2"), HybridRetriever.for_dataset(f"{ds}_p2")
    ret.search("warm up", k=3)
    diff = []
    for i in z["stream"]:
        h = fx([i.text])
        diff.append(abs(float(r[""].predict_proba(h)[0, 1]) - i.p_hat))
        t0 = time.perf_counter(); i.p_qwen = float(r["_qwen4"].predict_proba(h)[0, 1])
        t1 = time.perf_counter(); top = ret.search(i.text, k=3)
        i.t_qwen_ms, i.t_search_ms = (t1 - t0) * 1e3, (time.perf_counter() - t1) * 1e3
        i.top_ids = [p["doc_id"] for p in top]
        i.top_text = [f" {normalize_answer(p['title'] + ' ' + p['text'][:1500])} " for p in top]
        i.support = {m: list(i.runs[m].rec.get("supporting_doc_ids") or []) for m in "SL"}
    assert max(diff) < 1e-6, "R1 not reproduced"
    for i in z["stream"]:
        for m in list(i.runs.values()):
            m.rec = None
        i.runs = {m: i.runs[m] for m in "SL"}
    (work / f"uclu_stream_{ds}.pkl").write_bytes(pickle.dumps(z))
    print(ds, "R1 max diff", max(diff), "mean ms: qwen R1", np.mean([i.t_qwen_ms for i in z["stream"]]).round(2),
          "search", np.mean([i.t_search_ms for i in z["stream"]]).round(1))


if __name__ == "__main__":
    main()
