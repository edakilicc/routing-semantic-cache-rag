"""Paper figures for Phase 2 (no new numbers: everything is read from results/).

  python -m src.analysis.paper_figures_p2            # all
  python -m src.analysis.paper_figures_p2 pareto     # main: 20b test EM-cost (6 points); RACA tau_adm curve;
                                                     # appendix: 20b test/val all routers, calibration
  python -m src.analysis.paper_figures_p2 schemas    # arch.png, eval.png

Main-text figures use full-word labels and at most three colours. Numbers that appear inside the schematics
(training/val/test sizes) are read from paper/numbers.tex, which paper_numbers_p2 writes from results/.

Outputs: figures/paper_pareto_main_20b_test.png, figures/paper_raca_curve_musique_qwen4.png,
  figures/paper_pareto_20b_<split>.png (all copied to paper/), paper/p2_calibration_<pair>.png,
  paper/arch.png, paper/eval.png.
"""
from __future__ import annotations

import json
import shutil
import sys

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src import replay as R1P

INK, INK2, GRID = "#191919", "#666666", "#ececec"
ROUTER_COL = {"R1": "#257de0", "R2": "#f47230", "R3": "#2a9d5c"}   # fixed order, never cycled
NEUTRAL = "#191919"
MARK = {"C0": "s", "small_only": "v", "oracle": "*", "C1": "o", "C2": "^", "C3": "D", "C4": "P",
        "C5": "p", "random": "X"}
CONF_NAME = {"C0": "C0 strong only", "small_only": "small only", "oracle": "oracle (not deployable)",
             "C1": "C1 routing", "C2": "C2 cache", "C3": "C3 routing + cache", "C4": "C4 RACA",
             "C5": "C5 cascade", "random": "random router (C1 share)"}
DS_NAME = {"hotpotqa": "HotpotQA", "musique": "MuSiQue"}
PAIR_NAME = {"20b": "gpt-oss-120b + gpt-oss-20b", "qwen4": "gpt-oss-120b + Qwen4-35B-A3B"}


def _short(key):
    if key.startswith("random_"):
        return "rand·" + key.split("_")[1]
    return {"small_only": "small", "oracle": "oracle"}.get(key, key.replace("_", "·"))


def points(ds, pair, split, cfg):
    res = ROOT / cfg["paths"]["results"]
    if split == "test":
        R = json.loads((res / f"p2_test_{ds}_{pair}_results.json").read_text(encoding="utf-8"))["results"]
        rnd = R["random_same_share_as_C1"]
    else:
        R = json.loads((res / f"p2_replay_{ds}_{pair}_val_selected.json").read_text(encoding="utf-8"))["selected"]
        rnd = R["random_same_share_as_C1"]
    keep = ["C0", "small_only", "oracle", "C2", "C5"] + [f"{c}_{n}" for c in ("C1", "C3", "C4") for n in ROUTER_COL]
    rows = [{"key": k, "conf": k.split("_")[0] if k not in ("small_only",) else k,
             "router": k.split("_")[1] if k[:2] in ("C1", "C3", "C4") else "",
             "EM": R[k]["EM"], "cost": R[k]["cost_per_q"] * 1e3, "p95": R[k]["p95_lat_s"]} for k in keep]
    rows += [{"key": f"random_{n}", "conf": "random", "router": n, "EM": rnd[n]["EM"],
              "cost": rnd[n]["cost_per_q"] * 1e3, "p95": rnd[n]["p95_lat_s"]} for n in ROUTER_COL]
    return pd.DataFrame(rows)


def grid_points(ds, pair, cfg):
    g = pd.read_csv(ROOT / cfg["paths"]["results"] / f"p2_replay_{ds}_{pair}_val_grid.csv")
    g = g[g.config != "oracle"]
    return pd.DataFrame({"EM": g.EM, "cost": g.cost_per_q * 1e3, "p95": g.p95_lat_s})


def _place(ax, labels, pts, fs=5.8):
    """Greedy label placement: try offsets around the point, keep the first whose text box
    overlaps neither an earlier label nor any marker; far offsets get a thin leader line."""
    from matplotlib.transforms import Bbox, offset_copy
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    r = 4.5 * fig.dpi / 72                       # ~ marker radius in pixels
    marks = [Bbox.from_bounds(*(ax.transData.transform(p) - r), 2 * r, 2 * r) for p in pts]
    ax_bb = ax.get_window_extent(rend)
    placed = []
    cands = [(5, 3, "left", "bottom"), (5, -3, "left", "top"), (-5, 3, "right", "bottom"),
             (-5, -3, "right", "top"), (0, 7, "center", "bottom"), (0, -7, "center", "top"),
             (9, 0, "left", "center"), (-9, 0, "right", "center"), (0, 11, "center", "bottom"),
             (0, -11, "center", "top")]
    ring = [(dx * k, dy * k, ha, va) for k in (2.2, 3.4, 4.6) for dx, dy, ha, va in
            [(6, 6, "left", "bottom"), (6, -6, "left", "top"), (-6, 6, "right", "bottom"), (-6, -6, "right", "top"),
             (0, 8, "center", "bottom"), (0, -8, "center", "top"), (9, 0, "left", "center"), (-9, 0, "right", "center")]]
    for px, py, txt in sorted(labels, key=lambda t: -t[1]):
        best = None
        for i, (dx, dy, ha, va) in enumerate(cands + ring):
            tr = offset_copy(ax.transData, fig=fig, x=dx, y=dy, units="points")
            t = ax.text(px, py, txt, transform=tr, ha=ha, va=va, fontsize=fs, color=INK, zorder=5)
            bb = t.get_window_extent(rend).expanded(1.04, 1.1)
            ok = (not any(bb.overlaps(b) for b in placed + marks)) and ax_bb.contains(bb.x0, bb.y0) \
                and ax_bb.contains(bb.x1, bb.y1)
            if ok:
                best = bb
                if i >= 8:                       # far from its point: draw a leader line
                    ax.annotate("", (px, py), xytext=(dx, dy), textcoords="offset points", zorder=3,
                                arrowprops=dict(arrowstyle="-", color="#8a8a8a", lw=0.5, shrinkA=0, shrinkB=3.5))
                break
            t.remove()
        if best is None:                          # nothing free: first candidate anyway
            t = ax.annotate(txt, (px, py), xytext=(5, 3), textcoords="offset points", fontsize=fs,
                            color=INK, zorder=5)
            best = t.get_window_extent(rend)
        placed.append(best)


def _place_opt(ax, labels, pts, line, fs, seed=42, restarts=12):
    """Joint label placement for the crowded appendix panels: every label picks one of many positions around
    its point; coordinate descent with seeded restarts minimises overlaps (label/label, label/marker), leader
    lines crossing labels, markers or each other, labels on the frontier `line`, and distance."""
    from matplotlib import patheffects
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pt = fig.dpi / 72
    M = np.array([ax.transData.transform(p) for p in pts])
    A = np.array([ax.transData.transform((x, y)) for x, y, _ in labels])
    size = []
    for x, y, txt in labels:
        t = ax.text(x, y, txt, fontsize=fs)
        e = t.get_window_extent(rend)
        size.append((e.width + 2 * pt, e.height + 0.6 * pt))
        t.remove()
    bb = ax.get_window_extent(rend)
    fr = ax.transData.transform(np.asarray(line, float))
    F = np.vstack([np.linspace(fr[i], fr[i + 1], 60) for i in range(len(fr) - 1)]) if len(fr) > 1 else np.zeros((0, 2))
    r = 4.6 * pt
    inside = lambda P, q, m=0.0: ((P[:, 0] > q[0] - m) & (P[:, 0] < q[2] + m) & (P[:, 1] > q[1] - m) & (P[:, 1] < q[3] + m))

    C = []                                            # per label: (box, leader points or None, own cost)
    for (ax_, ay_), (w, h) in zip(A, size):
        cs = []
        for gap in (0, 5, 10, 16, 23, 31, 40, 50):    # points between marker edge and label
            for ang in np.arange(0, 360, 15):
                u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
                k = min(w / 2 / abs(u[0]) if abs(u[0]) > 1e-9 else 1e9, h / 2 / abs(u[1]) if abs(u[1]) > 1e-9 else 1e9)
                c = np.array([ax_, ay_]) + u * (r + gap * pt + k)
                q = (c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2)
                if q[0] < bb.x0 + pt or q[2] > bb.x1 or q[1] < bb.y0 + pt or q[3] > bb.y1:
                    continue
                cost = 1.0 * gap + 400 * inside(M, q, r).sum() + 1.2 * inside(F, q).sum()
                seg = None
                if gap:
                    seg = np.array([[ax_, ay_] + u * r, [ax_, ay_] + u * (r + gap * pt)])
                    L = np.linspace(seg[0], seg[1], 30)
                    far = np.hypot(*(M - [ax_, ay_]).T) > 1.0
                    for m in M[far]:
                        cost += 45 * (np.hypot(*(L - m).T).min() < 0.8 * r)
                    cost += 6
                cs.append((q, seg, cost))
        C.append(cs)
    n = len(C)

    def pairs(P, R):
        """Overlap costs of all candidate positions of one label (P) against those of another (R)."""
        (q, l), (q2, l2) = P, R
        a, b = q[:, None, :], q2[None, :, :]
        v = 1000.0 * ((a[..., 0] < b[..., 2]) & (b[..., 0] < a[..., 2]) & (a[..., 1] < b[..., 3]) & (b[..., 1] < a[..., 3]))

        def through(l, q):                            # leader (sample points) of one label runs through the other label
            x, y = l[:, None, :, 0], l[:, None, :, 1]
            return ((x > q[None, :, None, 0]) & (x < q[None, :, None, 2]) & (y > q[None, :, None, 1])
                    & (y < q[None, :, None, 3])).any(-1)
        v += 300 * through(l, q2) + 300 * through(l2, q).T
        o = lambda p, q, s: (q[..., 0] - p[..., 0]) * (s[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (s[..., 0] - p[..., 0])
        A1, A2, B1, B2 = l[:, None, 0], l[:, None, -1], l2[None, :, 0], l2[None, :, -1]
        return v + 120 * ((o(A1, A2, B1) * o(A1, A2, B2) < 0) & (o(B1, B2, A1) * o(B1, B2, A2) < 0))
    # keep the 70 cheapest positions per label; pairwise costs are computed once
    C = [sorted(cs, key=lambda c: c[2])[:70] for cs in C]
    none = np.full((30, 2), np.nan)                   # no leader: every comparison is False
    G = [(np.array([c[0] for c in cs]), np.array([none if c[1] is None else np.linspace(*c[1], 30) for c in cs])) for cs in C]
    W = {(i, j): pairs(G[i], G[j]) for i in range(n) for j in range(i + 1, n)}
    own = [np.array([c[2] for c in cs]) for cs in C]
    rng = np.random.default_rng(seed)
    best, bestv = None, np.inf
    for _ in range(restarts):
        x = [int(rng.integers(0, len(cs))) for cs in C]
        for _ in range(40):
            moved = False
            for i in rng.permutation(n):
                v = own[i].copy()
                for j in range(n):
                    if j != i:
                        v += W[i, j][:, x[j]] if i < j else W[j, i][x[j], :]
                k = int(np.argmin(v))
                if v[k] < v[x[i]] - 1e-9:
                    x[i], moved = k, True
            if not moved:
                break
        tot = sum(own[i][x[i]] for i in range(n)) + sum(W[i, j][x[i], x[j]] for i in range(n) for j in range(i + 1, n))
        if tot < bestv:
            best, bestv = list(x), tot
    inv = ax.transData.inverted()
    hard = sum(W[i, j][best[i], best[j]] >= 1000 for i in range(n) for j in range(i + 1, n)) \
        + sum(own[i][best[i]] >= 400 for i in range(n))
    print(f"  labels {n}, overlaps {hard}")
    for i, (_, _, txt) in enumerate(labels):
        q, seg, _ = C[i][best[i]]
        ax.text(*inv.transform(((q[0] + q[2]) / 2, (q[1] + q[3]) / 2)), txt, ha="center", va="center", fontsize=fs,
                color=INK, zorder=6, path_effects=[patheffects.withStroke(linewidth=1.6, foreground="white")])
        if seg is not None:
            sd = inv.transform(seg)
            ax.plot(sd[:, 0], sd[:, 1], color="#6a6a6a", lw=0.6, zorder=5, scalex=False, scaley=False)


def _jitter(ax, P, x, tol=7.5, step=6.5, join=" = "):
    """Markers closer than `tol` points on the page are spread horizontally by `step` points
    (display only; the values are in the tables). Exact duplicates share one label 'a = b'.
    Returns (marker positions in data units, labels [(x, y, text)])."""
    fig = ax.figure
    fig.canvas.draw()
    k = 72 / fig.dpi
    d = ax.transData.transform(np.c_[P[x].to_numpy(), P.EM.to_numpy()])
    n = len(P)
    par = list(range(n))

    def f(i):
        while par[i] != i:
            i = par[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if np.hypot(*(d[i] - d[j])) * k < tol:
                par[f(j)] = f(i)
    pos, labels = d.copy(), []
    keys = (P["label"] if "label" in P else P.key.map(_short)).tolist()
    for root in sorted({f(i) for i in range(n)}):
        mem = sorted([i for i in range(n) if f(i) == root], key=lambda i: (d[i][0], i))
        off = (np.arange(len(mem)) - (len(mem) - 1) / 2) * step / k
        for i, o in zip(mem, off):
            pos[i] = [d[mem].mean(0)[0] + o, d[i][1]] if len(mem) > 1 else d[i]
        # exact duplicates (same x and EM) -> one label at their mean position
        seen = []
        for i in mem:
            dup = [j for j in mem if abs(P.iloc[j][x] - P.iloc[i][x]) < 1e-9 and abs(P.iloc[j].EM - P.iloc[i].EM) < 1e-9]
            if dup[0] in seen:
                continue
            seen.append(dup[0])
            c = pos[dup].mean(0)
            labels.append((c, join.join(keys[j] for j in dup)))
    inv = ax.transData.inverted()
    pos = inv.transform(pos)
    labels = [(*inv.transform(c), t) for c, t in labels]
    return pos, labels


def panel(ax, P, x, grid, fs=5.8, ms=36, only=None, line_kw=None):
    """One panel: optional faint grid, Pareto step line over the deployable points shown,
    markers (coinciding ones spread a little) with direct labels (all, or only those whose label contains
    one of the names in `only`; the legend identifies the rest)."""
    if grid is not None:
        ax.scatter(grid[x], grid.EM, s=1.2, color="#c4c4c4", alpha=0.18, lw=0, zorder=1, rasterized=True)
    dep = P[P.conf != "oracle"]
    base = pd.concat([dep[[x, "EM"]]] + ([grid[[x, "EM"]]] if grid is not None else []), ignore_index=True)
    fr = R1P.pareto(base, x)
    ax.step(fr[x], fr.EM, where="post", zorder=2, **(line_kw or dict(color=INK2, lw=1.1, alpha=0.85)))
    xs, ys = P[x].to_numpy(), P.EM.to_numpy()
    if grid is not None:
        xs, ys = np.r_[xs, grid[x]], np.r_[ys, grid.EM]
    xr, yr = xs.max() - xs.min(), ys.max() - ys.min()
    ax.set_xlim(xs.min() - 0.08 * xr, xs.max() + 0.12 * xr)
    ax.set_ylim(ys.min() - 0.10 * yr, ys.max() + 0.12 * yr)
    pos, labels = _jitter(ax, P, x)
    if only is not None:
        labels = [l for l in labels if any(part in only for part in l[2].split(" = "))]
    for (px, py), (_, r) in zip(pos, P.iterrows()):
        col = ROUTER_COL.get(r.router, NEUTRAL)
        face = "white" if r.conf in ("oracle", "random") else col
        ax.scatter(px, py, marker=MARK[r.conf], s=ms * (2 if r.conf == "oracle" else 1),
                   facecolor=face, edgecolor=col, lw=1.1, zorder=4)
    fx, fy = fr[x].to_numpy(), fr.EM.to_numpy()        # corners of the 'post' step line
    line = np.c_[np.repeat(fx, 2)[1:], np.repeat(fy, 2)[:-1]]
    _place_opt(ax, labels, [tuple(p) for p in pos], line, fs)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=fs + 0.7, colors=INK2)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


MAIN = [("C0", "Strong only"), ("small_only", "Small only"), ("C1_R1", "Router"),
        ("random_R1", "Random router"), ("C4_R1", "Router + RACA"), ("oracle", "Oracle")]
BASE_COL, ROUTE_COL = "#5f6670", ROUTER_COL["R1"]          # two colours: no router / router
MAIN_STYLE = {"C0": ("s", BASE_COL, True), "small_only": ("v", BASE_COL, True), "oracle": ("*", BASE_COL, False),
              "C1_R1": ("o", ROUTE_COL, True), "random_R1": ("o", ROUTE_COL, False), "C4_R1": ("D", ROUTE_COL, True)}


def main_fig(cfg, pair="20b", split="test"):
    """Main-text figure: EM vs cost, one panel per dataset, six points with full-word labels,
    no frontier line, a 'better' arrow. Router = R1 (question-feature router)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.17, wspace=0.22)
    for ax, ds in zip(axes, ("hotpotqa", "musique")):
        P = points(ds, pair, split, cfg).set_index("key").loc[[k for k, _ in MAIN]].reset_index()
        P["label"] = [n for _, n in MAIN]
        xs, ys = P.cost.to_numpy(), P.EM.to_numpy()
        xr, yr = xs.max() - xs.min(), ys.max() - ys.min()
        ax.set_xlim(xs.min() - 0.10 * xr, xs.max() + 0.14 * xr)
        ax.set_ylim(ys.min() - 0.16 * yr, ys.max() + 0.14 * yr)
        pos, labels = _jitter(ax, P, "cost", join=", ")
        for (px, py), k in zip(pos, P.key):
            m, col, filled = MAIN_STYLE[k]
            ax.scatter(px, py, marker=m, s=46 * (2.2 if m == "*" else 1), facecolor=col if filled else "white",
                       edgecolor=col, lw=1.2, zorder=4)
        _place(ax, labels, [tuple(p) for p in pos], fs=6.8)
        ax.annotate("better", xy=(0.80, 0.22), xytext=(0.95, 0.06), xycoords="axes fraction",
                    textcoords="axes fraction", ha="right", va="bottom", fontsize=6.8, color=BASE_COL,
                    arrowprops=dict(arrowstyle="-|>", color=BASE_COL, lw=0.9, mutation_scale=8))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=6.6, colors=INK2)
        ax.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlabel("Cost per question (×10⁻³ USD)", fontsize=7.5, color=INK2)
        ax.set_ylabel("Exact match (test)", fontsize=7.5, color=INK2)
        ax.set_title(DS_NAME[ds], fontsize=8.5, color=INK, loc="left")
    out = ROOT / cfg["paths"]["figures"] / f"paper_pareto_main_{pair}_{split}.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    shutil.copy(out, ROOT / "paper" / out.name)
    return out


ROUTER_WORD = {"R1": "Question-feature router", "R2": "First-step router", "R3": "Nearest-neighbour router"}


def raca_fig(cfg, ds="musique", pair="qwen4"):
    """Main-text figure: propagated errors against the admission threshold (test, C4 cache threshold held
    fixed per router, pre-registered grid). Hollow marker = locked setting."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res = ROOT / cfg["paths"]["results"]
    c = pd.read_csv(res / f"p2_test_{ds}_{pair}_tau_adm_curve.csv")
    c = c[(c.split == "test") & (c.policy == "raca")]
    locked = json.loads((res / f"p2_test_{ds}_{pair}_results.json").read_text(encoding="utf-8"))["results"]
    thr = cfg["thresholds_p2"][ds][pair]
    fin = c.tau_adm[np.isfinite(c.tau_adm)]
    lock_t = [thr[f"C4_{r}"]["tau_adm"] for r in ROUTER_COL]
    xmax = max(fin.max(), *[x for x in lock_t if np.isfinite(x)])
    xinf = xmax + 0.14
    fig, ax = plt.subplots(figsize=(3.45, 2.45))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.97, bottom=0.19)
    for r, col in ROUTER_COL.items():
        cr = c[c.router == r].sort_values("tau_adm")
        x = np.where(np.isfinite(cr.tau_adm), cr.tau_adm, xinf)
        y = cr.propagated_errors.to_numpy()
        ax.plot(x[:-1], y[:-1], color=col, lw=1.4, marker="o", ms=2.6, zorder=3, label=ROUTER_WORD[r])
        ax.plot(x[-2:], y[-2:], color=col, lw=1.0, ls=(0, (2, 2)), zorder=2)     # no grid point in between
        ax.plot(x[-1], y[-1], color=col, marker="o", ms=2.6, zorder=3)
        lt = thr[f"C4_{r}"]["tau_adm"]
        ax.scatter(lt if np.isfinite(lt) else xinf, locked[f"C4_{r}"]["propagated_errors"], s=46, facecolor="white",
                   edgecolor=col, lw=1.3, zorder=4)
    ax.scatter([], [], s=40, facecolor="white", edgecolor=INK2, lw=1.2, label="Locked setting")
    ax.legend(loc="upper right", frameon=False, fontsize=6.3, handletextpad=0.4, handlelength=1.6)
    ticks = [t for t in np.arange(0, xmax + 1e-9, 0.2)]
    ax.set_xticks(ticks + [xinf])
    ax.set_xticklabels([f"{t:.1f}" for t in ticks] + ["∞"])
    ax.set_xlabel("Admission threshold (router confidence needed\nto cache a small-model answer)", fontsize=7,
                  color=INK2)
    ax.set_ylabel("Propagated errors (test)", fontsize=7, color=INK2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=6.5, colors=INK2)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    out = ROOT / cfg["paths"]["figures"] / f"paper_raca_curve_{ds}_{pair}.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    shutil.copy(out, ROOT / "paper" / out.name)
    return out


def pareto_fig(pair, split, cfg):
    """Appendix figure: all routers, EM vs cost and vs P95, one row per dataset."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    # drawn at the printed size (\\textwidth = 7.14 in): font sizes are the sizes on the page (all >= 7 pt)
    # only the settings discussed in the text are labelled; colour (router) and shape (configuration) identify
    # every other marker through the legend
    fig, axes = plt.subplots(2, 2, figsize=(7.14, 8.0))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.855, bottom=0.06, hspace=0.27, wspace=0.2)
    line_kw = dict(color=INK, lw=1.5, alpha=0.9)
    for r_, ds in enumerate(("hotpotqa", "musique")):
        P = points(ds, pair, split, cfg)
        grid = grid_points(ds, pair, cfg) if split == "val" else None
        for c_, (x, xl) in enumerate((("cost", "Cost per question (10⁻³ USD)"), ("p95", "P95 latency (s)"))):
            ax = axes[r_, c_]
            panel(ax, P, x, grid, fs=8, ms=40, only={"C0", "C1·R1", "C4·R1"}, line_kw=line_kw)
            ax.tick_params(labelsize=8)
            ax.set_xlabel(xl, fontsize=9, color=INK2)
            ax.set_ylabel("Exact match (validation)" if split == "val" else "Exact match (test)", fontsize=9,
                          color=INK2)
            ax.set_title(DS_NAME[ds], fontsize=10, color=INK, loc="left")
    col_h = [Line2D([], [], marker="o", ls="", color=NEUTRAL, ms=5.5, label="no router")]
    col_h += [Line2D([], [], marker="o", ls="", color=col, ms=5.5, label=f"router {n}") for n, col in ROUTER_COL.items()]
    col_h += [Line2D([], [], color=INK, lw=1.5, label="Pareto frontier" + (" (grid + selected)" if split == "val" else ""))]
    if split == "val":
        col_h += [Line2D([], [], marker="o", ls="", color="#c4c4c4", ms=3, label="grid setting")]
    shp = [("C0", "C0 strong only"), ("small_only", "small only"), ("C1", "C1 routing"), ("C2", "C2 cache"),
           ("C3", "C3 routing + cache"), ("C4", "C4 RACA"), ("C5", "C5 cascade"),
           ("random", "random router, same share"), ("oracle", "oracle (not deployable)")]
    shp_h = [Line2D([], [], marker=MARK[k], ls="", ms=6 if k != "oracle" else 8, markeredgecolor=INK2,
                    markerfacecolor="white" if k in ("random", "oracle") else INK2, label=n) for k, n in shp]
    kw = dict(frameon=False, fontsize=8, columnspacing=1.2, handletextpad=0.3)
    fig.legend(handles=col_h, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=len(col_h), **kw)
    fig.legend(handles=shp_h, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=5, **kw)
    out = ROOT / cfg["paths"]["figures"] / f"paper_pareto_{pair}_{split}.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    shutil.copy(out, ROOT / "paper" / out.name)
    return out


# ---------------------------------------------------------------- schematics
STY = {"plain": ("#f4f5f7", "#5f6670", "-"), "decide": ("#f4f5f7", "#5f6670", "-"),
       "model": ("#f4f5f7", "#5f6670", "-"), "out": ("#e6f4ea", "#2e7d32", "-"),
       "post": ("#fafafa", "#9a9a9a", "--"), "raca": ("#fff1e6", "#e07b24", "-"),
       "lock": ("#fff1e6", "#e07b24", "-")}            # three colours: grey, orange, green


def nv(key):
    """A value from paper/numbers.tex (written from results/ by paper_numbers_p2)."""
    import re
    s = (ROOT / "paper" / "numbers.tex").read_text(encoding="utf-8")
    m = re.search(r"\\csname pv@" + re.escape(key) + r"\\endcsname\{([^}]*)\}", s)
    assert m, key
    return m.group(1).replace("{,}", ",")


class Canvas:
    """Drawing surface in units of 0.1 inch (axes fill the whole figure)."""
    def __init__(self, w, h):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.plt = plt
        self.fig = plt.figure(figsize=(w / 10, h / 10))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")

    def box(self, x, y, w, text, sty="plain", fs=6.4, h=None, top=None):
        """Box centred at (x, y) (or with its top edge at `top`); height from the text."""
        from matplotlib.patches import FancyBboxPatch
        fc, ec, ls = STY[sty]
        lines = text.split("\n")
        lh = fs * 1.32 / 72 * 10
        h = h or (len(lines) * lh + 1.3)
        if top is not None:
            y = top - h / 2
        self.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.7",
                                         fc=fc, ec=ec, lw=0.9, ls=ls, zorder=2))
        y0 = y + h / 2 - 0.65
        self.ax.text(x, y0, lines[0], ha="center", va="top", fontsize=fs, fontweight="bold", color=INK, zorder=3)
        if len(lines) > 1:
            self.ax.text(x, y0 - lh, "\n".join(lines[1:]), ha="center", va="top", fontsize=fs - 0.5, color=INK,
                         zorder=3, linespacing=1.32)
        return (x, y, w, h)

    def line(self, pts, label=None, ls="-", color="#5f6670", lpos=None, loff=(0, 0), fs=5.8, head=True):
        xs, ys = zip(*pts)
        self.ax.plot(xs[:-1] + (xs[-1],), ys, color=color, lw=0.9, ls=ls, zorder=1, solid_capstyle="round")
        if head:
            (ax_, ay_), (bx_, by_) = pts[-2], pts[-1]
            self.ax.annotate("", xy=pts[-1], xytext=(bx_ - 0.02 * (bx_ - ax_), by_ - 0.02 * (by_ - ay_)), zorder=1,
                             arrowprops=dict(arrowstyle="-|>", color=color, lw=0.9, mutation_scale=7,
                                             shrinkA=0, shrinkB=0))
        if label:
            k = len(pts) // 2 - 1 if lpos is None else lpos
            a, b = pts[k], pts[k + 1]
            self.ax.text((a[0] + b[0]) / 2 + loff[0], (a[1] + b[1]) / 2 + loff[1], label, fontsize=fs, color=INK2,
                         ha="center", va="center", zorder=3, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))

    def save(self, path):
        self.fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
        self.plt.close(self.fig)
        from PIL import Image, ImageChops  # trim surrounding white space, keep a small margin
        im = Image.open(path).convert("RGB")
        bb = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
        if bb:
            m = 30
            im.crop((max(bb[0] - m, 0), max(bb[1] - m, 0), min(bb[2] + m, im.width), min(bb[3] + m, im.height))).save(path, dpi=(300, 300))


def T(b):  return (b[0], b[1] + b[3] / 2)
def B(b):  return (b[0], b[1] - b[3] / 2)
def L(b):  return (b[0] - b[2] / 2, b[1])
def R(b):  return (b[0] + b[2] / 2, b[1])


def arch(path):
    from matplotlib.patches import FancyBboxPatch
    c = Canvas(72, 84)
    X, XR = 25, 57
    q = c.box(X, 0, 22, "Incoming question", top=82)
    pre = c.box(X, 0, 40, "Preprocessing\nembed the question (MiniLM) · extract entities, numbers, ordinals", top=77)
    look = c.box(X, 0, 36, "Semantic cache lookup\nmost similar cached question: similarity ≥ cache threshold?",
                 "decide", top=69.5)
    chk = c.box(X, 0, 36, "Compatibility checks\nentities and numbers match · source versions\nunchanged · user group allowed",
                "decide", top=61)
    reuse = c.box(X, 0, 36, "RACA reuse rule\nskip a cached small-model answer when the\nrouter predicts the new question is hard",
                  "raca", top=51.5)
    router = c.box(X, 0, 36, "Difficulty router: will the small model answer correctly?\n"
                             "question-feature, first-step or nearest-neighbour router,\n"
                             f"trained on {nv('hp.ntrain')} small-model runs per dataset",
                   "decide", top=41.5, fs=6.2)
    post = c.box(XR + 2, 0, 22, "Post-hoc checks\nordinal check · gpt-oss-20b verifier\n(not in the locked settings)", "post",
                 top=61, fs=6.0)
    store = c.box(XR + 2, 0, 22, "Cache store\nquestion embedding, answer, entities,\nsources and versions, user group,\n"
                                 "producing model, router confidence", top=77, fs=6.0)
    hit = c.box(XR + 2, 0, 22, "Return cached answer\n(no model call)", "out", top=51, fs=6.2)
    c.ax.add_patch(FancyBboxPatch((3, 12.5), 44, 19, boxstyle="round,pad=0,rounding_size=0.8", fc="#f8f9fb",
                                  ec="#a8aeb6", lw=0.8, ls="--", zorder=0))
    c.ax.text(4, 13.4, "ReAct RAG agent (at most 4 searches and 6 model calls, 3 passages per search)", fontsize=5.6,
              color=INK2, va="center")
    small = c.box(14, 0, 19, "Small model\ngpt-oss-20b  or  Qwen4-35B-A3B", "model", top=28.0, fs=6.0)
    strong = c.box(36, 0, 17, "Strong model\ngpt-oss-120b", "model", top=28.0, fs=6.0)
    ret = c.box(25, 0, 38, "Search tool\nhybrid keyword (BM25) + dense (MiniLM) search · one corpus per dataset", top=20.5,
                fs=6.0)
    ans = c.box(XR + 2, 0, 22, "Final answer\nwith supporting paragraphs", "out", top=24, fs=6.2)
    adm = c.box(XR + 2, 0, 22, "RACA admission gate\nstrong-model answer: always cached\nsmall-model answer: cached only if\n"
                               "router confidence ≥ admission threshold", "raca", top=15, fs=6.0)
    log = c.box(XR + 2, 0, 22, "Run log\ntokens · latency · steps", top=40.5, fs=6.0)
    c.line([B(q), T(pre)]); c.line([B(pre), T(look)])
    c.line([B(look), T(chk)], "yes", loff=(2.2, 0))
    c.line([B(chk), T(reuse)], "pass", loff=(2.6, 0))
    c.line([B(reuse), T(router)], "skip", loff=(2.6, 0))
    c.line([R(reuse), L(hit)], "reuse", loff=(0, 1.0))
    c.line([L(look), (4.5, look[1]), (4.5, router[1] + 1.5), (X - 18, router[1] + 1.5)], "no", lpos=1)
    c.line([L(chk), (5.5, chk[1]), (5.5, router[1] - 1.0), (X - 18, router[1] - 1.0)], "fail", lpos=1, loff=(0, -2))
    c.line([R(chk), L(post)], ls="--", color="#9aa0a8", head=False)
    rb = B(router)
    c.line([(14, rb[1]), T(small)], "easy", loff=(-2.8, 0))
    c.line([(36, rb[1]), T(strong)], "hard", loff=(2.8, 0))
    c.line([B(small), (19, T(ret)[1])], color="#9aa0a8"); c.line([B(strong), (31, T(ret)[1])], color="#9aa0a8")
    c.line([(47, ans[1]), L(ans)], "answer", loff=(0, 1.0))
    c.line([B(ans), T(adm)])
    c.line([T(ans), B(log)], color="#9aa0a8")
    c.line([R(adm), (70.5, adm[1]), (70.5, store[1]), R(store)], "admit", ls=":", lpos=1, loff=(0, 0))
    c.line([L(store), R(look)], "lookup", ls=":", loff=(0, 1.0))
    c.save(path)


def evalp(path):
    c = Canvas(72, 27)
    W, TOP = 9.4, 25
    xs = [5.3, 15.4, 25.5, 35.6, 45.7, 55.8, 66.2]
    d = c.box(xs[0], 0, W, f"Data\nHotpotQA and\nMuSiQue, each:\ntrain {nv('hp.ntrain')}\nvalidation {nv('hp.nval')}\n"
                           f"test {nv('hp.ntest')}\n+ paraphrases and\nnear-miss edits", top=TOP, fs=5.6)
    runs = c.box(xs[1], 0, W, "Agent runs\nlogged once per\nmodel; training\nquestions: small\nmodels only",
                 top=TOP, fs=5.6)
    rt = c.box(xs[2], 0, W, "Routers\nper model pair;\nlabel: small model\ncorrect; question-\nfeature, first-step,\n"
                            "nearest-neighbour", top=TOP, fs=5.6)
    rep = c.box(xs[3], 0, W, "Offline replay\nvalidation stream;\nall configurations,\nrandom and\noracle routers",
                top=TOP, fs=5.6)
    sel = c.box(xs[4], 0, W, "Selection\non validation:\nlowest cost with\nexact match within\n2 points of strong\n"
                             "only; fewest\nfalse hits", top=TOP, fs=5.6)
    lock = c.box(xs[5], 0, W, "Lock + commit\nthresholds\ncommitted before\nthe test split\nis opened", "lock", top=TOP,
                 fs=5.6)
    test = c.box(xs[6], 0, W + 1, "Test (once)\nlocked settings;\nexact match, cost,\nP95 latency,\ncache hits,\nfalse hits,\n"
                                  "propagated errors,\nbootstrap intervals", "out", top=TOP, fs=5.6)
    post = c.box(47.7, 0, 34, "Post-hoc analyses (labelled; nothing selected on test)\ncache threshold 0.90 · "
                              "latency-limited selection · calibration ·\nordinal check · gpt-oss-20b verifier · "
                              "verified routed cache ·\neffect of reused wrong answers", "post",
                 top=11.0, fs=5.6)
    xp = c.box(15.4, 0, 26, "Exploratory, validation only\n(defined after the test; not tested)\n"
                            "post-answer admission · faster Qwen4 ·\nthree-way choice", "post", top=11.0, fs=5.6)
    boxes = [d, runs, rt, rep, sel, lock, test]
    ymid = TOP - 4.5
    for a, b in zip(boxes, boxes[1:]):
        c.line([(R(a)[0], ymid), (L(b)[0], ymid)])
    c.line([(xs[3], B(rep)[1]), (xs[3], T(post)[1])], ls="--", color="#9aa0a8")
    c.line([(xs[6], B(test)[1]), (xs[6], post[1]), R(post)], ls="--", color="#9aa0a8")
    c.line([(xs[1], B(runs)[1]), (xs[1], T(xp)[1])], ls="--", color="#9aa0a8")
    c.save(path)


def arch_v2(path):
    """Figure 1, version 2: left-to-right system architecture drawn at the printed size (figure*, \\textwidth
    = 7.16 in, scale 1.0) as a vector PDF, so the font sizes below are the printed sizes (8-8.5 pt).
    Black/grey only, one accent colour for the two RACA rules. The order of operations follows src/replay.py
    (lookup -> checks -> reuse rule on a hit; router on a miss; agent; admission)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Rectangle
    matplotlib.rcParams["pdf.fonttype"] = 42             # embed TrueType fonts
    W, H, Y0 = 7.16, 3.0, 0.16                         # Y0: extra strip below for the p-hat line to admission
    fig = plt.figure(figsize=(W, H + Y0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(-Y0, H); ax.axis("off")
    K, G, ACC = "#1a1a1a", "#6b6b6b", "#d9631e"
    FT, FS, FL = 8.5, 8.0, 8.0                          # title, subtitle, edge label (points, printed size)

    def box(x, y, w, h, title, sub=None, acc=False, dash=False):
        ec = ACC if acc else K
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc="white", ec=ec, lw=1.0 if acc else 0.7, ls="--" if dash else "-", zorder=2))
        if sub:
            two = "\n" in sub
            ax.text(x, y + (0.15 if two else 0.085), title, ha="center", va="center", fontsize=FT,
                    fontweight="bold", color=ec if acc else K, zorder=3)
            ax.text(x, y - (0.085 if two else 0.10), sub, ha="center", va="center", fontsize=FS, color=K,
                    zorder=3, linespacing=1.05)
        else:
            ax.text(x, y, title, ha="center", va="center", fontsize=FT, fontweight="bold", color=K, zorder=3)
        return dict(x=x, y=y, w=w, h=h, l=x - w / 2, r=x + w / 2, t=y + h / 2, b=y - h / 2)

    def arrow(pts, label=None, at=0, off=(0, 0.085), color=K, ls="-", ha="center", head=True, lw=0.7):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=1, solid_capstyle="butt")
        if head:
            ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=1,
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=8, shrinkA=0, shrinkB=0))
        if label:
            (ax0, ay0), (bx0, by0) = pts[at], pts[at + 1]
            ax.text((ax0 + bx0) / 2 + off[0], (ay0 + by0) / 2 + off[1], label, fontsize=FL, color=G, ha=ha,
                    va="center", zorder=3, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))

    yt, ym, yb, yr = 1.98, 1.05, 0.45, 0.75             # top row (cache), agent rows, router/admission row
    q = box(0.36, yt, 0.64, 0.50, "Question", "$q$")
    lk = box(1.41, yt, 1.16, 0.62, "Semantic cache", "nearest,\n" r"cos $\geq \tau_c$")
    ck = box(2.66, yt, 1.04, 0.62, "Compatibility", "entity, version,\ngroup")
    ru = box(4.00, yt, 1.16, 0.62, "RACA reuse", "small entry and\n" r"$\hat p(q) < \tau_r$?", acc=True)
    an = box(6.38, yt, 1.20, 0.42, "Answer")
    st = box(1.41, 2.63, 1.16, 0.34, "Cache store")
    rt = box(2.66, yr, 1.00, 0.95, "Router", "easy if\n" r"$\hat p(q) \geq \tau_r$")
    ax.add_patch(Rectangle((3.34, 0.07), 2.16, 1.39, fc="none", ec=G, lw=0.6, ls=(0, (3, 2)), zorder=0))
    ax.text(3.40, 0.16, "ReAct agent", fontsize=FL, color=G, ha="left", va="center")
    sl = box(4.00, ym, 0.92, 0.36, "Strong LLM")
    sm = box(4.00, yb, 0.92, 0.36, "Small LLM")
    rv = box(5.02, yr, 0.72, 0.62, "Retrieval", "BM25\n+ dense")
    ad = box(6.38, yr, 1.20, 0.62, "RACA admission", r"store answer $a$?", acc=True)

    arrow([(q["r"], yt), (lk["l"], yt)])
    arrow([(lk["r"], yt), (ck["l"], yt)])
    arrow([(ck["r"], yt), (ru["l"], yt)], "hit", off=(0, 0.09))
    arrow([(ru["r"], yt), (an["l"], yt)], "otherwise: reuse", off=(0, 0.09))
    arrow([(st["x"], st["b"]), (lk["x"], lk["t"])], color=G)
    # misses: no entry with cos >= tau_c, or none passes the checks -> router
    arrow([(lk["x"], lk["b"]), (lk["x"], rt["y"]), (rt["l"], rt["y"])], "miss", at=0, off=(0.0, 0.0))
    arrow([(ck["x"], ck["b"]), (ck["x"], rt["t"])], "fail", off=(0.0, 0.0))
    # reuse rule: bypass the small-model entry -> strong model
    arrow([(ru["x"], ru["b"]), (ru["x"], sl["t"])], "yes: bypass", off=(0.05, 0.11), color=ACC, ha="left")
    # router decision
    arrow([(rt["r"], ym), (sl["l"], ym)], "hard", off=(-0.01, 0.09))
    arrow([(rt["r"], yb), (sm["l"], yb)], "easy", off=(-0.01, -0.09))
    # search calls of the agent
    for b_, y in ((sl, ym), (sm, yb)):
        arrow([(b_["r"], y), (rv["l"], rv["y"] + (0.15 if y == ym else -0.15))], head=False, color=G)
    # the answer a is produced by the LLM that ran (not by retrieval): both LLMs feed one output line,
    # which goes to the Answer and to the admission rule
    xo, xb, yo1, yo0 = 4.28, 5.60, 1.36, 0.16           # exit point on the LLM boxes, output bus
    ax.plot([xo, xo, xb], [sl["t"], yo1, yo1], color=K, lw=0.7, zorder=1)
    ax.plot([xo, xo, xb], [sm["b"], yo0, yo0], color=K, lw=0.7, zorder=1)
    ax.plot([xb, xb], [yo0, yo1], color=K, lw=0.7, zorder=1)
    arrow([(xb, yo1), (an["x"], yo1), (an["x"], an["b"])], "answer $a$", at=0, off=(0.0, 0.09))
    arrow([(xb, ad["y"]), (ad["l"], ad["y"])])
    # admission writes to the store (feedback loop around the top)
    xl = 7.08
    arrow([(ad["r"], ad["y"]), (xl, ad["y"]), (xl, st["y"]), (st["r"], st["y"])], "admit", at=2, off=(0.0, 0.09),
          color=ACC)
    # the router's score p-hat(q) is an input of both RACA rules (src/replay_p2.py: on a hit to a small-model
    # entry the router is consulted before the reuse decision; the admission rule stores p-hat with the answer)
    DSH = (0, (2.5, 2))
    xr = rt["x"] + 0.30
    arrow([(xr, rt["t"]), (xr, 1.555), (ru["l"] + 0.28, 1.555), (ru["l"] + 0.28, ru["b"])], r"$\hat p(q)$", at=1,
          off=(0.0, 0.0), color=G, ls=DSH)
    arrow([(xr, rt["b"]), (xr, -0.07), (ad["l"] + 0.30, -0.07), (ad["l"] + 0.30, ad["b"])], r"$\hat p(q)$", at=1,
          off=(0.0, 0.0), color=G, ls=DSH)
    fig.savefig(path, transparent=False, facecolor="white")
    fig.savefig(ROOT / "figures" / "arch_v2_preview.png", dpi=300, facecolor="white")   # raster preview only
    plt.close(fig)


def eval_v2(path):
    """Figure 2, version 2: evaluation protocol in four stages, same design language as Figure 1 (arch_v2),
    drawn at the printed size (\\textwidth = 7.16 in) as a vector PDF. Details are in the caption; eval.png is kept."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    matplotlib.rcParams["pdf.fonttype"] = 42
    W, H = 7.16, 2.02
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    K, G = "#1a1a1a", "#6b6b6b"
    FT, FS = 8.5, 8.0

    def box(x, y, w, h, title, sub, dash=False, lw=0.7):
        ec = G if dash else K
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc="white", ec=ec, lw=lw, ls=(0, (3, 2)) if dash else "-", zorder=2))
        ax.text(x, y + h / 2 - 0.13, title, ha="center", va="center", fontsize=FT, fontweight="bold", color=K, zorder=3)
        ax.text(x, y + h / 2 - 0.25, sub, ha="center", va="top", fontsize=FS, color=K, zorder=3, linespacing=1.15)
        return dict(x=x, y=y, l=x - w / 2, r=x + w / 2, t=y + h / 2, b=y - h / 2)

    def arrow(p0, p1, color=K, ls="-"):
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=0.7, ls=ls, zorder=1)
        ax.annotate("", xy=p1, xytext=(p1[0] + (p0[0] - p1[0]) * 0.01, p1[1] + (p0[1] - p1[1]) * 0.01), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=0.7, mutation_scale=8, shrinkA=0, shrinkB=0))

    w, gap, y, h = 1.45, 0.38, 1.42, 0.92
    xs = [0.11 + w / 2 + i * (w + gap) for i in range(4)]
    s1 = box(xs[0], y, w, h, "Data & logging", "splits and derived\nquestions; agent\nruns logged once\nper model")
    s2 = box(xs[1], y, w, h, "Validation", "1. train routers\n(training runs)\n2. offline replay\n3. select settings")
    s3 = box(xs[2], y, w, h, "Lock settings", "routers and\nthresholds fixed;\ncommitted before\nthe test is opened", lw=1.3)
    s4 = box(xs[3], y, w, h, "Test (once)", "locked settings;\nreplay of the\ntest stream;\nno changes")
    for a, b in ((s1, s2), (s2, s3), (s3, s4)):
        arrow((a["r"], y), (b["l"], y))
    ax.text((s3["r"] + s4["l"]) / 2, y + 0.11, "open", fontsize=FS, color=G, ha="center", va="center")
    # analyses outside the locked protocol (dashed, grey)
    yl, hl = 0.34, 0.56
    xp = box(xs[1], yl, 2.30, hl, "Exploratory (after the test)", "validation data only; not tested", dash=True)
    ph = box(5.95, yl, 2.30, hl, "Post-hoc (after the test)", "validation and test; labelled;\nnothing selected on test",
             dash=True)
    arrow((xs[1], s2["b"]), (xs[1], xp["t"]), color=G, ls=(0, (3, 2)))
    arrow((xs[3], s4["b"]), (xs[3], ph["t"]), color=G, ls=(0, (3, 2)))
    fig.savefig(path, transparent=False, facecolor="white")
    fig.savefig(ROOT / "figures" / "eval_v2_preview.png", dpi=300, facecolor="white")   # raster preview only
    plt.close(fig)


def main():
    cfg = load_config()
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "pareto"):
        print("->", main_fig(cfg))                      # main text: 20b pair, test, six points
        print("->", raca_fig(cfg))                      # main text: RACA tau_adm curve (Qwen4, MuSiQue, test)
        for split in ("test", "val"):                    # appendix: 20b pair, all routers
            print("->", pareto_fig("20b", split, cfg))
        from src.analysis.posthoc_p2 import plot_calibration
        plot_calibration(cfg)                            # redrawn from the stored calibration points
        for pair in ("20b", "qwen4"):                    # appendix: calibration (post-hoc (c))
            src = ROOT / cfg["paths"]["figures"] / f"p2_calibration_{pair}.png"
            shutil.copy(src, ROOT / "paper" / src.name)
            print("->", ROOT / "paper" / src.name)
    if what == "arch2":                                    # Figure 1, version 2 (vector); arch.png is kept
        arch_v2(ROOT / "paper" / "arch_v2.pdf")
        print("-> paper/arch_v2.pdf")
    if what == "eval2":                                    # Figure 2, version 2 (vector); eval.png is kept
        eval_v2(ROOT / "paper" / "eval_v2.pdf")
        print("-> paper/eval_v2.pdf")
    if what in ("all", "schemas"):
        arch(ROOT / "paper" / "arch.png")
        evalp(ROOT / "paper" / "eval.png")
        print("-> paper/arch.png, paper/eval.png")


if __name__ == "__main__":
    main()
