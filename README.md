# The Hidden Cost of Reuse: Model Routing and Semantic Caching in Multi-Hop RAG Agents

Esra Eda Kılıç, Department of Computer Engineering, TED University.

This repository contains the code, result files, figures and LaTeX source of the paper ([PDF](paper/main.pdf)). The paper studies two efficiency techniques together in a multi-step retrieval-augmented ReAct agent: difficulty-based model routing and semantic caching. It measures how often their combination serves wrong small-model answers again, and it evaluates a router-aware admission rule (RACA) against simpler policies.

---

## 1. Project Overview

LLMs differ widely in answer quality, latency and price. Sending every question to a strong model gives good answers but is slow and expensive; sending every question to a small model is cheap but fails on hard questions. The trade-off matters more in **agent pipelines**, where one user question triggers several model and tool calls. Two observations point to savings:

- **Routing:** questions differ in difficulty, so a cheaper model can answer some of them.
- **Semantic caching:** users often ask questions with the same meaning as earlier ones, so some answers can be reused.

Both techniques can fail. A router can send a hard question to the small model, and a cache can return the answer of a question that only *looks* similar. When the two are combined, their errors can interact. If the small model answers a misrouted question wrongly, a cache that stores every answer serves the same wrong answer to later paraphrases. We call this **cache error propagation**.

**Research question.** Can routing and semantic caching in a multi-model agent reduce latency and cost while preserving accuracy? The paper splits it into four questions:

| | Question |
|---|---|
| RQ1 | How does difficulty-based routing affect accuracy, latency and cost compared with always using the strong model? |
| RQ2 | How does semantic caching affect answer reuse, efficiency and false hits? |
| RQ3 | How do routing and cache thresholds influence the quality–latency–cost balance when both are combined? |
| RQ4 | Does combining routing with caching cause error propagation through the cache, and can a router-aware admission rule reduce it without losing the efficiency gains? |

## 2. Research Objectives

- **Accuracy, cost and latency.** Routing and caching save cost (and possibly latency) by using the small model or a stored answer instead of the strong model. The question is how much accuracy this costs. Accuracy is measured with exact match (EM) and F1, cost relative to strong-only, and latency as the 95th-percentile end-to-end time.
- **False hit vs. propagated error.** These are two different cache failures:
  - A **false hit** is a *wrong match*: the cache serves an entry stored for a different question group. A near-miss edit that changes the answer (for example, "second" → "third") but is still served the original answer is counted separately as an **edit false hit**.
  - A **propagated error** is a *correct match with a wrong stored answer*: a cache hit that serves an incorrect answer originally produced by the small model.
- **The combination.** We measure how often propagation happens when routing and caching operate together, how much of it actually costs accuracy, and under which conditions the router's confidence helps to control it.

## 3. Proposed Method: Router-Aware Cache Admission (RACA)

RACA reuses the router's score $\hat p(q)$, the router's estimate of the probability that the small model answers question $q$ correctly, for two cache decisions.

| Rule | Behaviour |
|---|---|
| **Admission** | Strong-model answers are always stored. Small-model answers are stored only if $\hat p(q) \ge \tau_{adm}$, with $\tau_{adm} \ge \tau_r$. |
| **Reuse** | A hit on a small-model entry is bypassed if the new question is predicted hard ($\hat p(q) < \tau_r$); the question then goes to the strong model. |
| **Upgrade** | A new strong-model entry replaces the small-model entry it supersedes. |

Here $\tau_r$ is the routing threshold (a question goes to the small model if $\hat p(q) \ge \tau_r$), $\tau_c$ is the cosine threshold of the cache, and $\tau_{adm}$ is the admission threshold. RACA needs no verifier. With routers R1 and R3, it adds no model call. With R2, a reuse decision needs the small model's first search step, whose cost and latency are counted.

**Admission policies compared.**

| Policy | What is stored |
|---|---|
| Admit-all (C3) | every answer |
| RACA, $\tau_{adm} = \tau_r$ (loose) | every answer; the difference from admit-all comes from the reuse rule alone (bypass and upgrade) |
| RACA, locked $\tau_{adm}$ (C4) | strong-model answers, and small-model answers with $\hat p(q) \ge \tau_{adm}$ |
| Strong-only admission ($\tau_{adm} = \infty$, strict) | strong-model answers only; propagates no small-model errors by construction |

**When RACA can help, and its limits.** RACA helps only if the router's confidence separates correct from wrong small-model answers. It cannot help when the cache is nearly closed, when the router sends almost every question to the small model (the bypass never fires), or when the strong model is the less accurate one (storing only its answers keeps the worse ones). It does not address false hits, which come from a wrong match rather than a wrong stored answer. In our results, RACA did **not** improve on simpler admission policies at the locked settings, and its admission threshold lowered propagated errors mainly by reducing reuse (Section 6).

## 4. System Architecture

![System architecture](figures/arch_v2_preview.png)

*Vector version: [`paper/arch_v2.pdf`](paper/arch_v2.pdf). Orange: the RACA rules; dashed grey arrows: the router score $\hat p(q)$ used by both rules.*

| Component | Role |
|---|---|
| ReAct agent | Native tool calling with `search(query)` and a final answer with supporting paragraph IDs; at most 4 searches within at most 6 LLM calls; temperature 0 |
| Retriever | Hybrid BM25 + dense retrieval (`all-MiniLM-L6-v2`), merged with Reciprocal Rank Fusion; top $k = 3$ paragraphs |
| Router | Estimates $\hat p(q)$ and sends easy questions to the small model (R1–R3, Section 5) |
| Semantic cache | Stores question embedding, answer, entities and numbers, supporting paragraph IDs with versions, user group, producing model and $\hat p$; compatibility checks for entities/numbers, source versions and user group |
| LLMs | Strong model gpt-oss-120b; small model gpt-oss-20b or Qwen4-35B-A3B; API-served (OpenRouter) |

**How a question is processed.**

1. The question is embedded, and the cache tries stored questions with cosine $\ge \tau_c$ in order of similarity.
2. The first candidate that passes the compatibility checks is a hit; otherwise the question is a miss.
3. On a hit with a small-model entry, RACA's reuse rule asks the router: if $\hat p(q) < \tau_r$, the entry is bypassed and the strong model answers. Otherwise the cached answer is returned.
4. On a miss, the router sends the question to the small model if $\hat p(q) \ge \tau_r$, otherwise to the strong model. The chosen model answers with the ReAct agent and the retriever.
5. The admission rule decides whether the new answer is stored. Answers served from the cache are not stored again.

## 5. Experimental Setup

**Datasets.** HotpotQA (distractor setting) and the answerable part of MuSiQue (two to four hops). Per dataset: 5,000 training questions (official training set, answered by the small model only, used to train the routers), 300 validation and 500 test questions (a seeded custom split of the official development sets, not the official test sets). Each dataset has its own corpus (7,868 paragraphs for HotpotQA, 9,833 for MuSiQue).

**Cache workload.** Some validation and test questions receive derived questions: paraphrases (same answer) and near-miss edits (similar wording, different answer). They were generated by an LLM and reviewed by one person with LLM assistance. Edits have no gold answer and are used only to count false hits. The test streams have 1,104 items (HotpotQA) and 1,127 items (MuSiQue); the validation streams have 665 and 690.

**Model pairs.** Both pairs share the strong model gpt-oss-120b.

| Pair | Small model | Character |
|---|---|---|
| 20b pair | gpt-oss-20b | clearly weaker and cheaper than the strong model |
| Qwen4 pair | Qwen4-35B-A3B | cheaper and not less accurate, but much slower at the locked settings |

### Why these datasets and models

**Datasets**
- **HotpotQA** (distractor setting) is a standard multi-hop question answering benchmark and is widely used to evaluate tool-using ReAct agents. Each question comes with a fixed set of paragraphs, so a closed corpus can be built and frozen.
- **MuSiQue** (answerable part) needs two to four hops, so it adds harder questions with longer reasoning chains. Only answerable questions are used because the agent must always return an answer.
- Validation and test questions come from the official development sets because the gold answers of the official test sets are not public.

**Models**
- **gpt-oss-120b (strong model)** is an open-weight model available through OpenRouter on Groq with low latency and a fixed reasoning-effort setting. It is the reference (C0) for accuracy and cost.
- **gpt-oss-20b (first small model)** is from the same family and runs on the same provider with the same prompt and settings, so the pair differs mainly in model size. It is clearly weaker and cheaper than the strong model, which makes routing errors and propagated errors measurable.
- **Qwen4-35B-A3B (second small model)** is a mixture-of-experts model from another family. It was chosen in a pre-registered pilot, run before the main experiments: 5 candidates (Qwen4-35B-A3B, Mistral-Small-3.2, Gemma-4-26B, Nemotron-3-Nano, Llama-3.1-8B) answered 100 training questions per dataset that do not overlap the validation or test sets. A candidate had to pass fixed gates: no-answer rate ≤ 5%, tool-call success ≥ 90%, cost ≤ 0.7× gpt-oss-120b, EM at most 20 points below gpt-oss-120b, and limits on errors and rejected calls. Three candidates passed, and Qwen4-35B-A3B had the highest pre-defined weighted score (0.750; Mistral 0.658, Llama 0.400; `results/p2_e1_pilot_report.json`). This pair checks whether the findings hold when the small model is not clearly weaker than the strong model.

**Other components**
- All LLMs are called through an API; nothing is run locally because of limited memory. For the same reason, embeddings use the small `all-MiniLM-L6-v2` model on CPU.
- The hybrid retriever (BM25 + MiniLM with Reciprocal Rank Fusion) was kept after comparing it with BM25 and dense retrieval alone (`results/retrieval_recall_hotpotqa.csv`).

**Routers.**

| Router | Signal |
|---|---|
| R1 (question-feature router) | Logistic regression with Platt calibration over hand-crafted question features and score statistics of one hybrid search; no LLM call |
| R2 (first-step router) | Decides after the small model's first search step, using that query, the retrieved passages, ranking uncertainty and reasoning length; the cost and latency of that step are added if the question is escalated |
| R3 (nearest-neighbour router) | $k$-nearest neighbours over MiniLM question embeddings; not calibrated |

Baselines: a random router with the same small-model share, and an oracle router that sends a question to the small model exactly when the small model is correct (not deployable).

**Configurations.**

| ID | Name | Model choice | Stored in the cache |
|---|---|---|---|
| C0 | Strong only | all → strong | no cache |
| – | Small only | all → small | no cache |
| C1 | Routing only | router | no cache |
| C2 | Cache only | misses → strong | all |
| C3 | Routing + cache | router | all (admit all) |
| C4 | Routing + RACA | router | strong; small if $\hat p \ge \tau_{adm}$ |
| – | Strong-only admission | router | strong only |
| C5 | Cascade | small, escalate | no cache |

**Protocol.**

![Evaluation protocol](figures/eval_v2_preview.png)

- Every validation and test item is answered once by each model of each pair, and all runs are logged.
- Configurations are compared by **offline replay** of these logs. Embedding, lookup, checks and routing are executed for real, and their time is added.
- Thresholds are selected on validation only: the lowest-cost setting whose EM is at most 2 points below C0; with a cache, zero false hits on validation, or the fewest within the EM tolerance.
- The selected thresholds (`config.yaml`, `thresholds_p2`) were committed before the test split was opened. The test streams were then evaluated once.
- Analyses defined later are labelled **post-hoc** or **exploratory**.

**Metrics.**

| Metric | Definition |
|---|---|
| EM, F1 | Official normalization; MuSiQue answers are matched against all aliases |
| Cost | Mean USD cost per question from logged token counts and list prices, reported relative to C0 |
| P95 latency | 95th-percentile end-to-end latency per question |
| Hit rate | Share of the stream answered from the cache |
| False hits | Hits served from an entry stored for a different question group; hits on edits reported as edit false hits |
| Propagated errors | Cache hits serving an incorrect answer originally produced by the small model |

Confidence intervals are 95% cluster-bootstrap intervals over question groups; rates of rare events use Wilson intervals.

## 6. Key Findings

Test split at the locked settings, router R1. Cost is relative to C0; P95 in seconds (source: `paper/tab_main.tex`, `results/p2_test_*`).

| Configuration | HotpotQA EM | Cost | P95 | MuSiQue EM | Cost | P95 |
|---|---|---|---|---|---|---|
| C0 strong only (gpt-oss-120b) | 0.587 | 100% | 4.3 | 0.351 | 100% | 4.9 |
| *20b pair:* small only | 0.542 | 49% | 3.3 | 0.280 | 49% | 3.9 |
| C1 routing | 0.572 | 66% | 3.9 | 0.342 | 92% | 5.1 |
| C3 routing + cache | 0.586 | 77% | 4.1 | 0.343 | 88% | 5.1 |
| C4 RACA | 0.586 | 78% | 4.1 | 0.343 | 88% | 5.1 |
| C5 cascade | 0.569 | 77% | 6.5 | 0.330 | 105% | 8.1 |
| *Qwen4 pair:* C1 routing | 0.607 | 22% | 16.3 | 0.426 | 40% | 42.9 |

**Routing.**
- With gpt-oss-20b, routing was more useful on HotpotQA: it cut the cost to 66% of C0 at an EM change of −1.5 points (95% CI [−3.5, 0.4]).
- On MuSiQue the saving was smaller: 92% of C0's cost, at an EM change of −0.9 points (95% CI [−2.2, 0.2]).
- The routers had modest test AUCs (20b pair: R1/R2/R3 0.660/0.614/0.600 on HotpotQA and 0.647/0.653/0.574 on MuSiQue). Routed settings were close to a random router with the same small-model share.
- With Qwen4, the cost-first selection sent practically every question to the small model. Routing became "small only", with high EM and low cost, but P95 latency rose to 16.3 s and 42.9 s.

**Caching.**
- *Locked settings.* Under the zero-false-hit requirement the selected cache was almost closed ($\tau_c = 0.99$; hit rate 0.4% on HotpotQA and 0.2% on MuSiQue), with about the same cost as C0. It still served the original answer to 3 of 112 (HotpotQA) and 1 of 155 (MuSiQue) near-miss edits.
- *Post-hoc, looser threshold* ($\tau_c = 0.90$, entity check off): the cache answers 41.8% of the HotpotQA stream from the cache. EM rises by +2.1 points ([0.3, 3.9]) on HotpotQA and changes by +0.3 points ([−1.5, 2.2]) on MuSiQue. But the cache serves the unedited answer to 57 of 112 (HotpotQA) and 84 of 155 (MuSiQue) edits.

**Error propagation and RACA.**
- *Post-hoc, 20b pair, $\tau_c = 0.90$, entity check off, router R1 at its locked $\tau_r$:*
  - Admit-all propagates 108 (HotpotQA) and 35 (MuSiQue) small-model errors.
  - RACA with $\tau_{adm} = \tau_r$ propagates 82 and 23.
  - Strong-only admission propagates 0 and 0, at a lower hit rate (14.5% and 35.1%).
- *Post-hoc harm analysis, same conditions (verifier off), admit-all, items with a gold answer:* only **18 of these 143** propagated errors (15 of 108 on HotpotQA, 3 of 35 on MuSiQue) replaced an answer that would have been correct without the cache. The remaining propagated errors would have been wrong without the cache as well. This analysis was defined after the test results had been seen.
- *Locked settings.* RACA showed no improvement over simpler admission policies, and the reuse bypass did not fire. With Qwen4 on MuSiQue, C4 propagated 5 errors against 1 for C3 (at a looser cache threshold than C3).
- *Fixed-threshold curve (pre-registered grid).* Raising $\tau_{adm}$ lowered propagated errors from 32 to 0 (R1), but the hit rate fell from 8.9% to 0.0%. Propagation reached zero only when the cache was effectively closed.

The EM differences between admit-all and RACA are descriptive; no interval was computed for them.

## 7. Exploratory Analyses (validation only)

These three analyses were defined after the test results had been seen. They use only the validation streams, choose and evaluate their settings on the same data, and were **not evaluated on test**. They are not claims about test performance.

| Analysis | Idea | Validation result |
|---|---|---|
| **RACA-X** (post-answer admission) | Admit small-model answers using a signal computed *after* the answer: agreement with a second model's logged answer, a tie-breaker model and a learned correctness score | Agreement predicts small-model correctness well (AUC 0.767 / 0.829, against 0.584 / 0.613 for R1's $\hat p$), but EM is unchanged relative to the cache with a verifier (+0.0 points, [−1.6, 1.6], pooled) |
| **Faster Qwen4** (model and provider change, no router) | Run Qwen4-35B-A3B on a different provider with reasoning disabled | P95 3.2 s / 4.1 s instead of 15.4 s / 41.3 s, at EM 0.600 / 0.460 (original configuration 0.607 / 0.457; difference +0.2 points, [−2.7, 3.2], pooled) |
| **Three-way choice** | Choose per question among the cache, gpt-oss-20b and gpt-oss-120b | A gold-answer ceiling (not deployable) would gain +8.0 EM points over the cache with a verifier, but the learned estimate of when the strong model is needed has an AUC of 0.48; the selected rule is −1.2 points ([−3.1, 0.7]) behind the cache with a verifier |

The faster Qwen4 configuration is **not** an independently tested result. It changes two settings that were frozen for the main experiments (provider and reasoning effort), so their separate effects on latency are not known. Its list price is 2× that of the original endpoint. The reasoning setting was chosen on part of the same validation questions.

## 8. Repository Structure

```
.
├── config.yaml          # generation settings, models, prices, routers, locked thresholds, data hashes
├── requirements.txt     # pinned Python dependencies
├── src/
│   ├── data/            # dataset-independent loader interface; HotpotQA and MuSiQue adapters; prepare.py
│   ├── llm.py           # OpenAI-compatible client, fixed settings, retries, JSONL logging
│   ├── agent.py         # ReAct agent (prompts in prompts.py)
│   ├── retrieval.py     # hybrid BM25 + dense retriever
│   ├── cache.py         # semantic cache, compatibility checks, admission policies (incl. RACA)
│   ├── routing_p2.py    # routers R1-R3
│   ├── run_agent.py     # logged agent runs (resumable)
│   ├── replay_p2.py     # offline replay of all configurations on validation
│   ├── evaluate_test_p2.py  # one-time test evaluation at the locked thresholds
│   ├── metrics.py, cost.py, budget.py, ...
│   └── analysis/        # post-hoc and exploratory analyses; paper numbers, tables and figures
├── results/             # CSV / JSON / Markdown results behind every number in the paper
├── figures/             # generated figures
├── paper/               # LaTeX source, generated tables (tab_*.tex), macro values (numbers.tex), figures
└── tests/               # unit tests
```

Modules with the `_p2` suffix implement the pipeline reported in the paper. Modules without it come from an earlier phase of the project and are kept because the `_p2` modules import shared parts of them. In `src/analysis/`, `racax_*` is RACA-X, `hizli_*` is the faster Qwen4 analysis and `uclu_*` is the three-way choice.

## 9. Installation & Reproduction

**Environment** (Python 3.11, CPU only):

```bash
conda create -n cmpe490 python=3.11
conda activate cmpe490
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m pytest -q tests        # data-dependent tests are skipped if data/ is missing
```

**Regenerating the paper's numbers, tables and figures from `results/`** (no API calls, no logs needed):

```bash
python -m src.analysis.paper_numbers_p2 --check   # writes paper/numbers.tex and paper/tab_raca.tex; reports missing macro keys
python -m src.analysis.paper_tables_p2            # writes paper/tab_main.tex and paper/tab_f1.tex
python -m src.analysis.paper_figures_p2 pareto    # result figures (Pareto plots, RACA curve, calibration)
python -m src.analysis.paper_figures_p2 arch2     # Fig. 1 (paper/arch_v2.pdf)
python -m src.analysis.paper_figures_p2 eval2     # Fig. 2 (paper/eval_v2.pdf)
```

Every number in the paper is a `\rv{key}` macro whose value is computed from `results/` and written to `paper/numbers.tex`. All values and tables are reproduced from `results/` without the raw logs.

**Experiments that need the raw logs or data** (no API calls):

```bash
python -m src.routing_p2 hotpotqa --pair 20b                  # train routers R1-R3 (needs data/ and logs/)
python -m src.replay_p2 hotpotqa --pair 20b --split val       # offline replay and threshold selection (validation)
python -m src.evaluate_test_p2 hotpotqa --pair 20b --unlock-test   # one-time test evaluation at locked thresholds
```

**Experiments that call paid APIs** ⚠️

- `src.run_agent`: logged agent runs (see `python -m src.run_agent --help`; `--max-cost-usd` sets a spend limit).
- `src.cache_eval_p2`: generation of derived questions.
- Analyses that call a verifier or new models, for example `src.analysis.posthoc_p2` and `src.analysis.hizli_run`.

These scripts need an API key in a local `.env` file, which is read with `python-dotenv`:

```
OPENROUTER_API_KEY=...   # provider: openrouter (default in config.yaml)
GROQ_API_KEY=...         # only if provider: groq
```

**Data and logs not in this repository.**
- `logs/` (raw LLM call logs) and `data/` (question samples, corpora, embeddings) are not included because of their size.
- The datasets are public on Hugging Face: `hotpotqa/hotpot_qa` (distractor) and `dgslibisey/MuSiQue`. `python -m src.data.prepare <dataset> --phase2` builds the validation and test samples, and `--phase2-train N` builds the training questions. `config.yaml` (`frozen_data`) holds the SHA-256 hashes of the frozen data files.
- The derived questions were generated by an LLM and reviewed by hand, so they cannot be regenerated exactly.

Some code comments and result files refer to internal planning notes (for example "PLAN.md decision 16"). These notes are not part of this repository; the decisions they refer to are described in the paper.

## 10. Paper

- Paper (PDF): [`paper/main.pdf`](paper/main.pdf), compiled from the source below.
- LaTeX source: [`paper/main.tex`](paper/main.tex), bibliography [`paper/refs.bib`](paper/refs.bib), tables `paper/tab_*.tex`, macro values [`paper/numbers.tex`](paper/numbers.tex).
- Figures: [`paper/arch_v2.pdf`](paper/arch_v2.pdf) (Fig. 1), [`paper/eval_v2.pdf`](paper/eval_v2.pdf) (Fig. 2) and the PNG figures in [`paper/`](paper/).
- The paper compiles with any LaTeX distribution that provides the `IEEEtran` class (for example, Overleaf).

## 11. Limitations

- **Offline replay.** Results come from replaying logged runs. A live end-to-end run and a re-run to estimate latency variance were not done.
- **Datasets and workload.** Two multi-hop datasets, with a custom split of public development sets. The paraphrases and edits were generated by an LLM and checked by one person with LLM assistance; real query streams may repeat less, and near-miss edits are few on validation.
- **Nearly closed cache.** At the locked thresholds the cache was almost closed, so propagation and the effect of RACA are measured mainly in post-hoc analyses and on one dataset–pair combination.
- **Provider latency.** Latency depends on the provider. The Qwen4 endpoint (one provider) has a long latency tail, and its content filter refused some test items.
- **Post-hoc and exploratory analyses.** They were defined after results were seen. The exploratory analyses use validation data only and have no test evaluation.
