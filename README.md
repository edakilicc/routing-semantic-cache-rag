# The Hidden Cost of Reuse: Model Routing and Semantic Caching in Multi-Hop RAG Agents

Esra Eda Kılıç, Department of Computer Engineering, TED University (CMPE490). Supervisor: Ali Berkol.

This repository contains the code, result files, figures and LaTeX source of the paper. It studies difficulty-based model routing and semantic caching together in a multi-step ReAct RAG agent on HotpotQA and MuSiQue. It also measures cache error propagation, where a wrong small-model answer is stored and served again, and evaluates Router-Aware Cache Admission (RACA). All configurations are compared by offline replay of logged agent runs.

## Contents

| Folder / file | Content |
|---|---|
| `paper/` | LaTeX source (`main.tex`, `refs.bib`), generated tables (`tab_*.tex`), macro values (`numbers.tex`) and the figures used in the paper |
| `src/` | Data loaders, retriever, agent, routers, cache, replay, test evaluation and analysis scripts |
| `results/` | Result tables and metrics (CSV, JSON, Markdown) from which every number in the paper is computed |
| `figures/` | Generated figures |
| `tests/` | Unit tests |
| `config.yaml` | Fixed generation settings, model names, prices, locked thresholds and hashes of the frozen data files |
| `requirements.txt` | Python dependencies (pinned versions) |

## Reproducing the paper numbers

Every number in the paper is a `\rv{key}` macro. Its value is computed from the files in `results/` and written to `paper/numbers.tex`:

```
python -m src.analysis.paper_numbers_p2 --check   # regenerates paper/numbers.tex; reports missing keys
python -m src.analysis.paper_tables_p2           # regenerates paper/tab_main.tex and paper/tab_f1.tex
python -m src.analysis.paper_figures_p2          # regenerates the result figures
```

The paper compiles with any LaTeX distribution that has the `IEEEtran` class (for example, Overleaf).

## What is not included

- Raw LLM call logs (`logs/`) and the downloaded datasets and embeddings (`data/`) are not included because of their size. The datasets are public: HotpotQA (`hotpotqa/hotpot_qa`, distractor setting) and MuSiQue (`dgslibisey/MuSiQue`) on Hugging Face. `python -m src.data.prepare <dataset>` rebuilds the question samples and corpora, and `config.yaml` (`frozen_data`) holds their SHA-256 hashes.
- Re-running the agent requires an API key in a local `.env` file (not included). Model calls go through OpenRouter, pinned to the Groq provider for the gpt-oss models.
- Some code comments and result files refer to internal planning notes (for example "PLAN.md decision 16"). These notes are not part of this repository; the decisions they refer to are described in the paper (Experimental Setup and Post-hoc Analyses).

## Evaluation protocol

Thresholds were selected on validation data only and locked before the test split was opened. The test split was evaluated once at the locked settings. Analyses defined after the test results are labelled post-hoc or exploratory in the paper.
