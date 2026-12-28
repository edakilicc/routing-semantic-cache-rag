"""USD cost from token counts (the paper's cost metric).

cost = (input - cached_input) * p_input + cached_input * p_cached_input + output * p_output
with Groq list prices from config.yaml (per 1M tokens), whatever provider served the
call. The provider-reported cost (OpenRouter usage.cost) is logged separately as a check.
"""
from src.config import load_config


def active_prices(config: dict | None = None) -> dict:
    cfg = config or load_config()
    key = cfg["providers"][cfg["provider"]]["prices_key"]
    return cfg["prices"][key]


def call_cost(model: str, input_tokens: int, output_tokens: int,
              reasoning_tokens: int = 0, cached_input_tokens: int = 0,
              config: dict | None = None) -> float:
    """output_tokens is the API's completion_tokens, which already includes reasoning
    tokens (billed at the output price), so reasoning is not added again.
    E1 candidates only (PLAN.md 6.3, registered deviation): some providers (Nebius)
    occasionally report reasoning_tokens > completion_tokens; the billed cost equals
    completion_tokens x output price, so cost uses output_tokens and the agent flags
    the call (reasoning_gt_output) instead of stopping.
    cached_input_tokens is the part of input_tokens served from the prompt cache."""
    cfg_cands = (config or load_config()).get("e1_candidates") or {}
    if reasoning_tokens > output_tokens and model not in cfg_cands:
        raise ValueError(
            f"reasoning_tokens ({reasoning_tokens}) > output_tokens ({output_tokens}): "
            "the API does not include reasoning in completion_tokens; fix call_cost"
        )
    if cached_input_tokens > input_tokens:
        raise ValueError(f"cached_input_tokens ({cached_input_tokens}) > input_tokens "
                         f"({input_tokens})")
    prices = active_prices(config)
    if model in prices:
        p = prices[model]
    else:   # E1 pilot candidate: its pinned OpenRouter endpoint's list price (PLAN.md 6.3)
        cand = ((config or load_config()).get("e1_candidates") or {}).get(model)
        if cand is None:
            raise KeyError(f"no price for {model}")
        p = dict(cand["prices"])
        if p.get("cached_input") is None:
            p.pop("cached_input", None)
    if p.get("input") is None or p.get("output") is None:
        raise ValueError(f"no price for {model} with the active provider; fill config.yaml")
    cached_price = p.get("cached_input", p["input"])
    return ((input_tokens - cached_input_tokens) * p["input"]
            + cached_input_tokens * cached_price + output_tokens * p["output"]) / 1e6
