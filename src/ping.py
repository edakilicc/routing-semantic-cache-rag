"""Step 1.1 check: both Groq models answer. Run: python -m src.ping"""
import sys
import uuid

from src.config import ROOT, load_config
from src.llm import GroqClient


def main() -> int:
    cfg = load_config()
    client = GroqClient(cfg)
    run_id = "ping-" + uuid.uuid4().hex[:8]
    log_path = ROOT / cfg["paths"]["logs"] / "ping.jsonl"
    ok = True
    for role in ("small", "strong"):
        model = cfg["models"][role]
        try:
            r = client.chat(
                model,
                [{"role": "user", "content": "Merhaba! Reply with one short sentence."}],
                log_path=log_path,
                log_extra={"run_id": run_id, "question_id": f"ping-{role}"},
            )
        except Exception as e:  # report and continue with the other model
            ok = False
            print(f"[FAIL] {model}: {type(e).__name__}: {e}")
            continue
        good = bool(r.content.strip())
        ok &= good
        print(f"[{'OK' if good else 'EMPTY'}] {model} (returned: {r.model_returned})")
        print(f"   answer: {r.content.strip()!r}")
        print(f"   tokens in/out/reasoning: {r.input_tokens}/{r.output_tokens}/"
              f"{r.reasoning_tokens}  latency: {r.latency_ms} ms  "
              f"attempts: {r.attempts}  retry_wait: {r.retry_wait_ms} ms")
    print(f"log: {log_path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
