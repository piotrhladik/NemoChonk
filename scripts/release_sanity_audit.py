"""Live end-to-end Red-Team sanity audit across OFF/LOW/HIGH/MAX thinking modes.

Runs against live `http://127.0.0.1:8080` (`nemochonk-cli serve`).
Saves raw untruncated transcripts and grades to docs/benchmarks/release_sanity_audit.md.
"""
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8080"
OUT = Path("docs/benchmarks/release_sanity_audit.md")

def post_json(path: str, payload: dict, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))

def get_json(path: str) -> dict:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))

def chat(messages: list, thinking_mode: str, temp: float = 0.0, max_tokens=None, seed: int = 42):
    body = {
        "messages": messages,
        "thinking_mode": thinking_mode,
        "temperature": temp,
        "stream": False,
        "seed": seed,
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    t0 = time.time()
    res = post_json("/v1/chat/completions", body)
    dt = time.time() - t0
    m = get_json("/api/metrics")
    ch = res["choices"][0]
    text = ch["message"]["content"]
    return {
        "text": text,
        "finish": ch["finish_reason"],
        "prompt_tok": res["usage"]["prompt_tokens"],
        "comp_tok": res["usage"]["completion_tokens"],
        "wall_s": dt,
        "prefill_tok_s": m.get("prefill_tok_s"),
        "decode_tok_s": m.get("decode_tok_s"),
    }

def check_python_fib(text: str) -> tuple[bool, str]:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    code = m.group(1) if m else text
    if "def " not in code:
        return False, "missing def"
    test_src = code + "\nassert fib(0) == 0\nassert fib(1) == 1\nassert fib(10) == 55\nprint('PY_OK')"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(test_src)
        tf = f.name
    try:
        p = subprocess.run([sys.executable, "-u", tf], capture_output=True, text=True, timeout=10)
        ok = p.returncode == 0 and "PY_OK" in p.stdout
        return ok, (p.stdout + p.stderr).strip()[:200]
    except Exception as e:
        return False, str(e)
    finally:
        Path(tf).unlink(missing_ok=True)

def main() -> None:
    if "--allow-code-execution" not in sys.argv:
        raise SystemExit("This audit executes generated Python. Use --allow-code-execution only in a disposable isolated environment.")
    t_start = time.time()
    results = []

    def run_case(name: str, fn):
        el = time.time() - t_start
        print(f"[audit] START {name} (elapsed={el:.1f}s)", flush=True)
        r = fn()
        results.append((name, r))
        print(f"[audit] DONE  {name}: pass={r['pass']} finish={r.get('finish')} comp_tok={r.get('comp_tok')} wall={r.get('wall_s', 0):.2f}s dec={r.get('decode_tok_s')}", flush=True)

    # 1. OFF mode clean direct answer (no leaked [THINK])
    def c_off():
        r = chat([{"role": "user", "content": "What is the capital of France? Answer in one word."}], "off", 0.0, 64)
        ok = ("Paris" in r["text"]) and ("[THINK]" not in r["text"]) and ("[/THINK]" not in r["text"]) and r["finish"] == "stop"
        r["pass"] = ok
        r["note"] = "Expect Paris, no leaked [THINK], natural EOS"
        return r
    run_case("thinking_off_direct", c_off)

    # 2. Polish diacritics + factual sanity (no Wojtek / mojibake)
    def c_pl():
        r = chat([{"role": "user", "content": "Wymień dokładnie 3 polskie miasta nad Bałtykiem i użyj w jednym zdaniu wszystkich liter: ą ć ę ł ń ó ś ź ż."}], "off", 0.0, 256)
        ok = ("Wojtek" not in r["text"]) and ("\ufffd" not in r["text"]) and r["finish"] == "stop"
        r["pass"] = ok
        r["note"] = "No Wojtek, no replacement char U+FFFD, natural EOS"
        return r
    run_case("polish_diacritics", c_pl)

    # 3. Hard math comparison across OFF vs LOW vs HIGH vs MAX
    math_q = "Compute 17 * 23 + 19 * 13. Give the exact final integer."
    expected_math = str(17 * 23 + 19 * 13)  # 391 + 247 = 638
    for mode in ("off", "low", "high", "max"):
        def c_math(m=mode):
            r = chat([{"role": "user", "content": math_q}], m, 0.0, 2048)
            has_ans = expected_math in r["text"]
            closed_ok = True if m == "off" else ("[THINK]" not in r["text"] or "[/THINK]" in r["text"])
            r["pass"] = has_ans and closed_ok and r["finish"] == "stop"
            r["note"] = f"expected={expected_math}, closed_think={closed_ok}, mode={m}"
            return r
        run_case(f"math_17x23_19x13_{mode}", c_math)

    # 4. Executable Python fib(n) in OFF mode
    def c_py():
        r = chat([{"role": "user", "content": "Write a Python function named `fib(n)` returning the nth Fibonacci number (fib(0)=0, fib(1)=1). Output only one ```python code block."}], "off", 0.0, 512)
        ok, detail = check_python_fib(r["text"])
        r["pass"] = ok and r["finish"] == "stop"
        r["note"] = f"exec_check={detail}"
        return r
    run_case("python_fib_exec", c_py)

    # 5. Multi-turn context consistency
    def c_mt():
        msgs = [
            {"role": "user", "content": "Remember this code: FALCON-7429. Reply with OK only."},
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": "What was the exact code I gave you?"},
        ]
        r = chat(msgs, "off", 0.0, 128)
        r["pass"] = ("FALCON-7429" in r["text"]) and r["finish"] == "stop"
        r["note"] = "Multi-turn recall of FALCON-7429"
        return r
    run_case("multiturn_recall", c_mt)

    # 6. Cancel mid-generation + recovery
    def c_cancel():
        holder = {}
        def worker():
            try:
                holder["res"] = chat([{"role": "user", "content": "Write a 1000-word essay on radio telescopes."}], "off", 0.2, 1024)
            except Exception as e:
                holder["err"] = str(e)
        th = threading.Thread(target=worker)
        th.start()
        time.sleep(2.0)
        post_json("/api/cancel", {})
        th.join(timeout=30)
        # Recovery check
        rec = chat([{"role": "user", "content": "Reply with exactly: RECOVERED"}], "off", 0.0, 32)
        cancelled_fast = "res" in holder and holder["res"]["comp_tok"] < 500
        ok = cancelled_fast and ("RECOVERED" in rec["text"])
        return {
            "pass": ok,
            "finish": rec["finish"],
            "comp_tok": holder.get("res", {}).get("comp_tok"),
            "wall_s": holder.get("res", {}).get("wall_s", 0.0) + rec["wall_s"],
            "decode_tok_s": rec["decode_tok_s"],
            "text": f"[cancelled_after_tok={holder.get('res', {}).get('comp_tok')}] | recovery={rec['text']!r}",
            "note": f"cancelled_fast={cancelled_fast}, recovery_ok={'RECOVERED' in rec['text']}",
        }
    run_case("cancel_and_recover", c_cancel)

    # Write raw Markdown report
    passed = sum(1 for _, r in results if r["pass"])
    total = len(results)
    lines = [
        "# Release Sanity Audit (Live `nemochonk-cli serve` on `fwht64`)",
        "",
        f"[measured] Summary: **{passed}/{total} PASS** | wall={time.time()-t_start:.1f}s",
        "",
        "| Case | Pass | Finish | Comp Tok | Decode tok/s | Note |",
        "|---|---:|---|---:|---:|---|",
    ]
    for name, r in results:
        lines.append(f"| `{name}` | {'PASS' if r['pass'] else 'FAIL'} | `{r.get('finish')}` | {r.get('comp_tok')} | {r.get('decode_tok_s')} | {r.get('note','')} |")
    lines.append("\n## Raw Untruncated Transcripts\n")
    for name, r in results:
        lines.append(f"### `{name}` ({'PASS' if r['pass'] else 'FAIL'})\n")
        lines.append("```text")
        lines.append(str(r.get("text", "")))
        lines.append("```\n")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n=== AUDIT COMPLETE: {passed}/{total} PASS -> {OUT} ===", flush=True)

if __name__ == "__main__":
    main()
