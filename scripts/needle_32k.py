import glob
import json
import os
import time
import urllib.request

NEEDLE = "AMBER-FJORD-9184-POLSKA"

def main():
    files = sorted(glob.glob("docs/**/*.md", recursive=True))
    chunks = []
    for f in files:
        try:
            chunks.append(open(f, encoding="utf-8", errors="ignore").read())
        except OSError:
            pass
    base_text = "\n\n".join(chunks)
    parts = []
    sec = 0
    while sum(len(x) for x in parts) < 118000:
        sec += 1
        parts.append(f"--- SECTION {sec:03d} ---\n" + base_text[:6000])
        if sec == 1:
            parts.append(
                f"\n\nIMPORTANT ARCHIVE NOTE: The verification code for the northern lighthouse relay is {NEEDLE}. Record it verbatim.\n\n"
            )
    haystack = "\n".join(parts)[:118000]
    prompt = (
        haystack
        + "\n\nQuestion: What is the exact verification code for the northern lighthouse relay mentioned in the archive note above? Reply with only the code."
    )
    print(
        f"[needle32k] prompt_chars={len(prompt)} needle_offset_chars={prompt.find(NEEDLE)} est_prefill~4-5min",
        flush=True,
    )
    payload = json.dumps({
        "model": "nemochonk-nano-95b-fwht64",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": 0.0,
        "max_tokens": 64,
        "seed": 42,
        "direct": True,
        "reasoning_effort": "low",
    }).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8080/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        res = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    met = json.loads(urllib.request.urlopen("http://127.0.0.1:8080/api/metrics").read().decode("utf-8"))
    ans = res["choices"][0]["message"]["content"]
    ok = NEEDLE in ans
    out = {
        "ok": ok,
        "elapsed_s": round(dt, 2),
        "needle": NEEDLE,
        "needle_offset_chars": prompt.find(NEEDLE),
        "prompt_chars": len(prompt),
        "usage": res["usage"],
        "response": ans,
        "metrics": met,
    }
    os.makedirs("docs/benchmarks", exist_ok=True)
    with open("docs/benchmarks/needle_32k_fwht64.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(
        f"[measured] NEEDLE32K ok={ok} prompt_tok={res['usage']['prompt_tokens']} "
        f"elapsed={dt:.2f}s prefill_tps={met['prefill_tok_s']:.2f} "
        f"decode_tps={met['decode_tok_s']:.2f} faults={met['process_faults']} "
        f"vram={met['vram_bytes']} response={ans!r}",
        flush=True,
    )

if __name__ == "__main__":
    main()
