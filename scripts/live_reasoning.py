"""Exact-answer smoke tests for the local server. No generated code is run."""
import json
import urllib.request


def ask(messages, mode):
    body = dict(messages=messages, temperature=0, seed=42, stream=False,
                thinking_mode=mode, max_tokens=1024)
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as response:
        result = json.load(response)
    choice = result["choices"][0]
    message = choice["message"]
    answer = (message.get("content") or "").strip()
    reasoning = len((message.get("reasoning_content") or "").strip())
    usage = result["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    print(mode, choice["finish_reason"], usage, "reasoning_chars", reasoning, repr(answer), flush=True)
    valid = choice["finish_reason"] == "stop" and (reasoning > 0) == (mode == "high")
    return answer, valid, usage["prompt_tokens"] - cached, cached


def user(text):
    return {"role": "user", "content": text}


def main():
    cases = [
        ("off", "Oblicz 17*23+19*13. Podaj tylko liczbę.", "638"),
        ("high", "Oblicz 17*23+19*13. Podaj tylko liczbę.", "638"),
        ("high", "What does this Python expression evaluate to? Answer with the integer only. "
         "sum(i*i for i in range(1,12) if i%3==1)", "166"),
        ("high", "Ewa jest przed Igą. Jan jest za Igą. Ola jest przed Ewą. "
         "W kolejce są tylko te cztery osoby. Podaj wyłącznie imię trzeciej osoby.", "Iga"),
    ]
    failures = []
    for i, (mode, prompt, expected) in enumerate(cases):
        answer, valid, _, _ = ask([user(prompt)], mode)
        if not valid or answer != expected:
            failures.append(i)

    rows = [f"Record {i}: unchanged." for i in range(950)]
    rows[61] = "Record 61: access tag is CEDAR-718."
    rows[860] = "Record 860: access tag is RIVER-493."
    history = [user("\n".join(rows) + "\nReturn only the access tag of record 61.")]
    answer, valid, fresh, _ = ask(history, "off")
    if not valid or answer != "CEDAR-718" or fresh < 4096:
        failures.append("long")
    history += [{"role": "assistant", "content": answer}, user("Now only the tag of record 860.")]
    answer, valid, _, cached = ask(history, "off")
    if not valid or answer != "RIVER-493" or cached < 4096:
        failures.append("cache")
    if failures:
        raise SystemExit(f"Failed cases: {failures}")
    print("PASS 6/6")


if __name__ == "__main__":
    main()
