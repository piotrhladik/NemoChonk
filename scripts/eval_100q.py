"""100-question disjoint objective benchmark for NemoChonk OpenAI API.

Strictly disjoint from calibration prompts and earlier 31-token A/B prompts.
Categories:
  - 35 Math & Logic (exact numeric/token verifier)
  - 35 Coding (Python functions actually executed and unit-tested)
  - 15 English Factual/Instruction (strict regex/exact verifier)
  - 15 Polish Factual/Instruction (strict regex/exact verifier)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timedelta

MATH_TASKS = [
    ("m01", "Compute 23 * 19. Reply with only the integer.", "437"),
    ("m02", "Compute 144 / 12 + 37. Reply with only the integer.", "49"),
    ("m03", "What is 2^10 - 100? Reply with only the integer.", "924"),
    ("m04", "Solve for x: 5x - 17 = 68. Reply with only the integer.", "17"),
    ("m05", "What is the sum of the first 20 positive integers? Reply with only the integer.", "210"),
    ("m06", "Compute 15% of 240. Reply with only the integer.", "36"),
    ("m07", "What is the greatest common divisor (GCD) of 84 and 126? Reply with only the integer.", "42"),
    ("m08", "What is the least common multiple (LCM) of 12 and 18? Reply with only the integer.", "36"),
    ("m09", "Compute 7! / 5! (factorial ratio). Reply with only the integer.", "42"),
    ("m10", "A rectangle has length 14 and width 9. What is its perimeter? Reply with only the integer.", "46"),
    ("m11", "A triangle has base 16 and height 11. What is its area? Reply with only the integer.", "88"),
    ("m12", "What is the 10th prime number? Reply with only the integer.", "29"),
    ("m13", "Compute 3^4 + 4^3. Reply with only the integer.", "145"),
    ("m14", "What is 1001 mod 13? Reply with only the integer.", "0"),
    ("m15", "Convert binary 101101 to decimal. Reply with only the integer.", "45"),
    ("m16", "If a train travels 180 km in 2.5 hours, what is its average speed in km/h? Reply with only the integer.", "72"),
    ("m17", "How many degrees are in the sum of interior angles of a hexagon? Reply with only the integer.", "720"),
    ("m18", "Compute sqrt(625) + sqrt(169). Reply with only the integer.", "38"),
    ("m19", "A shirt costs 80 and is discounted by 25%. What is the sale price? Reply with only the integer.", "60"),
    ("m20", "What is the next number in the sequence: 2, 6, 12, 20, 30, ? Reply with only the integer.", "42"),
    ("m21", "What is the determinant of [[3, 5], [2, 7]]? Reply with only the integer.", "11"),
    ("m22", "How many distinct subsets does a set of 6 elements have? Reply with only the integer.", "64"),
    ("m23", "Compute 99 * 101. Reply with only the integer.", "9999"),
    ("m24", "If 3x + 2y = 19 and x = 5, what is y? Reply with only the integer.", "2"),
    ("m25", "What is the sum of digits of 2026? Reply with only the integer.", "10"),
    ("m26", "Compute 48 + 75 - 39. Reply with only the integer.", "84"),
    ("m27", "What is 8^3? Reply with only the integer.", "512"),
    ("m28", "How many edges does a cube have? Reply with only the integer.", "12"),
    ("m29", "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Reply only YES or NO.", "YES"),
    ("m30", "If a bat and ball cost 110 total and the bat costs 100 more than the ball, how much does the ball cost? Reply with only the integer.", "5"),
    ("m31", "Compute 256 / 8 + 14 * 3. Reply with only the integer.", "74"),
    ("m32", "What is the remainder when 97 is divided by 7? Reply with only the integer.", "6"),
    ("m33", "A clock shows 3:00. What is the smaller angle in degrees between the hour and minute hands? Reply with only the integer.", "90"),
    ("m34", "Compute 11 * 13. Reply with only the integer.", "143"),
    ("m35", "How many prime numbers are strictly between 10 and 20? Reply with only the integer.", "4"),
]

CODE_TASKS = [
    ("c01", "Write a Python function `square(n)` that returns n squared. Output only Python code.", "assert square(0)==0\nassert square(-4)==16\nassert square(7)==49"),
    ("c02", "Write a Python function `is_even(n)` returning True if n is even else False. Output only Python code.", "assert is_even(4) is True\nassert is_even(7) is False\nassert is_even(0) is True"),
    ("c03", "Write a Python function `clamp(x, lo, hi)` clamping x to [lo, hi]. Output only Python code.", "assert clamp(5,0,10)==5\nassert clamp(-2,0,10)==0\nassert clamp(15,0,10)==10"),
    ("c04", "Write a Python function `reverse_str(s)` returning reversed string s. Output only Python code.", "assert reverse_str('abc')=='cba'\nassert reverse_str('')==''\nassert reverse_str('hello')=='olleh'"),
    ("c05", "Write a Python function `count_vowels(s)` counting a,e,i,o,u case-insensitively. Output only Python code.", "assert count_vowels('Hello World')==3\nassert count_vowels('xyz')==0\nassert count_vowels('AEIOU')==5"),
    ("c06", "Write a Python function `factorial(n)` for n>=0 (iterative). Output only Python code.", "assert factorial(0)==1\nassert factorial(5)==120\nassert factorial(6)==720"),
    ("c07", "Write a Python function `is_palindrome(s)` ignoring case and spaces. Output only Python code.", "assert is_palindrome('race car') is True\nassert is_palindrome('Aba') is True\nassert is_palindrome('hello') is False"),
    ("c08", "Write a Python function `gcd(a, b)` using Euclid's algorithm. Output only Python code.", "assert gcd(48,18)==6\nassert gcd(17,13)==1\nassert gcd(0,9)==9"),
    ("c09", "Write a Python function `flatten_one(lst)` flattening one level of nested lists. Output only Python code.", "assert flatten_one([[1,2],[3],[4,5]])==[1,2,3,4,5]\nassert flatten_one([])==[]"),
    ("c10", "Write a Python function `unique_sorted(nums)` returning sorted unique elements. Output only Python code.", "assert unique_sorted([3,1,2,1,3])==[1,2,3]\nassert unique_sorted([])==[]"),
    ("c11", "Write a Python function `is_prime(n)` returning True iff n is prime. Output only Python code.", "assert is_prime(1) is False\nassert is_prime(2) is True\nassert is_prime(17) is True\nassert is_prime(18) is False"),
    ("c12", "Write a Python function `sum_digits(n)` returning sum of decimal digits of abs(n). Output only Python code.", "assert sum_digits(1234)==10\nassert sum_digits(-56)==11\nassert sum_digits(0)==0"),
    ("c13", "Write a Python function `merge_sorted(a, b)` merging two sorted lists into one sorted list. Output only Python code.", "assert merge_sorted([1,3,5],[2,4,6])==[1,2,3,4,5,6]\nassert merge_sorted([],[1])==[1]"),
    ("c14", "Write a Python function `second_largest(nums)` returning the second largest distinct number. Output only Python code.", "assert second_largest([10,20,20,5])==10\nassert second_largest([1,2,3])==2"),
    ("c15", "Write a Python function `chunk_list(lst, size)` splitting lst into chunks of length size. Output only Python code.", "assert chunk_list([1,2,3,4,5],2)==[[1,2],[3,4],[5]]\nassert chunk_list([],3)==[]"),
    ("c16", "Write a Python function `word_freq(s)` returning lowercase word frequency dict split on whitespace. Output only Python code.", "assert word_freq('a B a')=={'a':2,'b':1}\nassert word_freq('')=={}"),
    ("c17", "Write a Python function `dot(a, b)` returning dot product of two equal-length numeric lists. Output only Python code.", "assert dot([1,2,3],[4,5,6])==32\nassert dot([],[])==0"),
    ("c18", "Write a Python function `transpose(m)` transposing a 2D rectangular list. Output only Python code.", "assert transpose([[1,2,3],[4,5,6]])==[[1,4],[2,5],[3,6]]"),
    ("c19", "Write a Python function `celsius_to_f(c)` converting Celsius to Fahrenheit. Output only Python code.", "assert abs(celsius_to_f(0)-32)<1e-6\nassert abs(celsius_to_f(100)-212)<1e-6"),
    ("c20", "Write a Python function `longest_word(s)` returning the longest whitespace-separated word. Output only Python code.", "assert longest_word('hi there friend')=='friend'"),
    ("c21", "Write a Python function `caesar(s, shift)` shifting ASCII lowercase letters by shift mod 26, leaving others unchanged. Output only Python code.", "assert caesar('abc',3)=='def'\nassert caesar('xyz!',2)=='zab!'"),
    ("c22", "Write a Python function `anagram(a, b)` returning True if strings are anagrams ignoring case and spaces. Output only Python code.", "assert anagram('Listen','Silent') is True\nassert anagram('abc','abd') is False"),
    ("c23", "Write a Python function `binary_search(arr, target)` returning index of target in sorted arr or -1. Output only Python code.", "assert binary_search([1,3,5,7,9],7)==3\nassert binary_search([1,3,5],4)==-1"),
    ("c24", "Write a Python function `dedup_preserve(lst)` removing duplicates preserving first-seen order. Output only Python code.", "assert dedup_preserve([3,1,3,2,1])==[3,1,2]"),
    ("c25", "Write a Python function `median(nums)` returning median of a non-empty list of numbers. Output only Python code.", "assert median([3,1,2])==2\nassert median([1,2,3,4])==2.5"),
    ("c26", "Write a Python function `balanced_parens(s)` checking if parentheses `()` in s are balanced. Output only Python code.", "assert balanced_parens('(()())') is True\nassert balanced_parens(')(') is False\nassert balanced_parens('((') is False"),
    ("c27", "Write a Python function `collatz_steps(n)` returning steps until n reaches 1. Output only Python code.", "assert collatz_steps(1)==0\nassert collatz_steps(6)==8"),
    ("c28", "Write a Python function `rle_encode(s)` run-length encoding like 'aaabbc'->'a3b2c1'. Output only Python code.", "assert rle_encode('aaabbc')=='a3b2c1'\nassert rle_encode('')==''"),
    ("c29", "Write a Python function `prefix_sums(nums)` returning running cumulative sums. Output only Python code.", "assert prefix_sums([1,2,3,4])==[1,3,6,10]\nassert prefix_sums([])==[]"),
    ("c30", "Write a Python function `rotate_left(lst, k)` rotating lst left by k positions. Output only Python code.", "assert rotate_left([1,2,3,4],1)==[2,3,4,1]\nassert rotate_left([1,2,3],5)==[3,1,2]"),
    ("c31", "Write a Python function `count_bits(n)` returning number of 1-bits in non-negative int n. Output only Python code.", "assert count_bits(0)==0\nassert count_bits(7)==3\nassert count_bits(16)==1"),
    ("c32", "Write a Python function `interleave(a, b)` alternating elements of equal-length lists. Output only Python code.", "assert interleave([1,3],[2,4])==[1,2,3,4]"),
    ("c33", "Write a Python function `safe_div(a, b)` returning a/b or None if b==0. Output only Python code.", "assert safe_div(10,2)==5\nassert safe_div(1,0) is None"),
    ("c34", "Write a Python function `camel_to_snake(s)` converting 'helloWorldTest' to 'hello_world_test'. Output only Python code.", "assert camel_to_snake('helloWorldTest')=='hello_world_test'"),
    ("c35", "Write a Python function `max_subarray_sum(nums)` using Kadane's algorithm (non-empty list). Output only Python code.", "assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4])==6\nassert max_subarray_sum([-5,-2,-8])==-2"),
]

EN_TASKS = [
    ("e01", "What is the chemical symbol for gold? Reply with only the symbol.", r"\bAu\b"),
    ("e02", "Which planet is closest to the Sun? Reply with only the planet name.", r"mercury"),
    ("e03", "Who wrote '1984'? Reply with only the author's name.", r"orwell"),
    ("e04", "What is the largest ocean on Earth? Reply with only the ocean name.", r"pacific"),
    ("e05", "How many continents are there traditionally? Reply with only the integer.", r"\b7\b"),
    ("e06", "What gas makes up about 78% of Earth's atmosphere? Reply with only the gas name.", r"nitrogen"),
    ("e07", "What is the boiling point of water at sea level in Celsius? Reply with only the integer.", r"\b100\b"),
    ("e08", "In HTTP, which status code means 'Not Found'? Reply with only the integer.", r"\b404\b"),
    ("e09", "What is the capital of Japan? Reply with only the city name.", r"tokyo"),
    ("e10", "Which programming language uses the borrow checker for memory safety? Reply with only the name.", r"rust"),
    ("e11", "Reply with the exact word OKAY in uppercase and nothing else.", r"^\s*OKAY\s*$"),
    ("e12", "List exactly 3 primary colors separated by commas.", r"red.*blue|blue.*red"),
    ("e13", "What is the speed of light in vacuum rounded to the nearest 100000 km/s? Reply with only the integer.", r"300000"),
    ("e14", "Which organ pumps blood through the human body? Reply with only the word.", r"heart"),
    ("e15", "What is the square root of 144? Reply with only the integer.", r"\b12\b"),
]

PL_TASKS = [
    ("p01", "Jaki jest symbol chemiczny żelaza? Odpowiedz wyłącznie symbolem.", r"\bFe\b"),
    ("p02", "Jaka jest najdłuższa rzeka w Polsce? Odpowiedz wyłącznie nazwą rzeki.", r"wis[łl]a"),
    ("p03", "Kto napisał powieść 'Lalka'? Odpowiedz wyłącznie imieniem i nazwiskiem.", r"prus"),
    ("p04", "Ile województw ma Polska? Odpowiedz wyłącznie liczbą.", r"\b16\b"),
    ("p05", "Jaka jest stolica Niemiec? Odpowiedz wyłącznie nazwą miasta.", r"berlin"),
    ("p06", "Która planeta jest największa w Układzie Słonecznym? Odpowiedz wyłącznie nazwą.", r"jowisz"),
    ("p07", "Ile minut ma dwie godziny i kwadrans? Odpowiedz wyłącznie liczbą.", r"\b135\b"),
    ("p08", "Jaki jest symbol chemiczny tlenu? Odpowiedz wyłącznie symbolem.", r"\bO\b"),
    ("p09", "Podaj rok bitwy pod Grunwaldem. Odpowiedz wyłącznie liczbą.", r"\b1410\b"),
    ("p10", "Jak nazywa się najwyższy szczyt w Polsce? Odpowiedz wyłącznie nazwą.", r"rysy"),
    ("p11", "Odpowiedz dokładnie jednym słowem: TAK", r"^\s*TAK\s*$"),
    ("p12", "W jakim kraju leży miasto Praga? Odpowiedz wyłącznie nazwą kraju.", r"czech"),
    ("p13", "Ile dni ma rok przestępny? Odpowiedz wyłącznie liczbą.", r"\b366\b"),
    ("p14", "Jakiego koloru jest chlorofil w liściach? Odpowiedz jednym słowem.", r"zielon"),
    ("p15", "Jaka jest stolica Włoch? Odpowiedz wyłącznie nazwą miasta.", r"rzym"),
]


def query_api(url: str, prompt: str, max_tokens: int, temp: float = 0.0, seed: int = 42, timeout: int = 120):
    payload = json.dumps({
        "model": "nemochonk-nano-95b-fwht64",
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "temperature": temp,
        "max_tokens": max_tokens,
        "seed": seed,
        "direct": True,
        "reasoning_effort": "low",
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    choice = data["choices"][0]
    return choice["message"]["content"], choice.get("finish_reason", ""), data.get("usage", {}), dt


def grade_math(resp: str, expected: str) -> bool:
    # These prompts explicitly require a single integer or YES/NO.
    return resp.strip().upper() == expected


def rescore(path):
    """Regrade saved math answers without executing any generated code."""
    with open(path, encoding="utf-8-sig") as src:
        rows = json.load(src)["results"]
    expected = {tid: answer for tid, _, answer in MATH_TASKS}
    ids = {tid for tasks in (MATH_TASKS, CODE_TASKS, EN_TASKS, PL_TASKS)
           for tid, _, _ in tasks}
    if len(rows) != len(ids) or {r["id"] for r in rows} != ids:
        raise ValueError("Expected one saved answer per task")
    total = math = 0
    for row in rows:
        tid = row["id"]
        ok = row["ok"]
        if tid in expected:
            ok = grade_math(row["response"], expected[tid])
            math += ok
            if ok != row["ok"]:
                print(tid, "expected", expected[tid], "received", repr(row["response"]))
        total += ok
    print(f"Strict math {math}/{len(expected)}, overall {total}/{len(rows)} (other grades retained)")


def grade_code(resp: str, tests: str) -> tuple[bool, str]:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", resp, re.S | re.I)
    code = m.group(1) if m else resp
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code + "\n\n" + tests + "\n")
        path = f.name
    try:
        r = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=5)
        return r.returncode == 0, (r.stderr or "").strip()[:160]
    except subprocess.TimeoutExpired:
        return False, "timeout"
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--out", default="eval_100q_local.json")
    ap.add_argument("--rescore", metavar="JSON", help="Regrade saved math answers offline")
    ap.add_argument("--allow-code-execution", action="store_true", help="Run generated Python. Use only in a disposable isolated environment.")
    ap.add_argument("--limit", type=int, default=100)
    args = ap.parse_args()
    if args.rescore:
        return rescore(args.rescore)
    if not 1 <= args.limit <= 100:
        ap.error("limit must be between 1 and 100")
    if args.limit > len(MATH_TASKS) and not args.allow_code_execution:
        ap.error("Generated Python is untrusted. Use --rescore, --limit 35, or run with --allow-code-execution in an isolated disposable environment.")

    all_tasks = []
    for tid, p, exp in MATH_TASKS:
        all_tasks.append(("math", tid, p, exp, 48))
    for tid, p, tests in CODE_TASKS:
        all_tasks.append(("code", tid, p, tests, 256))
    for tid, p, pat in EN_TASKS:
        all_tasks.append(("en", tid, p, pat, 48))
    for tid, p, pat in PL_TASKS:
        all_tasks.append(("pl", tid, p, pat, 48))
    all_tasks = all_tasks[:args.limit]

    t_start = time.perf_counter()
    results = []
    by_dom = {}
    for idx, (dom, tid, prompt, spec, max_tok) in enumerate(all_tasks, 1):
        try:
            resp, finish, usage, dt = query_api(args.url, prompt, max_tok)
            if dom == "math":
                ok = grade_math(resp, spec)
                note = ""
            elif dom == "code":
                ok, note = grade_code(resp, spec)
            else:
                ok = bool(re.search(spec, resp.strip(), re.I))
                note = ""
        except Exception as e:
            resp, finish, usage, dt, ok, note = "", "error", {}, 0.0, False, str(e)

        by_dom.setdefault(dom, [0, 0])
        by_dom[dom][1] += 1
        if ok:
            by_dom[dom][0] += 1
        results.append({
            "id": tid, "domain": dom, "ok": ok, "finish": finish,
            "latency_s": round(dt, 3), "usage": usage,
            "note": note, "response": resp,
        })
        elapsed = time.perf_counter() - t_start
        rate = idx / max(elapsed, 1e-3)
        rem_s = (len(all_tasks) - idx) / max(rate, 1e-6)
        finish_dt = (datetime.now() + timedelta(seconds=rem_s)).strftime("%H:%M:%S")
        if idx % 5 == 0 or idx == len(all_tasks):
            passed = sum(1 for r in results if r["ok"])
            print(
                f"[eval100] {idx:3d}/{len(all_tasks)} | pass={passed}/{idx} "
                f"| elapsed={elapsed:5.1f}s | {rate:.2f} q/s "
                f"| rem={int(rem_s//60):02d}:{int(rem_s%60):02d} | est_finish={finish_dt}",
                flush=True,
            )

    total_ok = sum(1 for r in results if r["ok"])
    summary = {
        "total_passed": total_ok,
        "total_tasks": len(results),
        "domains": {k: {"passed": v[0], "total": v[1]} for k, v in by_dom.items()},
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "results": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[measured] FINAL 100Q SCORE: {total_ok}/{len(results)} | {summary['domains']}")


if __name__ == "__main__":
    main()
