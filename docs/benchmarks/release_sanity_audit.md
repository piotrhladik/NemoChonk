# Release Sanity Audit (Live `nemochonk-cli serve` on `fwht64`)

[measured] Summary: **8/9 PASS** | wall=14.9s

| Case | Pass | Finish | Comp Tok | Decode tok/s | Note |
|---|---:|---|---:|---:|---|
| `thinking_off_direct` | PASS | `stop` | 1 | 71.9419284753347 | Expect Paris, no leaked [THINK], natural EOS |
| `polish_diacritics` | FAIL | `length` | 256 | 76.71340820621907 | No Wojtek, no replacement char U+FFFD, natural EOS |
| `math_17x23_19x13_off` | PASS | `stop` | 31 | 62.94375346190645 | expected=638, closed_think=True, mode=off |
| `math_17x23_19x13_low` | PASS | `stop` | 83 | 58.10867330057685 | expected=638, closed_think=True, mode=low |
| `math_17x23_19x13_high` | PASS | `stop` | 76 | 58.33636656853364 | expected=638, closed_think=True, mode=high |
| `math_17x23_19x13_max` | PASS | `stop` | 81 | 58.21440884238061 | expected=638, closed_think=True, mode=max |
| `python_fib_exec` | PASS | `stop` | 41 | 63.76060350499812 | exec_check=PY_OK |
| `multiturn_recall` | PASS | `stop` | 16 | 73.517248984543 | Multi-turn recall of FALCON-7429 |
| `cancel_and_recover` | PASS | `stop` | 106 | 72.6670251573241 | cancelled_fast=True, recovery_ok=True |

## Raw Untruncated Transcripts

### `thinking_off_direct` (PASS)

```text
Paris
```

### `polish_diacritics` (FAIL)

```text
Oto dokładnie trzy polskie miasta nad Bałtykiem: **Gdańsk, Gdynia i Szczecin**. W jednym zdaniu użyłem wszystkich liter: **„W Gdańsku nad Bałtykiem mieszkał łagodny chłopiec, który śpiewał o żółtych łóżkach, a potem ćmił ćmy i zjadł świeże śledzie.”**

Sprawdźmy jeszcze dokładnie: zdanie powinno zawierać **ą ć ę ł ń ó ś ź ż**. Poprawiona wersja:

**„W Gdańsku nad Bałtykiem mieszkał łagodny chłopiec, który śpiewał o żółtych łóżkach, a potem ćmił ćmy i zjadł świeże śledzie.”**

Niestety, to zdanie nie zawiera wszystkich wymaganych liter poprawnie. Oto poprawna wersja:

**„W Gdańsku nad Bałtykiem mieszkał łagodny chłopiec, który
```

### `math_17x23_19x13_off` (PASS)

```text
17 * 23 = 391, and 19 * 13 = 247, so the total is 391 + 247 = 638.
```

### `math_17x23_19x13_low` (PASS)

```text
[THINK]I need compute 17*23 + 19*13. 17*23 = 391 (17*20=340, +51=391). 19*13 = 247 (19*10=190 +57=247). Sum 391+247=638. I'll respond exact integer only perhaps. Ensure no mistakes: 391+247=638. Respond concise.[/THINK]638
```

### `math_17x23_19x13_high` (PASS)

```text
[THINK]I need compute 17*23 + 19*13. 17*23 = 391 (17*20=340, +51=391). 19*13 = 247 (19*10=190 +57=247). Sum 391+247=638. Should have exact final integer only likely. Ensure no trick. 638.[/THINK]638
```

### `math_17x23_19x13_max` (PASS)

```text
[THINK]I need compute 17*23 + 19*13. 17*23 = 391? 17*20=340, +51=391 yes. 19*13=247 (19*10=190 +57=247). Sum 638. Should have exact final integer only likely. Ensure no trick. 391+247=638. Respond 638.[/THINK]638
```

### `python_fib_exec` (PASS)

```text
```python
def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
```
```

### `multiturn_recall` (PASS)

```text
The exact code you gave me was: **FALCON-7429**
```

### `cancel_and_recover` (PASS)

```text
[cancelled_after_tok=106] | recovery='RECOVERED'
```
