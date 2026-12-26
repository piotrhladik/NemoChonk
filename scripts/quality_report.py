"""Produce a local, dependency-free HTML report from a completed --quality-ab log."""
import argparse
import html
import re
from pathlib import Path
from statistics import mean

ARMS = ("MXFP4", "TernaryFP32", "Production")
ROW = re.compile(r"^\[measured\] (\w+) (\w+) pos=(\d+) target=(\d+) top=(\d+) nll=([\d.-]+) kl=([\d.-]+)$")


def parse(text):
    rows = {}
    for line in text.splitlines():
        match = ROW.match(line)
        if not match:
            continue
        arm, case, pos, token, best, loss, divergence = match.groups()
        key = (case, int(pos), int(token))
        record = rows.setdefault(key, {})
        if arm in record:
            raise ValueError(f"duplicate {arm} at {key}")
        record[arm] = int(best), float(loss), float(divergence)
    if not rows or any(set(row) != set(ARMS) for row in rows.values()):
        raise ValueError("incomplete or misaligned audit")
    for arm in ARMS:
        if f"arm={arm} targets={len(rows)} " not in text:
            raise ValueError(f"missing summary for {arm}")
    return rows


def render(rows):
    parts = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NemoChonk | Cold expert audit</title>
<style>
*{box-sizing:border-box}body{background:#101820;color:#eef6fa;margin:0;font:16px/1.5 system-ui}
main{max-width:1080px;padding:5vw 4vw;margin:auto}small,b{color:#7ee2cf;letter-spacing:.08em}
h1{font-size:clamp(2rem,5vw,4rem);line-height:1;margin:24px 0}
p{color:#bacbd7;max-width:78ch}section{display:flex;flex-wrap:wrap;gap:14px;margin:32px 0}
article{flex:1;min-width:215px;padding:20px;background:#1a2936;border-top:3px solid #7ee2cf}
strong{font:32px monospace}div{overflow:auto}table{width:100%;border-collapse:collapse;font:14px monospace}
td,th{padding:10px 8px;text-align:right;border-bottom:1px solid #364751}td:first-child,th:first-child{text-align:left}
th{color:#b4cad8}em{color:#ffc679;font-style:normal}button{background:#1a2936;border:1px solid #557080;color:white;padding:8px 14px;cursor:pointer;margin:4px}
button[aria-pressed=true]{color:#101820;background:#7ee2cf}footer{margin-top:32px;border-top:1px solid #557080}
</style><main><small>NEMOCHONK &nbsp; / &nbsp; OFFLINE AUDIT</small>
<h1>Cold expert fidelity</h1>
<p>Same answer tokens, three inference paths. Lower negative log likelihood (NLL) means more probability assigned to the specified answer. A different valid answer can also score poorly.</p>''']
    n = len(rows)
    parts.append(f'<b>[measured] {len({k[0] for k in rows})} prompts · {n} scored tokens</b><section>')
    for arm in ARMS:
        loss = mean(row[arm][1] for row in rows.values())
        kl = mean(row[arm][2] for row in rows.values())
        agree = sum(row[arm][0] == row["MXFP4"][0] for row in rows.values())
        hit = sum(row[arm][0] == k[2] for k, row in rows.items())
        parts.append(f'<article>{arm}<br><strong>{loss:.4f}</strong> nats<br>Mean KL {kl:.4f}<br>Top-1 vs raw {agree}/{n}<br>Target hits {hit}/{n}</article>')
    parts.append('''</section><h2>Token detail</h2>
<p>ΔW isolates the weight representation at matched FP32 arithmetic. ΔK includes the production activation quantization and kernel arithmetic. Positive values indicate more loss. Amber marks a top token different from raw MXFP4. Filters affect only the table.</p>
<nav><button aria-pressed="true" data-filter="all">All</button>''')
    for case in dict.fromkeys(k[0] for k in rows):
        parts.append(f'<button data-filter="{html.escape(case)}">{html.escape(case)}</button>')
    parts.append('''</nav><div><table><thead><tr><th>Case</th><th>Pos</th><th>Target ID</th><th>Raw top</th><th>Ternary top</th><th>Prod top</th><th>Raw NLL</th><th>ΔW</th><th>ΔK</th></tr></thead><tbody>''')
    for (case, pos, target), row in rows.items():
        raw, tern, prod = (row[arm] for arm in ARMS)
        parts.append(f'<tr data-case="{case}"><td>{case}</td><td>{pos}</td><td>{target}</td>')
        for top, _, _ in (raw, tern, prod):
            parts.append(f'<td>{top}</td>' if top == raw[0] else f'<td><em>{top}</em></td>')
        parts.append(f'<td>{raw[1]:.4f}</td><td>{tern[1]-raw[1]:+.4f}</td><td>{prod[1]-tern[1]:+.4f}</td></tr>')
    parts.append('''</tbody></table></div><footer><p>Diagnostic only. Forced answer prefixes with an empty THINK block. KL is computed over the vocabulary from the raw reference to the tested distribution. Only the cold expert path varies. This sample cannot establish a general quality percentage.</p></footer></main>
<script>document.querySelectorAll('button').forEach(b=>b.onclick=()=>{
document.querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',x===b));
document.querySelectorAll('tbody tr').forEach(r=>r.hidden=b.dataset.filter!='all'&&r.dataset.case!=b.dataset.filter)
})</script></html>''')
    return "\n".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(parse(args.log.read_text(encoding="utf-8"))), encoding="utf-8")
