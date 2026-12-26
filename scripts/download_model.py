import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
OUT_DIR = Path(r"G:\nemochonk_raw")
SKIP_PREFIXES = ()
SKIP_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg")


def fmt_mmss(sec: float) -> str:
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    info = api.model_info(REPO_ID, files_metadata=True)

    files = []
    for s in info.siblings:
        name = s.rfilename
        if name.startswith(SKIP_PREFIXES) and SKIP_PREFIXES:
            continue
        if name.lower().endswith(SKIP_SUFFIXES):
            continue
        size = int(s.size or 0)
        files.append((name, size))

    files.sort(key=lambda x: (0 if x[1] < 100_000_000 else 1, x[0]))
    total_bytes = sum(sz for _, sz in files)
    print(f"[download] Repo: {REPO_ID} (sha={info.sha})")
    print(f"[download] Dest: {OUT_DIR}")
    print(f"[download] Files: {len(files)}, Total size: {total_bytes / 1e9:.3f} GB ({total_bytes / (1024**3):.3f} GiB)")
    for name, sz in files:
        print(f"  - {name:45s} {sz / 1e9:8.3f} GB")

    manifest = {
        "repo_id": REPO_ID,
        "sha": info.sha,
        "total_bytes": total_bytes,
        "files": [{"name": n, "size": sz} for n, sz in files],
    }
    (OUT_DIR / "_download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    t0 = time.monotonic()
    done_bytes = 0
    for idx, (name, sz) in enumerate(files, 1):
        target = OUT_DIR / name
        if target.exists() and sz > 0 and target.stat().st_size == sz:
            done_bytes += sz
            elapsed = time.monotonic() - t0
            print(f"[{idx}/{len(files)}] SKIP (already complete): {name} ({sz/1e9:.3f} GB) | done={done_bytes/1e9:.3f}/{total_bytes/1e9:.3f} GB")
            continue

        print(f"[{idx}/{len(files)}] Downloading: {name} ({sz / 1e9:.3f} GB) ...", flush=True)
        ft0 = time.monotonic()
        # Download with live periodic background ETA monitor
        import threading
        stop_ev = threading.Event()

        def monitor(fname: str = name, fsize: int = sz, base_done: int = done_bytes, ft_start: float = ft0):
            while not stop_ev.wait(10.0):
                # Sum local file + any .incomplete partial files inside .cache/huggingface/download
                cur = 0
                if (OUT_DIR / fname).exists():
                    cur = (OUT_DIR / fname).stat().st_size
                else:
                    dl_dir = OUT_DIR / ".cache" / "huggingface" / "download"
                    if dl_dir.exists():
                        for p in dl_dir.rglob("*.incomplete"):
                            try:
                                cur += p.stat().st_size
                            except OSError:
                                pass
                now = time.monotonic()
                dt = max(now - t0, 1e-3)
                fdt = max(now - ft_start, 1e-3)
                tot_cur = min(base_done + cur, total_bytes)
                mbs = tot_cur / dt / (1024 * 1024)
                fmbs = cur / fdt / (1024 * 1024)
                rem_bytes = max(total_bytes - tot_cur, 0)
                eta_s = rem_bytes / max(tot_cur / dt, 1.0)
                finish = (datetime.now() + timedelta(seconds=eta_s)).strftime("%H:%M:%S")
                pct = 100.0 * tot_cur / max(total_bytes, 1)
                print(
                    f"  [ETA] elapsed={fmt_mmss(dt)} | {fname}: {cur/1e9:.2f}/{fsize/1e9:.2f} GB ({fmbs:.1f} MB/s) | "
                    f"total={tot_cur/1e9:.2f}/{total_bytes/1e9:.2f} GB ({pct:.1f}%, avg {mbs:.1f} MB/s) | "
                    f"remaining={fmt_mmss(eta_s)} | est. finish={finish}",
                    flush=True,
                )

        mon = threading.Thread(target=monitor, daemon=True)
        mon.start()
        try:
            local_path = hf_hub_download(
                repo_id=REPO_ID,
                filename=name,
                local_dir=str(OUT_DIR),
                revision=info.sha,
            )
        finally:
            stop_ev.set()
            mon.join(timeout=2.0)

        actual_sz = Path(local_path).stat().st_size
        if sz > 0 and actual_sz != sz:
            raise RuntimeError(f"Size mismatch for {name}: got {actual_sz}, expected {sz}")
        done_bytes += actual_sz
        dt = max(time.monotonic() - t0, 1e-3)
        rem_bytes = max(total_bytes - done_bytes, 0)
        eta_s = rem_bytes / max(done_bytes / dt, 1.0)
        finish = (datetime.now() + timedelta(seconds=eta_s)).strftime("%H:%M:%S")
        print(
            f"[{idx}/{len(files)}] DONE: {name} ({actual_sz/1e9:.3f} GB in {fmt_mmss(time.monotonic()-ft0)}) | "
            f"total={done_bytes/1e9:.3f}/{total_bytes/1e9:.3f} GB | avg={done_bytes/dt/(1024*1024):.1f} MB/s | "
            f"remaining={fmt_mmss(eta_s)} | est. finish={finish}",
            flush=True,
        )

    total_dt = time.monotonic() - t0
    print(f"[download] COMPLETE in {fmt_mmss(total_dt)} ({total_bytes / max(total_dt, 1e-3) / (1024*1024):.1f} MB/s avg)")


if __name__ == "__main__":
    main()
