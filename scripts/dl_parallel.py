"""多线程 Range 分块下载大文件（绕过单连接限速），可断点续传。

用法:
  python scripts/dl_parallel.py <url> <输出文件路径> [--workers 16] [--chunk-mb 8]
示例:
  python scripts/dl_parallel.py "https://.../torch-2.14.1%2Bcu126-cp312-cp312-win_amd64.whl" wheels\torch-2.14.1+cu126-cp312-cp312-win_amd64.whl

说明：按 chunk 切分为多个 HTTP Range 请求并行下载，每个分块存为 .parts/ 下的临时文件；
再次运行会跳过已完成的分块（可中断续传）；全部完成后拼接并校验总字节数。
"""

from __future__ import annotations

import argparse
import shutil
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0"}


def get_total_size(url: str) -> int:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", **UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        cr = r.headers.get("Content-Range")
        if cr and "/" in cr:
            return int(cr.split("/")[-1])
        return int(r.headers.get("Content-Length", 0))


def fetch_range(url: str, start: int, end: int, retries: int = 6) -> bytes:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", **UA})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
            last_err = RuntimeError(f"短读 {len(data)}/{end - start + 1}")
        except Exception as e:
            last_err = e
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"区间 {start}-{end} 下载失败: {last_err!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk-mb", type=int, default=8)
    args = ap.parse_args()

    out = Path(args.out)
    parts_dir = out.with_suffix(out.suffix + ".parts")
    if out.exists():
        print(f"已存在: {out} ({out.stat().st_size / 1e6:.1f} MB)，跳过")
        return

    total = get_total_size(args.url)
    chunk = args.chunk_mb * 1024 * 1024
    ranges = [(s, min(s + chunk, total) - 1) for s in range(0, total, chunk)]
    parts_dir.mkdir(parents=True, exist_ok=True)
    print(f"总大小 {total / 1e6:.1f} MB，分 {len(ranges)} 块，{args.workers} 线程")

    lock = threading.Lock()
    done = {"n": 0}
    t0 = time.time()

    def work(i: int) -> None:
        s, e = ranges[i]
        part = parts_dir / f"{i:05d}.part"
        if part.exists() and part.stat().st_size == e - s + 1:
            data = None
        else:
            data = fetch_range(args.url, s, e)
            part.write_bytes(data)
        with lock:
            done["n"] += 1
            if done["n"] % 10 == 0 or done["n"] == len(ranges):
                el = max(time.time() - t0, 1e-6)
                print(f"  {done['n']}/{len(ranges)}  {total * done['n'] / len(ranges) / 1e6:.0f} MB  "
                      f"{total * done['n'] / len(ranges) / 1e6 / el:.1f} MB/s", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, i) for i in range(len(ranges))]
        for f in as_completed(futs):
            f.result()

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fo:
        for i in range(len(ranges)):
            fo.write((parts_dir / f"{i:05d}.part").read_bytes())
    got = out.stat().st_size
    if got != total:
        print(f"大小不符: {got} != {total}", file=sys.stderr)
        sys.exit(1)
    shutil.rmtree(parts_dir)
    dt = time.time() - t0
    print(f"完成: {out}  {got / 1e6:.1f} MB，{dt:.0f}s，{got / 1e6 / dt:.1f} MB/s")


if __name__ == "__main__":
    main()
