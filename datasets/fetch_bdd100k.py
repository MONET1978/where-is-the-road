"""BDD100K 按需下载工具（Kaggle 镜像）。

背景：官方站点 bdd-data.berkeley.edu 在当前网络不可达；Kaggle 镜像
`marquis03/bdd100K` 打包成一个 5.78 GB 的 zip，单连接速度只有几十 KB/s，
但支持 HTTP Range 请求（可随机读取 zip 内部条目）。因此本脚本不下载整个
压缩包，而是通过 zip 中央目录定位条目，只取回需要的文件：

  1. --index          读取 zip 中央目录，生成 条目索引 (name -> 偏移/大小)
  2. --extract-labels 只取回 train/val 的标注 JSON
  3. --fetch-images   按给好的文件名清单，多线程取回对应图像

用法（在项目根目录执行）：
    python datasets/fetch_bdd100K.py --index
    python datasets/fetch_bdd100K.py --extract-labels
    python datasets/fetch_bdd100K.py --fetch-images data/raw/meta/images_train.txt --split train
"""

from __future__ import annotations

import argparse
import json
import struct
import threading
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
META_DIR = DATA_RAW / "meta"
INDEX_PATH = META_DIR / "kaggle_zip_index.json"
ANNO_DIR = DATA_RAW / "annotations"
IMAGE_DIR = DATA_RAW / "bdd100k" / "images"

KAGGLE_REF = "marquis03/bdd100k"
DATASET_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_REF}"
LABEL_ENTRIES = {
    "train": "train/annotations/bdd100k_labels_images_train.json",
    "val": "val/annotations/bdd100k_labels_images_val.json",
}
UA = {"User-Agent": "Mozilla/5.0"}

Entry = Tuple[int, int, int]  # (local_header_offset, compressed_size, uncompressed_size)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def resolve_signed_url() -> str:
    """解析 Kaggle 下载接口的 302 跳转，拿到 GCS 签名地址（3 天内有效）。"""
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        opener.open(urllib.request.Request(DATASET_URL, headers=UA), timeout=60)
    except urllib.error.HTTPError as e:
        url = e.headers.get("location")
        if not url:
            raise RuntimeError(f"无法解析签名地址: HTTP {e.code}")
        return url
    raise RuntimeError("下载接口未返回跳转地址")


class RemoteZip:
    """只通过 HTTP Range 读取 zip 指定区间的最小实现。"""

    def __init__(self, url: str, retries: int = 5, workers: int = 12, chunk_bytes: int = 1024 * 1024):
        self.url = url
        self.retries = retries
        self.workers = workers
        self.chunk_bytes = chunk_bytes
        _, cr = self._read(0, 0)
        self.total = int(cr.split("/")[-1])

    def _read(self, start: int, end: int) -> Tuple[bytes, str]:
        last_err = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(
                    self.url, headers={"Range": f"bytes={start}-{end}", **UA}
                )
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read(), r.headers.get("Content-Range", "")
            except Exception as e:  # 网络抖动时退避重试
                last_err = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"读取区间 {start}-{end} 失败: {last_err!r}")

    def read(self, start: int, end: int, workers: int | None = None) -> bytes:
        """读取区间；大区间按 chunk_bytes 切分后多连接并行，单连接被限速时提高吞吐。"""
        n = end - start + 1
        workers = workers or self.workers
        if n <= self.chunk_bytes or workers <= 1:
            data, _ = self._read(start, end)
        else:
            bounds = [
                (s, min(s + self.chunk_bytes, end + 1) - 1)
                for s in range(start, end + 1, self.chunk_bytes)
            ]
            with ThreadPoolExecutor(max_workers=workers) as ex:
                data = b"".join(ex.map(lambda b: self._read(b[0], b[1])[0], bounds))
        if len(data) != n:
            raise RuntimeError(f"短读: 期望 {n} 字节，实际 {len(data)}")
        return data

    def load_entries(self) -> Dict[str, Entry]:
        """解析 EOCD / Zip64 EOCD，再解析中央目录，返回全部条目。"""
        tail, _ = self._read(max(0, self.total - 65536 - 20), self.total - 1)
        i = tail.rfind(b"PK\x05\x06")
        if i < 0:
            raise RuntimeError("未找到 EOCD")
        _, _, _, _, n_total, cd_size, cd_off, _ = struct.unpack("<IHHHHIIH", tail[i:i + 22])
        if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or n_total == 0xFFFF:
            j = tail.rfind(b"PK\x06\x07")
            z64_off = struct.unpack("<Q", tail[j + 8:j + 16])[0]
            z64, _ = self._read(z64_off, z64_off + 55)
            n_total, cd_size, cd_off = struct.unpack("<QQQ", z64[32:56])

        buf = self.read(cd_off, cd_off + cd_size - 1)

        entries: Dict[str, Entry] = {}
        p = 0
        while p < len(buf) and buf[p:p + 4] == b"PK\x01\x02":
            (_, _, _, _, _, _, _, _, csz, usz, nlen, elen, clen,
             _, _, _, loff) = struct.unpack("<IHHHHHHIIIHHHHHII", buf[p:p + 46])
            name = buf[p + 46:p + 46 + nlen].decode("utf-8", "replace")
            extra = buf[p + 46 + nlen:p + 46 + nlen + elen]
            q = 0
            while q + 4 <= len(extra):
                hid, hsize = struct.unpack("<HH", extra[q:q + 4])
                body = extra[q + 4:q + 4 + hsize]
                q += 4 + hsize
                if hid != 0x0001:
                    continue
                r = 0
                if usz == 0xFFFFFFFF:
                    usz = struct.unpack("<Q", body[r:r + 8])[0]; r += 8
                if csz == 0xFFFFFFFF:
                    csz = struct.unpack("<Q", body[r:r + 8])[0]; r += 8
                if loff == 0xFFFFFFFF:
                    loff = struct.unpack("<Q", body[r:r + 8])[0]; r += 8
            if not name.endswith("/"):
                entries[name] = (loff, csz, usz)
            p += 46 + nlen + elen + clen
        return entries

    def extract(self, entry: Entry) -> bytes:
        """按条目解压：单次 Range 请求取回 [本地文件头 + 压缩数据]，再 raw deflate 解压。

        慢网络下每张图两次往返是主要瓶颈，因此头部预留 2KB 缓冲一次读完。
        """
        loff, csz, usz = entry
        if usz == 0:
            return b""
        head_reserve = 2048
        end = min(loff + 30 + head_reserve + csz, self.total) - 1
        buf = self.read(loff, end)
        if buf[:4] != b"PK\x03\x04":
            raise RuntimeError(f"本地文件头签名错误 @ {loff}")
        nlen, elen = struct.unpack("<HH", buf[26:30])
        data_start = 30 + nlen + elen
        comp = buf[data_start:data_start + csz]
        if len(comp) != csz:
            raise RuntimeError(f"压缩数据长度不足: {len(comp)} != {csz}")
        out = zlib.decompressobj(-15).decompress(comp)
        if len(out) != usz:
            raise RuntimeError(f"解压长度不符: {len(out)} != {usz}")
        return out


def cmd_index() -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    url = resolve_signed_url()
    rz = RemoteZip(url)
    entries = rz.load_entries()
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump({"total_bytes": rz.total, "entries": entries}, f)

    print(f"zip 总大小: {rz.total / 1e9:.2f} GB, 条目数: {len(entries)}")
    for split in ("train", "val", "test"):
        n = sum(1 for k in entries if k.startswith(f"{split}/") and k.endswith(".jpg"))
        print(f"  {split} 图像: {n}")
    print("非图像条目:")
    for k, (_, csz, usz) in entries.items():
        if not k.endswith(".jpg"):
            print(f"  {k}  压缩 {csz / 1e6:.1f} MB / 原始 {usz / 1e6:.1f} MB")
    print("样例条目:", [k for k in list(entries)[:3]])
    print(f"索引已保存: {INDEX_PATH}")


def load_index() -> Dict[str, Entry]:
    if not INDEX_PATH.exists():
        raise FileNotFoundError(f"缺少索引 {INDEX_PATH}，请先运行 --index")
    return json.loads(INDEX_PATH.read_text(encoding="utf-8"))["entries"]


def cmd_extract_labels() -> None:
    entries = load_index()
    rz = RemoteZip(resolve_signed_url())
    ANNO_DIR.mkdir(parents=True, exist_ok=True)
    for split, name in LABEL_ENTRIES.items():
        out = ANNO_DIR / Path(name).name
        if out.exists():
            print(f"已存在，跳过: {out}")
            continue
        t0 = time.time()
        data = rz.extract(entries[name])
        out.write_bytes(data)
        print(f"{name} -> {out}  ({len(data) / 1e6:.1f} MB, {time.time() - t0:.0f}s)")


def cmd_fetch_images(names_file: str, split: str, workers: int, index: Dict[str, Entry] | None = None) -> None:
    entries = index if index is not None else load_index()
    names = [l.strip() for l in Path(names_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    out_dir = IMAGE_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)

    todo: List[Tuple[str, str]] = []
    for n in names:
        key = f"{split}/images/{n}" if not n.startswith(f"{split}/") else n
        if key not in entries:
            raise KeyError(f"zip 索引中不存在条目: {key}")
        if not (out_dir / Path(key).name).exists():
            todo.append((key, Path(key).name))
    print(f"{split}: 需要 {len(names)} 张, 待下载 {len(todo)} 张")

    lock = threading.Lock()
    counter = {"done": 0, "bytes": 0}
    rz = RemoteZip(resolve_signed_url())

    def work(item: Tuple[str, str]) -> None:
        key, fname = item
        data = rz.extract(entries[key])
        tmp = out_dir / (fname + ".part")
        tmp.write_bytes(data)
        tmp.rename(out_dir / fname)
        with lock:
            counter["done"] += 1
            counter["bytes"] += len(data)
            if counter["done"] % 100 == 0:
                print(f"  {counter['done']}/{len(todo)}  {counter['bytes'] / 1e6:.0f} MB", flush=True)

    t0 = time.time()
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(work, it): it for it in todo}
        for f in as_completed(futs):
            try:
                f.result()
            except Exception as e:
                failed.append((futs[f], repr(e)))
    dt = time.time() - t0
    print(f"完成 {counter['done']}/{len(todo)}，{counter['bytes'] / 1e6:.0f} MB，{dt:.0f}s，"
          f"{counter['bytes'] / 1e6 / max(dt, 1e-6):.2f} MB/s；失败 {len(failed)}")
    for k, e in failed[:10]:
        print("  FAIL", k, e)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", action="store_true", help="读取 zip 中央目录并保存条目索引")
    ap.add_argument("--extract-labels", action="store_true", help="只取回 train/val 标注 JSON")
    ap.add_argument("--fetch-images", type=str, default=None, help="图像文件名清单（每行一个）")
    ap.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if args.index:
        cmd_index()
    if args.extract_labels:
        cmd_extract_labels()
    if args.fetch_images:
        cmd_fetch_images(args.fetch_images, args.split, args.workers)
    if not (args.index or args.extract_labels or args.fetch_images):
        ap.print_help()


if __name__ == "__main__":
    main()
