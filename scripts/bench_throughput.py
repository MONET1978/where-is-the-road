"""设备吞吐基准：测量检测模型前向+反向的原始吞吐（img/s），用于跨机器对比与定训练参数。

说明：只测模型计算（不含数据增强/数据加载/验证），是真实训练速度的上界。
用法:
  python scripts/bench_throughput.py --device 0 --batch 16 --imgsz 640
  python scripts/bench_throughput.py --device mps --batch 8 --imgsz 640
"""

from __future__ import annotations

import argparse
import time

import torch
from ultralytics import YOLO


def sum_tensors(o):
    """训练模式输出是嵌套 dict（one2many / one2one），把所有张量求和构造标量 loss。"""
    if torch.is_tensor(o):
        return o.float().sum()
    if isinstance(o, dict):
        return sum(sum_tensors(v) for v in o.values())
    if isinstance(o, (list, tuple)):
        return sum(sum_tensors(v) for v in o)
    return 0


def sync(device: str) -> None:
    if device.startswith("mps"):
        torch.mps.synchronize()
    elif device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n.yaml", help="模型结构 yaml（随机初始化，不下载权重）")
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()
    # Ultralytics 风格的 "0" 需要转成 PyTorch 的 "cuda:0"
    device = f"cuda:{args.device}" if args.device.isdigit() else args.device

    m = YOLO(args.model).model.to(device).train()
    n_params = sum(p.numel() for p in m.parameters()) / 1e6
    x = torch.randn(args.batch, 3, args.imgsz, args.imgsz, device=device)

    for _ in range(args.warmup):
        loss = sum_tensors(m(x))
        loss.backward()
        m.zero_grad(set_to_none=True)
    sync(device)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t0 = time.time()
    for _ in range(args.iters):
        loss = sum_tensors(m(x))
        loss.backward()
        m.zero_grad(set_to_none=True)
    sync(device)
    dt = time.time() - t0
    n_img = args.batch * args.iters
    print(f"model={args.model} params={n_params:.2f}M device={device} batch={args.batch} imgsz={args.imgsz}")
    print(f"fwd+bwd: {n_img} imgs / {dt:.2f}s = {n_img / dt:.1f} img/s (raw compute only)")
    if device.startswith("cuda"):
        print(f"peak VRAM: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")


if __name__ == "__main__":
    main()
