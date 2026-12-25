"""Stage 0 环境检查：一次性收集硬件、Python、依赖与磁盘信息，输出到 reports/。

运行：
    conda activate cv_det
    python scripts/00_env_check.py
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_JSON = PROJECT_ROOT / "reports" / "stage0_env_report.json"


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception as e:
        return f"<failed: {e!r}>"


def _pkg_version(name: str) -> str:
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception as e:
        return f"MISSING ({type(e).__name__})"


def main() -> None:
    report: dict = {"timestamp": datetime.now().isoformat(timespec="seconds")}

    # --- 硬件与系统 ---
    mem_gb = None
    try:
        import psutil

        mem_gb = round(psutil.virtual_memory().total / 1024**3, 1)
    except Exception:
        pass
    cpu = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    if not cpu or cpu.startswith("<failed"):
        cpu = platform.processor() or platform.machine()
    report["system"] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "cpu": cpu,
        "cpu_cores": os.cpu_count(),
        "mem_gb": mem_gb,
    }
    disk = shutil.disk_usage(str(PROJECT_ROOT))
    report["disk"] = {
        "total_gb": round(disk.total / 1024**3, 1),
        "free_gb": round(disk.free / 1024**3, 1),
    }

    # --- 深度学习框架 ---
    report["packages"] = {
        name: _pkg_version(name)
        for name in ["torch", "torchvision", "ultralytics", "cv2", "numpy", "yaml", "matplotlib", "pandas"]
    }
    try:
        import torch

        report["torch"] = {
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "mps_available": bool(torch.backends.mps.is_available()),
            "num_threads": torch.get_num_threads(),
        }
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            report["torch"].update({
                "cuda_device": props.name,
                "cuda_vram_gb": round(props.total_memory / 1024**3, 1),
            })
            x = torch.randn(1024, 1024, device="cuda")
            report["torch"]["cuda_matmul_ok"] = bool(torch.isfinite(x @ x).all().item())
        elif torch.backends.mps.is_available():
            x = torch.randn(1024, 1024, device="mps")
            report["torch"]["mps_matmul_ok"] = bool(torch.isfinite(x @ x).all().item())
    except Exception as e:
        report["torch"] = {"error": repr(e)}

    # --- 数据集是否已就绪 ---
    report["data"] = {
        "raw_dir_exists": (PROJECT_ROOT / "data" / "raw").exists(),
        "bdd_images_dir_exists": (PROJECT_ROOT / "data" / "raw" / "bdd100k" / "images").exists(),
        "annotation_files": sorted(
            p.name for p in (PROJECT_ROOT / "data" / "raw" / "annotations").glob("*.json")
        ),
    }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n报告已写入: {REPORT_JSON}")


if __name__ == "__main__":
    main()
