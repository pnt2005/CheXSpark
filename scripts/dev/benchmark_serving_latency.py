"""Đo hiệu năng phục vụ (serving) của pipeline 3 giai đoạn CheXSpark.

Hai phần:
  A. In-process: gọi thẳng `InferenceEngine.predict` trên N ảnh, lấy `timings_ms`
     từng giai đoạn (preprocess / segmentation / classification / gradcam / total),
     chạy 2 lượt: có Grad-CAM và không Grad-CAM. Ghi RAM (RSS) trước/sau nạp model.
  B. HTTP: khởi động uvicorn `serving.api:app`, gửi request POST /api/v1/predict
     với mức đồng thời 1/2/4/8 → latency end-to-end (p50/p95) và throughput.

Chạy trong đúng image serving (môi trường triển khai):

    docker run --rm -e SERVING_USE_REGISTRY=0 -e SERVING_DEVICE=cpu ^
        -v %cd%/src:/app/src:ro -v %cd%/notebooks:/app/notebooks:ro ^
        -v %cd%/scripts:/app/scripts:ro -v %cd%/data/bronze/images:/app/data/bronze/images:ro ^
        -v %cd%/data/outputs:/app/data/outputs ^
        chexspark-serving:1.0 python scripts/dev/benchmark_serving_latency.py

Kết quả: data/outputs/serving_latency_benchmark.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(os.getenv("CHEXSPARK_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src"))

STAGES = ("preprocess", "segmentation", "classification", "gradcam", "total")


def rss_mb(pid: int | str = "self") -> float:
    """RSS (MB) từ /proc — chỉ có trên Linux (container)."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return float("nan")


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(xs: list[float]) -> dict:
    return {
        "mean": round(statistics.fmean(xs), 1),
        "p50": round(pct(xs, 0.50), 1),
        "p95": round(pct(xs, 0.95), 1),
        "min": round(min(xs), 1),
        "max": round(max(xs), 1),
    }


def pick_images(img_dir: Path, n: int, seed: int) -> list[Path]:
    files = sorted(img_dir.glob("*.png"))
    random.Random(seed).shuffle(files)
    return files[:n]


# --------------------------------------------------------------------------- #
# A. In-process
# --------------------------------------------------------------------------- #
def bench_inprocess(images: list[Path], warmup: int) -> dict:
    import torch

    from serving.pipeline import InferenceEngine

    rss0 = rss_mb()
    t0 = time.perf_counter()
    engine = InferenceEngine(use_registry=False, device="cpu")
    load_s = time.perf_counter() - t0
    rss1 = rss_mb()

    for p in images[:warmup]:
        engine.predict(str(p), want_gradcam=True)

    out = {
        "model_load_s": round(load_s, 2),
        "rss_mb_before_load": rss0,
        "rss_mb_after_load": rss1,
        "torch_threads": torch.get_num_threads(),
        "mask_input": engine.mask_input,
        "heart_mode": engine.heart_mode,
    }
    for want in (True, False):
        rows = [engine.predict(str(p), want_gradcam=want)["timings_ms"] for p in images]
        key = "with_gradcam" if want else "without_gradcam"
        out[key] = {s: summarize([r[s] for r in rows]) for s in STAGES if not (s == "gradcam" and not want)}
        out[key]["throughput_img_s"] = round(1000 / statistics.fmean(r["total"] for r in rows), 2)
    out["rss_mb_peak_after_runs"] = rss_mb()
    return out


# --------------------------------------------------------------------------- #
# B. HTTP end-to-end
# --------------------------------------------------------------------------- #
def _post(url: str, data: bytes, name: str) -> float:
    boundary = "----chexsparkbench"
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\n"
        "Content-Type: image/png\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        r.read()
        assert r.status == 200, r.status
    return (time.perf_counter() - t) * 1e3


def bench_http(images: list[Path], levels: list[int], per_level: int, port: int) -> dict:
    env = dict(os.environ, SERVING_USE_REGISTRY="0", SERVING_DEVICE="cpu")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "serving.api:app", "--host", "127.0.0.1",
         "--port", str(port), "--log-level", "warning"],
        cwd=ROOT, env=env,
    )
    base = f"http://127.0.0.1:{port}/api/v1"
    payloads = [(p.name, p.read_bytes()) for p in images]
    url = f"{base}/predict?gradcam=true"
    try:
        # Sẵn sàng = /predict trả 200 (trả 503 tới khi model nạp xong). Không dùng
        # /health vì nó gọi gold_status() → treo khi MinIO không chạy.
        t0 = time.perf_counter()
        while True:
            try:
                _post(url, payloads[0][1], payloads[0][0])
                break
            except Exception:
                pass
            if proc.poll() is not None or time.perf_counter() - t0 > 300:
                raise RuntimeError("uvicorn không khởi động được")
            time.sleep(1)
        startup_s = time.perf_counter() - t0

        for name, data in payloads[:3]:  # warm-up
            _post(url, data, name)

        out = {"startup_s": round(startup_s, 1), "levels": {}}
        for c in levels:
            jobs = [payloads[i % len(payloads)] for i in range(per_level)]
            t = time.perf_counter()
            with ThreadPoolExecutor(max_workers=c) as ex:
                lat = list(ex.map(lambda j: _post(url, j[1], j[0]), jobs))
            wall = time.perf_counter() - t
            out["levels"][str(c)] = {
                "requests": per_level,
                "latency_ms": summarize(lat),
                "throughput_req_s": round(per_level / wall, 2),
            }
            print(f"[http] c={c}: p50={pct(lat, .5):.0f}ms p95={pct(lat, .95):.0f}ms "
                  f"thr={per_level / wall:.2f} req/s", flush=True)
        out["server_rss_mb"] = rss_mb(proc.pid)
        return out
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(ROOT / "data/bronze/images"))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--levels", default="1,2,4,8")
    ap.add_argument("--per-level", type=int, default=32)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(ROOT / "data/outputs/serving_latency_benchmark.json"))
    args = ap.parse_args()

    images = pick_images(Path(args.images), args.n, args.seed)
    import torch

    result = {
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cpu_count": os.cpu_count(),
            "device": "cpu",
            "n_images": len(images),
            "image_source": "NIH ChestX-ray14 PNG 1024×1024 (data/bronze/images), seed=%d" % args.seed,
        }
    }
    print("[A] in-process…", flush=True)
    result["inprocess"] = bench_inprocess(images, args.warmup)
    print(json.dumps(result["inprocess"], indent=1), flush=True)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[B] HTTP…", flush=True)
    result["http"] = bench_http(images, [int(x) for x in args.levels.split(",")],
                                args.per_level, args.port)
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", args.out)


if __name__ == "__main__":
    main()
