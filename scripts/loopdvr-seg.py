"""LoopSeg-X (LoopDVR) next to YOLO26x-seg on one video, side by side. Runs inside the recipe image.

  ./run-recipe.sh vision/loopdvr-seg                          # DeepStream's 1080p 30 FPS sample clip
  ./run-recipe.sh vision/loopdvr-seg -- --source out/my.mp4   # your video, put under ./out

Both models see every frame at 640x640 in FP16 with PyTorch eager, confidence 0.45 and up. The time per
model counts preprocessing, the forward pass and postprocessing (masks scaled to the frame), not the drawing.
The video (H.264, LoopSeg-X left, YOLO26x-seg right) and the result line go to ./out.
"""

import argparse
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

sys.path.insert(0, "/opt/loopdvr")
from loopdvr.build import build_model, load_config
from loopdvr.inference import predict_image
from loopdvr.visualization import draw_predictions

CLIP = "/opt/samples/sample_1080p_h264.mp4"
CONF = 0.45
WARMUP = 20  # frames before the clock starts: the first ones carry CUDA start-up


def timed(fn, *args, **kw):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn(*args, **kw)
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) * 1000


def label(img, text, sub):
    cv2.rectangle(img, (0, 0), (img.shape[1], 64), (20, 20, 20), -1)
    cv2.putText(img, text, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(img, sub, (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    return img


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)  # passed by run-recipe.sh: the YOLO26 repo
    p.add_argument("--rev", required=True)
    p.add_argument("--source", default=CLIP)
    p.add_argument("--frames", type=int, default=0, help="stop after this many frames (0 = all)")
    a = p.parse_args()

    cfg = load_config(Path("/opt/loopdvr/configs/loopseg/loopseg-x.yaml"))
    loop = build_model(cfg, Path("/opt/loopdvr/weights/loopseg-x.pth"), "cuda").eval()
    snap = Path("/hf/hub") / f"models--{a.model.replace('/', '--')}" / "snapshots" / a.rev
    yolo = YOLO(str(snap / "yolo26x-seg.pt"))

    cap = cv2.VideoCapture(a.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    raw, out = Path(f"/out/loopdvr-seg-{stamp}.raw.mp4"), Path(f"/out/loopdvr-seg-{stamp}.mp4")
    writer = None
    t_loop, t_yolo, n = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok or (a.frames and n >= a.frames):
            break
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        with torch.autocast("cuda", dtype=torch.float16):
            pred, ms_l = timed(predict_image, loop, cfg, pil, threshold=CONF)
        res, ms_y = timed(yolo.predict, frame, imgsz=640, conf=CONF, half=True, verbose=False)
        res = res[0]
        if n >= WARMUP:
            t_loop.append(ms_l)
            t_yolo.append(ms_y)
        left = cv2.cvtColor(np.asarray(draw_predictions(pil, pred, CONF).convert("RGB")), cv2.COLOR_RGB2BGR)
        right = res.plot()
        h, w = frame.shape[:2]
        half = (w // 2, h // 2)
        left = label(cv2.resize(left, half), "LoopSeg-X (LoopDVR)", f"{ms_l:.1f} ms per frame")
        right = label(cv2.resize(right, half), "YOLO26x-seg (Ultralytics)", f"{ms_y:.1f} ms per frame")
        both = np.hstack([left, right])
        if writer is None:
            writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, both.shape[1::-1])
        writer.write(both)
        n += 1
    cap.release()
    writer.release()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", str(out)], check=True)
    raw.unlink()

    ml, my = statistics.median(t_loop), statistics.median(t_yolo)
    line = (f"{stamp} frames {n} ({Path(a.source).name}, {frame_size(a.source)}): LoopSeg-X {ml:.1f} ms "
            f"({1000 / ml:.0f} FPS), YOLO26x-seg {my:.1f} ms ({1000 / my:.0f} FPS), median after {WARMUP} warm-up "
            f"frames; peak GPU memory {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB; torch {torch.__version__}")
    print(line)
    print(f"video: out/{out.name}")
    with open("/out/loopdvr-seg.txt", "a") as f:
        f.write(line + "\n")


def frame_size(src):
    cap = cv2.VideoCapture(src)
    size = f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
    cap.release()
    return size


if __name__ == "__main__":
    main()
