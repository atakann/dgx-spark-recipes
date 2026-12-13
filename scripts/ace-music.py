"""ACE Music V1 Flash, text to song, one DGX Spark. Runs inside the recipe image.

Loads the three models (about 100 s), writes the song (about 56 s for 60 s of audio) and saves out/<name>.wav.

  ./run-recipe.sh audio/ace-music-v1-flash -- --caption "Warm jazz piano trio, brushed drums, upright bass" --seconds 60
  ./run-recipe.sh audio/ace-music-v1-flash -- --caption "Acoustic folk, warm male vocals" --lyrics /out/lyrics.txt

Describe the style; do not name real singers or artists (the license forbids imitating them).
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rev", required=True, help="the snapshot sha in the HF cache")
    ap.add_argument("--caption", required=True, help="the style of the song, in words")
    ap.add_argument("--lyrics", help="a text file with lyrics ([verse], [chorus] ...); none for instrumental")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--name", default="song")
    a = ap.parse_args()
    models = Path("/hf/hub") / ("models--" + a.model.replace("/", "--")) / "snapshots" / a.rev
    if not (models / "config.json").exists():
        sys.exit(f"no snapshot at {models}: run the recipe with --setup first")
    runs = Path("/out/runs")
    cmd = [sys.executable, "-m", "acemusic.generate", "--models", str(models), "--out", str(runs),
           "--caption", a.caption, "--duration", str(a.seconds), "--seed", str(a.seed)]
    if a.lyrics:
        cmd += ["--lyrics", Path(a.lyrics).read_text()]
    t0 = time.time()
    before = set(runs.glob("*")) if runs.exists() else set()
    subprocess.run(cmd, check=True)
    new = [p for p in runs.glob("*") if p not in before and (p / "music.wav").exists()]
    if not new:
        sys.exit("no music.wav was written")
    out = Path("/out") / f"{a.name}.wav"
    shutil.copy(new[0] / "music.wav", out)
    print(f"saved {out} in {time.time() - t0:.0f} s (model loading included)")


if __name__ == "__main__":
    main()
