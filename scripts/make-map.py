#!/usr/bin/env python3
"""Draw assets/recipes-map-{dark,light}.png: every committed recipe by task and model, with its engines and how many
Sparks it needs. Run after adding a recipe: python3 scripts/make-map.py (needs macOS with Google Chrome for the PNG)."""

import html
import os
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
TASKS = [("llm", "LLM servers"), ("decision", "Decision models"), ("image", "Image"), ("video", "Video"), ("speech", "Speech"), ("audio", "Audio"), ("vision", "Vision")]
ENGINES = {"vllm": "vLLM", "sglang": "SGLang", "llamacpp": "llama.cpp", "tensorfold": "TensorFold", "flare": "Flare",
           "strata": "Edge0", "tabbyapi": "ExLlamaV3"}
# display names for the model part of a recipe file name (the rest of the name is quant, draft, engine, tp2)
NAMES = {
    "arete-27b": "Arete 27B", "diffusiongemma-26b-a4b": "DiffusionGemma 26B", "edge0-145b": "Edge0 145B",
    "ernie-5.5-flash-preview": "ERNIE 5.5 Flash", "flint-1.1": "Flint 1.1", "glm-5.3-flash": "GLM-5.3-Flash",
    "hy4-flash": "Hy4-flash", "hy4.1-flash": "Hy4.1-flash", "inkling-2-mini": "Inkling 2 Mini", "kolibri-1.1": "Kolibri 1.1",
    "ling-3.0-flash": "Ling-3.0-flash", "ling-3.2-air": "Ling-3.2-air", "mimo-v2.6-flash": "MiMo-V2.6-Flash",
    "minicpm-v-4.7-35b-a3b": "MiniCPM-V 4.7", "minicpm5-15b-a2.5b": "MiniCPM5 15B-A2.5B", "qwen4-35b-a3b": "Qwen4 35B-A3B", "minimax-h3-image-pe": "MiniMax-H3 prompt model",
    "mistral-5-nano": "Mistral 5 Nano", "muse-glimmer-1.5-30b": "Muse Glimmer 1.5 30B", "nanbeige4.3-33b": "Nanbeige4.3 33B", "nemotron-3.5-bolt": "Nemotron 3.5 Bolt", "nemotron-3.5-decision-8b": "Nemotron 3.5 Decision 8B",
    "nemotron-3.5-lightning": "Nemotron 3.5 Lightning", "nemotron-3.5-super-vl": "Nemotron 3.5 Super VL",
    "ornith-1.5-122b": "Ornith 1.5 122B", "qwen3.8-27b": "Qwen3.8-27B", "qwen3.8-flash-next": "Qwen3.8-Flash-Next",
    "ripple-65b-preview": "Ripple 65B", "flux-3-klein": "FLUX 3 Klein", "ming-image-0.2-design": "Ming-Image 0.2",
    "minimax-h3-image": "MiniMax-H3-Image", "qwen-image-2.1": "Qwen-Image 2.1", "fasth3-qad": "FastH3",
    "ltx-2.5-distilled": "LTX 2.5", "drama-3": "Drama 3", "nemotron-3.5-transcribe": "Nemotron 3.5 Transcribe", "cohere-transcribe-2": "Cohere Transcribe 2", "haru-122b": "Haru 122B", "ace-music-v1-flash": "ACE Music V1 Flash",
    "loopdvr-seg": "LoopSeg-X", "yolo26-deepstream": "YOLO26 DeepStream", "yolo26-tensorrt": "YOLO26 TensorRT",
}
FONT = os.environ.get("FONT", "Inter")
THEMES = {
    # the banner's colors (assets/banner.png)
    "dark": dict(bg="#0e0f12", card="#15171c", line="#25282f", text="#ecebe8", dim="#8a909a", green="#76b900",
                 blue="#5aa9e6"),
    "light": dict(bg="#ffffff", card="#f6f8fa", line="#d0d7de", text="#1f2328", dim="#59636e", green="#4e7a00",
                  blue="#1f6fb2"),
}


def spark(dy=0.0):
    """One DGX Spark as the isometric gold box of atakans.com's inference simulator, shifted down by dy."""
    pts = [("-12.99,7.50 0.00,15.00 0.00,10.00 -12.99,2.50", "#d8ae4e"),
           ("12.99,7.50 0.00,15.00 0.00,10.00 12.99,2.50", "#c0933a"),
           ("0.00,-5.00 12.99,2.50 0.00,10.00 -12.99,2.50", "#eccb72")]
    move = lambda q: " ".join(f"{float(x):.2f},{float(y) + dy:.2f}" for x, y in (c.split(",") for c in q.split()))
    out = "".join(f'<polygon points="{move(q)}" fill="{c}"/>' for q, c in pts)
    out += f'<polygon points="{move("0.00,-2.80 9.18,2.50 0.00,7.80 -9.18,2.50")}" fill="none" stroke-opacity="0.45"/>'
    return out


def icon(n, color):
    """n stacked Sparks; two get a QSFP cable on the right."""
    boxes = "".join(spark(-8.0 * i) for i in reversed(range(n)))
    cable = f'<path d="M13.5,{4.5 - 8 * (n - 1)} q5,4 0,8" fill="none" stroke="#5aa9e6" stroke-width="2"/>' if n == 2 else ""
    top = -6.0 - 8.0 * (n - 1)
    return (f'<svg viewBox="-14 {top:.1f} 34 {22.0 + 8.0 * (n - 1):.1f}" width="{64}" height="{42 + 15 * (n - 1)}">'
            f'<g stroke="{color}" stroke-width="1" stroke-linejoin="round" vector-effect="non-scaling-stroke">'
            f"{boxes}</g>{cable}</svg>")


def recipes():
    files = subprocess.run(["git", "ls-files", "recipes/*.yaml"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    for f in files:
        task, stem = pathlib.Path(f).parent.name, pathlib.Path(f).stem
        text = (ROOT / f).read_text()
        sparks = int(m.group(1)) if (m := re.search(r"^sparks:\s*(\d)", text, re.M)) else 1
        key = max((k for k in NAMES if stem.startswith(k)), key=len, default=stem)
        engine = next((v for k, v in ENGINES.items() if re.search(rf"(^|-){k}(-|$)", stem)), "")
        yield task, NAMES.get(key, stem), engine, sparks


def page(theme):
    t = THEMES[theme]
    groups = {task: {} for task, _ in TASKS}
    for task, name, engine, sparks in recipes():
        g = groups.setdefault(task, {}).setdefault(name, [set(), set()])
        if engine:
            g[0].add(engine)
        g[1].add(sparks)
    total = sum(len(list(recipes())) for _ in [0])
    cols = []
    for task, title in TASKS:
        rows = []
        for name in sorted(groups[task], key=str.lower):
            engines, sparks = groups[task][name]
            badge = "".join(f'<span class="b{s}">{s}</span>' for s in sorted(sparks))
            eng = f'<span class="e">{html.escape(" · ".join(sorted(engines)))}</span>' if engines else ""
            rows.append(f'<div class="r"><span class="n">{html.escape(name)}</span>{badge}{eng}</div>')
        n = sum(1 for r in recipes() if r[0] == task)
        cols.append(f'<div class="c {task}"><div class="h">{title} <span>{n}</span></div><div class="rr" style="grid-template-rows:repeat({-(-len(rows) // (3 if task == 'llm' else 1))},auto)">{"".join(rows)}</div></div>')
    return f"""<!doctype html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family={FONT.replace(' ', '+')}:wght@400;600;800&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
<style>
body{{margin:0;background:{t['bg']};font-family:'{FONT}',sans-serif;color:{t['text']};width:1500px}}
.w{{padding:40px 40px 36px}} .top{{display:flex;align-items:baseline;gap:18px;margin-bottom:26px}}
.top b{{font-size:40px;font-weight:800;letter-spacing:-0.02em}} .top em{{font-style:normal;color:{t['green']}}} .top i{{font-style:normal;color:{t['dim']};font-size:24px}}
.g{{display:grid;gap:16px}} .side{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}}
.c{{background:{t['card']};border:1px solid {t['line']};border-radius:14px;padding:18px 20px}}
.llm .rows{{columns:2}} .h{{font-weight:800;font-size:24px;margin-bottom:12px;color:{t['green']}}}
.h span{{color:{t['dim']};font-weight:600;font-size:20px;margin-left:6px}}
.r{{display:flex;align-items:center;gap:8px;padding:6px 0;border-top:1px solid {t['line']};font-size:21px;break-inside:avoid}}
.n{{font-weight:600;white-space:nowrap}} .e{{margin-left:auto;color:{t['dim']};font-family:'JetBrains Mono';font-size:14px;white-space:nowrap}}
.b1,.b2{{font-family:'JetBrains Mono';font-weight:700;font-size:13px;border-radius:6px;padding:1px 6px}}
.b1{{color:{t['green']};border:1.5px solid {t['green']}}} .b2{{color:{t['blue']};border:1.5px solid {t['blue']}}}
.k{{margin-top:18px;color:{t['dim']};font-size:18px;display:flex;align-items:center;gap:8px}} .kk{{display:inline-flex;align-items:center;gap:8px;margin-left:22px}} .kk svg{{display:block}}
.llm .rr{{display:grid;grid-template-columns:repeat(3,1fr);grid-auto-flow:column;column-gap:28px}}
</style></head><body><div class="w">
<div class="top"><b>dgx-spark-<em>recipes</em></b><i>{total} measured recipes · one or two DGX Sparks</i></div>
<div class="g">{cols[0]}<div class="side">{''.join(cols[1:])}</div></div>
<div class="k">Sparks needed: <span class="kk">{icon(1, t['text'])}<span class="b1">1</span>one Spark</span><span class="kk">{icon(2, t['text'])}<span class="b2">2</span>two Sparks over QSFP</span></div>
</div><script>document.fonts.ready.then(() => document.body.dataset.h = Math.ceil(document.querySelector('.w').getBoundingClientRect().height))</script></body></html>"""


def main():
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    for theme in THEMES:
        src = ROOT / "assets" / f".map-{theme}.html"
        src.write_text(page(theme))
        out = pathlib.Path(os.environ.get("OUT", ROOT / "assets")) / f"recipes-map-{theme}.png"
        flags = [chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=6000"]
        # the page tells its own height, so a longer list is never cut; headless Chrome needs a taller window than that
        dom = subprocess.run([*flags, "--window-size=1500,2000", "--dump-dom", src.as_uri()], capture_output=True, text=True).stdout
        h = int(re.search(r'data-h="(\d+)"', dom).group(1))
        subprocess.run([*flags, "--force-device-scale-factor=2", f"--window-size=1500,{h + 200}", f"--screenshot={out}", src.as_uri()],
                       capture_output=True)
        subprocess.run(["sips", "-c", str(2 * h), "2998", "--cropOffset", "1", "1", str(out)], capture_output=True, check=True)
        src.unlink()
        print(out)


if __name__ == "__main__":
    main()
