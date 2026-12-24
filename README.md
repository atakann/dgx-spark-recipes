![dgx-spark-recipes: tested recipes for NVIDIA DGX Spark, one Spark or two](assets/banner.png)

# DGX Spark recipes

Recipes for the NVIDIA DGX Spark (GB10, 128 GB unified memory), on one Spark or two: LLM serving, image,
video and speech, and vision (detection and tracking on video). Each one was run and measured on Sparks.

Every recipe:
- pins the container image, the engine version and the model revision
- ships with the numbers it was measured at
- runs without host changes: read-only model cache, no added privileges, output in `./out`

Not affiliated with NVIDIA or any model maker. Each model keeps its own license.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/recipes-map-dark.png">
  <img alt="Every recipe by task and model, with its engines and whether it needs one or two Sparks" src="assets/recipes-map-light.png">
</picture>

## Quick start

```bash
git clone https://github.com/atakann/dgx-spark-recipes
cd dgx-spark-recipes
./run-recipe.sh image/qwen-image-2.1-turbo --setup
```

`--setup` builds the image and downloads the model at the pinned revision. Leave it out
on later runs. Script arguments go after `--`:

```bash
./run-recipe.sh image/qwen-image-2.1-turbo -- --prompt "a red fox in fresh snow" --seed 7
```

Needs Docker with the NVIDIA runtime (DGX OS has both) and the `hf` CLI for `--setup`.

## Recipes

A recipe is `recipes/<task>/<name>.yaml` and runs as `./run-recipe.sh <task>/<name>`.
LLM recipe names end in the engine. Server recipes start in the background and serve on port 8000
(`HOST`, `PORT` to change).

Two-Spark recipes (`Sparks` 2) run from the first Spark and start the second one over ssh. Set `WORKER` to the
second Spark's ssh host (key login, same user); the QSFP link, its RoCE devices and the head's address are found
on each Spark. `--setup` copies the image to the worker and downloads the model there too; `--stop` stops both.

```bash
WORKER=spark2 ./run-recipe.sh llm/qwen3.8-flash-next-fp4-vllm-tp2 --setup
WORKER=spark2 ./run-recipe.sh llm/qwen3.8-flash-next-fp4-vllm-tp2 --stop
```

### LLM servers (`llm/`)

| recipe | model | engine | Sparks | one user |
|---|---|---|---|---|
| `ornith-1.5-122b-q4km-llamacpp` | Ornith-1.5-122B, Q4_K_M GGUF | llama.cpp v0.7.0, built for sm_121 | 1 | 28.2 tok/s |
| `ornith-1.5-122b-nvfp4-vllm` | Ornith-1.5-122B, NVFP4 | vLLM nightly 77154ca | 1 | 26.5 tok/s, prefill 2,447 tok/s |
| `kolibri-1.1-q8-llamacpp` | Kolibri 1.1 (Aleph Alpha), Q8_0 GGUF | llama.cpp PR #32891, built for sm_121 | 1 | 50 tok/s, 36 tok/s at 120K |
| `diffusiongemma-26b-a4b-nvfp4-vllm` | DiffusionGemma 26B-A4B (block diffusion), NVFP4 | vLLM 0.30.0 | 1 | 112-139 tok/s end to end |
| `minicpm-v-4.7-35b-a3b-fp8-dspark-vllm` | MiniCPM-V 4.7 35B-A3B, FP8 + DSpark | vLLM nightly f2f9edcac | 1 | 87-92 tok/s on code and JSON |
| `minicpm-v-4.7-35b-a3b-awq-dspark-vllm` | same, OpenBMB's 4-bit AWQ + DSpark | vLLM nightly f2f9edcac | 1 | 111-120 tok/s on code, JSON, rewrites |
| `nemotron-3.5-lightning-nvfp4-dspark-vllm` | Nemotron 3.5 Lightning 30B-A3B, NVFP4 + DSpark | vLLM 0.30.0 | 1 | 102-152 tok/s on code, JSON, rewrites, explanations |
| `nemotron-3.5-bolt-vllm` | Nemotron 3.5 Bolt 74B, 2-bit QAD | vLLM nightly 77154ca + b12x | 1 | 29 tok/s |
| `nemotron-3.5-bolt-lilicorr-vllm` | same, with NVIDIA's LiLiCorr draft | vLLM nightly 77154ca + b12x | 1 | 93-104 tok/s on code, JSON, rewrites |
| `qwen3.8-flash-next-fp4-vllm` | Qwen3.8-Flash-Next FP4-Local (NVIDIA's QAD NVFP4), MTP 4 | vLLM 8244d1c (eugr/spark-vllm-b12x) | 1 | 49-64 tok/s on JSON, code, rewrites, explanations |
| `qwen3.8-flash-next-fp4-flare` | same model, MTP 5 | NVIDIA Flare 5f37bd1 (research prototype) | 1 | 42-66 tok/s on JSON, rewrites, code, explanations |
| `qwen3.8-flash-next-fp4-vllm-tp2` | same model, MTP 4, TP=2 (NVIDIA's cluster command) | vLLM 8244d1c (eugr/spark-vllm-b12x) | 2 | 74-98 tok/s on JSON, code, rewrites, explanations |
| `glm-5.3-flash-fp4-vllm-tp2` | GLM-5.3-Flash FP4-Local (NVIDIA's QAD NVFP4), MTP 5, TP=2 (the card's command) | vLLM 8244d1c (eugr/spark-vllm-b12x) | 2 | 31 tok/s, 55 for four users |
| `glm-5.3-flash-fp4-tensorfold-tp2` | same weights, TP=2 (TensorFold's GLM recipe) | TensorFold 1.1.9 release | 2 | 44-48 tok/s on JSON, code, rewrites |
| `qwen3.8-27b-nvfp4-bf16head-vllm` | Qwen3.8-27B, NVFP4 with a BF16 lm_head ([atakans](https://huggingface.co/atakans/Qwen3.8-27B-NVFP4-BF16head)) | vLLM 0.30.0 | 1 | 11.1 tok/s |
| `nanbeige4.3-33b-nvfp4-dflash2-vllm` | Nanbeige4.3-33B, NVFP4 (primitive-ai), with ProCreations' DFlash2 draft | vLLM nightly 77154ca + b12x | 1 | 22-24 tok/s on JSON and code, 11.3 without the draft |
| `ling-3.0-flash-mxfp4-sglang` | Ling-3.0-flash 124B-A5B, MXFP4 (inclusionAI), MTP 3, FP8 lm_head, FlashInfer MoE | SGLang 20621aa + inclusionAI 079d404 | 1 | 51-57 tok/s on JSON, code, rewrites |
| `inkling-2-mini-nvfp4-sglang` | Inkling 2 Mini 26B-A3.4B (looped), official NVFP4/MXFP8, DSpark | SGLang inkling-2-mini image (efac853) | 1 | 43-67 tok/s on JSON, code, rewrites, explanations |
| `inkling-2-mini-nvfp4-vllm` | same model and weights, DSpark (7 draft tokens) | vLLM inkling-2-mini image (c2dc759, PR #69028) | 1 | 40-66 tok/s on JSON, code, rewrites, explanations |
| `ling-3.0-flash-fp8-sglang-tp2` | Ling-3.0-flash, FP8 (inclusionAI), MTP 3, FP8 lm_head, TP=2 | SGLang 20621aa + inclusionAI 079d404 | 2 | 72-80 tok/s on JSON, code, rewrites, explanations |
| `nemotron-3.5-super-vl-nvfp4-lilicorr-vllm` | Nemotron 3.5 Super VL 120B-A12B, NVFP4 (NVIDIA), vision-language, with NVIDIA's LiLiCorr draft | vLLM 0.32.0 | 1 | 62-71 tok/s on JSON, code, rewrites |
| `ripple-65b-preview-nvfp4-dflash2-vllm` | Ripple-65B Preview, dense, NVFP4 (Ricursive), with Ricursive's DFlash2 draft | vLLM nightly 4fab5a07 | 1 | 18-29 tok/s on JSON, code, rewrites; 7.7 on stories |
| `qwen3.8-27b-bf16-dspine-sglang` | Qwen3.8-27B, BF16, with Tencent's DSpine draft (16 tokens), patched for GPUs without FA3 | SGLang 0.5.22 + DSpine 0cc92d8 | 1 | 29-31 tok/s on JSON, code, rewrites; 8 on stories |
| `qwen3.8-27b-pi-adapted-vllm` | Qwen3.8-27B, BF16, with harness-hub's pi adapter as a LoRA module (the adapter card's command); one server gives the base model and the adapted one | vLLM 0.30.0 | 1 | 4.2-4.5 tok/s for one user, about 30 in total for 8 requests |
| `arete-27b-nvfp4-vllm` | Arete-27B (Nous Research's Qwen3.8-27B fine-tune), NVFP4 ([atakans](https://huggingface.co/atakans/Arete-27B-NVFP4)) | vLLM nightly 4fab5a07 | 1 | 13.2 tok/s, 9.1 at 128K |
| `minimax-h3-image-pe-sglang` | MiniMax-H3-Image-PE (prompt expansion for MiniMax-H3-Image, a Qwen3.8-27B fine-tune), MiniMax's FP4 | SGLang nightly 7e31007a | 1 | a 200-300 word prompt in 44-47 s |
| `edge0-145b-nvfp4-strata` | Edge0-145B, NVFP4 (Edge0), a latent sparse MoE rebuilt from Qwen3.8-Flash-Next, MTP 4 | Edge0 257ff84 (edge0-strata), built for sm_121 | 1 | 36-39 tok/s on JSON, code, rewrites; 24 on stories |
| `hy4-flash-nvfp4-vllm-tp2` | Hy4-flash 220B-A12B (Tencent), NVFP4 experts and FP8 Engram tables ([atakans](https://huggingface.co/atakans/Hy4-flash-NVFP4)), DFly 5, TP=2 with expert parallel | vLLM 77766db (hy4-flash image) + six files | 2 | 36-38 tok/s on JSON, code, rewrites; 17 on stories |
| `hy4.1-flash-nvfp4-vllm-tp2` | Hy4.1-flash 220B-A11.3B (Tencent), RadixArk's NVFP4 experts with the Engram tables as FP8 rows ([atakans](https://huggingface.co/atakans/Hy4.1-flash-NVFP4-Engram-FP8)), DFly 7, TP=2 with expert parallel | vLLM hy41-flash image (official, by digest) | 2 | 48-56 tok/s on JSON, code, rewrites; 24.5 at 128K |
| `mimo-v2.6-flash-nvfp4-vllm-tp2` | MiMo-V2.6-Flash-RL 309B-A15B (Xiaomi), NVIDIA's NVFP4 build, MTP 3, TP=2 | vLLM nightly f2f9edcac + two files (vllm#70196) | 2 | 38-44 tok/s on JSON, code, rewrites; 28 at 128K |
| `ling-3.2-air-nvfp4-vllm` | Ling-3.2-air 124B-A5.5B (inclusionAI), primitive-ai's NVFP4 build, MTP 3, KDA linear attention | vLLM nightly f2f9edcac (the MiMo image) | 1 | 44-50 tok/s on JSON, code, rewrites; 26 at 128K |
| `ernie-5.5-flash-preview-vllm-tp2` | ERNIE-5.5-Flash-Preview 280B-A14B (Baidu), Baidu's FP8 build with MXFP4 experts, DSpark 7, TP=2 with expert parallel. **Patched:** one attention file of Baidu's plugin is changed so it runs on GB10 (see the changelog) | vLLM 5df63a7 + vLLM-ERNIE ba322a5 + one patched file | 2 | 30-45 tok/s on JSON, code, rewrites; 18 without the draft |
| `qwen4-35b-a3b-nvfp4-vllm` | Qwen4-35B-A3B (Qwen, MoE, 3B active), our NVFP4 build (atakans/Qwen4-35B-A3B-NVFP4, 36 GB) | vLLM qwen4 image | 1 | 54.2 tok/s on code, 48 tok/s after a 128K prompt |
| `qwen4-35b-a3b-fp8-vllm` | Qwen4-35B-A3B (Qwen, MoE, 3B active), official FP8, 12-07 MTP | vLLM qwen4 image | 1 | 58.3 tok/s on code, 44 tok/s after a 128K prompt |
| `qwen4-35b-a3b-q8-llamacpp` | same model, unsloth's Q8_0 GGUF (60 GB) with the 12-07 MTP head, 256K window | llama.cpp b13043, built for sm_121 | 1 | 80 tok/s on code with 3 MTP drafts, 52 tok/s after a 128K prompt |
| `qwen4-35b-a3b-exl3-8bpw-tabbyapi` | same model, our 8.0 bpw EXL3 ([atakans](https://huggingface.co/atakans/Qwen4-35B-A3B-EXL3-8.0bpw), 55 GB): 94.5% same next token as BF16, Q8_0 GGUF 93.1% | ExLlamaV3 1.7.3 + TabbyAPI 9c60108, built for sm_121 | 1 | 87-89 tok/s on code with MTP, about 50 without |
| `muse-glimmer-1.5-30b-int4-llamacpp` | Muse Glimmer 1.5 30B (Meta, dense), Meta's 4-bit GGUF with Meta's DFlash2 draft, 256K window | llama.cpp b13043, built for sm_121 | 1 | 68-87 tok/s on JSON, code, rewrites; 24 on stories; 14 without the draft |
| `mistral-5-nano-mxfp4-vllm` | Mistral 5 Nano Preview (NemoChonk 95B-A7B), Mistral's MXFP4 weights, text and images, MTP 3, 256K window | vLLM nightly 9192bb29 | 1 | 21-28 tok/s on JSON, code, rewrites; 19 after a 128K prompt |
| `minicpm5-15b-a2.5b-dspark-vllm` | MiniCPM5-15B-A2.5B (OpenBMB, MoE, 2.5B active), official BF16 with OpenBMB's DSpark draft (7 tokens) | vLLM nightly 3d7020d | 1 | 87-94 tok/s on code, JSON, rewrites; 43 on stories |
| `flint-1.1-nvfp4-llamacpp` | Flint 1.1 39.8B-A2.5B (Recursive, coding), ggml-org's NVFP4 GGUF (22.6 GB), always reasons | llama.cpp b12930, built for sm_121 | 1 | 95-96 tok/s on every prompt, no draft |
| `flint-1.1-q8-llamacpp` | same model, Q8_0 GGUF (42.4 GB) | llama.cpp b12930, built for sm_121 | 1 | 67-69 tok/s |

### Decision models (`decision/`)

A decision model writes no text. It reads a state and a set of typed questions in one forward pass and returns the
probability of each option, for routing, triage, tool choice or a yes/no gate in an agent. Serve it, then
`POST /v1/systemone` (example in the CHANGELOG entry).

| recipe | model | engine | Sparks | measured |
|---|---|---|---|---|
| `nemotron-3.5-decision-8b-nvfp4-vllm` | Nemotron 3.5 Decision 8B, NVFP4 (NVIDIA, 7 GB) | vLLM nemotron-3.5-decision-8b image (0.35 rc) | 1 | 90.7% on BANKING77, 223 ms a decision |

### Image (`image/`)

| recipe | model | engine | Sparks | time |
|---|---|---|---|---|
| `qwen-image-2.1-turbo` | Qwen-Image 2.1 Turbo, BF16, 8 steps | diffusers 0.41.0 | 1 | 55.5 s per 2048² image |
| `image/ming-image-0.2-design` | Ming-Image-0.2-Design (inclusionAI), design images with exact text, BF16, 12 steps | Ming-Image d561511 on vLLM 0.32.0's torch | 1 | 101-128 s per 3-4 MP image, load 360 s once |
| `qwen-image-2.1-base` | Qwen-Image 2.1, BF16, 40 steps | diffusers 0.41.0 | 1 | 257 s per 2048² image |
| `flux-3-klein` | FLUX 3 Klein, BF16 and NVFP4 | ComfyUI v0.41.0 | 1 | 7.2 s per 1 MP image (NVFP4) |
| `minimax-h3-image-sglang` | MiniMax-H3-Image, BF16, 6 steps (server) | SGLang nightly 7e31007a | 1 | 81 s per 4096² image, 16 s per 2048² |
| `minimax-h3-image-mxfp8-sglang` | MiniMax-H3-Image, online MXFP8, 6 steps (server) | SGLang nightly 7e31007a | 1 | 66 s per 16 MP image; 34 GiB free with the prompt model loaded |

### Video (`video/`)

| recipe | model | engine | Sparks | time |
|---|---|---|---|---|
| `fasth3-qad` | FastH3-QAD-v2, NVFP4, video with sound | FastVideo d4f1445 | 1 | 8.1 min for 10 s of 1344×768 |
| `ltx-2.5-distilled` | LTX-2.5 22B distilled, BF16, video with sound (Lightricks, gated) | LTX-2 4f52161 | 1 | 5.3 min for 10 s of 1344×768 |

### Speech (`speech/`)

| recipe | model | engine | Sparks | speed |
|---|---|---|---|---|
| `drama-3` | Fish Audio Drama 3, text to speech | SGLang-Omni 22d4ace | 1 | 1.1× real time, one request |
| `nemotron-3.5-transcribe-fp8` | NVIDIA Nemotron 3.5 Transcribe 30B-A4B, FP8, speech to text with word timestamps and speakers | vLLM 0.32.0 + NeMo Speech 2ed70ab | 1 | 29× real time, WER 11.19 on Earnings-22 |
| `nemotron-3.5-transcribe-nvfp4` | same model, NVFP4 | vLLM 0.32.0 + NeMo Speech 2ed70ab | 1 | 33× real time, WER 11.85 on Earnings-22 |
| `cohere-transcribe-2` | Cohere Transcribe 2, speech to text | vLLM cohere-asr-v2 image (5d531f7) | 1 | 533× real time, WER 10.37 on Earnings-22 |
| `cohere-transcribe-2-nano` | Cohere Transcribe 2 Nano (450M) | vLLM cohere-asr-v2 image (5d531f7) | 1 | 1,229× real time, WER 10.66 on Earnings-22 |
| `haru-122b-a10b-nvfp4` | Haru-122B-A10B-Preview, NVFP4, full-duplex speech (listens and speaks at once) | vLLM 0.32.0 + vLLM-Omni 0.32.0 + haru_vllm 91b2450 | 1 | 95 ms per 133 ms frame, one conversation in real time |

### Audio (`audio/`)

| recipe | model | engine | Sparks | speed |
|---|---|---|---|---|
| `ace-music-v1-flash` | ACE Music V1 Flash, songs with vocals or instrumental from a description and lyrics, 48 kHz stereo | vLLM nightly a7969e71 + ACE Music d51f48d9 | 1 | 60 s of song written in 56 s (26.7 music tokens/s) |

### Vision (`vision/`)

| recipe | model | engine | Sparks | speed |
|---|---|---|---|---|
| `yolo26-tensorrt` | YOLO26s, TensorRT FP16, ByteTrack, one video | Ultralytics 8.4.192, TensorRT 11.2.1.2 | 1 | 164 FPS on a 1080p 30 FPS clip |
| `yolo26-deepstream` | YOLO26s, TensorRT FP16, NvSORT, N videos in one pipeline | DeepStream 9.2, TensorRT 10.16.1 | 1 | 16 videos at 33.4 FPS each |
| `loopdvr-seg` | LoopSeg-X (LoopDVR) next to YOLO26x-seg, side by side, one video | NGC PyTorch 26.08, FP16 eager | 1 | 28.8 and 10.5 ms per 1080p frame |

## CHANGELOG

### 2026-12-24

#### Hy4.1-flash NVFP4 on two Sparks

`llm/hy4.1-flash-nvfp4-vllm-tp2` runs Tencent's Hy4.1-flash (220B total with 64B of Engram tables, 11.3B active) from
[atakans/Hy4.1-flash-NVFP4-Engram-FP8](https://huggingface.co/atakans/Hy4.1-flash-NVFP4-Engram-FP8):
[RadixArk's NVFP4 build](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4) (NVIDIA ModelOpt 0.49) with two changes.
The four Engram tables are FP8 rows with one BF16 scale per row, so the checkpoint is 164.9 GB instead of 227 GB and
fits two Sparks; and the ModelOpt settings are in `hf_quant_config.json`, since with them in `config.json` vLLM's DFly
check sees the BF16 drafter as quantized and stops ("DFly does not support quantized draft weights"). The image is
vLLM's official `hy41-flash` image by digest with no files added: it already has the SM120 attention and ModelOpt
NVFP4 expert loading (vllm-project/vllm#68387). `--enable-expert-parallel` is needed: without it each Spark holds all
experts.

Measured on two Sparks, one user, thinking off (`chat_template_kwargs {"reasoning_effort":"no_think"}`), DFly 7, 700
tokens at temperature 1.0, median of 3: code 55.6, JSON 48.6, rewrite 47.7, explain 34.9, translate 23.9, story 21.5
tok/s. Prefill 2,203 tok/s at 32K, 2,788 at 64K, 2,115 at 128K, where decode is 24.5 tok/s. GPQA Diamond 85.4% and
IFEval 83.2% with thinking off at temperature 0 and a 16K cap; on GPQA the model still reasons in its answer, 2.8K
tokens a question. From a clean clone with the model in the cache, `--setup` and the start took 8.5 minutes; the
lowest free memory was 13 GiB on the first Spark and 14 GiB on the second with a 33K-token prompt.

### 2026-12-20

#### Mistral 5 Nano Preview on one Spark

`llm/mistral-5-nano-mxfp4-vllm` serves Mistral's own MXFP4 weights of Mistral 5 Nano Preview
([mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), 95B with 6.7B
active, 59 GB, Mistral 5 Ecosystem license) on a stock vLLM nightly, pinned by digest, with no patches. The flags are the
DGX Spark settings of vLLM's own recipe, with the model's MTP head drafting 3 tokens.

```bash
./run-recipe.sh llm/mistral-5-nano-mxfp4-vllm --setup
curl -s 127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "mistral-5-nano", "reasoning_effort": "low",
  "messages": [{"role": "user", "content": "Write a binary search in Python."}]}'
```

One user, reasoning effort low, temperature 1.0, up to 700 tokens, decode tok/s:

| rewrite | code | translate | explain | JSON | story |
|---|---|---|---|---|---|
| 27.6 | 23.6 | 23.0 | 21.9 | 20.8 | 17.2 |

| prompt | first token | decode | first token of the next turn |
|---|---|---|---|
| 64K | 39.5 s | 21.7 tok/s | 0.8 s |
| 128K | 83.0 s | 19.1 tok/s | 1.3 s |

- vLLM's notes ask for NVIDIA driver 595 or newer on the Spark. This ran on driver 580.173.02, text and images, without
  a driver update.
- Thinking cannot be turned off. `reasoning_effort` (low, high, max) goes in the request itself; the Mistral tokenizer
  refuses `chat_template_kwargs`.
- Ready in 279 s with the image and weights already on the Spark, lowest free 34 GiB.

#### Muse Glimmer 1.5 30B with its DFlash2 draft on one Spark

`llm/muse-glimmer-1.5-30b-int4-llamacpp` serves Meta's 4-bit GGUF of Muse Glimmer 1.5
([meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), Apache-2.0) on
llama.cpp b13043, the same image as the Qwen4 Q8_0 recipe. The weights are 15.7 GB and were trained for 4 bits. The
same repo holds a 1.9 GB DFlash2 draft model, and the recipe drafts 15 tokens a step with it.

```bash
./run-recipe.sh llm/muse-glimmer-1.5-30b-int4-llamacpp --setup
curl -s 127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "muse-glimmer-1.5", "chat_template_kwargs": {"reasoning_effort": "low"},
  "messages": [{"role": "user", "content": "Write a binary search in Python with tests."}]}'
```

The model is dense, so every token reads all of the weights and the draft makes most of the speed. One user, reasoning
effort low, temperature 0, up to 700 tokens, decode tok/s:

| | rewrite | code | JSON | translate | explain | story |
|---|---|---|---|---|---|---|
| this recipe | 86.9 | 73.3 | 68.4 | 56.9 | 44.7 | 23.9 |
| without the draft (llama.cpp b13358) | 14.0 | 13.9 | 13.9 | 14.3 | 13.9 | 13.9 |

Long prompts, 256 tokens out:

| prompt | first token | decode | first token of the next turn |
|---|---|---|---|
| 32K | 33.1 s | 28.9 tok/s | 0.5 s |
| 64K | 69.2 s | 26.8 tok/s | 0.6 s |
| 128K | 151.6 s | 23.4 tok/s | 0.7 s |

- Thinking cannot be turned off. `reasoning_effort` takes `low`, `medium`, `high` and `xhigh`, and `xhigh` is the
  default. Meta recommends `high` or `xhigh` for coding and agents.
- Text only. Images and video need llama.cpp changes that were still open pull requests on this day.
- From a clean `--setup` on one Spark: ready in 163 s with the image's build layers cached, lowest free 91 GiB.

### 2026-12-16

#### Nemotron 3.5 Decision 8B on one Spark: the first decision model

`decision/nemotron-3.5-decision-8b-nvfp4-vllm` serves NVIDIA's NVFP4 build of Nemotron 3.5 Decision 8B
([nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4),
OpenMDW-1.1) on vLLM's own image for it (arm64, pinned by digest). vLLM has the model built in, so no remote code
runs. A read holds up to 32K tokens: the state, one question and its options.

```bash
./run-recipe.sh decision/nemotron-3.5-decision-8b-nvfp4-vllm --setup
curl -s 127.0.0.1:8000/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "nemotron-3.5-decision-8b",
  "state": {"ticket": "My card was charged twice for the same order and the shop does not answer."},
  "questions": {
    "team": {"type": "choice", "instructions": "Which team should handle this ticket?",
             "criteria": {"cards": "Card orders and delivery", "disputes": "Wrong or double charges",
                          "fraud": "Stolen cards and fraud"}},
    "refund": {"type": "noul", "instructions": "Is the customer asking for money back?"},
    "urgency": {"type": "score", "instructions": "How urgent is it?",
                "criteria": ["Can wait a week", "This week", "Today"]}}}'
```

The three question types and what this request returned on the Spark (472 input tokens, one pass per question):

| type | returns | here |
|---|---|---|
| `choice` | the option and each option's probability | `disputes`, 0.999 |
| `noul` | the probability of yes | 0.36 |
| `score` | the expected level on the given scale and each level's probability | 0.88: "This week" at 0.86 |

On the BANKING77 test split (3,080 bank messages, one `choice` question over 77 intents, ~2,000 tokens a read):

| | Nemotron Decision NVFP4, this recipe | Nemotron Decision BF16 (same image, RTX 4090) |
|---|---|---|
| accuracy | 90.7% | 90.8% |
| one decision alone | 223 ms | 221 ms |
| most decisions a second | 3.6 (16 or 64 at once) | 4.9 |

The work is all prefill: the options are in every read, so more requests at once add nothing past 16.
From a clean `--setup` on one Spark: image and model download in 258 s, ready about 7 min after start (vLLM's
start-up work, the weights load in seconds), lowest free 102 GiB.

### 2026-12-14

#### Qwen4-35B-A3B as an 8-bit EXL3 on ExLlamaV3

`llm/qwen4-35b-a3b-exl3-8bpw-tabbyapi` serves our 8.0 bpw EXL3 of Qwen4-35B-A3B
([atakans/Qwen4-35B-A3B-EXL3-8.0bpw](https://huggingface.co/atakans/Qwen4-35B-A3B-EXL3-8.0bpw)) with TabbyAPI as the
OpenAI-compatible server and MTP drafting. Every transformer layer, the head and the n-gram table are at 8 bits. The
image (`images/exllamav3-tabby`) builds ExLlamaV3 1.7.3 (cfb17699) for sm_121 in NGC PyTorch 26.07, pinned by digest,
with TabbyAPI 9c601088.

| | this EXL3 | unsloth Q8_0 GGUF |
|---|---|---|
| same next token as BF16, 512 / 4K / 16K tokens | 94.5 / 95.7 / 95.7% | 93.1 / 94.3 / 94.4% |
| GPQA Diamond, IFEval (thinking off) | 70.2%, 83.9% | |
| code, one user | 87-89 tok/s with MTP | |

From a clean `--setup` on one Spark: image build and download in 846 s, ready 45 s later, lowest free 77 GiB.

### 2026-12-13

#### ACE Music V1 Flash on one Spark: whole songs from a description

`audio/ace-music-v1-flash` runs ACE Music V1 Flash, a model that writes songs with vocals in 30 languages, or
instrumental music, from a short description and optional lyrics, at 48 kHz stereo. Three models run in a chain: a
looped Qwen3.5-2B (its middle 8 layers run twice per token) writes 25 music tokens per second of audio, with a small
DSpark drafter, and a 2B DiT and a decoder turn the tokens into sound. The language model runs on vLLM, the DiT and
decoder in PyTorch (`images/acemusic`: vLLM's nightly arm64 image by digest, ACE Music's code at d51f48d9). The
recipe downloads only the folders this setup reads, 13.7 GB of the repo.

| | per run |
|---|---|
| music tokens per second | 26.7-26.8 (real time is 25) |
| a 60 s song, written | 56 s |
| whole run with model loading | 159-160 s |
| lowest free memory | 89 GiB |

```bash
./run-recipe.sh audio/ace-music-v1-flash --setup -- --caption "Warm jazz piano trio, brushed drums, upright bass" --seconds 60
./run-recipe.sh audio/ace-music-v1-flash -- --caption "Acoustic folk, warm male vocals, fingerpicked guitar" --lyrics /out/lyrics.txt
```

The song lands in `out/song.wav` (`--name` changes it); a lyrics file goes into `out/` first, with `[verse]` and
`[chorus]` lines. Describe the style in words and leave out the names of real singers and artists: the weights come
under the ACE Music v1 Flash Community License, which forbids imitating them and asks for a separate license for
music-generation services and above USD 500K of yearly revenue. The outputs are yours.

### 2026-12-08

#### Haru-122B on one Spark: a model that listens and speaks at the same time

`speech/haru-122b-a10b-nvfp4` serves higurashi-ai's Haru-122B-A10B-Preview (Apache-2.0), a full-duplex speech
model made from Qwen3.5-122B-A10B: every 133 ms it takes one frame of your audio and gives back one frame of
its own audio and text, so it can answer while you still talk. The weights are the official NVFP4 build
(75 GB, no Python files in the repo). The engine is vLLM 0.32.0 with vLLM-Omni 0.32.0 and Haru's own
`haru_vllm` plugin at commit 91b2450 (`images/haru`, on vLLM's official arm64 image). The plugin's dependency
`sphn` has no arm64 wheel, so the image builds it against the system libopus.

The serve command is the repo's one-GPU config as it is. Only the two start timeouts are raised, because the
weights take about 10 min to load on a Spark and the defaults stop the start at 5 and 10 min.

| | one conversation | two at once |
|---|---|---|
| time per 133 ms frame, median | 95 ms | 176 ms |
| frames over 133 ms | 0 of 382 | 382 of 382 |

One conversation holds real time; two do not. Ready 10 min after the command, lowest free memory 26 GiB.
Haru ships without a voice: you give it a clip of the voice it speaks with (3 s to 3 min, a voice you have
the right to use).

```bash
./run-recipe.sh speech/haru-122b-a10b-nvfp4 --setup
docker exec -d haru-122b-a10b-nvfp4 python3 -m haru.server --backend vllm --vllm-url http://127.0.0.1:8000
```

Then open `http://localhost:8998` on the Spark. From another machine, forward the port first
(`ssh -L 8998:127.0.0.1:8998 <spark>`): the browser gives the microphone only to localhost or HTTPS pages.

#### Cohere Transcribe 2 and Transcribe 2 Nano on one Spark

`speech/cohere-transcribe-2` and `speech/cohere-transcribe-2-nano` serve Cohere's two speech-to-text models
(Apache-2.0) on vLLM's `cohere-asr-v2` image, the official arm64 build by digest. The command is the model
card's, with 0.25 of the memory (about 30 GiB) and 64 sequences instead of 0.9 and 1,024. The audio limits in
the recipe let one request carry a 20 min call. The repos hold no Python files, so `--trust-remote-code`
loads no code.

Measured on the same three Earnings-22 calls as Nemotron 3.5 Transcribe (61 min of audio, one call at a time,
warm), scored with the Open ASR Leaderboard's normalizer:

| model | WER | 61 min of audio in | ready after | lowest free memory |
|---|---|---|---|---|
| Cohere Transcribe 2 | 10.37 | 7 s, 533× real time | 106 s | 82 GiB |
| Cohere Transcribe 2 Nano | 10.66 | 3 s, 1,229× | 101 s | 83 GiB |
| Nemotron 3.5 Transcribe FP8 (11-02) | 11.19 | 126 s, 29× | | 32 GiB |

The models write plain text: no word times and no speaker tags. The first call after a start is slower
(3.3 s against 2.3 s for a 20 min call).

```bash
./run-recipe.sh speech/cohere-transcribe-2 --setup
ffmpeg -i call.mp3 -ac 1 -ar 16000 call.wav
curl -s localhost:8000/v1/audio/transcriptions -F model=cohere-transcribe-2 -F language=en -F file=@call.wav
```

### 2026-12-03

#### Qwen4-35B-A3B NVFP4 on one Spark

`llm/qwen4-35b-a3b-nvfp4-vllm` serves our NVFP4 build of Qwen4-35B-A3B
([atakans/Qwen4-35B-A3B-NVFP4](https://huggingface.co/atakans/Qwen4-35B-A3B-NVFP4): routed experts and the n-gram table
in NVFP4, everything else as Qwen shipped it, 36 GB) with the same image and flags as the FP8 recipe below.

Measured 2026-12-04 on the same Spark and settings as the FP8: JSON 56.8, code 54.2, rewrite 55.0, explain 51.6,
story 45.1 tok/s (11-16% above the FP8); after a 32K / 64K / 128K prompt 45 / 46 / 48 tok/s, prompts read at about
4,150 tok/s. Clean start with the command below: ready with 39 GiB free; the first start downloads the 36 GB build.

```bash
./run-recipe.sh llm/qwen4-35b-a3b-nvfp4-vllm --setup
```

#### Qwen4-35B-A3B on one Spark

`llm/qwen4-35b-a3b-fp8-vllm` serves Qwen's official FP8 weights of Qwen4-35B-A3B (35B MoE, 3B active, Apache-2.0) on
vLLM's dedicated `qwen4` image (pinned by digest; Qwen4 MoE support is not in vLLM main yet), with Qwen's 2026-12-07
MTP weights as a three-token draft (`index_share_for_mtp_iteration`, as in vLLM's own Qwen4 recipe), FP8 KV cache, a
128K window and the 20B n-gram table read from disk (`--engram-config {"disk_offload":true}`), which leaves 39 GiB free.

Measured 2026-12-10, one user, thinking off, temperature 0, 300 tokens: JSON 62.6, code 58.3, rewrite 57.1, explain
52.7, story 33.4 tok/s (the old one-token draft: 49.5, 47.9, 48.0, 46.5, 38.9; free-form prose accepts fewer draft
tokens, 1.9 against 3.4 on code); after a 32K / 64K / 128K prompt 40 / 40 / 44 tok/s, prompts read at about
3,600 tok/s. GPQA Diamond 74.7% and IFEval 81.0% with thinking off (2026-12-04; the 12-07 update changed only the
MTP layer). Clean start with the command below: ready in 151 s with the model in the cache.

```bash
./run-recipe.sh llm/qwen4-35b-a3b-fp8-vllm --setup
```

#### Qwen4-35B-A3B on llama.cpp

`llm/qwen4-35b-a3b-q8-llamacpp` serves unsloth's Q8_0 GGUF of Qwen4-35B-A3B (60 GB in two parts, with Qwen's
2026-12-07 MTP head inside the file) on llama.cpp b13043 built for the GB10 (`images/llama-cpp-b13043`). The MTP head
drafts three tokens (`--spec-type draft-mtp --spec-draft-n-max 3`), one slot with a 256K window.

Why three drafts: a ladder from 0 to 8 drafts on 2026-12-11 (spark1, this recipe with only the draft count changed,
one user, thinking off, Qwen's non-thinking sampling, median of 5 runs) put 3 first on average over five prompts.
Three against two: code 79.6 vs 74.5, JSON 85.5 vs 78.9, rewrite 75.3 vs 69.2, explain 69.3 vs 66.5, story 48.2 vs
51.9 tok/s (no draft: about 50 on every prompt). JSON keeps gaining up to 6 drafts, a story is fastest with 1.

Measured 2026-12-08 with two drafts, median of three runs, one user, thinking off: code 79.3, JSON 84-87, rewrite
73-76, explain 75, story 55 tok/s; after a 32K / 128K / 250K prompt 62 / 52 / 44 tok/s, prompts read at 1,800 tok/s
at 32K and 1,410 tok/s at 250K (a 250K prompt takes 177 s), second turns in under 0.5 s. Writing is faster than the
FP8 on vLLM; reading long prompts is about half as fast. Clean start with the command below on 2026-12-10: image
built in 387 s, model downloaded and ready in 557 s, lowest free memory 51 GiB, MTP draft acceptance 76% on a code
request.

```bash
./run-recipe.sh llm/qwen4-35b-a3b-q8-llamacpp --setup
```

#### MiniCPM5-15B-A2.5B on one Spark

`llm/minicpm5-15b-a2.5b-dspark-vllm` serves OpenBMB's MiniCPM5-15B-A2.5B (15B MoE, 2.5B active, Apache-2.0) from the
official BF16 weights with OpenBMB's DSpark draft on a vLLM nightly (`3d7020d`) that has MiniCPM5 support
(vllm-project/vllm#69127) and its tool parser fix (#69128): the model card's serve command plus tool calling and a
131K window.

Measured 2026-12-03, one user, thinking off, temperature 0, 300 tokens, best of 3: code 94.2, JSON 87.7, rewrite
87.3, explain 59.1, story 42.7 tok/s (mean acceptance 2.2-5.3 of 7 drafts); prefill 3,764 / 2,682 / 1,728 tok/s at
32K / 64K / 128K. GPQA Diamond 54.5% and IFEval 86.0% with thinking off (16K cap, about 600 tokens per answer).
Clean start with the command below: ready in 108 s with the model in the cache, 42 GiB left free.

```bash
./run-recipe.sh llm/minicpm5-15b-a2.5b-dspark-vllm --setup
```

#### Flint 1.1 on one Spark, NVFP4 and Q8_0

`llm/flint-1.1-nvfp4-llamacpp` and `llm/flint-1.1-q8-llamacpp` serve Recursive's Flint 1.1 (39.8B MoE, 2.5B active,
Apache-2.0) from ggml-org's GGUF files at `1b02bc8` on llama.cpp b12930 (`images/llama-cpp-b12930`, the first image here
with Flint support, ggml-org/llama.cpp#30928), two slots of 131K, the model card's sampling. The official SGLang kit
targets B300/H200 (FlashAttention-4's SM100 kernel), so it does not run on GB10 as it is.

Measured 2026-12-02, one user, temperature 0, 300 tokens, best of 3 (Flint 1.1 always reasons): NVFP4 95.2-95.9 tok/s,
Q8_0 66.6-68.5 tok/s on JSON, code, rewrite, explain and story; prefill 2,536 / 2,247 / 1,828 tok/s (NVFP4) and
2,060 / 1,872 / 1,587 tok/s (Q8_0) at 32K / 64K / 128K, second turn of a 128K chat 0.34 s and 0.36 s. Clean start on
2026-12-03 with the commands below: ready in 28 s (NVFP4) and 43 s (Q8_0) with the image cached, `17 * 23` answered 391.

```bash
./run-recipe.sh llm/flint-1.1-nvfp4-llamacpp --setup
./run-recipe.sh llm/flint-1.1-q8-llamacpp --setup
```

### 2026-12-02

#### ERNIE-5.5-Flash-Preview on two Sparks, with a patch

`llm/ernie-5.5-flash-preview-vllm-tp2` serves Baidu's ERNIE-5.5-Flash-Preview (280B total, 14B active, Baidu's FP8
build with MXFP4 experts) on two Sparks with vLLM and Baidu's vLLM-ERNIE plugin, TP=2 with expert parallel over the
QSFP link, FP8 KV and the model's DSpark drafter (7 tokens).

**This recipe carries a patch.** The plugin at `ba322a5` does not start on compute capability 12 (GB10, RTX 50, RTX PRO):
its DSA layers ask for the FLASHMLA_SPARSE backend, which has no sm_12x build. `images/vllm-ernie/attention.py`
replaces one file of the plugin: the HCA layers use vLLM's `DeepseekV4FlashInferSM120Attention`, and the DSA layers
use a FlashInfer SM120 sparse MLA impl that passes the per-head attention sink (heads padded to 8 for prefill, sink
-inf on the pad heads). Everything else is Baidu's plugin as released and the official vLLM image by digest. It is
my change, not Baidu's; until the plugin supports capability 12, this is how it runs on a Spark.

Measured 2026-11-26, one user, thinking off, temperature 0: JSON 44.6, code 30.4, rewrite 29.7, explain 25.0, story
17.7 tok/s; 18.3 without the drafter; prefill 1,236 / 1,272 / 1,295 tok/s at 32K / 64K / 128K. GPQA Diamond 81.3%,
IFEval 90.2% (thinking off, 16K cap). Clean start on 2026-12-02 with the command below: image build and copy 2.5 min
with the model in the cache, ready 21 min later (kernel autotune), lowest free memory 17 GiB on the head; `17 * 23`
answered 391. The model is Apache-2.0.

```bash
WORKER=<second Spark> ./run-recipe.sh llm/ernie-5.5-flash-preview-vllm-tp2 --setup
```

### 2026-12-01

#### LoopSeg-X (LoopDVR) next to YOLO26x-seg on one video

`vision/loopdvr-seg` runs Intellindust AI Lab's LoopSeg-X (LoopDVR, a looped transformer: the same layers run
several times, 36.7M parameters) and Ultralytics' YOLO26x-seg (70.7M) on every frame of one video and writes them
side by side. Both run in PyTorch eager, FP16, at 640x640, confidence 0.45 and up. LoopDVR is plain PyTorch with no
CUDA extensions, so it runs on the NGC PyTorch 26.08 of the Ultralytics arm64 image as it is. The image holds the
LoopDVR source at `60fb9e6` and `loopseg-x.pth` from the authors' weights release (sha256 `7e6c4bef`, checked at
build, loaded with `weights_only=True`); `yolo26x-seg.pt` comes from `Ultralytics/YOLO26` (sha256 `92b3de00`).

On DeepStream's 1080p 30 FPS sample clip (1443 frames), median time per frame with preprocessing and mask
postprocessing, after 20 warm-up frames: LoopSeg-X 28.8 ms (35 FPS), YOLO26x-seg 10.5 ms (96 FPS); 576 MiB peak
GPU memory for both. LoopDVR is Apache-2.0; YOLO26 and Ultralytics are AGPL-3.0.

```bash
./run-recipe.sh vision/loopdvr-seg --setup
./run-recipe.sh vision/loopdvr-seg -- --source out/my.mp4
```

### 2026-11-28

#### Ling-3.2-air on one Spark

`llm/ling-3.2-air-nvfp4-vllm` runs inclusionAI's [Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air)
(124B MoE, 5.5B active; 35 KDA linear-attention layers and 7 MLA layers, image and video input) from
[primitive-ai's NVFP4 build](https://huggingface.co/primitive-ai/Ling-3.2-air-NVFP4) (78 GB: routed experts in NVFP4,
attention and shared experts in BF16) with the model's MTP draft. It reuses the MiMo image (a vLLM nightly that serves
the model natively). One user, thinking off: JSON 50.5, code 49.5, rewrite 48.7, story 32.6 tok/s (22.3 without
MTP); decode 33.7 / 31.3 / 26.0 tok/s at 32K / 64K / 128K, and the second 128K turn starts in 1.6 s from the prefix
cache; GPQA Diamond 74.2%, IFEval 86.9%. BF16 KV cache, because with FP8 KV the MLA decode kernel needs more shared
memory than GB10 has. A 128K prefill takes about 18 GiB beyond vLLM's pool, so the pool is 0.68: lowest free memory
17 GiB. A clean start is ready in about 6 minutes.

```bash
./run-recipe.sh llm/ling-3.2-air-nvfp4-vllm --setup
```

### 2026-11-27

#### Ming-Image-0.2-Design on one Spark

`image/ming-image-0.2-design` runs inclusionAI's [Ming-Image-0.2-Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design)
(MIT): a 6B DiT driven by a BailingMM2 language model, made for design images whose text must be exact, such as
posters, covers, menus and app screens. BF16 and the model's default 12 steps. The image is Ming-Image's own code
(d561511) with the packages it pins, on vLLM 0.32.0's arm64 image for a torch with GB10 kernels. The script loads the
model once and renders a list of prompts: load 360 s, then 101 to 128 s for each of six images at 3.1 to 4.2 MP.
Write every visible word into the prompt; text the prompt does not spell out comes out garbled. Short titles and
menu-style lists came out right; it miscounted chart bars and broke a date in a thin decorative typeface.

```bash
./run-recipe.sh image/ming-image-0.2-design --setup -- --prompt "Square album cover ... Band name at the top: THE PALE ECHOES." --width 2048 --height 2048
./run-recipe.sh image/ming-image-0.2-design -- --jobs /out/jobs.json   # a list of {name, prompt, width, height}
```

#### MiMo-V2.6-Flash on two Sparks, with a vLLM fix

`llm/mimo-v2.6-flash-nvfp4-vllm-tp2` runs Xiaomi's [MiMo-V2.6-Flash-RL](https://huggingface.co/nvidia/MiMo-V2.6-Flash-RL-NVFP4)
(309B MoE, 15B active) from NVIDIA's NVFP4 build (174 GB), TP=2 over the QSFP link, with the model's MTP draft. vLLM's
MiMo loader cannot read this build yet: the NVFP4 fused QKV stops the load, the dense MLP's FP8 scale is skipped
(every answer is NaN), and the MTP draft runs unscaled. The image `images/vllm-mimo-nvfp4` is a vLLM nightly plus the
two model files of [vllm-project/vllm#70196](https://github.com/vllm-project/vllm/pull/70196), which fixes all three;
once it merges, the plain nightly will do. One user, thinking off: JSON 44.0, code 37.6, rewrite 41.8, story 30.5 tok/s
(31.5 without MTP); decode 32.5 / 30.4 / 28.1 tok/s at 32K / 64K / 128K; GPQA Diamond 68.7%, IFEval 83.2%. Text only
and BF16 KV cache, both to keep 12 GiB free and because FP8 KV crashes on this GPU (vllm#61927).

```bash
WORKER=<second Spark> ./run-recipe.sh llm/mimo-v2.6-flash-nvfp4-vllm-tp2 --setup
```

### 2026-11-25

#### MiniCPM-V 4.7 on one Spark, with its DSpark draft

`llm/minicpm-v-4.7-35b-a3b-fp8-dspark-vllm` runs OpenBMB's [MiniCPM-V 4.7 35B-A3B](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B)
(a vision MoE with 3B active) from OpenBMB's own FP8 build (38 GB) with its DSpark draft. vLLM 0.30.0 does not know
the model yet, so the image is a vLLM nightly (0.34.0rc1, pinned by digest). The command is OpenBMB's DSpark command
for one GPU, plus the reasoning and tool-call parsers its template needs, and 5 draft tokens instead of the card's 15:
on a Spark, 5 was level on code and JSON and faster everywhere else.

About 43 GiB free while serving. One user, thinking off: code 86.9 tok/s, JSON 92.1, rewrite 79.1, explain 75.5,
story 44.1 (no draft: about 40 on every prompt). At long context the draft costs more than it gains (13.7 tok/s at
60K against 32.8 with no draft), so drop `--speculative-config` for long documents. GPQA Diamond 79.3%, IFEval 88.7%
(thinking off, 64K cap).

```bash
./run-recipe.sh llm/minicpm-v-4.7-35b-a3b-fp8-dspark-vllm --setup
```

#### MiniCPM-V 4.7 in OpenBMB's 4-bit AWQ

`llm/minicpm-v-4.7-35b-a3b-awq-dspark-vllm` is the FP8 recipe's command with OpenBMB's own [AWQ build](https://huggingface.co/openbmb/MiniCPM-V-4.7-35B-A3B-AWQ)
(4-bit weights, group 128, 22.7 GB instead of 38 GB; the vision tower stays unquantized). On the same Spark and the
same draft it is faster on every prompt: code 119.5 tok/s against 86.9, JSON 110.9 against 92.1, rewrite 111.0 against
79.1, explain 101.0 against 75.5. Quality is level within the 95% intervals: GPQA Diamond 81.3% against 79.3%, IFEval
87.4% against 88.7% (thinking off, 64K cap).

```bash
./run-recipe.sh llm/minicpm-v-4.7-35b-a3b-awq-dspark-vllm --setup
```

#### Nemotron 3.5 Lightning on one Spark, with its DSpark draft

`llm/nemotron-3.5-lightning-nvfp4-dspark-vllm` runs NVIDIA's NVFP4 of [Nemotron 3.5 Lightning 30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4)
(a hybrid Mamba and attention MoE, 3B active) with NVIDIA's DSpark draft. The card's DGX Spark command on vLLM 0.30.0
(Marlin MoE backend, FP8 KV cache, FlashInfer Mamba, 3 draft tokens) with 0.60 of the memory and 256K context.

One user, thinking off: code 118.2 tok/s, JSON 122.8, rewrite 151.7, explain 102.7, translate 101.9, story 73.3
(no draft: about 68). Unlike MiniCPM, the draft keeps paying at long context: 90.5 tok/s at 32K, 79.2 at 64K and
77.3 at 128K (no draft: 61 at 128K). A second turn on the same 128K prompt starts in 8.8 s. GPQA Diamond 60.6%,
IFEval 75.0% (thinking off, 64K cap, 3 and 8 runaway answers cut).

```bash
./run-recipe.sh llm/nemotron-3.5-lightning-nvfp4-dspark-vllm --setup
```

### 2026-11-24

#### DiffusionGemma on one Spark, on vLLM

`llm/diffusiongemma-26b-a4b-nvfp4-vllm` runs NVIDIA's NVFP4 of [DiffusionGemma 26B-A4B](https://huggingface.co/nvidia/diffusiongemma-26B-A4B-it-NVFP4),
Gemma 4 26B-A4B made a block-diffusion model: it fills 256-token blocks in parallel instead of writing one token at a
time. The card's command on vLLM 0.30.0 (V2 model runner, Triton attention) with 0.60 of the memory and 64K context.
The server refuses `temperature`, `seed` and similar fields for diffusion models, and blocks stream whole, so the
honest speed is tokens over the time of the whole request.

About 40 GiB free while serving. One user, thinking off, 300 tokens: 112 to 139 tok/s end to end on code, JSON and
rewrite, 86 to 95 on explain, 63 to 65 on story (the same base model in BF16 decodes 24.5 tok/s on one Spark). Prefill
1,433 tok/s at 32K. GPQA Diamond 62.6%, IFEval 82.6% (thinking off, 16K cap, no answer cut).

```bash
./run-recipe.sh llm/diffusiongemma-26b-a4b-nvfp4-vllm --setup
```

#### Kolibri 1.1 on one Spark, on llama.cpp

`llm/kolibri-1.1-q8-llamacpp` runs Aleph Alpha's [Kolibri 1.1](https://huggingface.co/Aleph-Alpha/Kolibri-1.1)
(75B total, 3.4B active, sparse attention, German and English, Apache 2.0) from Aleph Alpha's own Q8_0 GGUF (80 GB).
Kolibri's vLLM plugin accepts only H100 and B200 GPUs, so `images/llama-kolibri` builds llama.cpp for sm_121 from pull
request #32891, which adds the model, at its pinned head. The flags are plain `llama-server` ones with the card's
sampling; several slots (`-np`) need `--kv-unified` with this model.

About 37 GiB free while serving. One user, thinking off: about 50 tok/s on every prompt; 43.7, 39.8 and 36.1 tok/s at
32K, 64K and 120K context, prefill 1,533, 1,356 and 1,117 tok/s, a second turn at 120K in 0.45 s. GPQA Diamond 65.7%,
IFEval 79.5% (thinking off, 16K cap). Two coding harnesses (Pi, opencode) built a 26-test shared-expense app with it at
reasoning effort low: 6 of 6 takes passed, 5 to 8 minutes each.

```bash
./run-recipe.sh llm/kolibri-1.1-q8-llamacpp --setup
```

#### Qwen3.8-27B with harness-hub's Pi adapter, on vLLM

`llm/qwen3.8-27b-pi-adapted-vllm` serves [harness-hub/Qwen3.8-27B-pi-adapted](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted),
a LoRA for the Pi coding agent, with the adapter card's command on vLLM 0.30.0: one server answers both the base model
and the adapted one. 4.2 to 4.5 tok/s for one user, about 30 tok/s in total for 8 requests, ready in 8 min, 43.6 GiB free.

```bash
./run-recipe.sh llm/qwen3.8-27b-pi-adapted-vllm --setup
```

#### DSpine: sampled requests fixed on the GB10

On `llm/qwen3.8-27b-bf16-dspine-sglang`, requests with a temperature above 0 sometimes gave "!!!!" at about 3 tok/s:
flashinfer's softmax returned NaN rows in the sampled verify step on the GB10, so every draft was rejected.
`images/dspine/gb10.patch` now makes SGLang use its Triton softmax there (image `0cc92d8-gb10-2`). Measured again at
temperature 0.7: JSON 29.6, code 26.7, rewrite 27.5, explain 15.5, story 7.5 tok/s.

### 2026-11-21

#### Inkling 2 Mini on one Spark, on SGLang and on vLLM

`llm/inkling-2-mini-nvfp4-sglang` runs Thinking Machines' [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(26.4B total, 3.4B active; layers 6 to 17 run three times for every token) from the official checkpoint: 20 GB, the
experts trained and shipped in NVFP4 (the last four layers MXFP8), so there is nothing to quantize. The engine is SGLang's
`inkling-2-mini` image (pinned by digest) with DSpark speculative decoding from the draft head in the checkpoint; the
flags are the "dgx-spark, dspark" command of SGLang's Inkling-2-Mini cookbook, plus a served name, metrics and the
`inkling2` tool-call parser.

Clean start ready in 6.7 min, 55 GiB free while serving. One user, thinking off: JSON 43.1 tok/s, code 48.9, rewrite
66.5, explain 43.9, story 32.3; on long code answers about 4 tokens are accepted per model step. GPQA Diamond 75.8%,
IFEval 86.7% (thinking off, 16K cap). Two coding harnesses (Pi, opencode) built a 27-test path search app with it at
reasoning effort low: 9 of 9 takes passed, median under 5 minutes.

```bash
./run-recipe.sh llm/inkling-2-mini-nvfp4-sglang --setup
```

`llm/inkling-2-mini-nvfp4-vllm` is the same model on vLLM's `inkling-2-mini` image (built from vLLM PR #69028, not in a
release yet), with the dgx_spark_gb10 command of vLLM's recipe and one change: `--gpu-memory-utilization 0.5`, since the
default 0.9 would take 109 GiB of the Spark's unified memory. First start ready in 8.9 min with the image pull, 55 GiB
free. JSON 43.2 tok/s, code 53.9, rewrite 66.4, explain 40.5, story 33.5, with 1.9 to 3.9 tokens accepted per step;
the two engines are within a few percent of each other on every prompt.

```bash
./run-recipe.sh llm/inkling-2-mini-nvfp4-vllm --setup
```

### 2026-11-18

#### Hy4-flash NVFP4 on two Sparks

`llm/hy4-flash-nvfp4-vllm-tp2` runs Tencent's Hy4-flash (220B total with 64B of Engram tables, 12B active) from my
NVFP4 build, [atakans/Hy4-flash-NVFP4](https://huggingface.co/atakans/Hy4-flash-NVFP4): experts NVFP4 with NVIDIA
ModelOpt, Engram tables FP8, 165 GB. No released vLLM runs Hy4-flash; the image `images/vllm-hy4-flash` is vLLM's
official `hy4-flash` image by digest plus six Python files. That code takes FP8 checkpoints only and stops on GPUs
that are not Hopper or data-center Blackwell. The files send Hy4's per-head learnable attention sink through
FlashInfer's SM120 sparse MLA kernel (the kernel takes a sink; vLLM's SM120 backend did not pass one), for the sparse
layers, the sliding-window layers and the DFly drafter, and load ModelOpt NVFP4 experts. `--enable-expert-parallel` is
needed: without it each Spark holds all experts and the model does not fit.

Measured on two Sparks, one user, thinking off (`chat_template_kwargs {"reasoning_effort":"no_think"}`), DFly 5: JSON
38.3, code 36.5, rewrite 36.1, explain 25.0, story 17.3 tok/s; about 15 tok/s without the drafter. Prefill 1,110 tok/s
at 4K, 1,403 at 16K, 1,461 at 32K. The weights load in 104 s; the first start takes about 9 minutes because FlashInfer
tunes its kernels. With the 6G KV cache (578k tokens, 262,144 a request) the lowest free memory was 12.8 GiB. From a
clean copy: `--setup` takes 2.5 minutes with the model already in the cache and the server is ready 9.7 minutes later.

Why six files and not a stock image: no released vLLM runs Hy4-flash, and the pull request's code checks the GPU
before it loads anything. The kernel side was already there in FlashInfer 0.7.4; the files only connect it. The
changes are in vllm-project/vllm#68380.

### 2026-11-16

#### Edge0-145B-NVFP4 on one Spark, on Edge0's own engine

`llm/edge0-145b-nvfp4-strata` serves Edge0-145B-NVFP4 (a latent sparse MoE rebuilt from Qwen3.8-Flash-Next: 48 layers,
512 experts, 48 GiB of experts in NVFP4) on Edge0's engine at 257ff84, built from source for the GB10 (sm_121): the
engine `edge0-strata` with CUDA and the launcher `edge0-infer`. The launcher starts the engine with its own template
for this model (MTP draft of 4 tokens, 131,072-token window, int8 KV). The recipe adds one option: `--mmap-experts`.

Why: with the template alone the engine copies the experts into RAM (45.8 GiB) and holds them again in its GPU
expert cache. On a PC these are two memories; on the Spark they are one, and 11.3 GiB stayed free on a 128 GB Spark
after one short prompt. Strata's DGX Spark notes (`docs/DGX_SPARK_LINUX.md`) name `--mmap-experts` for this: the
experts are read in place from the model files. With it 56 to 58 GiB stay free, and decode speed is the same.

Measured from a clean start, one user, thinking off, temperature 0.7, 300 tokens, best of 5: JSON 36.9, code 35.9,
rewrite 38.6, explain 32.3, story 24.4 tok/s. Ready 2.5 minutes after the command (image built, model on disk);
lowest free memory 56.2 GiB. In the lab run a 128K prompt read in 119 s (about 1,080 tok/s at 32K, 64K and 128K),
decode held 27 tok/s at every depth, the second turn started in 0.8 to 4.5 s, and the lowest free memory was
51.8 GiB. GPQA Diamond 82.3% and IFEval 81.0% with thinking off at temperature 0 and a 16K-token cap, no answer cut.

Notes:
- Model name `edge0_145b`. Thinking is on by default; `"chat_template_kwargs": {"enable_thinking": false}` turns it off.
- The engine serves one request at a time; more requests wait in a queue.
- The launcher listens on a non-loopback address only with an API key file, so this recipe uses the host network and
  serves on 127.0.0.1 (`PORT` to change). The launcher refuses `HOST=0.0.0.0`.
- `--setup` downloads 106 GB. The image also holds the engine's regression test for the prefill hang on the DGX Spark
  (Edge0 PR #199, fixed in this commit); it needs no model:
  `docker run --rm --gpus all dgx-spark-recipes/edge0:257ff84 /opt/edge0/edge0-strata/build/lat_dense_d_tail_test`
- License: Edge0 Community Model License 1.0. A commercial model offering needs a license from Edge0; read it first.

```bash
./run-recipe.sh llm/edge0-145b-nvfp4-strata --setup
./run-recipe.sh llm/edge0-145b-nvfp4-strata --stop
```

### 2026-11-14

#### MiniMax-H3-Image: a 4096×4096 image in 81 s

`image/minimax-h3-image-sglang` serves MiniMax-H3-Image (a 33.1B DiT, distilled to 6 steps, text to image and image
editing) on SGLang's nightly image of 2026-11-13, pinned by digest and used as it ships. Everything stays on the GPU
in BF16; SGLang precomputes the AdaLN projections on the GB10 and asks for 106 GiB of available memory at the start,
so run it with nothing else loaded. The text encoder is the one of MiniMax-H3: `--setup` downloads 69 GB of the
204 GB image repo and the 67 GB `text_encoder/` folder of `MiniMaxAI/MiniMax-H3`. For this a recipe can now give
`include:` glob patterns, and `extra:` with `extra_revision:` and `extra_include:` for a second repo (`{extra}` in
`args`).

The model's license (MiniMax-H3-Image Community License) does not cover the EU, the UK, South Korea and the US.

Measured on one Spark from this command: the server is ready 8.3 min after the start; a 4096×4096 image takes
81-82 s and a 2048×2048 one 15.9 s (warm requests, with the PNG). The first request compiles kernels and takes 70 s
at 2K. Lowest free memory 22.8 GiB. SGLang's own cookbook gives 16.2 s at 2K and 85 s at 4736×3552 for the Spark.

```bash
./run-recipe.sh image/minimax-h3-image-sglang --setup
curl -s http://127.0.0.1:8000/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"prompt": "a red fox in fresh snow, documentary photo", "size": "4096x4096", "seed": 7, "response_format": "b64_json"}' \
  | jq -r '.data[0].b64_json' | base64 -d > fox.png
./run-recipe.sh image/minimax-h3-image-sglang --stop
```

Not in the recipe: `--quantization mxfp8 --component-quantizations.text_encoder mxfp8` (online MXFP8) gave 65-69 s at
4096×4096 and 11.8 s at 2K in the lab, with 49.8 GiB free; the same seed then gives the same scene with other details.

#### MiniMax-H3-Image with its prompt expansion model on one Spark

MiniMax ships a second model for MiniMax-H3-Image: MiniMax-H3-Image-PE, a Qwen3.8-27B fine-tune that turns a short
request into a long image prompt and picks an aspect ratio. Both fit on one Spark when the image model runs with
online MXFP8: `image/minimax-h3-image-mxfp8-sglang` is the recipe above with
`--quantization mxfp8 --component-quantizations.text_encoder mxfp8`, and `llm/minimax-h3-image-pe-sglang` serves
MiniMax's own FP4 checkpoint (17 GB) with the flags from its card. One flag is mine: `--max-mamba-cache-size 8`.
SGLang sizes that state cache for 101 requests by default, which is 14.3 GB for this model; 8 requests need 1.3 GB.

`scripts/h3-image-pe.py` sends a request through both servers. It reads MiniMax's task prompt, system prompt and
request parameters (thinking on, JSON schema answer) from the model's folder in the Hugging Face cache; `--setup`
does not download the repo's own Python script. The image is about 16 MP in the ratio that the model picked.

Measured on one Spark from these commands: both servers are ready 12.7 min after the first command (7.7 min for
the image model, then 4.9 min for the prompt model). A prompt of 200-300 words takes 44-47 s (613-649 tokens with
the thinking), a 4992×3328 image 66-67 s; the first image compiles kernels and takes 109 s. Lowest free memory
34.0 GiB. Start the image server first: SGLang checks the available memory when it places that model.

```bash
./run-recipe.sh image/minimax-h3-image-mxfp8-sglang --setup
PORT=8001 ./run-recipe.sh llm/minimax-h3-image-pe-sglang --setup
python3 scripts/h3-image-pe.py "An old watchmaker at his workbench." watchmaker.png
./run-recipe.sh image/minimax-h3-image-mxfp8-sglang --stop
PORT=8001 ./run-recipe.sh llm/minimax-h3-image-pe-sglang --stop
```

Both models are under the MiniMax-H3-Image Community License, which does not cover the EU, the UK, South Korea and
the US.

### 2026-11-10 (2)

#### LTX-2.5 distilled: 10 s of video with sound in 5.3 minutes

`video/ltx-2.5-distilled` runs Lightricks' LTX-2.5 (a 22B audio and video DiT) with its distilled transformer in BF16,
the Gemma text encoder, the video and audio VAEs and the x2 spatial upscaler, through Lightricks' own
`ltx_pipelines.distilled` at 4f52161 (8 steps, the upscale, 3 more steps). `images/ltx` is the README's install with
Python pinned to 3.12. The repo is gated: accept the terms on its Hugging Face page and log in with `hf auth login`
before `--setup`, which downloads only these five files (71 GB). `file:` in a recipe now takes a space-separated list.

The HF cache keeps each file as a symlink to a blob with no extension, and the pipeline resolves the paths and then
rejects the text encoder for not ending in `.safetensors`; `scripts/ltx.py` keeps the paths as given.

Measured on one Spark from this command: 10 s of 1344×768 at 24 fps (241 frames) with sound from the Tokyo prompt in
the script, 5.3 min from start to file, lowest free memory 71.8 GiB. The same prompt took FastH3-QAD-v2 8.1 min.

```bash
./run-recipe.sh video/ltx-2.5-distilled --setup
./run-recipe.sh video/ltx-2.5-distilled -- --prompt-file out/my-prompt.txt --seconds 5
```

### 2026-11-10

#### Arete-27B in NVFP4 on one Spark

`llm/arete-27b-nvfp4-vllm` serves `atakans/Arete-27B-NVFP4`, my NVFP4 build of Nous Research's Arete-27B (a fine-tune
of Qwen3.8-27B), on the same vLLM nightly as the Ripple recipe. I quantized it with ModelOpt 0.48.0 and NVIDIA's recipe
for Qwen3.8-27B: MLP and lm_head in NVFP4, attention in FP8, 20 GB against 55 GB in BF16. Arete has no MTP weights, so
there is no draft.

Measured from a clean start, one user, temperature 0.7, 300 tokens, thinking off, best of 5: 13.2 tok/s on JSON, code,
rewrite, explain and story. Ready 6.3 minutes after the command with the download (3.0 minutes from the server start);
lowest free memory 65.3 GiB. In the lab: 11.8 tok/s at 32K, 9.1 at 128K, a 128K prompt read in 82 s and the second turn
in 1.1 s; GPQA Diamond 80.3% and IFEval 83.0%, against 81.8% and 85.5% for BF16, thinking off.

```bash
./run-recipe.sh llm/arete-27b-nvfp4-vllm --setup
```

### 2026-11-09

#### Qwen3.8-27B with Tencent's DSpine draft, on a GPU without FA3

`llm/qwen3.8-27b-bf16-dspine-sglang` serves Qwen3.8-27B in BF16 with `tencent/Qwen3.8-27B-DSpine-b16`, a five-layer
draft that proposes 16 tokens per block, on SGLang 0.5.22 with Tencent's DSpine plugin. The plugin requires FA3 for
the draft attention, and the GB10 has no FA3. `images/dspine` applies `gb10.patch` (3 files): the draft attention runs
on Triton, and the ragged verify graph that batches of 8 use is skipped when the backend cannot capture it. With
FlashInfer as the draft attention backend the output was garbage, so the patch allows Triton only. The command is
Tencent's Qwen3.8-27B command with Triton attention, 0.70 of the memory and no `--trust-remote-code`.

Measured from a clean start, one user, temperature 0.7, 300 tokens, thinking off, best of 5: JSON 30.5, code 30.6,
rewrite 29.0, explain 16.3, story 8.0 tok/s. In the lab, on the same setup, z-lab's DFlash2 draft (8 tokens) gave JSON
23.4, code 23.6, rewrite 19.2, explain 18.6, story 10.3, and no draft 4.5 on every prompt. The long blocks win on
structured text and lose on prose. Greedy answers to six prompts: DFlash2 matched no draft byte for byte on all six,
DSpine on four; on the other two it picked a different token at a near tie ("cliff" for "rock", the other JOIN order).
Without DSpine's ReplaySSM the server does not fit in memory, so the source of the difference is not isolated. Ready
10.3 minutes after the command; lowest free memory 21.6 GiB.

```bash
./run-recipe.sh llm/qwen3.8-27b-bf16-dspine-sglang --setup
```

### 2026-11-08

#### Ripple-65B Preview on one Spark, with Ricursive's DFlash2 draft

`llm/ripple-65b-preview-nvfp4-dflash2-vllm` serves Ricursive's NVFP4 build of Ripple-65B Preview (a dense 65B model:
64 sliding-window and 16 full-attention layers) with Ricursive's DFlash2 draft, 7 tokens, on a vLLM nightly image
pinned by digest. Ripple is in-tree in vLLM since PR #65745, so there is no `--trust-remote-code` and the repo's `.py`
files are not used. 256K window with a 24 GiB KV cache (64 KiB per token on the full-attention layers). The model has
no switch for thinking: it decides per turn. The repo ships no sampling defaults; temperature 0.6 and top_p 0.95 are
our choice.

Measured from a clean start, one user, temperature 0.7, 300 tokens, best of 5: JSON 17.9, code 21.1, rewrite 28.9,
explain 11.7, story 7.7 tok/s; the draft lands about 5-7 tokens a step on structured text and 2 on stories. It is a
dense model, so prose without help from the draft is slow. In the lab run decode held 8.2 tok/s at 32K context and 7.1
at 128K, where the prompt read in 204 s. GPQA Diamond 69.2% and IFEval 90.0% at temperature 0 with a 16K-token cap;
49 of 198 GPQA answers and 14 of 200 IFEval answers hit the cap and count as wrong. Ready 4.4 minutes after the
command; lowest free memory 25.0 GiB.

```bash
./run-recipe.sh llm/ripple-65b-preview-nvfp4-dflash2-vllm --setup
```

### 2026-11-03

#### Nemotron 3.5 Super VL on one Spark, with NVIDIA's LiLiCorr draft

`llm/nemotron-3.5-super-vl-nvfp4-lilicorr-vllm` serves NVIDIA's NVFP4 build of Nemotron 3.5 Super VL (120B total,
12B active; Mamba-2, MoE and attention layers with a vision encoder) with the LiLiCorr DFlash draft, from the model
card's DGX Spark command on the official vLLM 0.32.0 image. Two changes keep 10+ GiB free: 0.70 of the memory instead
of 0.75 (the first start's MoE autotune took 0.75 down to 8.5 GiB) and a 256K window instead of 1M (1M needs 10 GiB of
KV cache that 0.70 does not leave). `--trust-remote-code` stays, because vLLM's own config for this model lacks fields
the repo's config code adds; the repo's 8 `.py` files at the pinned revision hold config and image processing code
only. The first start is ready about 12 minutes after the command.

Measured from a clean start, one user, thinking off, temperature 0.7, median of 5: JSON 71.2, code 64.0, rewrite
62.3, explain 44.6, story 30.1 tok/s; the draft lands about 6-7 tokens a step on structured text and 3 on prose.
In the lab run decode held 33 tok/s at 32K context and 29 at 128K, where the prompt read in 53 s. A document page as
an image was read and answered in 5.5 s. Lowest free memory 20.2 GiB.

```bash
./run-recipe.sh llm/nemotron-3.5-super-vl-nvfp4-lilicorr-vllm --setup
```

### 2026-11-02

#### Nemotron 3.5 Transcribe on one Spark, FP8 and NVFP4

`speech/nemotron-3.5-transcribe-fp8` and `speech/nemotron-3.5-transcribe-nvfp4` serve NVIDIA's quantized
Nemotron 3.5 Transcribe (30B MoE, 4B active) on vLLM 0.32.0 with the NeMo Speech plugin, built from NeMo Speech's
own `uv.lock` (`images/nemotron-transcribe`). The flags are the model card's, without `--trust-remote-code` (the
repos have no code), with 8 sequences and 0.62 of the memory. NVIDIA's timestamp middleware is on, so a reply
can carry word times and speaker tags.

Measured on three Earnings-22 calls from the Open ASR long-form set (61 min of audio, one call at a time, warm),
scored with the leaderboard's normalizer:

| build | WER | 61 min of audio in | lowest free memory |
|---|---|---|---|
| BF16 (not a recipe) | 11.42 | 188 s, 20× real time | |
| FP8 | 11.19 | 126 s, 29× | 32 GiB |
| NVFP4 | 11.85 | 110 s, 33× | 36 GiB |

`scripts/nemotron-transcribe.py` sends one WAV with NVIDIA's speaker-tag prompt and writes the reply as `.json`
and `.srt`. A 65 s film scene with two speakers took 5.0 s (FP8) and 4.2 s (NVFP4). In long one-speaker
stretches (a 20 min call) NeMo's aligner drops most word times without an error; the transcript stays complete,
and the script says when the times cover less than 90% of the words. The first start compiles kernels into
`./cache` (about 21 min), later starts take about 7 min, and the first request after a start about 40 s.

```bash
./run-recipe.sh speech/nemotron-3.5-transcribe-fp8 --setup
ffmpeg -i film.mp4 -vn -ac 1 -ar 16000 film.wav
python3 scripts/nemotron-transcribe.py film.wav
```

### 2026-11-01

#### Qwen3.8-Flash-Next on one Spark: a safe start

`llm/qwen3.8-flash-next-fp4-vllm` loaded its weights with `--load-format b12x`, from NVIDIA's DGX Spark command.
Measured at one-second steps, that loader took MemAvailable under 1 GiB (0.7-1.0 GiB) for about two seconds at
the end of the load in all three starts we logged, with nothing else running on the Spark; on a first start the
b12x kernel compile then took it down again. The recipe now uses vLLM's own loader and one b12x compile worker (`env: B12X_COMPILE_WORKERS=1`):
lowest free memory 17.1 GiB on the first start and 18.0 GiB on later starts, at about the same speed (JSON 64,
code 58, rewrite 60 tok/s; 68, 62 and 47 on 10-23). Starts take longer: 32 min the first time, 12 min after. `run-recipe.sh` now passes a recipe's
`env:` to one-Spark servers too. If you ran this recipe before, pull and restart it.

#### GLM-5.3-Flash FP4-Local on two Sparks with TensorFold

`llm/glm-5.3-flash-fp4-tensorfold-tp2` serves the same `nvidia/GLM-5.3-Flash-FP4-Local` weights as the vLLM
recipe with TensorFold 1.1.9's signed release binary, following TensorFold's own GLM recipe
([docs/recipes/glm-5.3-flash-cuda.md](https://github.com/ashhart/TensorFold/blob/v1.1.9/docs/recipes/glm-5.3-flash-cuda.md),
Apache-2.0). `images/tensorfold` downloads the release archive, checks its sha256 and the archive's own
`SHA256SUMS`, and puts it on NGC PyTorch (by digest) for CUDA 13, NCCL and verbs. `run-recipe.sh` gains
`engine: tensorfold` (both ranks get the same flags; `TF_GLM_RANK`, `TF_GLM_WORLD` and `NCCL_COMM_ID` place them)
and a `cpuset:` key. This recipe pins each rank to GB10's efficiency cores (0-4, 10-14), as TensorFold's runbook
advises, and reserves 17 GiB with a 147,456-token window, so 15+ GiB stays free on each Spark.

Measured from a clean start with the command below, one user, reasoning effort low, temperature 0.7, median of 5:
JSON 48.1, code 48.2, rewrite 44.4, explain 39.8, story 33.4 tok/s; the low point was 15.9 GiB free. Lab runs with
the same settings were 5-15% faster on most prompts (cause not found); there a 128k prompt read in 91 s and turn 2
came from TensorFold's prompt cache in about 1 s. Against the vLLM recipe on the same weights, one user is faster on
most prompts and four users are level.

```bash
WORKER=spark2 ./run-recipe.sh llm/glm-5.3-flash-fp4-tensorfold-tp2 --setup
```

### 2026-10-31

#### YOLO26 on video: Ultralytics with TensorRT, and DeepStream

Two recipes detect and track objects in video with `yolo26s.pt` from `Ultralytics/YOLO26` (the same file as
Ultralytics' GitHub release, sha256 `646f8bc3`). By default both run DeepStream's 1080p 30 FPS H.264 sample
clip (1443 frames); `-- --source out/<file>` takes your own video from `./out`. Both use TensorRT FP16: on the
Spark, INT8 is not faster than FP16 for YOLO26n, s and m at batch 1, and it loses 1.1 to 1.8 mAP on COCO val2017.

`vision/yolo26-tensorrt` exports the model to a TensorRT FP16 engine with Ultralytics 8.4.192 (TensorRT 11.2.1.2,
ModelOpt 0.45.0; 27 s on the first run, then cached in `./out/yolo26-tensorrt`) and runs the loop of
Ultralytics' tracking docs: read a frame, `model.track(persist=True)` with ByteTrack. One pass of the clip:
163.6 FPS for decode and tracking, 14.1 tracked objects per frame. It writes the clip with boxes and track IDs
as H.264. Its image copies the clip from the DeepStream image, so its `--setup` pulls that image too (31.8 GB).

`vision/yolo26-deepstream` runs N copies of the clip through one DeepStream 9.2 pipeline: NVDEC decode, one batch
of N frames for TensorRT FP16 (YOLO26's NMS-free head, read by our parser in `images/deepstream-yolo`), and NvSORT
tracking. It measures 60 s with no display, each stream as fast as it can, then writes one pass of the clip as an
N-tile mosaic with NVENC. The first run exports the ONNX on the CPU and builds the engine for N (about 30 s).

| streams | FPS per stream | in total | GPU | NVDEC |
|---|---|---|---|---|
| 8 | 74.1 | 593 | 93% | 36% |
| 16 | 33.4 | 535 | 96% | 34% |

At 16 streams the GPU is full and NVDEC is a third busy: on the Spark, compute is the limit, not video decoding.
YOLO26 and Ultralytics are AGPL-3.0.

```bash
./run-recipe.sh vision/yolo26-tensorrt --setup
./run-recipe.sh vision/yolo26-deepstream --setup
./run-recipe.sh vision/yolo26-deepstream -- --streams 8
```

### 2026-10-29

#### Ling-3.0-flash on one Spark (MXFP4) and on two (FP8), SGLang

`llm/ling-3.0-flash-mxfp4-sglang` runs `inclusionAI/Ling-3.0-flash-fp4` (70 GB: MXFP4 routed experts, block FP8 dense
layers) on one Spark; `llm/ling-3.0-flash-fp8-sglang-tp2` runs `inclusionAI/Ling-3.0-flash-fp8` (128.5 GB) at TP=2.
Both use MTP with 3 draft steps (the model's own NEXTN layer) and an online FP8 lm_head, the setup of NVIDIA's and
Ant Ling's DGX Spark guide (inclusionAI/ling-cookbook), with one change: that guide uses the humming MoE kernel, and
with it 4 of 14 to 7 of 8 answers to the same SVG prompt carried broken tokens in my tests (Chinese characters inside
the SVG namespace URL, lines cut short), on their branch and on SGLang main of 2026-10-29. The one-Spark recipe uses
the FlashInfer MXFP4 MoE kernel and the two-Spark one SGLang's default kernel for FP8: 0 of 8 broken on each.

`images/sglang-ling` is SGLang's nightly at 20621aa (the base of the inclusionAI branch) with that branch's one
commit: three files, fetched at the pinned commit and checked against their sha256. Two-Spark recipes with
`engine: sglang` start SGLang's ranks with `--dist-init-addr`; vLLM recipes are unchanged. `/metrics` is on.

Measured with the commands below, one user, thinking off, temperature 0.7, 300 tokens, best of 5:

| | JSON | code | rewrite | explain | story | translation | random words | four users |
|---|---|---|---|---|---|---|---|---|
| MXFP4, one Spark | 57.3 | 51.1 | 54.9 | 51.4 | 40.1 | 41.5 | 23.9 | 48.9 |
| FP8, two Sparks | 78.0 | 78.2 | 80.1 | 71.6 | 56.4 | 57.3 | 34.2 | 71.2 |

The draft helps on text it can predict and costs on text it cannot (random words). GPQA Diamond and IFEval with
thinking off: 68.2% and 84.0% for the one-Spark recipe; the FP8 checkpoint at TP=2 without the draft and the FP8
lm_head scored 65.7% and 84.5%. 28-29 GiB stay free on each Spark; the first start takes about 9 minutes on one
Spark and 14 on two, with the image copy.

```bash
./run-recipe.sh llm/ling-3.0-flash-mxfp4-sglang --setup
WORKER=spark2 ./run-recipe.sh llm/ling-3.0-flash-fp8-sglang-tp2 --setup
```

### 2026-10-28

#### Nanbeige4.3-33B NVFP4 with a DFlash2 draft

`llm/nanbeige4.3-33b-nvfp4-dflash2-vllm` runs `primitive-ai/Nanbeige4.3-33B-NVFP4` (22 GB) with
`ProCreations/Nanbeige4.3-33B-DFlash2` (3 layers, blocks of 8, made for SGLang) on the `images/vllm` image. vLLM loads
the draft as `DFlash2DraftModel` with `"method":"dflash"` and 7 draft tokens. The repo's `generation_config.json` has
no sampling values, so vLLM would sample at temperature 1.0; the recipe sets the model card's 0.6 and top_p 0.95 as
server defaults. 256k context, a 56 GiB KV cache, port 8000, model name `nanbeige`.

Measured with the command below, one user, thinking off, temperature 0.7, 300 tokens, best of 5: JSON 24.2 tok/s,
code 21.9, explain 16.5, rewrite 14.0, story 13.2, translation to Turkish 10.9. Without the draft every prompt type
runs at 11.3. On random-word prompts the draft gives nothing (11.0). 30 GiB stays free; the first start takes about
6 minutes.

```bash
./run-recipe.sh llm/nanbeige4.3-33b-nvfp4-dflash2-vllm --setup
```

### 2026-10-25

#### GLM-5.3-Flash FP4-Local on two Sparks

`llm/glm-5.3-flash-fp4-vllm-tp2` runs `nvidia/GLM-5.3-Flash-FP4-Local` with TP=2 and MTP 5, the command from NVIDIA's model card, on its own image `images/vllm-glm-flash` (the same eugr/spark-vllm-b12x digest with GLM's environment). It sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on both Sparks: without it free memory fell to 4 GiB right after the weights loaded, with it the low point was 12 GiB and 20 GiB stays free while serving. Other changes from the card: `--gpu-memory-utilization 0.80` with a 3G KV cache (302k tokens), 256k context, text only. Measured from a clean copy, thinking off: 33.4 tok/s for one user, 41.3 for two, 59.9 for four (the server limit); an 8k prompt reads in 3.6 s.

#### Two-Spark recipes: Qwen3.8-Flash-Next FP4-Local with TP=2

`run-recipe.sh` runs recipes with `sparks: 2` on two DGX Sparks: one vLLM tensor-parallel rank a Spark, the worker
first (headless), then the head with the API. It finds the QSFP link on each Spark (the RoCE devices that are up and
the head's address on them), passes them to NCCL, copies the image to the worker and downloads the model there during
`--setup`, and stops both with `--stop`. The containers get the RDMA devices and `IPC_LOCK`, not `--privileged`.
A recipe's `env:` line adds engine variables.

The first two-Spark recipe is `llm/qwen3.8-flash-next-fp4-vllm-tp2`, NVIDIA's vLLM cluster playbook command for
`nvidia/Qwen3.8-Flash-Next-FP4-Local` on the one-Spark recipe's image, with up to 32 images a request instead of 1.
Measured on two Sparks, one user, temperature 0.7, MTP 4, median of 5: JSON 98.0, code 95.0, rewrite 75.1,
explain 73.5, story 51.3 tok/s. The one-Spark recipe gives 62.4 and 58.0 on JSON and code. The collectives run over
RoCE on both HCAs.

### 2026-10-24

#### Recipes move into task folders; the quantization recipe becomes a server recipe

Recipes now sit in `recipes/llm`, `recipes/image`, `recipes/video` and `recipes/speech`, and run as
`./run-recipe.sh <task>/<name>` (for example `./run-recipe.sh llm/qwen3.8-flash-next-fp4-flare`).
LLM recipe names end in the engine: `ornith-1.5-122b-q4km` is now `llm/ornith-1.5-122b-q4km-llamacpp`,
`ornith-1.5-122b-nvfp4` is `llm/ornith-1.5-122b-nvfp4-vllm`, `nemotron-3.5-bolt` and
`nemotron-3.5-bolt-lilicorr` end in `-vllm`, and `qwen3.8-flash-next-fp4` is `llm/qwen3.8-flash-next-fp4-vllm`.
The tables gain a Sparks column.

The ModelOpt recipe that quantized Qwen3.8-27B is gone. In its place, `llm/qwen3.8-27b-nvfp4-bf16head-vllm`
downloads the finished checkpoint (`atakans/Qwen3.8-27B-NVFP4-BF16head`) and serves it on vLLM 0.30.0:
11.1 tok/s, one user, on every prompt type. A recipe without `build:` now pulls its published image.

#### Qwen3.8-Flash-Next FP4-Local on NVIDIA Flare

Added a server recipe for the same `nvidia/Qwen3.8-Flash-Next-FP4-Local` checkpoint on NVIDIA's Flare research
prototype (`flare-local-inference` 5f37bd1, built from source in `images/flare`). `--setup` exports a Flare
package once, then the server starts in under a minute. Measured on one Spark, one user, temperature 0.7,
MTP 5, median of 5: JSON 66.2, rewrite 49.4, code 45.8, explain 42.4, story 27.6 tok/s. The recipe caps Flare's
memory at 25 GiB below the total, so the KV cache (430k tokens) leaves 32 GiB free.

`run-recipe.sh` gains two recipe keys: `home: true` keeps an engine's home directory (signing key, trust store,
prepared package) in `./cache/<recipe>`, and `prepare:` runs a one-time step during `--setup`. In server args,
`{dev_key}` becomes the fingerprint of the locally generated Flare signing key.

### 2026-10-23

#### Qwen3.8-Flash-Next FP4-Local on vLLM, NVIDIA's DGX Spark command

Added a server recipe for `nvidia/Qwen3.8-Flash-Next-FP4-Local` (NVIDIA's QAD build: routed experts
NVFP4, attention MXFP8, 96 GiB) with the command from NVIDIA's model card: the community image the card
names (`eugr/spark-vllm-b12x`, pinned by digest to nightly-20261015, vLLM 8244d1c), the card's
environment and flags, MTP 4. Port 8000, model name `qwen3.8-flash-next`.

One user, thinking off, temperature 0.7, 300 tokens, median of 5 (`spec.py`): JSON 62.4 tok/s,
code 58.0, explain 46.5, rewrite 44.2, story 33.6. On random text, where the MTP draft rarely
matches, decode is 21.3 tok/s.

The first start compiles vLLM's, Triton's and b12x's kernels into `./cache/qwen3.8-flash-next-fp4`
and takes 17 min; later starts take about 5 min.

```bash
./run-recipe.sh qwen3.8-flash-next-fp4 --setup
```

`run-recipe.sh` takes a new key, `io_uring: true`: b12x reads the weights and the PLE table through
io_uring with locked buffers, which Docker's default seccomp profile blocks.

### 2026-10-22

#### FastH3-QAD-v2 on FastVideo: 10 s of video with sound

Added a recipe for `FastVideo/FastH3-QAD-v2` (an NVFP4 DiT trained with QAD, with its NVFP4 text
encoder, light video VAE and audio VAE) on FastVideo d4f1445, with FastVideo's own DGX Spark config
and the environment variables its header lists. It runs in the foreground and writes the MP4 and
FastVideo's stage log to `./out`.

By default it makes 10 s of 1344×768 video (243 frames) from a two-shot prompt with speech, rain and
music, seed 0: 489 s (8.1 min) with the kernels cached, of which 392 s of denoising (8 DiT
steps) and 96 s of video decoding. Peak memory 46.6 GiB allocated. The first run also compiles FlashInfer's FP4 kernels (about 3.5 min) into
`./cache/fasth3-qad`; later runs reuse them. `-- --ref` runs FastVideo's own request (832×480,
124 frames); `-- --prompt-file out/<file>` takes your prompt from `./out`.

```bash
./run-recipe.sh fasth3-qad --setup
```

#### Drama 3 on SGLang-Omni: text to speech

Added a server recipe for `fishaudio/drama-3` (35B MoE, 3B active) on SGLang-Omni 22d4ace, built for
the GB10: upstream's Dockerfile without its amd64-only kernel cache, with OpenFst built from source
for arm64. The first start compiles FlashInfer's SM121 kernels into `./cache/drama-3`.

`scripts/drama-tts.py` sends a sentence and a paragraph to `/v1/audio/speech`, one at a time:
5.2 s of speech in 4.8 s (1.07× real time) and 30.4 s in 27.3 s (1.11×). The wav files go to `./out`.

SGLang's default memory share (0.70) gave the KV cache 47 GiB and left 1 GiB free; the recipe sets
`--tts_engine.gpu_memory_fraction 0.45`, and about 42 GiB stays available.

```bash
./run-recipe.sh drama-3 --setup
python3 scripts/drama-tts.py
```

`run-recipe.sh` now keeps FlashInfer's JIT kernels per recipe in `./cache/<recipe>` (`cache: true`)
and applies `memory` to script recipes too.

#### Nemotron 3.5 Bolt on vLLM, with and without NVIDIA's draft

Added two server recipes for `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB` (74B MoE, 9B active,
native 2-bit QAD, 23 GiB) with NVIDIA's flags, text only. Port 8000, model name `bolt`.

Without the draft: 29 tok/s decode, one user. With the LiLiCorr draft (DFlash, 7 tokens),
temperature 0, 300 tokens: code 94 tok/s, JSON 93, rewrite 104, story 48. Translation to Turkish
is slower with the draft (26 tok/s), because the draft is accepted less often.

```bash
./run-recipe.sh nemotron-3.5-bolt --setup
./run-recipe.sh nemotron-3.5-bolt-lilicorr --setup
```

#### FLUX 3 Klein on ComfyUI, BF16 and NVFP4

Added a ComfyUI server recipe with BFL's own files (`flux-3-image-klein-comfy`): BF16 and NVFP4
in one server, on NVIDIA's PyTorch for the GB10. Open `http://127.0.0.1:8000` for the UI.

`scripts/klein-bench.py` makes 24 images (2 formats, 1 and 4 MP, 3 prompts, 2 seeds, 16 steps)
through the API with BFL's text-to-image graph. Median time per image:

| | 1 MP | 4 MP |
|---|---|---|
| BF16 | 10.6 s | 55.9 s |
| NVFP4 | 7.2 s | 44.1 s |

Only the linear layers are 4-bit in NVFP4; attention stays BF16, so the gain is smaller at 4 MP.
NVFP4 keeps the scene but not every detail of the BF16 image.

```bash
./run-recipe.sh flux-3-klein --setup
python3 scripts/klein-bench.py
```

`run-recipe.sh` now takes a draft model (`draft`, `draft_revision`) and the engine's own
listen flags (`serve`) in a recipe.

### 2026-10-21

#### Ornith-1.5-122B NVFP4 on vLLM

Added a server recipe for the lab's own NVFP4 build (ModelOpt, 78 GB), text only, on vLLM
nightly 77154ca. Same API as the Q4_K_M recipe: port 8000, model name `ornith`.

One user, warm: 26.5 tok/s decode, prefill about 2,450 tok/s (a 7.6k-token prompt in 3.0 s;
Q4_K_M on llama.cpp: about 790 tok/s).
vLLM reserves about 110 GiB for weights, FP8 KV cache and graphs; the container is capped at 112g.
Quality with thinking off, against the Q4_K_M build on the same questions: GPQA Diamond 70.2%
(Q4_K_M 74.2%, difference within noise), IFEval prompt-strict 82.0% (Q4_K_M 76.5%, +5.5,
95% CI +0.5 to +10.5).

Server recipes now run with `--ipc host`, which vLLM needs for its shared memory.

```bash
./run-recipe.sh ornith-1.5-122b-nvfp4 --setup
```

### 2026-10-20

#### Ornith-1.5-122B on one Spark, llama.cpp built for GB10

Added a server recipe for Ornith-1.5-122B-A10B (released today, MIT) with the lab's own Q4_K_M GGUF
(76 GB). It serves an OpenAI-compatible API on port 8000, bound to 127.0.0.1 unless you set `HOST`.

One user, warm: 28.2 tok/s decode, prefill about 790 tok/s (a 6.7k-token prompt in 8.5 s), about 80 GiB in use.
(Corrected 2026-10-21: this line first said an 8k-token prompt; the benchmark had cut the prompts to ~6.7k.)
GPQA Diamond 74.2% with thinking off (simple-evals format, 198 questions, 95% CI 67.7 to 79.8).
An independent run on the lab's API with thinking on reported 85.5.

The prebuilt llama.cpp CUDA image (CUDA 12.8, compiled up to sm_120) decoded this model at
1.8 tok/s on the GB10, with the GPU mostly idle. The recipe builds llama.cpp v0.7.0 with CUDA 13
for sm_121 instead; which of those changes matters most was not isolated. It also loads the weights
without mmap (one copy in unified memory) and turns off auto-fit, which reads page cache
as used memory and moves the layers to the CPU.

```bash
./run-recipe.sh ornith-1.5-122b-q4km --setup
```

#### Qwen3.8-27B NVFP4 quantization with ModelOpt

Added a recipe that makes an NVFP4 checkpoint on one Spark with NVIDIA ModelOpt 0.47.0:
MLP in NVFP4, attention in FP8, `lm_head` and embeddings in BF16, Local-Hessian calibration.

Calibration takes about 50 min; the export is 22 GiB. Against BF16 on WikiText-2 it loses
2.2% perplexity (KLD 0.0295, top-1 agreement 91.1%). NVIDIA's own NVFP4 of the same model
loses 2.9% (KLD 0.0398, 88.7%). The result is on Hugging Face as
`atakans/Qwen3.8-27B-NVFP4-BF16head`.

Calibration downloads two datasets, so log in with `hf auth login` first.

```bash
./run-recipe.sh qwen3.8-27b-nvfp4-quant --setup
```

### 2026-10-19

#### Qwen-Image 2.1, base and Turbo

Added diffusers recipes for both checkpoints, BF16 as released.

At 2048×2048 a step takes 6.3 s on both, because they are the same 7B transformer.
Turbo needs 8 steps (55.5 s per image), base needs 40 (257 s). Peak memory is
56.6 GiB on both, in the untiled VAE decode. Loading takes about 4 min.

```bash
./run-recipe.sh qwen-image-2.1-turbo --setup
./run-recipe.sh qwen-image-2.1-base --setup
```
