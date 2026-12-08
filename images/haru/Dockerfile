# Haru (higurashi-ai, full-duplex speech) on vLLM 0.32.0 + vLLM-Omni 0.32.0 with Haru's own haru_vllm plugin, arm64.
# Base: vLLM's official 0.32.0 arm64 image by digest; torch, FlashInfer and numpy stay at the base image's versions.
# Built by run-recipe.sh --setup as dgx-spark-recipes/haru:91b2450
FROM vllm/vllm-openai@sha256:6ff5ff0ddf3658d2c2d677dac5ca2d4726ce0156b4371166d918181b210bd4bc
ARG HARU_SHA=91b2450779f1afdf1a877d7e3ff08c519ab50995
RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg pkg-config libopus-dev && rm -rf /var/lib/apt/lists/*
RUN git init -q /opt/haru && cd /opt/haru && git remote add origin https://github.com/higurashi-ai/Haru.git \
    && git fetch -q --depth 1 origin ${HARU_SHA} && git checkout -q FETCH_HEAD
# sphn (Opus for the web demo) has no arm64 wheel: it builds from source against the system libopus
RUN export CMAKE_POLICY_VERSION_MINIMUM=3.5 && python3 -m pip freeze | grep -i -E "^(torch|torchvision|torchaudio|vllm|triton|numpy|flashinfer[a-z-]*)==" > /opt/constraints.txt \
    && cat /opt/constraints.txt \
    && (uv pip install --system -c /opt/constraints.txt vllm-omni==0.32.0 -e /opt/haru/haru -e /opt/haru/haru_vllm \
        || python3 -m pip install -c /opt/constraints.txt vllm-omni==0.32.0 -e /opt/haru/haru -e /opt/haru/haru_vllm) \
    && python3 -c "import torch, vllm, vllm_omni, haru, haru_vllm; print(torch.__version__, vllm.__version__, torch.cuda.is_available())"
