# ExLlamaV3 1.7.3 (cfb17699) built for the GB10 (sm_121) in NGC PyTorch 26.07 (by digest), with TabbyAPI (9c601088)
# as its OpenAI-compatible server. No weights inside. TabbyAPI imports uvloop on any Linux, but its pyproject lists it
# for x86_64 only, so it is added here.
# Note: a CUTLASS DSL module that ExLlamaV3 loads reads sys.argv for "-diagnostic"; a short flag that starts with
# "-h" (convert.py's "-hb") makes it print help and exit, so pass long flags.
FROM nvcr.io/nvidia/pytorch@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c
ARG EXL3=cfb17699ac7a32108e6c60dd87b1c8b38c35e6e2
ARG TABBY=9c601088440e225979cc217473a767878beb024b
ENV TORCH_CUDA_ARCH_LIST=12.1 MAX_JOBS=8
RUN mkdir -p /opt/exllamav3 && curl -fsSL https://github.com/turboderp-org/exllamav3/archive/$EXL3.tar.gz \
    | tar -xz --strip-components=1 -C /opt/exllamav3 \
 && pip install --no-cache-dir tokenizers rich typing_extensions safetensors ninja pillow pyyaml marisa_trie pydantic \
      "llguidance>=1.7.0" \
 && cd /opt/exllamav3 && pip install --no-cache-dir --no-build-isolation --no-deps . \
 && python3 -c "import exllamav3, exllamav3_ext, importlib.metadata as m; print('exllamav3', m.version('exllamav3'))"
RUN mkdir -p /opt/tabbyapi && curl -fsSL https://github.com/theroyallab/tabbyAPI/archive/$TABBY.tar.gz \
    | tar -xz --strip-components=1 -C /opt/tabbyapi \
 && pip install --no-cache-dir "fastapi-slim>=0.115" "pydantic>=2.11,<3" ruamel.yaml rich "uvicorn>=0.28.1" "jinja2>=3.1.0" \
      loguru "sse-starlette>=2.2.0" packaging "tokenizers>=0.21.0" numpy aiofiles aiohttp async_lru \
      "huggingface_hub>=0.32" psutil "httptools>=0.5.0" pillow requests setuptools uvloop
WORKDIR /opt/tabbyapi
ENTRYPOINT ["python3", "main.py"]
