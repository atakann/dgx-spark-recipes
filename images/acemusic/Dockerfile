# ACE Music V1 Flash on DGX Spark: vLLM's nightly arm64 image (pinned by digest) for its torch 2.14 + cu132 with sm_121
# kernels and vLLM 0.35 (the language model runs on vLLM), ACE Music's code at d51f48d9 and the package's own
# dependencies at the versions in its uv.lock. No weights inside.
FROM vllm/vllm-openai@sha256:88e0b17b1e873f6a14b69af9977a8ccf7da3e1ed8910c4f15b74b0cde4c308e4
ARG ACE=d51f48d9be1702b4ce6c01e91276eb4918281b09
RUN mkdir -p /opt/acemusic && curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/archive/$ACE.tar.gz \
    | tar -xz --strip-components=1 -C /opt/acemusic
RUN pip install --no-cache-dir scipy==1.18.1 soundfile==0.14.0 tinytag==2.3.2 loguru==0.8.0 py3langid==0.3.0 \
      flash-linear-attention==0.6.0 fla-core==0.6.0 compressed-tensors==0.17.0 \
 && pip install --no-cache-dir --no-deps -e /opt/acemusic \
 && python3 -c "import torch, vllm, acemusic; print(torch.__version__, vllm.__version__)" \
 && ln -sf /usr/bin/python3 /usr/local/bin/python
ENTRYPOINT []
