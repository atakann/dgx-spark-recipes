# PATCHED image. vLLM for Baidu's ERNIE-5.5-Flash-Preview on DGX Spark: the official vLLM image (commit 5df63a7, arm64), pinned by
# digest, plus Baidu's vLLM-ERNIE plugin at ba322a5 with one file changed so the model starts on compute capability 12:
#   attention.py  HCA layers use vLLM's DeepseekV4FlashInferSM120Attention; DSA layers use a FlashInfer SM120 sparse
#                 MLA impl that passes the per-head attention sink (heads padded to 8 for prefill, sink -inf on the pad).
#                 The plugin's DSA path asks for FLASHMLA_SPARSE, which has no sm_12x build.
# No weights inside.
FROM vllm/vllm-openai@sha256:6ff5ff0ddf3658d2c2d677dac5ca2d4726ce0156b4371166d918181b210bd4bc
ADD https://github.com/baidu/vLLM-ERNIE.git#ba322a5634f91d3e6f96ae711df72ddaf3c38b6e /opt/vllm-ernie
RUN pip install --no-deps --no-cache-dir /opt/vllm-ernie && python3 -c "import vllm, vllm_ernie; print(vllm.__version__)"
COPY attention.py /usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/nvidia/attention.py
ENV CUTE_DSL_ARCH=sm_121a VLLM_WORKER_MULTIPROC_METHOD=spawn
# vLLM, Triton and FlashInfer keep their compile caches under $HOME/.cache; with "cache: true"
# that is ./cache/<recipe>, so only the first start compiles
ENV HOME=/cache
ENTRYPOINT ["vllm", "serve"]
