# LoopDVR (Intellindust AI Lab, Apache-2.0) next to Ultralytics YOLO26 on NVIDIA's PyTorch for the GB10:
# the ultralytics/ultralytics:latest-nvidia-arm64 image of 2026-10-29 (NGC PyTorch 26.08, torch 2.14).
# LoopDVR is plain PyTorch (no CUDA extensions), so it runs on this torch as it is.
FROM ultralytics/ultralytics@sha256:97baf8bf16742e6be7bfba5239bbe3b1ffbccf8d8fb434d54282ce15ddc466f7
# OpenCV here cannot write H.264; ffmpeg converts its MPEG-4 output so the video plays anywhere
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
# The test clip: DeepStream's 1080p 30 FPS H.264 sample (1443 frames), as in vision/yolo26-tensorrt
COPY --from=ghcr.io/nvidia/deepstream@sha256:87014f626496737dc888eb80d5de9baf5a37c834033cabfbbcc50139c7183251 \
    /opt/nvidia/deepstream/deepstream/samples/streams/sample_1080p_h264.mp4 /opt/samples/
# LoopDVR source at a pinned commit, and the LoopSeg-X checkpoint from the authors' weights release,
# checked against the release's sha256. The checkpoint loads with torch.load(weights_only=True).
ADD https://github.com/Intellindust-AI-Lab/LoopDVR.git#60fb9e66f9214e8ea41f85e9062807a042242692 /opt/loopdvr
ADD --checksum=sha256:7e6c4bef9805e896e386cf9c862aee1ca81962eb7a9e9bbac10882fe2b5a8c4f \
    https://github.com/Siruuui/LoopDVR_Weights/releases/download/v1.0/loopseg-x.pth /opt/loopdvr/weights/
RUN chmod -R a+rX /opt/loopdvr
# the recipe runs as your user, offline, with nothing to install at run time
ENV YOLO_AUTOINSTALL=false YOLO_OFFLINE=true
# The script runs as /run.py; PYTHONSAFEPATH keeps / off the path (see images/ultralytics)
ENV PYTHONSAFEPATH=1
