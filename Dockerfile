# Custom RunPod serverless worker for nanonets/Nanonets-OCR2-3B.
# Originally pinned to vLLM 0.9.2 (the version proven to serve this model
# correctly — 0.15-0.20 hang/crash/garbage). Bases on the official vLLM
# OpenAI image so the vLLM version is guaranteed, then adds a small RunPod
# serverless handler that proxies jobs to the in-container vLLM OpenAI
# server on 127.0.0.1:8000.
#
# Bumped to v0.25.1 (from v0.9.2): RunPod started scheduling this account's
# workers onto Blackwell-generation GPUs (SM120, e.g. "RTX PRO 6000
# Blackwell MIG"). v0.9.2's bundled PyTorch/vLLM CUDA kernels predate
# Blackwell and hang forever trying to initialize on that hardware (RunPod
# then silently retries, which looks like an endless "initializing" state
# from the outside) — confirmed live 2026-07-17 alongside the identical
# issue on the sibling MiniCPM worker, which was fixed the same way.
# v0.25.1 has Blackwell kernels and was verified end-to-end (real invoice
# image -> correct OCR text, not garbage) on this same model class
# (MiniCPM-V) before applying the same bump here; re-verify output quality
# for Nanonets-OCR2-3B specifically after this deploys, given the prior
# 0.15-0.20 regression note above.
FROM vllm/vllm-openai:v0.25.1

RUN pip install --no-cache-dir runpod requests
RUN python3 -c "from huggingface_hub import snapshot_download; snapshot_download('nanonets/Nanonets-OCR2-3B')"

# Model is baked into the image above. Without this, vLLM's
# --trust-remote-code path still calls out to the Hub on every worker boot
# to check for updated remote-code files; if that call hangs (HF
# unreachable/slow from the host), the worker sits in "initializing"
# forever with no crash and no unhealthy signal. Offline mode forces the
# local cache. (Matches the fix already applied to the MiniCPM worker.)
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

WORKDIR /app
COPY handler.py /app/handler.py

# Override the base image's vLLM entrypoint; we launch vLLM ourselves from handler.py.
ENTRYPOINT []
CMD ["python3", "/app/handler.py"]
