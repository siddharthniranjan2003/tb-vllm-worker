# Custom RunPod serverless worker for nanonets/Nanonets-OCR2-3B.
# Bases on the official vLLM OpenAI image so the vLLM version is guaranteed,
# then adds a small RunPod serverless handler that proxies jobs to the
# in-container vLLM OpenAI server on 127.0.0.1:8000.
#
# ---------------------------------------------------------------------------
# DO NOT UPGRADE vLLM PAST v0.10.2. Pinned deliberately.
# ---------------------------------------------------------------------------
# Nanonets-OCR2-3B is a Qwen2.5-VL-3B-Instruct fine-tune (config.json declares
# Qwen2_5_VLForConditionalGeneration). vLLM >= 0.11 regressed Qwen2.5-VL
# decoding: the model emits a stream of "!" (token id 0 — i.e. NaN logits
# collapsing under argmax) instead of text. Upstream: vllm-project/vllm#27775
# and #14126. v0.9.2 / v0.10.1 / v0.10.2 are the known-good versions.
#
# This is corroborated externally — HuggingFace's uv-scripts/ocr collection
# ships a Nanonets-OCR2-3B recipe pinned to a v0.10.2 image with the same
# rationale, after trying >=0.15.1 and reverting.
#
# Confirmed the hard way here (2026-07-17/18): we bumped to v0.25.1 to get
# Blackwell (SM120) kernels after RunPod's scheduler started force-assigning
# this account's workers to "RTX PRO 6000 Blackwell MIG 1g.24gb" (on which
# v0.9.2 has no kernels and hangs at init forever). v0.25.1 booted but
# returned pure "!!!!" garbage; so did v0.24.0. Reproduced on BOTH Blackwell
# and real Ampere A40, and on text-only prompts with no image at all — so it
# is a decode regression, not a hardware or vision-encoder problem. Ruled out
# individually: --enforce-eager on/off, sampling params (temperature,
# repetition_penalty), image DPI / prompt-token budget, and KV/prefix cache
# reuse (fresh worker, first-ever request).
#
# The Blackwell hang is instead solved at the infra layer: the endpoint runs
# the 24GB tier (AMPERE_24: A5000/3090/L4) with the "RTX PRO 6000 MIG 1g.24gb"
# spec UNCHECKED in the RunPod console (endpoint -> Advanced -> Enabled GPU
# types). That opt-out is console-only — no API field exists for it — and it is
# required: gpuPoolIds/explicit GPU names alone do NOT exclude the MIG slice.
# We never needed Blackwell — it was only ever forced on us by the scheduler.
#
# If you ever must run this on Blackwell: there is NO publicly confirmed
# vLLM version that serves this model correctly on SM120. v0.15-0.20 are
# known bad, v0.24/v0.25 confirmed bad here; v0.13/v0.14/v0.21-v0.23 are
# untested. Verify OCR output on a real invoice before trusting any bump.
FROM vllm/vllm-openai:v0.9.2

RUN pip install --no-cache-dir runpod requests
RUN python3 -c "from huggingface_hub import snapshot_download; snapshot_download('nanonets/Nanonets-OCR2-3B')"

WORKDIR /app
COPY handler.py /app/handler.py

# Override the base image's vLLM entrypoint; we launch vLLM ourselves from handler.py.
ENTRYPOINT []
CMD ["python3", "/app/handler.py"]
