# The one image that neural jobs and encoder packages share: PyTorch with CUDA, transformers and
# sentence-transformers. Built with the network, as mlteam wrote the requirements; see packages.py.
FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
COPY neural-requirements.txt /neural-requirements.txt
# The cache lets a build that lost its connection go on from the wheels it has.
RUN --mount=type=cache,target=/pip-cache \
    python -m pip install --cache-dir=/pip-cache --retries=20 --root-user-action=ignore pip==26.3.1 \
    && python -m pip install --require-hashes --only-binary=:all: --no-compile --cache-dir=/pip-cache \
        --retries=20 --resume-retries=20 --disable-pip-version-check --root-user-action=ignore \
        --progress-bar=off --requirement=/neural-requirements.txt
# Jobs have no network and a read-only disk. Libraries keep their caches in /tmp, and look for
# models only where the code says, in the model cache at /models. transformers would also download
# compiled code from the Hub when a model starts to train; that is off.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp XDG_CACHE_HOME=/tmp/cache \
    HF_HOME=/tmp/cache/huggingface HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false USE_HUB_KERNELS=NO
