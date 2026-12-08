# Isolated job runner image for validation profiles.
# Jobs run as an unprivileged user with no network, a read-only source mount,
# read-only model weights and a single writable output directory.
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements.txt /tmp/requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision==0.29.2+cpu \
 && pip install -r /tmp/requirements.txt \
 && useradd --uid 10001 --create-home runner
USER 10001:10001
WORKDIR /work
