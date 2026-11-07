# Demo container (T6.2). Build from the repo root:
#   docker build -f app/Dockerfile -t cgan-polymer-demo .
# Run against a local serving bundle (offline):
#   docker run --rm -p 7860:7860 -v "$PWD/artifacts/bundle:/home/user/app/artifacts/bundle:ro" \
#     cgan-polymer-demo python app/app.py --source local
# On a Hugging Face Space it pulls the model repo named by the CGAN_MODEL_REPO variable.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba

# Spaces run the container as uid 1000; everything the app writes lives under its home.
RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app

COPY app/requirements.txt app/requirements.txt
RUN pip install -r app/requirements.txt

# The package itself, without its training-only dependencies (wandb, datasets, tqdm).
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-deps .

COPY --chown=user configs/ configs/
COPY --chown=user app/ app/
RUN mkdir -p artifacts && chown user artifacts

USER user
EXPOSE 7860
CMD ["python", "app/app.py", "--config", "configs/default.yaml"]
