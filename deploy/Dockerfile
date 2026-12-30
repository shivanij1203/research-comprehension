# Hugging Face Docker Space for Lemma, uploads only.
FROM python:3.12-slim

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# CPU-only torch: the default Linux wheel brings CUDA and is several GB.
RUN pip install --no-cache-dir torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user deploy/requirements-space.txt requirements-space.txt
RUN pip install --no-cache-dir -r requirements-space.txt

USER user
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    HOST=0.0.0.0 \
    PORT=7860 \
    PUBLIC_DEPLOY=1 \
    UPLOADS_ONLY=1 \
    DAILY_BUDGET_USD=2 \
    QUESTIONS_PER_HOUR=30 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false

# Download the embedding model at build time so the first visitor doesn't wait for it.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

COPY --chown=user . .
EXPOSE 7860
CMD ["python", "-m", "app.server"]
