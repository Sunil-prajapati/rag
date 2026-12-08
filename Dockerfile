# The API in a container. Build and start everything with:
#   docker compose up -d --build
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1

WORKDIR /srv

# The CPU build of PyTorch. The default Linux build includes large GPU libraries.
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

# Packages before code, so a code change does not reinstall them
COPY requirements.txt .
RUN pip install -r requirements.txt

# Do not run as the administrator (root) user
RUN useradd --create-home app \
    && mkdir -p /home/app/.cache/huggingface /srv/data \
    && chown -R app:app /home/app /srv/data

COPY app app
COPY db db
USER app
EXPOSE 8000

# Create the tables if needed, then serve. 0.0.0.0 is inside the container only;
# docker-compose.yml publishes the port to this computer alone.
CMD ["sh", "-c", "python -m app.init_db && exec uvicorn app.api:app --host 0.0.0.0 --port 8000"]
