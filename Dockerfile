# Dockerfile — containerises the Streamlit app.
#
# WHY slim over alpine: chromadb and its native deps (onnxruntime, sqlite)
# ship manylinux wheels that install cleanly on Debian-based images; alpine's
# musl libc would force slow, fragile source builds.
FROM python:3.11-slim

# Never write .pyc files, never buffer stdout — logs stream in real time,
# which matters when watching the container during a demo.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies in their own layer, BEFORE copying the source code.
# WHY: Docker caches layers top-down. Code changes daily; requirements change
# rarely. This ordering means a code edit rebuilds in seconds instead of
# re-downloading every wheel.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Now the application code (respects .dockerignore).
COPY . .

EXPOSE 8501

# Healthcheck against Streamlit's built-in liveness endpoint, so
# `docker ps` / compose can report the app as healthy rather than just "up".
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

# address=0.0.0.0 is required inside a container — Streamlit's default
# localhost bind would be unreachable from the host.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
