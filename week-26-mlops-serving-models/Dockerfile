# Day 177: the Adult income model as a container image.
# GitHub Actions builds it (.github/workflows/serve-container.yml) from a build folder that
# "python day177_exercise.py --stage FOLDER" fills: this file, requirements-serve.txt, and app/
# holding only the seven files the server needs, at the same paths as in the repository.

# An exact Python version, and the digest of that image, so every rebuild starts from the same bytes.
FROM python:3.11.17-slim-bookworm@sha256:f06d01d4ba3f8ad5af45a3ec87df19c1d317d8e8961edc0fabda61811af6f7cf

# No .pyc files; output not buffered, so "docker logs" shows it at once; the BLAS thread count Days 174 to 176 used.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=4

WORKDIR /app

# Dependencies first: this layer is rebuilt only when the requirements change, not when the code does.
COPY requirements-serve.txt .
RUN pip install --no-cache-dir --disable-pip-version-check --root-user-action=ignore --require-hashes -r requirements-serve.txt

# An ordinary user to run the server, so the process has no root rights inside the container.
RUN useradd --create-home --uid 10001 app

# The code and the model last: they change most often.
COPY app/ /app/

USER app
EXPOSE 8000

# Docker marks the container unhealthy if /health stops answering. --start-interval: how often to check during the
# start period (Docker's default there is 5 s, which kept a first draft "starting" for 5.45 s after it could answer).
HEALTHCHECK --interval=2s --timeout=2s --start-period=5s --start-interval=1s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=1)"]

# Exec form, no shell: Python is process 1 and receives docker stop's SIGTERM itself. -I: isolated mode.
CMD ["python", "-I", "week-26-mlops-serving-models/day177_exercise.py", "--serve", "--host", "0.0.0.0", "--port", "8000"]
