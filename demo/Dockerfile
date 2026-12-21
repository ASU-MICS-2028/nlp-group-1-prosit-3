# The demo page for the class Coolify server; the six models run on Modal (demo/modal_models.py).
# Build from the repo root: docker build -f demo/Dockerfile .   Needs MODELS_URL and MODELS_KEY at run time.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY demo/requirements-page.txt demo/
RUN pip install --no-cache-dir -r demo/requirements-page.txt
COPY common common
COPY demo/app.py demo/
COPY eval/results eval/results
RUN useradd --uid 1000 app
USER app
ENV PORT=7860 GRADIO_ANALYTICS_ENABLED=False
EXPOSE 7860
CMD ["python", "-m", "demo.app"]
