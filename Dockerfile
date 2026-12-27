FROM python:3.11-slim

# opencv-python-headless a besoin de libglib ; libgl1 pour opencv-python (installé par anomalib)
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /code

COPY requirements-app.txt requirements.txt requirements-protocol.txt ./
RUN pip install --no-cache-dir -r requirements-app.txt

# docker compose build --build-arg INSTALL_PATCHCORE=true  -> ajoute torch CPU + anomalib (lourd)
ARG INSTALL_PATCHCORE=false
RUN if [ "$INSTALL_PATCHCORE" = "true" ]; then pip install --no-cache-dir -r requirements.txt; fi
# Mode « protocol » (modèles du protocole commun, results/protocol monté en volume).
ARG INSTALL_PROTOCOL=false
RUN if [ "$INSTALL_PROTOCOL" = "true" ]; then pip install --no-cache-dir -r requirements-protocol.txt; fi

COPY src ./src
COPY app ./app
COPY docs/HYPOTHESES.md ./docs/HYPOTHESES.md

ENV PYTHONPATH=/code \
    MODEL_BACKEND=mock \
    STATE_DIR=/code/app_state

EXPOSE 8000
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
