# CPU-only serving image (PRD FR-7.5). Model weights, raw data and the Hugging Face cache are mounted
# by docker-compose.yml, never baked in. Ollama (D1) runs on the host.
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 JAVA_HOME=/usr/lib/jvm/default-java

# JRE: VnCoreNLP word segmentation (D2). curl: fetch its model files.
RUN apt-get update && apt-get install -y --no-install-recommends default-jre-headless curl \
    && rm -rf /var/lib/apt/lists/* && test -d "$JAVA_HOME"
WORKDIR /app

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
# lime / underthesea / pytest are only for analysis and tests
RUN grep -vE "^(lime|underthesea|pytest)" requirements.txt > /tmp/req.txt && pip install --no-cache-dir -r /tmp/req.txt

# Word segmenter only: py_vncorenlp's own downloader shells out to wget and fetches unused models.
RUN B=https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master && D=tools/vncorenlp \
    && mkdir -p $D/models/wordsegmenter $D/models/dep $D/models/ner $D/models/postagger \
    && curl -fsSL -o $D/VnCoreNLP-1.2.jar $B/VnCoreNLP-1.2.jar \
    && curl -fsSL -o $D/models/wordsegmenter/vi-vocab $B/models/wordsegmenter/vi-vocab \
    && curl -fsSL -o $D/models/wordsegmenter/wordsegmenter.rdr $B/models/wordsegmenter/wordsegmenter.rdr

COPY src/ src/
COPY configs/ configs/
COPY data/policies/ data/policies/
COPY runs/ runs/
EXPOSE 8000 7860
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
