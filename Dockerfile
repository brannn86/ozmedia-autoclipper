FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg fontconfig fonts-montserrat fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
# yt-dlp needs a JS runtime for YouTube
COPY --from=denoland/deno:bin /deno /usr/local/bin/deno
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
ENV DATA_DIR=/data
# update yt-dlp on every start: YouTube breaks old versions often
CMD pip install -q -U "yt-dlp[default]" ; exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers
