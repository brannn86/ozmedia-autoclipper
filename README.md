# OZ Autoclipper

Long video (upload or link) → Groq Whisper transcript → LLM picks the best moments → ffmpeg renders
9:16 or 16:9 clips with word-by-word captions and optional brand kit (logo, highlight color, font).
Jobs run one at a time in a queue; files are deleted after 48h.

## Run locally
    uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements.txt
    cp .env.example .env   # fill in keys
    set -a; . ./.env; set +a; .venv/bin/uvicorn app.main:app --reload
Needs ffmpeg + yt-dlp on PATH. Tests: `.venv/bin/python -m pytest tests` (AI calls stubbed).

## Deploy (VPS)
    rsync -a --exclude .venv --exclude data ./ root@VPS:/opt/autoclipper/
    cd /opt/autoclipper && cp .env.example .env && nano .env
    systemctl enable --now docker && docker compose up -d --build
Then add `deploy/nginx-tools.ozmedianet.com.conf` to the site in aaPanel and issue SSL there.
