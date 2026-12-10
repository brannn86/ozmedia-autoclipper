"""Web app + single background worker. Jobs run one at a time (queue) to keep the VPS responsive."""
import base64
import json
import os
import re
import secrets
import shutil
import sqlite3
import subprocess
import threading
import time
import traceback
import uuid
import zipfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response

from . import pipeline

DATA = Path(os.getenv("DATA_DIR", "data"))
JOBS, KITS = DATA / "jobs", DATA / "brandkits"
RETENTION_HOURS = float(os.getenv("RETENTION_HOURS", "48"))
APP_USER, APP_PASSWORD = os.getenv("APP_USER", "clipper"), os.getenv("APP_PASSWORD", "")
STATIC = Path(__file__).parent / "static"
for d in (JOBS, KITS):
    d.mkdir(parents=True, exist_ok=True)

app = FastAPI()


def db():
    con = sqlite3.connect(DATA / "app.db", timeout=30)
    con.row_factory = sqlite3.Row
    return con


with db() as con:
    con.execute("""CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, created REAL, status TEXT,
                   stage TEXT, error TEXT, params TEXT, clips TEXT)""")
    con.execute("UPDATE jobs SET status='queued', stage='requeued after restart' WHERE status='running'")


def update(job_id, **kw):
    with db() as con:
        con.execute(f"UPDATE jobs SET {', '.join(f'{k}=?' for k in kw)} WHERE id=?", [*kw.values(), job_id])


@app.middleware("http")
async def basic_auth(request: Request, call_next):
    if APP_PASSWORD:
        try:
            user, _, pw = base64.b64decode(request.headers.get("authorization", "")[6:]).decode().partition(":")
        except Exception:
            user = pw = ""
        if not (secrets.compare_digest(user, APP_USER) and secrets.compare_digest(pw, APP_PASSWORD)):
            return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="autoclipper"'})
    return await call_next(request)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


# ---------- brand kits ----------

def load_kit(kit_id):
    p = KITS / re.sub(r"[^a-z0-9]", "", kit_id or "") / "kit.json"
    return json.loads(p.read_text()) if kit_id and p.exists() else None


@app.get("/api/brandkits")
def list_kits():
    kits = [json.loads(p.read_text()) for p in KITS.glob("*/kit.json")]
    return sorted(kits, key=lambda k: k["name"].lower())


@app.post("/api/brandkits")
def create_kit(name: str = Form(...), color: str = Form("#FFD400"),
               logo: UploadFile | None = File(None), font: UploadFile | None = File(None)):
    if not re.fullmatch(r"#[0-9A-Fa-f]{6}", color):
        raise HTTPException(400, "color must look like #FFD400")
    kit_id = uuid.uuid4().hex[:12]
    d = KITS / kit_id
    d.mkdir()
    kit = {"id": kit_id, "name": name.strip()[:60] or "Untitled", "color": color, "dir": str(d.resolve())}
    if logo and logo.filename:
        if not logo.filename.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
            raise HTTPException(400, "logo must be png/jpg/webp")
        kit["logo"] = str((d / ("logo" + Path(logo.filename).suffix.lower())).resolve())
        with open(kit["logo"], "wb") as f:
            shutil.copyfileobj(logo.file, f)
    if font and font.filename:
        if not font.filename.lower().endswith((".ttf", ".otf")):
            raise HTTPException(400, "font must be .ttf or .otf")
        fp = d / ("font" + Path(font.filename).suffix.lower())
        with open(fp, "wb") as f:
            shutil.copyfileobj(font.file, f)
        fam = subprocess.run(["fc-scan", "--format", "%{family[0]}", fp], capture_output=True, text=True).stdout.strip()
        if not fam:
            shutil.rmtree(d)
            raise HTTPException(400, "could not read that font file")
        kit["font_family"] = fam
    (d / "kit.json").write_text(json.dumps(kit))
    return kit


@app.delete("/api/brandkits/{kit_id}")
def delete_kit(kit_id: str):
    if load_kit(kit_id):
        shutil.rmtree(KITS / kit_id)
    return {"ok": True}


# ---------- jobs ----------

@app.post("/api/jobs")
def create_job(file: UploadFile | None = File(None), url: str = Form(""), prompt: str = Form(""),
               num_clips: int = Form(5), min_seconds: int = Form(20), max_seconds: int = Form(60),
               aspect: str = Form("9:16"), captions: bool = Form(True), hook_text: bool = Form(True), brandkit_id: str = Form(""),
               language: str = Form("")):
    has_file = bool(file and file.filename)
    if has_file == bool(url.strip()):
        raise HTTPException(400, "give either a file or a URL")
    if url and not re.match(r"https?://", url.strip()):
        raise HTTPException(400, "URL must start with http(s)://")
    if aspect not in ("9:16", "16:9"):
        raise HTTPException(400, "aspect must be 9:16 or 16:9")
    if not (1 <= num_clips <= 20 and 5 <= min_seconds <= max_seconds <= 180):
        raise HTTPException(400, "1-20 clips, 5-180 seconds, min <= max")
    if brandkit_id and not load_kit(brandkit_id):
        raise HTTPException(400, "unknown brand kit")
    job_id = uuid.uuid4().hex[:12]
    work = JOBS / job_id
    work.mkdir()
    if has_file:
        with open(work / ("source" + (Path(file.filename).suffix.lower() or ".mp4")), "wb") as f:
            shutil.copyfileobj(file.file, f, 4 << 20)
    params = {"url": url.strip(), "filename": file.filename if has_file else "", "prompt": prompt.strip()[:2000],
              "num_clips": num_clips, "min_seconds": min_seconds, "max_seconds": max_seconds, "aspect": aspect,
              "captions": captions, "hook_text": hook_text, "brandkit_id": brandkit_id, "language": language.strip()[:5]}
    with db() as con:
        con.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?)",
                    (job_id, time.time(), "queued", "waiting", "", json.dumps(params), "[]"))
    return {"id": job_id}


def job_dict(r):
    return {**dict(r), "params": json.loads(r["params"]), "clips": json.loads(r["clips"])}


@app.get("/api/jobs")
def list_jobs():
    with db() as con:
        return [job_dict(r) for r in con.execute("SELECT * FROM jobs ORDER BY created DESC LIMIT 50")]


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    update(job_id, status="failed", stage="failed", error="cancelled")  # a running job stops before its next clip render
    return {"ok": True}


@app.post("/api/jobs/{job_id}/retry")
def retry_job(job_id: str):
    update(job_id, status="queued", stage="waiting", error="", clips="[]")
    return {"ok": True}


@app.get("/files/{job_id}/{name}")
def get_file(job_id: str, name: str):
    p = JOBS / Path(job_id).name / Path(name).name
    if not re.fullmatch(r"(clip\d+\.mp4|clips\.zip)", p.name) or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, filename=p.name)


# ---------- worker ----------

def process(job_id, params):
    work = JOBS / job_id
    kit = load_kit(params["brandkit_id"])
    src = next(work.glob("source.*"), None)  # reused on retry
    if not src:
        update(job_id, stage="downloading video")
        src = pipeline.download(params["url"], work)
    total = pipeline.duration(src)
    transcript = work / "transcript.json"
    if transcript.exists():  # retry: don't pay for transcription twice
        t = json.loads(transcript.read_text())
        words, segments = t["words"], t["segments"]
    else:
        update(job_id, stage=f"transcribing {round(total / 60)} min of audio")
        words, segments = pipeline.transcribe(src, work, params["language"])
        if not segments:
            raise RuntimeError("no speech found in the video")
        transcript.write_text(json.dumps({"words": words, "segments": segments}))
    update(job_id, stage="AI is picking the best moments")
    clips = pipeline.pick_clips(segments, words, params["prompt"], params["num_clips"],
                                params["min_seconds"], params["max_seconds"], total)
    if not clips:
        raise RuntimeError("the AI found no usable clips; try a different prompt or clip length")
    for i, clip in enumerate(clips, 1):
        with db() as con:
            if con.execute("SELECT error FROM jobs WHERE id=?", (job_id,)).fetchone()[0] == "cancelled":
                raise RuntimeError("cancelled")
        update(job_id, stage=f"rendering clip {i}/{len(clips)}")
        clip["file"] = f"clip{i}.mp4"
        pipeline.render(src, clip, words, work / clip["file"], params["aspect"], params["captions"], kit,
                        clip["hook"] if params.get("hook_text", True) else "")
        update(job_id, clips=json.dumps(clips[:i]))
    with zipfile.ZipFile(work / "clips.zip", "w", zipfile.ZIP_STORED) as z:
        for c in clips:
            z.write(work / c["file"], c["file"])


def cleanup():
    cutoff = time.time() - RETENTION_HOURS * 3600
    with db() as con:
        old = [r[0] for r in con.execute("SELECT id FROM jobs WHERE created < ?", (cutoff,))]
        con.execute("DELETE FROM jobs WHERE created < ?", (cutoff,))
    for job_id in old:
        shutil.rmtree(JOBS / job_id, ignore_errors=True)


def worker():
    last_cleanup = 0
    while True:
        if time.time() - last_cleanup > 3600:
            cleanup()
            last_cleanup = time.time()
        with db() as con:
            row = con.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created LIMIT 1").fetchone()
            if row:
                con.execute("UPDATE jobs SET status='running' WHERE id=?", (row["id"],))
        if not row:
            time.sleep(2)
            continue
        try:
            process(row["id"], json.loads(row["params"]))
            update(row["id"], status="done", stage="done")
        except Exception as e:
            traceback.print_exc()
            update(row["id"], status="failed", stage="failed", error=str(e)[:1000])


if os.getenv("RUN_WORKER", "1") == "1":
    threading.Thread(target=worker, daemon=True).start()
