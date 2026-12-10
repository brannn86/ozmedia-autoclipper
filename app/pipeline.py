"""Clip pipeline: download -> transcribe (Groq Whisper) -> pick clips (LLM) -> render (ffmpeg)."""
import json
import math
import os
import subprocess
import time
from pathlib import Path

import httpx

STT_PROVIDER = os.getenv("STT_PROVIDER", "openai")  # openai (Groq or any OpenAI-compatible) | elevenlabs
STT_BASE_URL = os.getenv("STT_BASE_URL", "https://api.groq.com/openai/v1")
STT_API_KEY = os.getenv("STT_API_KEY", "")
STT_MODEL = os.getenv("STT_MODEL", "scribe_v2" if STT_PROVIDER == "elevenlabs" else "whisper-large-v3-turbo")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")  # anthropic | openai (any OpenAI-compatible router)
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "claude-opus-5-5")
FFMPEG_THREADS = os.getenv("FFMPEG_THREADS", "2")
YTDLP_COOKIES = os.getenv("YTDLP_COOKIES", "")
CHUNK_SECONDS = 1800  # 30 min of 16kHz mono 32kbps mp3 is ~7MB, under Groq's upload cap
NICE = ["nice", "-n", "15"]  # the VPS also serves the radio stream; renders must yield to it


def run(cmd, cwd=None):
    p = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True)
    if p.returncode != 0:
        name = Path(str(cmd[len(NICE)] if cmd[0] == "nice" else cmd[0])).name
        raise RuntimeError(f"{name} failed: {p.stderr.strip()[-800:]}")
    return p.stdout


def duration(path):
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path]).strip())


def download(url, work: Path) -> Path:
    cmd = ["yt-dlp", "--no-playlist", "-f", "bv*[height<=1080]+ba/b[height<=1080]/b",
           "--merge-output-format", "mp4", "-o", work / "source.%(ext)s", url]
    if YTDLP_COOKIES:
        cmd[1:1] = ["--cookies", YTDLP_COOKIES]
    run(NICE + cmd)
    return next(work.glob("source.*"))


def _post_retry(url, **kw):
    for attempt in range(4):
        r = httpx.post(url, timeout=600, **kw)
        if r.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
            if r.status_code >= 400:
                raise RuntimeError(f"{url} -> {r.status_code}: {r.text[:500]}")
            return r.json()
        time.sleep(int(r.headers.get("retry-after", 0) or 0) or 5 * (attempt + 1))


def transcribe(src: Path, work: Path, language=""):
    """Returns (words, segments), timestamps in seconds of the source."""
    words, segments = [], []
    total = duration(src)
    for i in range(math.ceil(total / CHUNK_SECONDS)):
        offset = i * CHUNK_SECONDS
        audio = work / f"audio{i}.mp3"
        run(NICE + ["ffmpeg", "-y", "-ss", offset, "-t", CHUNK_SECONDS, "-i", src,
                    "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k", audio])
        with open(audio, "rb") as f:
            files = {"file": (audio.name, f, "audio/mpeg")}
            if STT_PROVIDER == "elevenlabs":
                data = {"model_id": STT_MODEL, "timestamps_granularity": "word", "tag_audio_events": "true"}
                if language:
                    data["language_code"] = language
                res = _post_retry("https://api.elevenlabs.io/v1/speech-to-text",
                                  headers={"xi-api-key": STT_API_KEY}, data=data, files=files)
                res = {"words": [{"word": w["text"], "start": w["start"], "end": w["end"], "event": w["type"] == "audio_event"}
                                 for w in res.get("words", [])
                                 if w.get("type") in ("word", "audio_event") and w.get("start") is not None]}
            else:
                data = {"model": STT_MODEL, "response_format": "verbose_json",
                        "timestamp_granularities[]": ["word", "segment"]}
                if language:
                    data["language"] = language
                res = _post_retry(f"{STT_BASE_URL}/audio/transcriptions",
                                  headers={"Authorization": f"Bearer {STT_API_KEY}"}, data=data, files=files)
        audio.unlink()
        tokens = [{"word": w["word"].strip(), "start": w["start"] + offset, "end": w["end"] + offset,
                   "event": w.get("event", False)} for w in res.get("words", []) if w["word"].strip()]
        # sound tags like (laughter) go to the LLM transcript, never into captions
        words += [{k: t[k] for k in ("word", "start", "end")} for t in tokens if not t["event"]]
        segments += ([{"start": s["start"] + offset, "end": s["end"] + offset, "text": s["text"].strip()}
                      for s in res["segments"]] if res.get("segments") else segments_from_words(tokens))
    return words, segments


def segments_from_words(words, max_len=15.0):
    """Sentence-ish lines for the LLM when the STT returns only words: split on punctuation, pauses or length."""
    segs, cur = [], []
    for w in words:
        if cur and (w["start"] - cur[-1]["end"] > 1.0 or w["end"] - cur[0]["start"] > max_len):
            segs.append(cur)
            cur = []
        cur.append(w)
        if w["word"][-1] in ".?!":
            segs.append(cur)
            cur = []
    if cur:
        segs.append(cur)
    return [{"start": g[0]["start"], "end": g[-1]["end"], "text": " ".join(x["word"] for x in g)} for g in segs]


def call_llm(system, user):
    if LLM_PROVIDER == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=LLM_API_KEY or None)
        kw = {}
        if LLM_MODEL in {"claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5"}:
            kw = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        msg = client.beta.messages.create(model=LLM_MODEL, max_tokens=16000, system=system,
                                          messages=[{"role": "user", "content": user}], **kw)
        if msg.stop_reason == "refusal":
            raise RuntimeError("The model declined this request.")
        return "".join(b.text for b in msg.content if b.type == "text")
    res = _post_retry(f"{LLM_BASE_URL}/chat/completions",
                      headers={"Authorization": f"Bearer {LLM_API_KEY}"},
                      json={"model": LLM_MODEL, "messages": [{"role": "system", "content": system},
                                                             {"role": "user", "content": user}]})
    return res["choices"][0]["message"]["content"]


SYSTEM_PROMPT = Path(__file__).parent / "system_prompt.md"  # house style; edit freely, read on every job


def pick_clips(segments, words, prompt, n, min_s, max_s, total):
    transcript = "\n".join(f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in segments)
    user = (f"Transcript with timestamps in seconds:\n<transcript>\n{transcript}\n</transcript>\n\n"
            f"Editor's brief: {prompt or 'Find the most engaging, viral-worthy moments.'}\n\n"
            f"Pick the {n} best clips, each between {min_s} and {max_s} seconds long, best first, not overlapping.\n"
            "Write title, hook and reason in the same language as the transcript. Reply with JSON only.\n"
            'Return exactly: {"clips":[{"start":12.3,"end":58.1,"title":"short catchy title",'
            '"hook":"on-screen hook text, max 8 words","reason":"why this works"}]}')
    text = call_llm(SYSTEM_PROMPT.read_text(), user)
    try:
        clips = json.loads(text[text.find("{"): text.rfind("}") + 1])["clips"]
    except (ValueError, KeyError) as e:
        raise RuntimeError(f"LLM returned unparseable output: {text[:300]}") from e
    return fix_clips(clips, words, n, min_s, max_s, total)


def fix_clips(clips, words, n, min_s, max_s, total):
    """Clamp to the video, snap to word boundaries, enforce max length, drop junk."""
    out = []
    for c in clips:
        try:
            start, end = max(0.0, float(c["start"])), min(total, float(c["end"]))
        except (KeyError, TypeError, ValueError):
            continue
        if words:
            start = min(words, key=lambda w: abs(w["start"] - start))["start"]
            end = min(start + max_s, end)
            ends = [w["end"] for w in words if start < w["end"] <= end + 0.5]
            end = min(ends[-1] if ends else end, start + max_s)
        end = min(end, start + max_s)
        if end - start < max(3, min_s * 0.5):
            continue
        out.append({"start": round(start, 2), "end": round(end + 0.15, 2),
                    "title": str(c.get("title", ""))[:120], "hook": str(c.get("hook", ""))[:80],
                    "reason": str(c.get("reason", ""))[:400]})
    return out[:n]


def ass_color(hex_color):
    h = hex_color.lstrip("#")
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}".upper()


def make_ass(words, start, end, w, h, font, highlight, hook=""):
    """Word-by-word karaoke captions (3 words per line, current word highlighted) and an optional hook box on top."""
    size = round(h * (0.055 if h > w else 0.06))
    hsize, vert = round(h * (0.032 if h > w else 0.05)), h > w
    head = (f"[Script Info]\nScriptType: v4.00+\nPlayResX: {w}\nPlayResY: {h}\n\n[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, BackColour, Bold, "
            "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV\n"
            f"Style: Default,{font},{size},&H00FFFFFF,&H00000000,&H80000000,-1,1,{max(3, size // 14)},0,2,60,60,"
            f"{round(h * (0.22 if h > w else 0.08))}\n"
            # opaque box in the brand color, below the logo, inside the safe top area
            f"Style: Hook,{font},{hsize},&H00111111,{ass_color(highlight)},&H00000000,-1,3,{hsize // 3},0,8,"
            f"{round(w * 0.1)},{round(w * 0.1)},{round(h * (0.13 if vert else 0.08))}\n\n[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    ts = lambda t: f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"
    ws = [x for x in words if x["start"] >= start - 0.05 and x["end"] <= end + 0.3]
    groups, cur = [], []
    for x in ws:
        if cur and (len(cur) == 3 or x["start"] - cur[-1]["end"] > 0.6):
            groups.append(cur)
            cur = []
        cur.append(x)
    if cur:
        groups.append(cur)
    lines = []
    col = ass_color(highlight)
    for g in groups:
        for i, x in enumerate(g):
            a = x["start"] - start
            b = (g[i + 1]["start"] if i + 1 < len(g) else x["end"]) - start
            text = " ".join(f"{{\\c{col}}}{y['word'].upper()}{{\\c&H00FFFFFF}}" if j == i else y["word"].upper()
                            for j, y in enumerate(g))
            lines.append(f"Dialogue: 0,{ts(max(0, a))},{ts(max(a + 0.05, b))},Default,,0,0,0,,{text}")
    hook = " ".join(hook.replace("{", "(").replace("}", ")").split())
    if hook:
        lines.append(f"Dialogue: 1,{ts(0)},{ts(end - start)},Hook,,0,0,0,,{hook}")
    return head + "\n".join(lines) + "\n"


def render(src, clip, words, out: Path, aspect, captions, kit, hook=""):
    src = Path(src).resolve()  # ffmpeg runs with cwd=job dir below
    w, h = (1080, 1920) if aspect == "9:16" else (1920, 1080)
    start, end = clip["start"], clip["end"]
    chain = [f"scale={w}:{h}:force_original_aspect_ratio=increase", f"crop={w}:{h}", "setsar=1"]
    if captions or hook:
        ass = out.with_suffix(".ass")
        font = (kit or {}).get("font_family") or "Montserrat"
        ass.write_text(make_ass(words if captions else [], start, end, w, h, font,
                                (kit or {}).get("color") or "#FFD400", hook))
        fonts = f":fontsdir={kit['dir']}" if kit and kit.get("font_family") else ""
        chain.append(f"subtitles={ass.name}{fonts}")  # relative name: avoids filter-path escaping
    inputs = ["-ss", start, "-t", round(end - start, 2), "-i", src]
    graph = f"[0:v]{','.join(chain)}[out]"
    if kit and kit.get("logo"):
        inputs += ["-i", kit["logo"]]
        m = round(w * 0.04)
        graph = graph[:-5] + f"[v];[1:v]scale={round(w * 0.16)}:-1[l];[v][l]overlay=W-w-{m}:{m}[out]"
    run(NICE + ["ffmpeg", "-y", *inputs, "-filter_complex", graph, "-map", "[out]", "-map", "0:a?",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-c:a", "aac", "-b:a", "128k",
                "-movflags", "+faststart", "-threads", FFMPEG_THREADS, out.name], cwd=out.parent)
