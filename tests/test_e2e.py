"""End-to-end with STT and LLM stubbed: upload -> queue -> render real clips with captions + brand kit."""
import glob
import json
import os
import subprocess

os.environ["RUN_WORKER"] = "0"


def test_full_job(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.environ["DATA_DIR"] = "data"  # relative, like the default: caught a render cwd bug
    from fastapi.testclient import TestClient
    from app import main, pipeline

    video = tmp_path / "long.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30", "-f", "lavfi",
                    "-i", "sine=frequency=440", "-t", "90", "-c:v", "libx264", "-preset", "ultrafast",
                    "-c:a", "aac", "-shortest", video], check=True, capture_output=True)
    logo = tmp_path / "logo.png"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=red:size=300x100", "-frames:v", "1", logo],
                   check=True, capture_output=True)

    words = [{"word": f"w{i}", "start": i * 0.5, "end": i * 0.5 + 0.4} for i in range(170)]
    segs = [{"start": i * 5.0, "end": i * 5.0 + 5, "text": "hello"} for i in range(17)]
    monkeypatch.setattr(pipeline, "transcribe", lambda *a: (words, segs))
    monkeypatch.setattr(pipeline, "call_llm", lambda s, u: 'Sure! {"clips":['
                        '{"start":10.2,"end":31,"title":"A","hook":"h","reason":"r"},'
                        '{"start":40,"end":200,"title":"B","hook":"h","reason":"r"},'
                        '{"start":"bad"}]}')

    c = TestClient(main.app)
    fonts = glob.glob("/usr/share/fonts/**/*.ttf", recursive=True)
    files = {"logo": ("logo.png", open(logo, "rb"), "image/png")}
    if fonts:
        files["font"] = ("f.ttf", open(fonts[0], "rb"), "font/ttf")
    kit = c.post("/api/brandkits", data={"name": "OZ", "color": "#00FF88"}, files=files).json()
    assert kit["id"] and (not fonts or kit["font_family"])

    assert c.post("/api/jobs", data={"url": "x", "num_clips": 3}).status_code == 400  # file and url missing/invalid mix
    job = c.post("/api/jobs", files={"file": ("long.mp4", open(video, "rb"), "video/mp4")},
                 data={"num_clips": 3, "min_seconds": 10, "max_seconds": 25, "aspect": "9:16",
                       "brandkit_id": kit["id"], "prompt": "best bits"}).json()
    row = main.db().execute("SELECT * FROM jobs WHERE id=?", (job["id"],)).fetchone()
    main.process(row["id"], json.loads(row["params"]))

    clips = json.loads(main.db().execute("SELECT clips FROM jobs WHERE id=?", (job["id"],)).fetchone()[0])
    assert len(clips) == 2  # bad clip dropped
    assert all(c_["end"] - c_["start"] <= 25.2 for c_ in clips)  # max length enforced
    assert clips[0]["start"] == 10.0  # snapped to a word start
    for c_ in clips:
        r = c.get(f"/files/{job['id']}/{c_['file']}")
        assert r.status_code == 200
        dims = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                               "stream=width,height", "-of", "csv=p=0", tmp_path / "data/jobs" / job["id"] / c_["file"]],
                              capture_output=True, text=True).stdout.strip()
        assert dims == "1080,1920"
    assert c.get(f"/files/{job['id']}/clips.zip").status_code == 200
    ass = (tmp_path / "data/jobs" / job["id"] / "clip1.ass").read_text()
    assert "Style: Hook," in ass and ",Hook,,0,0,0,,h" in ass  # hook box rendered by default

    # retry reuses source + transcript: transcribe must not be called again
    monkeypatch.setattr(pipeline, "transcribe", lambda *a: (_ for _ in ()).throw(AssertionError("re-transcribed")))
    assert c.post(f"/api/jobs/{job['id']}/retry").status_code == 200
    main.process(row["id"], json.loads(row["params"]))
    assert c.get(f"/files/{job['id']}/transcript.json").status_code == 404  # only clips are served
    assert c.get(f"/files/..%2F..%2Fapp.db/x").status_code == 404


def test_segments_from_words():
    from app.pipeline import segments_from_words
    ws = [{"word": t, "start": i, "end": i + 0.5} for i, t in enumerate(["Hi", "there.", "How", "are"])]
    ws.append({"word": "you?", "start": 10, "end": 10.5})  # long pause before
    segs = segments_from_words(ws)
    assert [s["text"] for s in segs] == ["Hi there.", "How are", "you?"]
    assert segs[0]["start"] == 0 and segs[0]["end"] == 1.5


def test_elevenlabs_sound_tags(tmp_path, monkeypatch):
    from app import pipeline
    audio = tmp_path / "a.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine", "-t", "2", audio], check=True, capture_output=True)
    monkeypatch.setattr(pipeline, "STT_PROVIDER", "elevenlabs")
    monkeypatch.setattr(pipeline, "_post_retry", lambda url, **kw: {"words": [
        {"text": "Lucu", "start": 0.1, "end": 0.4, "type": "word"},
        {"text": " ", "start": 0.4, "end": 0.5, "type": "spacing"},
        {"text": "(laughter)", "start": 0.5, "end": 1.2, "type": "audio_event"},
        {"text": "banget.", "start": 1.3, "end": 1.6, "type": "word"}]})
    words, segs = pipeline.transcribe(audio, tmp_path)
    assert [w["word"] for w in words] == ["Lucu", "banget."]  # no tag in captions
    assert segs[0]["text"] == "Lucu (laughter) banget."  # tag visible to the LLM
