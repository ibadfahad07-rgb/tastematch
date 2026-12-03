"""TasteMatch — a local website that learns your Spotify taste and checks new songs against it."""
import copy
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

import audio
import sources
from engine import DEFAULT_BLEND, KEYS, Profile, feature_meta

ROOT = Path(__file__).parent
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
LIB_FILE = DATA / "library.json"
HIST_FILE = DATA / "history.json"
CACHE_FILE = DATA / "meta_cache.json"

lock = threading.RLock()


def _load(path, default):
    try:
        return json.loads(path.read_text())
    except Exception:
        return default


def _save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


lib = _load(LIB_FILE, {"tracks": {}, "weights": {}})
history = _load(HIST_FILE, [])
meta_cache = _load(CACHE_FILE, {"albums": {}, "artists": {}})
lib_version = 0
job = {"running": False, "phase": "idle", "done": 0, "total": 0, "message": "", "started": None}
_profile_cache = {"key": None, "profile": None}


def save_lib():
    global lib_version
    with lock:
        lib_version += 1
        _save(LIB_FILE, lib)


def profile():
    with lock:
        key = lib_version
        if _profile_cache["key"] != key:
            _profile_cache["profile"] = Profile(
                copy.deepcopy(list(lib["tracks"].values())), lib["weights"], lib.get("blend", DEFAULT_BLEND))
            _profile_cache["key"] = key
        return _profile_cache["profile"]


# ---------- fetching sound data for one song ----------

def fetch_audio(t):
    """Find the song's 30s clip on Deezer and measure it. Updates t in place."""
    dz = sources.deezer_track(t.get("isrc", ""), t.get("name", ""), t.get("artist", ""))
    if not dz:
        t["audio"] = False
        t["audio_error"] = "not found on Deezer"
        return t
    t["deezer_id"] = dz.get("id")
    t["cover"] = (dz.get("album") or {}).get("cover_medium", "")
    t["preview"] = dz.get("preview", "")
    t["name"] = t.get("name") or dz.get("title", "")
    t["artist"] = t.get("artist") or (dz.get("artist") or {}).get("name", "")
    try:
        feats = audio.analyze_bytes(sources.download(dz["preview"]))
        t.setdefault("features", {}).update(feats)
        t["audio"] = True
        t.pop("audio_error", None)
    except Exception as e:  # noqa: BLE001
        t["audio"] = False
        t["audio_error"] = str(e)[:120]
    return t


def fetch_meta(t):
    """Genres, artists and related artists. Leaves t without meta if the lookup failed, so it's retried."""
    try:
        m = sources.song_meta(t.get("deezer_id"), t.get("artist", ""), meta_cache)
        if m is not None:
            t["meta"] = m
    except Exception:  # noqa: BLE001
        pass
    return t


def fetch_all(work, ids):
    """Run work on private copies in parallel, then swap the results in (safe to save meanwhile)."""
    with lock:
        copies = [copy.deepcopy(lib["tracks"][i]) for i in ids]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, t in enumerate(pool.map(work, copies), 1):
            with lock:
                lib["tracks"][t["id"]] = t
            job["done"] = n
            if n % 20 == 0:
                save_lib()
    save_lib()


def run_import(new_tracks):
    try:
        with lock:
            for t in new_tracks:
                cur = lib["tracks"].get(t["id"])
                if cur is None:
                    lib["tracks"][t["id"]] = {**t, "features": {}}
                else:
                    for k in ("name", "artist", "isrc"):
                        cur[k] = cur.get(k) or t.get(k, "")
            ids = [t["id"] for t in new_tracks]

        # 1) Spotify-style features from ReccoBeats
        need = [i for i in ids if lib["tracks"][i].get("recco") is None]
        job.update(phase="Getting energy, mood, tempo… (ReccoBeats)", done=0, total=len(need))
        for s in range(0, len(need), 40):
            chunk = need[s:s + 40]
            info, feats = sources.recco_info(chunk)
            with lock:
                for i in chunk:
                    t = lib["tracks"][i]
                    if i in info:
                        for k, v in info[i].items():
                            t[k] = t.get(k) or v
                    if i in feats:
                        t["features"].update(feats[i])
                        t["recco"] = True
                    else:
                        t["recco"] = False
            job["done"] = min(s + 40, len(need))
            save_lib()

        # 2) Bass & sound measurements from Deezer clips
        need = [i for i in ids if lib["tracks"][i].get("audio") is None]
        job.update(phase="Measuring bass and sound from 30s clips (Deezer)", done=0, total=len(need))
        fetch_all(fetch_audio, need)

        # 3) Genres and similar artists
        need = [i for i in ids if not lib["tracks"][i].get("meta")]
        job.update(phase="Getting genres and similar artists (Deezer)", done=0, total=len(need))
        fetch_all(fetch_meta, need)
        with lock:
            _save(CACHE_FILE, meta_cache)
        job.update(phase="done", message=f"Imported {len(ids)} songs.")
    except Exception as e:  # noqa: BLE001
        job.update(phase="error", message=str(e))
    finally:
        job["running"] = False


# ---------- web app ----------

app = FastAPI(title="TasteMatch")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/state")
def state():
    with lock:
        tr = list(lib["tracks"].values())
        return {
            "count": len(tr),
            "with_vibe": sum(1 for t in tr if t.get("recco")),
            "with_audio": sum(1 for t in tr if t.get("audio")),
            "job": job,
            "features": feature_meta(),
            "weights": lib["weights"],
            "blend": lib.get("blend", DEFAULT_BLEND),
            "with_meta": sum(1 for t in tr if t.get("meta")),
        }


@app.post("/api/import")
async def import_file(file: UploadFile = File(...)):
    if job["running"]:
        raise HTTPException(409, "An import is already running.")
    tracks = sources.parse_library_file(file.filename or "", await file.read())
    if not tracks:
        raise HTTPException(400, "Couldn't find any Spotify songs in that file. Use the CSV from Exportify.")
    job.update(running=True, phase="starting", done=0, total=len(tracks), message="", started=time.time())
    threading.Thread(target=run_import, args=(tracks,), daemon=True).start()
    return {"found": len(tracks)}


@app.post("/api/retry")
def retry():
    """Retry songs whose data couldn't be fetched last time."""
    if job["running"]:
        raise HTTPException(409, "An import is already running.")
    with lock:
        redo = []
        for t in lib["tracks"].values():
            if t.get("audio") is False or t.get("recco") is False or not t.get("meta"):
                if t.get("audio") is False:
                    t["audio"] = None
                    t.pop("meta", None)
                if t.get("recco") is False:
                    t["recco"] = None
                redo.append({"id": t["id"], "name": t.get("name", ""), "artist": t.get("artist", ""),
                             "isrc": t.get("isrc", "")})
    job.update(running=True, phase="starting", done=0, total=len(redo), message="", started=time.time())
    threading.Thread(target=run_import, args=(redo,), daemon=True).start()
    return {"retrying": len(redo)}


@app.get("/api/profile")
def get_profile():
    p = profile()
    return {"n": len(p.tracks), "features": p.summary()}


@app.get("/api/library")
def get_library():
    with lock:
        return [{k: t.get(k) for k in ("id", "name", "artist", "cover", "recco", "audio", "audio_error")}
                for t in lib["tracks"].values()]


class Weights(BaseModel):
    weights: dict[str, float]


@app.post("/api/weights")
def set_weights(w: Weights):
    with lock:
        lib["weights"] = {k: max(0.0, min(3.0, float(v))) for k, v in w.weights.items() if k in KEYS}
    save_lib()
    return {"ok": True}


class Blend(BaseModel):
    blend: float


@app.post("/api/blend")
def set_blend(b: Blend):
    with lock:
        lib["blend"] = max(0.0, min(1.0, b.blend))
    save_lib()
    return {"ok": True}


class Check(BaseModel):
    query: str


@app.post("/api/check")
def check(c: Check):
    p = profile()
    if len(p.tracks) < 20:
        raise HTTPException(400, "Import your liked songs first (need at least 20 analysed songs).")
    q = c.query.strip()
    sid = sources.spotify_id(q)
    t = {"id": sid or f"q:{q}", "name": "", "artist": "", "isrc": "", "features": {}}
    if sid:
        info, feats = sources.recco_info([sid])
        t.update(info.get(sid, {}))
        t["features"].update(feats.get(sid, {}))
    else:
        dz = sources.deezer_search(q)
        if not dz:
            raise HTTPException(404, "Couldn't find that song. Try pasting a Spotify link.")
        t.update(name=dz.get("title", ""), artist=(dz.get("artist") or {}).get("name", ""), isrc=dz.get("isrc", ""))
    fetch_audio(t)
    fetch_meta(t)
    if not t["features"]:
        raise HTTPException(404, "Couldn't get any sound data for that song.")
    result = p.score(t["features"], t.get("meta"))
    result["song"] = {k: t.get(k) for k in ("id", "name", "artist", "cover", "deezer_id", "preview")}
    result["sources"] = {"vibe": bool(sid and any(k in t["features"] for k in sources.RECCO_KEYS)),
                         "audio": bool(t.get("audio")), "meta": bool(t.get("meta"))}
    result["already_liked"] = bool(sid and sid in lib["tracks"])
    with lock:
        history.insert(0, {"time": time.time(), "song": result["song"], "match": result["match"],
                           "verdict": result["verdict"], "track": t})
        del history[50:]
        _save(HIST_FILE, history)
    return result


@app.get("/api/history")
def get_history():
    return [{k: h[k] for k in ("time", "song", "match", "verdict")} for h in history]


class Add(BaseModel):
    id: str


@app.post("/api/like")
def like(a: Add):
    """Add a checked song to your profile (e.g. you listened and loved it)."""
    for h in history:
        if h["track"]["id"] == a.id:
            with lock:
                lib["tracks"][a.id] = h["track"]
            save_lib()
            return {"ok": True}
    raise HTTPException(404, "Song not found in recent checks.")


if __name__ == "__main__":
    import uvicorn
    import webbrowser

    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:8765")).start()
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
