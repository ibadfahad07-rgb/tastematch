"""Where the data comes from: ReccoBeats (Spotify-style features) and Deezer (30s audio clips)."""
import csv
import io
import json
import re
import threading
import time
import unicodedata

import httpx

RECCO = "https://api.reccobeats.com/v1"
DEEZER = "https://api.deezer.com"
UA = {"User-Agent": "TasteMatch/1.0 (personal use)"}

client = httpx.Client(headers=UA, timeout=20, follow_redirects=True)

ID_RE = re.compile(r"(?:spotify:track:|open\.spotify\.com/(?:[\w-]+/)?track/)([A-Za-z0-9]{22})")


_gate = threading.Lock()
_last = [0.0]


def _get(url, params=None, tries=5):
    for i in range(tries):
        if url.startswith(DEEZER):  # Deezer allows 50 calls per 5 seconds
            with _gate:
                time.sleep(max(0.0, 0.12 - (time.time() - _last[0])))
                _last[0] = time.time()
        try:
            r = client.get(url, params=params)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 * (i + 1))
                continue
            # Deezer reports "quota exceeded" with a normal 200 status.
            if url.startswith(DEEZER) and r.json().get("error", {}).get("code") == 4:
                time.sleep(2 * (i + 1))
                continue
            return r
        except (httpx.HTTPError, ValueError):
            time.sleep(2 * (i + 1))
    return None


# ---------- Spotify links ----------

def spotify_id(text: str):
    """Pull a Spotify track ID out of a link, URI or bare ID. Follows spotify.link short links."""
    text = (text or "").strip()
    m = ID_RE.search(text)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9]{22}", text):
        return text
    if "spotify.link" in text or "spotify.app.link" in text:
        r = _get(text)
        if r is not None:
            m = ID_RE.search(str(r.url)) or ID_RE.search(r.text)
            if m:
                return m.group(1)
    return None


# ---------- Importing liked songs ----------

def parse_library_file(name: str, data: bytes):
    """Read an Exportify CSV, or YourLibrary.json from Spotify's account data download."""
    text = data.decode("utf-8-sig", errors="replace")
    tracks = []
    if name.lower().endswith(".json"):
        obj = json.loads(text)
        items = obj.get("tracks", obj) if isinstance(obj, dict) else obj
        for t in items:
            sid = spotify_id(t.get("uri", "") or t.get("trackUri", ""))
            if sid:
                tracks.append({"id": sid, "name": t.get("track") or t.get("trackName", ""),
                               "artist": t.get("artist") or t.get("artistName", ""), "isrc": ""})
    else:
        reader = csv.DictReader(io.StringIO(text))
        for row in reader:
            low = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            sid = None
            for v in low.values():
                sid = spotify_id(v)
                if sid:
                    break
            if not sid:
                continue
            tracks.append({
                "id": sid,
                "name": low.get("track name") or low.get("name") or "",
                "artist": low.get("artist name(s)") or low.get("artist name") or low.get("artist") or "",
                "isrc": low.get("isrc", ""),
            })
    seen, out = set(), []
    for t in tracks:
        if t["id"] not in seen:
            seen.add(t["id"])
            out.append(t)
    return out


# ---------- ReccoBeats ----------

RECCO_KEYS = ["energy", "danceability", "valence", "acousticness", "instrumentalness",
              "speechiness", "liveness", "loudness", "tempo"]


def _sid_from_href(href):
    m = ID_RE.search(href or "")
    return m.group(1) if m else None


def _recco_batch(path, ids):
    """Call a ReccoBeats batch endpoint; split the batch if the server rejects it."""
    if not ids:
        return []
    r = _get(f"{RECCO}/{path}", params={"ids": ",".join(ids)})
    if r is not None and r.status_code == 200:
        return r.json().get("content", [])
    if len(ids) > 1:
        mid = len(ids) // 2
        return _recco_batch(path, ids[:mid]) + _recco_batch(path, ids[mid:])
    return []


def recco_info(ids):
    """Spotify ID -> {name, artist, isrc} and {features}."""
    info, feats = {}, {}
    for i in range(0, len(ids), 40):
        chunk = ids[i:i + 40]
        for t in _recco_batch("track", chunk):
            sid = _sid_from_href(t.get("href"))
            if sid:
                info[sid] = {"name": t.get("trackTitle", ""),
                             "artist": ", ".join(a.get("name", "") for a in t.get("artists", [])),
                             "isrc": t.get("isrc") or ""}
        for f in _recco_batch("audio-features", chunk):
            sid = _sid_from_href(f.get("href"))
            if sid:
                feats[sid] = {k: f.get(k) for k in RECCO_KEYS if f.get(k) is not None}
                if f.get("isrc") and sid not in info:
                    info[sid] = {"name": "", "artist": "", "isrc": f["isrc"]}
    return info, feats


# ---------- Deezer ----------

def norm(text):
    text = unicodedata.normalize("NFKD", (text or "").lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w]+", " ", text).split())


def norm_title(text):
    base = re.sub(r"[(\[].*?[)\]]", " ", text or "")
    base = re.split(r"\s[-–]\s|\sfeat\.?\s|\sft\.?\s", base)[0]
    return norm(base) or norm(text)


def artist_names(text):
    """Artist string -> set of comparable names (keeps the whole string too, for names with commas)."""
    return {n for n in [norm(text), *(norm(p) for p in (text or "").split(","))] if n}


def deezer_artists(dz):
    names = {norm((dz.get("artist") or {}).get("name"))}
    names |= {norm(c.get("name")) for c in dz.get("contributors", [])}
    return names - {""}


def same_song(dz, name, artist):
    """(title matches, artist matches) between a Deezer result and the song we want."""
    a, b = norm_title(dz.get("title")), norm_title(name)
    return (not name or a == b or (len(min(a, b, key=len)) > 3 and (a in b or b in a)),
            not artist or bool(deezer_artists(dz) & artist_names(artist)))


def deezer_track(isrc="", name="", artist=""):
    """Find the song on Deezer (by ISRC first, then by name), rejecting wrong songs."""
    if isrc:
        r = _get(f"{DEEZER}/track/isrc:{isrc}")
        if r is not None and r.status_code == 200:
            j = r.json()
            if "error" not in j and j.get("preview") and any(same_song(j, name, artist)):
                return j
    if name:
        first = artist.split(",")[0]
        for q in (f'artist:"{first}" track:"{name}"', f"{first} {name}"):
            r = _get(f"{DEEZER}/search", params={"q": q, "limit": 8})
            data = (r.json().get("data") if r is not None and r.status_code == 200 else None) or []
            for dz in data:
                if dz.get("preview") and all(same_song(dz, name, artist)):
                    return dz
    return None


def _deezer_json(path, params=None):
    """JSON, {} if Deezer says it doesn't exist, None if the request failed."""
    r = _get(f"{DEEZER}/{path}", params=params)
    if r is None or r.status_code != 200:
        return None
    j = r.json()
    return {} if "error" in j else j


def song_meta(dz_id, artist, cache):
    """Genres and related artists for a song. cache holds albums and artists already looked up."""
    meta = {"artists": sorted(artist_names(artist)), "genres": [], "related": []}
    aid = None
    if dz_id:
        t = _deezer_json(f"track/{dz_id}")
        if t is None:
            return None
        if t:
            meta["artists"] = sorted(set(meta["artists"]) | deezer_artists(t))
            aid = (t.get("artist") or {}).get("id")
            alb = str((t.get("album") or {}).get("id") or "")
            if alb:
                if alb not in cache["albums"]:
                    j = _deezer_json(f"album/{alb}")
                    if j is None:
                        return None
                    cache["albums"][alb] = [g["name"] for g in (j.get("genres") or {}).get("data", [])]
                meta["genres"] = cache["albums"][alb]
    if not aid and artist:
        first = artist.split(",")[0]
        j = _deezer_json("search/artist", {"q": first, "limit": 5})
        if j is None:
            return None
        aid = next((x["id"] for x in j.get("data", []) if norm(x["name"]) == norm(first)), None)
    if aid:
        key = str(aid)
        if key not in cache["artists"]:
            j = _deezer_json(f"artist/{aid}/related", {"limit": 50})
            if j is None:
                return None
            cache["artists"][key] = sorted({norm(x["name"]) for x in j.get("data", [])} - {""})
        meta["related"] = cache["artists"][key]
    return meta


def deezer_search(text):
    r = _get(f"{DEEZER}/search", params={"q": text, "limit": 1})
    if r is not None and r.status_code == 200:
        data = r.json().get("data") or []
        if data:
            return data[0]
    return None


def download(url):
    r = _get(url)
    if r is None or r.status_code != 200:
        raise RuntimeError("could not download clip")
    return r.content
