"""The maths: your taste profile (mean, standard deviation, range) and how close a new song is."""
from collections import Counter

import numpy as np

# key, label, group, unit, default weight, plain-English meaning
FEATURES = [
    ("bass_total", "Bass (all low end)", "Bass", "%", 2.0, "Share of the sound below 250 Hz"),
    ("sub_bass", "Sub-bass", "Bass", "%", 1.5, "The deep rumble you feel, 20–60 Hz"),
    ("bass", "Mid-bass", "Bass", "%", 1.5, "Kick drums and bass lines, 60–250 Hz"),
    ("bass_punch", "Bass punch", "Bass", "dB", 1.5, "How much the bass pumps and hits vs. stays flat"),
    ("energy", "Energy", "Vibe", "", 1.0, "Intensity and activity, 0–1"),
    ("danceability", "Danceability", "Vibe", "", 1.0, "How suitable for dancing, 0–1"),
    ("valence", "Mood (happy)", "Vibe", "", 1.0, "0 = sad/dark, 1 = happy/bright"),
    ("tempo", "Tempo", "Rhythm", "BPM", 1.0, "Beats per minute"),
    ("busyness", "Busyness", "Rhythm", "/s", 0.7, "Hits and notes per second"),
    ("loudness", "Loudness", "Sound", "dB", 0.7, "Overall loudness (closer to 0 = louder)"),
    ("brightness", "Brightness", "Sound", "Hz", 1.0, "Where the sound's 'centre of gravity' is; higher = sharper/brighter"),
    ("treble", "Treble", "Sound", "%", 0.7, "Share of the sound above 4 kHz"),
    ("dynamics", "Dynamics", "Sound", "dB", 0.5, "How much the volume moves around"),
    ("acousticness", "Acoustic", "Character", "", 0.8, "Acoustic vs. electronic, 0–1"),
    ("instrumentalness", "Instrumental", "Character", "", 0.6, "Likelihood of no vocals, 0–1"),
    ("speechiness", "Speechiness", "Character", "", 0.6, "Rap / spoken words, 0–1"),
    ("liveness", "Live feel", "Character", "", 0.3, "Sounds like a live recording, 0–1"),
]
KEYS = [f[0] for f in FEATURES]
K_NEIGHBOURS = 10


DEFAULT_BLEND = 0.5  # 0 = sound only, 1 = genre & artists only


class Affinity:
    """How well a song's artists and genres fit the liked songs."""

    def __init__(self, tracks):
        self.metas = [t.get("meta") for t in tracks]
        known = [m for m in self.metas if m]
        self.artists = Counter(a for m in known for a in set(m["artists"]))
        self.n_genre = sum(1 for m in known if m["genres"])
        self.genres = Counter(g for m in known for g in set(m["genres"]))

    def score(self, meta, skip=None):
        """skip = index of the liked song being scored, so it can't vouch for itself."""
        if not meta or not (meta["artists"] or meta["genres"]):
            return None
        mine = set(meta["artists"])
        rel = set(meta["related"])
        same = near = 0
        for i, m in enumerate(self.metas):
            if not m or i == skip:
                continue
            theirs = set(m["artists"])
            if theirs & mine:
                same += 1
            elif theirs & rel or mine & set(m["related"]):
                near += 1
        artist_fit = max(1 - np.exp(-same / 2), 0.9 * (1 - np.exp(-near / 5)))
        genre_fit = None
        if meta["genres"] and self.n_genre:
            own = 1 if skip is not None else 0
            share = max((self.genres[g] - own) / self.n_genre for g in meta["genres"])
            genre_fit = float(np.sqrt(min(1.0, max(0.0, share) / 0.15)))
        fit = float(artist_fit if genre_fit is None else 0.65 * artist_fit + 0.35 * genre_fit)
        return dict(fit=fit, same=same, near=near, genres=meta["genres"],
                    genre_counts={g: self.genres[g] for g in meta["genres"]})


def feature_meta():
    return [dict(key=k, label=l, group=g, unit=u, weight=w, desc=d) for k, l, g, u, w, d in FEATURES]


def _matrix(tracks):
    X = np.full((len(tracks), len(KEYS)), np.nan)
    for i, t in enumerate(tracks):
        f = t.get("features", {})
        for j, k in enumerate(KEYS):
            v = f.get(k)
            if v is not None:
                X[i, j] = v
    return X


def _vector(features):
    return np.array([features.get(k, np.nan) if features.get(k) is not None else np.nan for k in KEYS], float)


class Profile:
    def __init__(self, tracks, weights=None, blend=DEFAULT_BLEND):
        self.tracks = [t for t in tracks if t.get("features")]
        self.X = _matrix(self.tracks)
        self.mean = np.nanmean(self.X, axis=0) if len(self.tracks) else np.zeros(len(KEYS))
        self.std = np.nanstd(self.X, axis=0) if len(self.tracks) else np.ones(len(KEYS))
        self.std = np.where(~np.isfinite(self.std) | (self.std < 1e-9), 1.0, self.std)
        w = weights or {}
        self.w = np.array([float(w.get(k, d)) for k, _, _, _, d, _ in FEATURES])
        self.Z = (self.X - self.mean) / self.std
        self._calibration = None
        self._blended = None
        self._masked = {}
        self.blend = blend
        self.affinity = Affinity(self.tracks)

    # -- distances --------------------------------------------------------
    def _dist_to_all(self, z, have=None):
        """Weighted RMS distance (in standard deviations) from z to every liked song."""
        diff = self.Z - (z if have is None else np.where(have, z, np.nan))
        ok = np.isfinite(diff) & (self.w > 0)
        sq = np.where(ok, diff ** 2, 0.0) * self.w
        wsum = np.where(ok, self.w, 0.0).sum(axis=1)
        d = np.sqrt(sq.sum(axis=1) / np.maximum(wsum, 1e-9))
        # Pairs sharing too few features aren't comparable.
        d[wsum < 0.35 * self.w.sum()] = np.inf
        return d

    def _knn(self, d, k=K_NEIGHBOURS):
        d = d[np.isfinite(d)]
        if len(d) == 0:
            return np.inf
        k = min(k, len(d))
        return float(np.sort(d)[:k].mean())

    def calibration(self):
        """For every liked song: how close is it to its own nearest liked songs? (leave-one-out)"""
        if self._calibration is None:
            vals = []
            for i in range(len(self.tracks)):
                d = self._dist_to_all(self.Z[i])
                d[i] = np.inf
                vals.append(self._knn(d))
            v = np.array(vals)
            self._own_knn = v
            self._calibration = np.sort(v[np.isfinite(v)])
        return self._calibration

    def _masked_calibration(self, have):
        """Calibration using only the measurements this song has, so missing data can't inflate its score."""
        if have.all():
            return self.calibration()
        key = have.tobytes()
        if key not in self._masked:
            Z = np.where(have, self.Z, np.nan)
            rows = np.isfinite(Z[:, have]).all(axis=1)
            vals = []
            for i in np.flatnonzero(rows):
                d = self._dist_to_all(self.Z[i], have)
                d[i] = np.inf
                vals.append(self._knn(d))
            v = np.array(vals)
            self._masked[key] = np.sort(v[np.isfinite(v)])
        return self._masked[key]

    def _sound_pct(self, knn, cal=None):
        cal = self.calibration() if cal is None else cal
        return 100 * (1 - np.searchsorted(cal, knn) / len(cal))

    def _mix(self, sound, fit):
        # Multiplied rather than averaged, so a song has to do well on BOTH.
        return max(sound, 1.0) ** (1 - self.blend) * max(100 * fit, 1.0) ** self.blend

    def blended(self):
        """The same mixed score for each liked song (leave-one-out), to rank new songs against."""
        if self._blended is None:
            self.calibration()
            vals = []
            for i, t in enumerate(self.tracks):
                a = self.affinity.score(t.get("meta"), skip=i)
                if a and np.isfinite(self._own_knn[i]):
                    vals.append(self._mix(self._sound_pct(self._own_knn[i]), a["fit"]))
            self._blended = np.sort(np.array(vals))
        return self._blended

    # -- public -----------------------------------------------------------
    def summary(self):
        out = []
        for j, (k, label, group, unit, w, desc) in enumerate(FEATURES):
            col = self.X[:, j]
            col = col[np.isfinite(col)]
            if len(col) == 0:
                out.append(dict(key=k, label=label, group=group, unit=unit, desc=desc, n=0))
                continue
            hist, edges = np.histogram(col, bins=24)
            out.append(dict(
                key=k, label=label, group=group, unit=unit, desc=desc, n=int(len(col)),
                mean=float(col.mean()), std=float(col.std()),
                p10=float(np.percentile(col, 10)), p50=float(np.percentile(col, 50)),
                p90=float(np.percentile(col, 90)), min=float(col.min()), max=float(col.max()),
                hist=hist.tolist(), edges=[float(e) for e in edges],
            ))
        return out

    def score(self, features, meta=None):
        x = _vector(features)
        z = (x - self.mean) / self.std
        d = self._dist_to_all(z)
        knn = self._knn(d)
        cal = self._masked_calibration(np.isfinite(x))
        if not np.isfinite(knn) or len(cal) == 0:
            pct = None
        else:
            # % of your own liked songs that are *further* from the rest of your taste than this one.
            pct = float(self._sound_pct(knn, cal))

        sound = pct
        aff = self.affinity.score(meta)
        if pct is not None and aff and self.blend > 0 and len(self.blended()) >= 20:
            pct = float(100 * np.searchsorted(self.blended(), self._mix(sound, aff["fit"])) / len(self.blended()))
            mixed = True
        else:
            mixed = False

        per = []
        for j, (k, label, group, unit, w, desc) in enumerate(FEATURES):
            if not np.isfinite(x[j]):
                continue
            zz = float(z[j])
            a = abs(zz)
            per.append(dict(key=k, label=label, unit=unit, value=float(x[j]), z=zz,
                            zone="in your zone" if a <= 1 else "a bit off" if a <= 2 else "way off",
                            weight=float(self.w[j])))

        order = np.argsort(d)
        closest = []
        for i in order[:5]:
            if not np.isfinite(d[i]):
                break
            t = self.tracks[i]
            closest.append(dict(id=t["id"], name=t.get("name", ""), artist=t.get("artist", ""),
                                distance=float(d[i])))

        if pct is None:
            verdict = "unknown"
        elif pct >= 35:
            verdict = "listen"
        elif pct >= 12:
            verdict = "maybe"
        else:
            verdict = "skip"
        return dict(match=pct, sound=sound, affinity=aff, used_affinity=mixed, verdict=verdict, knn_distance=knn, features=per, closest=closest)
