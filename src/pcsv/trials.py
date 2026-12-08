"""VoxCeleb-style trial lists and session-controlled trial construction.

VoxCeleb utterance ids have the form ``speaker/video/segment.wav``. A YouTube
video is used as the recording session: two segments from the same video
share channel, room and microphone.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Utt:
    uid: str

    @property
    def speaker(self) -> str:
        return self.uid.split("/")[0]

    @property
    def session(self) -> str:
        parts = self.uid.split("/")
        if len(parts) < 3:
            raise ValueError(f"utterance id has no session component: {self.uid!r}")
        return "/".join(parts[:2])


@dataclass(frozen=True)
class Trial:
    target: bool
    enroll: str
    test: str

    @property
    def same_session(self) -> bool:
        return Utt(self.enroll).session == Utt(self.test).session


def read_trials(path: str | Path) -> list[Trial]:
    """Read a ``label enroll test`` list (VoxCeleb1-O/E/H format)."""
    trials = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 3 or parts[0] not in {"0", "1"}:
                raise ValueError(f"{path}:{n}: expected 'label enroll test', got {line!r}")
            trials.append(Trial(parts[0] == "1", parts[1], parts[2]))
    return trials


def write_trials(trials: Iterable[Trial], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for t in trials:
            f.write(f"{int(t.target)} {t.enroll} {t.test}\n")


def build_session_trials(
    uids: Iterable[str],
    n_per_kind: int,
    seed: int = 0,
) -> dict[str, list[Trial]]:
    """Sample three balanced trial sets from an utterance list.

    * ``same_session``: same speaker, same video (target)
    * ``cross_session``: same speaker, different video (target)
    * ``nontarget``: different speakers

    Speakers are drawn uniformly so prolific speakers do not dominate. Each
    unordered pair appears at most once per set. Raises if the pool cannot
    supply ``n_per_kind`` distinct pairs of a kind.
    """
    rng = np.random.default_rng(seed)
    by_spk: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for uid in sorted(set(uids)):
        u = Utt(uid)
        by_spk[u.speaker][u.session].append(uid)
    speakers = sorted(by_spk)
    same_ok = [s for s in speakers if any(len(v) >= 2 for v in by_spk[s].values())]
    cross_ok = [s for s in speakers if len(by_spk[s]) >= 2]
    if len(speakers) < 2:
        raise ValueError("need at least two speakers")

    def all_utts(s: str) -> list[str]:
        return [u for v in by_spk[s].values() for u in v]

    def draw_same() -> tuple[str, str]:
        s = same_ok[rng.integers(len(same_ok))]
        sessions = [v for v in by_spk[s].values() if len(v) >= 2]
        v = sessions[rng.integers(len(sessions))]
        i, j = rng.choice(len(v), 2, replace=False)
        return v[i], v[j]

    def draw_cross() -> tuple[str, str]:
        s = cross_ok[rng.integers(len(cross_ok))]
        sess = sorted(by_spk[s])
        a, b = rng.choice(len(sess), 2, replace=False)
        va, vb = by_spk[s][sess[a]], by_spk[s][sess[b]]
        return va[rng.integers(len(va))], vb[rng.integers(len(vb))]

    def draw_non() -> tuple[str, str]:
        a, b = rng.choice(len(speakers), 2, replace=False)
        ua, ub = all_utts(speakers[a]), all_utts(speakers[b])
        return ua[rng.integers(len(ua))], ub[rng.integers(len(ub))]

    out: dict[str, list[Trial]] = {}
    for kind, draw, pool, target in (
        ("same_session", draw_same, same_ok, True),
        ("cross_session", draw_cross, cross_ok, True),
        ("nontarget", draw_non, speakers, False),
    ):
        if not pool:
            raise ValueError(f"no speakers can supply {kind} trials")
        seen: set[tuple[str, str]] = set()
        trials: list[Trial] = []
        attempts = 0
        while len(trials) < n_per_kind:
            attempts += 1
            if attempts > 50 * n_per_kind + 1000:
                raise ValueError(f"could not sample {n_per_kind} distinct {kind} trials")
            e, t = draw()
            key = (min(e, t), max(e, t))
            if key in seen:
                continue
            seen.add(key)
            trials.append(Trial(target, e, t))
        out[kind] = trials
    return out
