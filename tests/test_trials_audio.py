import numpy as np
import pytest

from pcsv.audio import CODECS, crop, degrade, ffmpeg_available
from pcsv.trials import Trial, build_session_trials, read_trials, write_trials


def test_read_write_roundtrip(tmp_path):
    p = tmp_path / "trials.txt"
    p.write_text("1 id1/vidA/00001.wav id1/vidB/00002.wav\n0 id1/vidA/00001.wav id2/vidC/00001.wav\n")
    trials = read_trials(p)
    assert trials[0] == Trial(True, "id1/vidA/00001.wav", "id1/vidB/00002.wav")
    assert not trials[0].same_session and not trials[1].target
    out = tmp_path / "out.txt"
    write_trials(trials, out)
    assert out.read_text() == p.read_text()


def test_read_trials_rejects_bad_lines(tmp_path):
    p = tmp_path / "bad.txt"
    p.write_text("2 a/b/c.wav a/b/d.wav\n")
    with pytest.raises(ValueError):
        read_trials(p)


def _pool():
    uids = []
    for s in range(6):
        for v in range(3):
            for k in range(4):
                uids.append(f"spk{s}/vid{s}_{v}/{k:05d}.wav")
    return uids


def test_build_session_trials_kinds_are_correct():
    sets = build_session_trials(_pool(), n_per_kind=40, seed=3)
    for t in sets["same_session"]:
        assert t.target and t.same_session and t.enroll != t.test
    for t in sets["cross_session"]:
        assert t.target and not t.same_session
        assert t.enroll.split("/")[0] == t.test.split("/")[0]
    for t in sets["nontarget"]:
        assert not t.target and t.enroll.split("/")[0] != t.test.split("/")[0]
    for kind in sets.values():
        keys = {tuple(sorted((t.enroll, t.test))) for t in kind}
        assert len(keys) == len(kind) == 40


def test_build_session_trials_is_deterministic():
    a = build_session_trials(_pool(), 20, seed=7)
    b = build_session_trials(_pool(), 20, seed=7)
    assert a == b


def test_build_session_trials_raises_when_pool_too_small():
    with pytest.raises(ValueError):
        build_session_trials(["a/v1/1.wav", "a/v1/2.wav", "b/v2/1.wav"], 50)


def test_crop_modes():
    wav = np.arange(16000 * 4, dtype=np.float32)
    assert crop(wav, 1.0).shape[0] == 16000 and crop(wav, 1.0)[0] == 0
    c = crop(wav, 2.0, mode="center")
    assert c[0] == 16000
    r1 = crop(wav, 1.5, mode="random", seed=5)
    assert np.array_equal(r1, crop(wav, 1.5, mode="random", seed=5))
    assert crop(wav, None) is wav
    assert crop(wav[:100], 1.0).shape[0] == 100
    with pytest.raises(ValueError):
        crop(wav, 1.0, mode="random")


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg not installed")
@pytest.mark.parametrize("codec", sorted(CODECS))
def test_degrade_preserves_length_and_changes_signal(codec):
    t = np.arange(16000) / 16000
    wav = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 6000 * t)).astype(np.float32)
    out = degrade(wav, codec)
    assert out.shape == wav.shape and out.dtype == np.float32
    assert not np.allclose(out, wav)
    # Narrowband codecs must remove the 6 kHz component.
    if codec != "opus_12k" and codec != "opus_6k":
        spec = np.abs(np.fft.rfft(out))
        assert spec[6000] < 0.05 * np.abs(np.fft.rfft(wav))[6000]
