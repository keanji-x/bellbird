"""Offline only, including CLI control flow and the real historical WAV."""

import collections
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from eval_bench import MODELS, QWEN, ROOT, corpus, runner
from eval_bench.android_live_audit import PACKAGES, parse
from eval_bench.asr import BlindASR, read_wav, resample, strip_tags
from eval_bench.audit import HISTORY, pair, score_wav
from eval_bench.metrics import normalize, score_text, sentences, summarize, waveform
from eval_bench.tokenizer_diff import (
    HF,
    Official,
    Pruned,
    compare,
    decode_bytes,
    engine_sentences,
)


def test_corpus_and_references():
    rows = corpus()
    assert len({r["id"] for r in rows}) == 32
    assert sorted(collections.Counter(r["category"] for r in rows).values()) == [4] * 8
    assert len(HISTORY) == 10
    for r in rows:
        if r["category"] == "novel_dialogue":
            assert 60 <= len(normalize(r["text"])) <= 150
            assert "“" in r["text"]
        if r["category"] == "short_first_sentence":
            assert 4 <= len(sentences(r["text"])[0]) <= 12
        if r["category"] == "multi_sentence_asym":
            assert 5 <= len(sentences(r["text"])) <= 7
        assert score_text(r["text"], r["text"])["raw_cer"] == 0


def test_syllables_and_edits():
    s = score_text("窗外的银杏叶。旧信", "窗外的银叶就信")
    assert s["diff"] == "窗外的银[-杏]叶[旧→就]信"
    assert s["del_rate"] == s["pinyin_del_rate"] == s["pinyin_ser"] == 1 / 8
    assert s["raw_cer"] == 2 / 8
    assert s["missing_syllables"][0]["syllable"] == "xing"
    assert score_text("旧信", "就信")["pinyin_ser"] == 0
    assert score_text("春风", "春风啊")["ins_count"] == 1
    assert score_text("首句", "")["head_del"] == 1
    assert score_text("尾句", "")["s2n_del"] is None


def test_edges_and_asymmetry():
    r = score_text("风吹过老屋。远处有灯火！", "吹过老屋远处有灯")
    assert r["head_del"] == r["tail_del"] == 1 / 6
    assert r["s1_del"] == r["s2n_del"] == 1 / 5
    r = score_text("风吹过老屋\n远处有灯火", "吹过老屋远处有灯火")
    assert r["s1_del"] == 1 / 5 and r["s2n_del"] == 0


def test_numeric_options():
    assert normalize("２０２６年12月12日，1.5倍速") == normalize(
        "二〇二六年十二月十二日一点五倍速"
    )
    assert normalize("十二月", "arabic") == "12月"
    assert normalize("007号") == "零零七号"
    assert normalize("ABC—8", "keep") == "abc8"
    assert len(sentences("1.5倍速。第2句")) == 2
    assert strip_tags("<|zh|><|NEUTRAL|> 你好<|Speech|>") == "你好"


def test_pairing_and_gate():
    rows = []
    for group, speed, hyp, duration in (
        ("a", 1, "窗外的银杏叶", 2),
        ("a", 2, "窗外的银叶", 1),
        ("b", 2, "窗外的银叶", 1),
    ):
        rows.append(
            dict(
                id="x",
                group=group,
                text="窗外的银杏叶",
                rate=speed,
                **score_text("窗外的银杏叶", hyp),
                **waveform([0.2] * duration, 1),
            )
        )
    pair(rows)
    assert rows[1]["duration_ratio"] == 1 and rows[1]["delta_del_count"] == 1
    assert rows[2]["duration_ratio"] is None and rows[2]["delta_del_rate"] is None
    assert summarize(rows[:1])["audio_gate"] and not summarize(rows)["audio_gate"]


@pytest.mark.parametrize("gap,expected", [(350, 0), (351, 1)])
def test_wave(gap, expected):
    audio = np.r_[np.zeros(110), 0.1, np.zeros(gap), 0.1, -1, 0.1, np.zeros(120)]
    r = waveform(audio, 1000)
    assert (r["leading_silence_ms"], r["trailing_silence_ms"]) == (110, 120)
    assert r["internal_dropouts"] == expected
    assert r["clip_count"] == r["click_count"] == 1 and r["peak_dbfs"] == 0
    assert waveform(np.zeros(400), 1000)["internal_dropouts"] == 0


@pytest.mark.parametrize("width", [1, 2, 3, 4])
def test_pcm(width, tmp_path):
    path = tmp_path / "stereo.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((2, width, 44100, 0, "NONE", "not compressed"))
        f.writeframes(bytes(width * 2 * 441))
    x, sr, _ = read_wav(path)
    assert len(x) == 441 and len(resample(x, sr)) == 160


@pytest.mark.skipif(
    not (MODELS / QWEN).exists() or not HF.exists(),
    reason="local Qwen files unavailable",
)
def test_real_tokenizers():
    hf, dp = Official(), Pruned()
    rows = [compare(r, hf, dp) for r in corpus()]
    assert all(r["lossless"] for r in rows)
    assert rows[0]["changes"][0]["span"] == "了一层"
    assert rows[0]["changes"][0]["hf"] == [99593, 99371]
    assert rows[0]["changes"][0]["dp"] == [34187, 105466]
    assert rows[1]["equal"] and len(dp.remap) == 45000
    text = "assistant I'm 3.5\r\nＡ🧭"
    assert (
        decode_bytes(dp.encode(text)) == decode_bytes(hf.encode(text)) == text.encode()
    )
    assert list(engine_sentences("风停了\n灯亮着")) == ["风停了，灯亮着。"]


def test_dp_tiebreak():
    dp = Pruned.__new__(Pruned)
    dp.vocab = {"a": 1, "b": 2, "c": 3, "ab": 5, "bc": 6}
    dp.max_len = 2
    assert dp.dp("abc") == ["a", "bc"]
    dp.vocab["bc"] = 7
    assert dp.dp("abc") == ["a", "bc"]  # exact tie keeps earlier predecessor


def test_logcat():
    data = """12-12 13:21:00.000 100 100 I AudioTrack: start(7) track=7 io.bellbird.tts
12-12 13:21:00.001 20 22 D AHAL_StreamOut_MI: gain = 0.0000
12-12 13:21:00.002 20 22 I AudioFlinger: track=8 ACTIVE underrun 900ms
12-12 13:21:00.020 20 22 W AudioFlinger: track=7 ACTIVE underrun stall=70ms
12-12 13:21:00.092 20 22 I AHAL_StreamOut_MI: gain=0.8
12-12 13:21:00.100 20 22 W AudioFlinger: ACTIVE underrun duration=10.5 ms
12-12 13:21:00.200 100 101 D AudioTrack: pause()
12-12 13:21:00.220 100 101 D AudioTrack: flush()
12-12 13:21:00.230 20 22 I AudioFlinger: ACTIVE underrun 900ms
12-12 13:21:00.250 200 201 I AudioTrack: start
12-12 13:21:00.350 200 201 I AudioTrack: stop"""
    r = parse(data.splitlines(), {200: PACKAGES[1]})
    a, b = r["windows"]
    assert r["gate"] == "FAIL" and r["underruns"] == 2
    assert a["startup_ms"] == 92 and a["stall_ms"] == 80.5
    assert a["fade_in"] and a["early_play_suspected"]
    assert a["events"][-1][1] == "flush"
    assert b["package"] == PACKAGES[1] and b["underruns"] == 0


def test_logcat_missing_coverage():
    start = "1797056237.003 42 1 D AudioTrack: start io.bellbird.tts"
    stop = "1797056237.093 42 1 D AudioTrack: stop"
    under = "1797056237.008 7 8 W AudioFlinger: ACTIVE underrun"
    assert parse([])["gate"] == parse([start])["gate"] == "UNKNOWN"
    assert parse([start, stop])["gate"] == "UNKNOWN"
    active = "1797056237.013 7 8 I AudioFlinger: track active"
    assert parse([start, active, stop])["gate"] == "PASS"
    assert parse([start, under, stop])["windows"][0]["stall_ms"] is None
    other = start.replace("42 1", "43 1")
    assert parse([start, other, under])["ambiguous"] == 1


def test_matrix_and_sim():
    assert len(list(runner.matrix())) == 32 * 5
    assert len({r[0]["category"] for r in runner.matrix(True)}) == 8
    for case, model, mode, rate in runner.matrix(True):
        opts = runner.voice_args(case, model, mode, rate, Path("root"), "tmp.wav")
        assert model == "vox"
        assert opts[opts.index("--text") + 1] == case["text"]
        assert "--no-chunk" not in opts
        assert "voxcpm_default" in opts
    sim = runner.parse_sim(
        "RTF=0.66 | TTFA=270.3ms | underruns=2 | total_stall=110.0ms | max_stall=100.1ms"
    )
    assert sim["underruns"] == 2 and sim["max_stall_ms"] == 100.1
    with pytest.raises(ValueError):
        runner.parse_sim("incomplete")


def test_host_report_without_device(monkeypatch, tmp_path):
    import eval_bench

    monkeypatch.setattr(eval_bench, "REPORTS", tmp_path)
    monkeypatch.setattr(runner, "BlindASR", object)
    monkeypatch.setattr(runner, "digest", lambda path: "fixture")
    monkeypatch.setattr(
        runner, "synthesize", lambda *args: (tmp_path / "host.wav", {"underruns": 0})
    )
    monkeypatch.setattr(
        runner,
        "score_wav",
        lambda path, asr, text: dict(
            path=str(path), text=text, **score_text(text, text), **waveform([0.2], 1)
        ),
    )
    assert (
        runner.main(["ablation", "--target", "host", "--quick", "--cli", "unused"]) == 2
    )
    assert (
        json.loads((tmp_path / "ablation_report.json").read_text())["gate"]
        == "INCOMPLETE"
    )


WAV = ROOT / "target/m72_autumn_125x.wav"


@pytest.mark.skipif(not WAV.exists(), reason="missing historical WAV")
def test_sensevoice_and_injected_head_cut():
    asr = BlindASR()
    ref = corpus()[0]["text"]
    row = score_wav(WAV, asr, ref)
    assert row["asr"]["text"].startswith("窗外的银杏叶")
    assert row["pinyin_del_count"] == 0
    assert 17 < row["duration_sec"] < 18
    x, sr, _ = read_wav(WAV)
    cut = score_text(ref, asr.recognize(x[sr // 2 :], sr)["text"])
    assert cut["head_del_count"] >= 2 and cut["pinyin_del_count"] >= 2
