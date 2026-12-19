"""Tests for the Turkish casing fix (v5): common.lower_first, copa_text's lang argument and
rerun_tr.py's bookkeeping. No downloads, no torch. Run from repo/:  python -m pytest -q tests"""
import json, sys, types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import copa_text, lower_first
import rerun_tr

ROOT = Path(__file__).resolve().parents[1]
XCOPA_OTHERS = ["et", "ht", "id", "it", "sw", "ta", "th", "vi", "zh", "qu"]


def test_turkish_capital_i_follows_turkish_rules():
    assert lower_first("Işık söndü.", "tr") == "ışık söndü."
    assert lower_first("İşçiler grev yaptı.", "tr") == "işçiler grev yaptı."
    assert lower_first("Kapı açıldı.", "tr") == "kapı açıldı."


def test_default_rule_unchanged_outside_turkish():
    for s in ["Isabella left.", "Il pleut.", "İstanbul", "Él salió.", "Это дом.", "他走了。"]:
        for lang in [None, "en"] + XCOPA_OTHERS:
            assert lower_first(s, lang) == s[0].lower() + s[1:]
    assert lower_first("İ") == "i\u0307"          # Python's default: i plus a combining dot above


def test_only_the_first_letter_changes_and_empty_is_safe():
    assert lower_first("IŞIK", "tr") == "ıŞIK"
    assert lower_first("", "tr") == ""


def test_copa_text_uses_the_language():
    assert copa_text("Adam düştü.", "cause", "İpe takıldı.", "tr") == ("Adam düştü because ", "ipe takıldı.")
    assert copa_text("Adam düştü.", "cause", "İpe takıldı.")[1] == "i\u0307pe takıldı."


def test_copa_text_identical_to_v2_for_every_other_language():
    def v2(premise, question, choice):          # copa_text as it was before v5
        conn = " because " if question == "cause" else " so "
        return premise.rstrip().rstrip(".。।။") + conn, choice[0].lower() + choice[1:]
    for lang in XCOPA_OTHERS + ["en"]:
        for choice in ["Ilma oli ilus.", "I went home.", "İ", "他走了。", "Atrapó el bus.", "Ọ lọ."]:
            for q in ["cause", "effect"]:
                assert copa_text("Mvua ilinyesha.", q, choice, lang) == v2("Mvua ilinyesha.", q, choice)


def test_rerun_plan_is_exactly_the_turkish_scores():
    assert rerun_tr.KEYS == ["xcopa_tr_0shot_s0"] + [f"xcopa_tr_4shot_s{s}" for s in range(5)]
    assert rerun_tr.todo("xglm-564M", {}) == [("xglm-564M.json", k) for k in rerun_tr.KEYS]
    assert rerun_tr.todo("bloom-7b1", {})[-1] == ("bloom-7b1_sum0.json", "xcopa_tr")
    finished = {"bloom-7b1.json": {k: {} for k in rerun_tr.KEYS}}
    assert rerun_tr.todo("bloom-7b1", finished) == [("bloom-7b1_sum0.json", "xcopa_tr")]


def test_every_planned_score_exists_in_results_v2():
    for name in rerun_tr.MODELS:
        tag = name.split("/")[-1]
        for fname, key in rerun_tr.todo(tag, {}):
            assert key in json.load(open(ROOT / "results_v2" / fname)), (fname, key)


def test_copy_source_copies_inputs_once(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    (src / "a.json").write_text('{"x": 1}')
    (src / "metrics.csv").write_text("m")
    (src / "zdata.csv").write_text("derived")
    rerun_tr.copy_source(str(src), str(dst))
    assert sorted(p.name for p in dst.iterdir()) == ["a.json", "metrics.csv"]
    (dst / "a.json").write_text('{"x": 2}')
    rerun_tr.copy_source(str(src), str(dst))
    assert json.loads((dst / "a.json").read_text()) == {"x": 2}


def test_four_shot_draws_match_the_documented_ones():
    # sweep.pick draws np.random.default_rng(seed).choice(n, k, replace=False). These are the Turkish
    # validation items each seed uses; none is one of the four with an I/İ answer (1, 35, 73, 96).
    expected = {0: [26, 50, 62, 82], 1: [45, 50, 74, 95], 2: [10, 25, 29, 81], 3: [8, 17, 23, 78], 4: [51, 70, 87, 92]}
    for seed, items in expected.items():
        assert sorted(int(i) for i in np.random.default_rng(seed).choice(100, 4, replace=False)) == items
        assert not set(items) & {1, 35, 73, 96}


def test_main_redoes_only_the_turkish_scores_and_resumes(tmp_path, monkeypatch):
    src, dst = tmp_path / "v2", tmp_path / "v3"
    src.mkdir()
    for f in (ROOT / "results_v2").iterdir():
        if f.is_file():
            (src / f.name).write_bytes(f.read_bytes())
    calls = []
    def run_xcopa(tok, mdl, lang, k, seed):
        assert lang == "tr"; calls.append((k, seed)); return 100.0 + k + seed
    def run_xcopa_sum(tok, mdl, lang):
        assert lang == "tr"; calls.append("sum"); return 77.0
    fake_sweep = types.SimpleNamespace(load_model=lambda name: (None, None), run_xcopa=run_xcopa,
                                       pick=lambda pool, k, seed: pool[:k])
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "sweep", fake_sweep)
    monkeypatch.setitem(sys.modules, "sum_robustness", types.SimpleNamespace(run_xcopa=run_xcopa_sum))
    monkeypatch.setattr(rerun_tr, "SRC", str(src))
    monkeypatch.setattr(rerun_tr, "SAVE", str(dst))
    rerun_tr.main()
    assert len(calls) == 8 * 6 + 2 and calls.count("sum") == 2
    assert sorted(c for c in calls if c != "sum") == sorted(([(0, 0)] + [(4, s) for s in range(5)]) * 8)
    assert not (dst / "analysis_v2.txt").exists() and not (dst / "zdata.csv").exists()
    log = json.load(open(dst / "turkish_rerun.json"))
    for f in sorted(p.name for p in src.iterdir() if p.suffix == ".json"):
        old, new = json.load(open(src / f)), json.load(open(dst / f))
        assert old.keys() == new.keys()
        changed = {k for k in old if old[k] != new[k]}
        if f.endswith("_sum0.json"):
            assert new["xcopa_tr"] == 77.0 and changed <= {"xcopa_tr"}
        else:
            assert changed <= set(rerun_tr.KEYS)
            for key in rerun_tr.KEYS:                # each key ran with its own shot count and seed
                assert new[key] == 100.0 + (0 if "_0shot_" in key else 4) + int(key[-1])
        for k in log[f]:
            assert log[f][k] == {"old": old[k], "new": new[k]}
    assert sum(len(v) for v in log.values()) == 50
    for f in ["metrics.csv", "proportions.csv", "byte_premium.csv"]:
        assert (dst / f).read_bytes() == (src / f).read_bytes()
    calls.clear()
    rerun_tr.main()                                  # second run: everything is already done
    assert calls == []
