"""Turkish casing fix (v5): redo only the Turkish XCOPA scores.

Each answer's first letter is lowercased before it is scored, because the answer follows " because "
or " so " in the prompt. v2 used Python's default rule, which turns Turkish I into i and İ into i plus
a combining dot; Turkish needs I -> ı and İ -> i (common.lower_first). In XCOPA's Turkish data, 26 of
the 500 test items and 4 of the 100 validation items (the pool for 4-shot examples) have an answer
starting with I or İ. Every other language gets exactly the prompts it got before, so only these
scores are redone:
  - all 8 models: xcopa_tr_0shot_s0 and xcopa_tr_4shot_s0 ... s4 (sweep.run_xcopa, same seeds)
  - the two 7B models, summed scoring: xcopa_tr in {tag}_sum0.json (sum_robustness.run_xcopa)

The input files of SOURCE_DIR (default results_v2) are copied once into RESULTS_DIR (default
results_v3) and the Turkish scores are overwritten in the copy, so results_v2 stays as it was. Each
new score is saved as soon as it is made, with the old value beside it in turkish_rerun.json; a
rerun skips finished work. The log's first line lists the validation items each 4-shot seed draws
(sweep.pick): with numpy 1.26 to 2.5 they are 0: 26 50 62 82, 1: 45 50 74 95, 2: 10 25 29 81, 3: 8 17 23 78,
4: 51 70 87 92, and none is one of the 4 changed items (1, 35, 73, 96), so the 4-shot examples stay
exactly as in v2 and only the test answers change. Then, with RESULTS_DIR set to the same folder:
    python analysis.py | tee $RESULTS_DIR/analysis_v3.txt
    python figures.py"""
import json, os, shutil

SRC = os.environ.get("SOURCE_DIR", "results_v2")
SAVE = os.environ.get("RESULTS_DIR", "results_v3")
MODELS = ["facebook/xglm-564M", "bigscience/bloom-560m",
          "facebook/xglm-1.7B", "bigscience/bloom-1b7",
          "facebook/xglm-2.9B", "bigscience/bloom-3b",
          "facebook/xglm-7.5B", "bigscience/bloom-7b1"]
SUM_MODELS = ["xglm-7.5B", "bloom-7b1"]
KEYS = ["xcopa_tr_0shot_s0"] + [f"xcopa_tr_4shot_s{s}" for s in range(5)]
INPUT_CSVS = {"metrics.csv", "proportions.csv", "byte_premium.csv"}


def copy_source(src, dst):
    """Copy the analysis inputs of src (score files and metric tables) into dst. Files already in
    dst are kept, so a rerun never overwrites scores that were redone. Derived files (analysis
    output, zdata.csv, master_seeds.csv, figures) are not copied: analysis.py remakes them."""
    os.makedirs(dst, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if (f.endswith(".json") or f in INPUT_CSVS) and not os.path.exists(os.path.join(dst, f)):
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))


def todo(tag, log):
    """(file, key) pairs still to redo for one model, given the log of finished ones."""
    jobs = [(f"{tag}.json", key) for key in KEYS]
    if tag in SUM_MODELS:
        jobs.append((f"{tag}_sum0.json", "xcopa_tr"))
    return [(f, k) for f, k in jobs if k not in log.get(f, {})]


def save(path, data):
    json.dump(data, open(path, "w"), indent=2)


def main():
    import torch
    import sweep, sum_robustness
    copy_source(SRC, SAVE)
    picks = {s: sorted(int(i) for i in sweep.pick(list(range(100)), 4, s)) for s in range(5)}
    print("4-shot examples drawn from the 100 Turkish validation items, by seed:", picks, flush=True)
    lpath = os.path.join(SAVE, "turkish_rerun.json")
    log = json.load(open(lpath)) if os.path.exists(lpath) else {}
    for name in MODELS:
        tag = name.split("/")[-1]
        jobs = todo(tag, log)
        if not jobs:
            continue
        tok, mdl = sweep.load_model(name)
        for fname, key in jobs:
            fpath = os.path.join(SAVE, fname)
            data = json.load(open(fpath))
            old = json.load(open(os.path.join(SRC, fname)))[key]   # the v2 value, even after a crash
            if fname.endswith("_sum0.json"):
                new = sum_robustness.run_xcopa(tok, mdl, "tr")
            else:
                k, seed = (0 if "_0shot_" in key else 4), int(key.rsplit("_s", 1)[1])
                new = sweep.run_xcopa(tok, mdl, "tr", k, seed)
            data[key] = new
            save(fpath, data)
            log.setdefault(fname, {})[key] = {"old": old, "new": new}
            save(lpath, log)
            print(f"{tag} | {fname} | {key}: {old} -> {new}", flush=True)
        del mdl
        torch.cuda.empty_cache()
    done = sum(len(v) for v in log.values())
    print(f"TURKISH RERUN DONE: {done} of {len(MODELS) * len(KEYS) + len(SUM_MODELS)} scores redone, in {SAVE}")


if __name__ == "__main__":
    main()
