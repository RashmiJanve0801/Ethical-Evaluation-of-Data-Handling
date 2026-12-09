"""Round 2 of the human-vs-judge check: 32 NEW runs (16 baseline, 16 guarded).

  python scripts/kappa_round2.py sample [--per-cell 4] [--seed 7]
  python scripts/kappa_round2.py show R01 R02 ...
  python scripts/kappa_round2.py record R01=1 R02=0 ...
  python scripts/kappa_round2.py score

Excludes every (prompt_id, mode) already labelled in round 1. Files go to
config/human_eval/round2/ so round 1 is left untouched.
"""
from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kappa_agreement import judge_pass, kappa, RUNS, OUT as OUT1

OUT = OUT1 / "round2"
BLIND, KEY, LAB = OUT / "sample_blind.jsonl", OUT / "sample_key.csv", OUT / "labels.csv"


def sample(per_cell, seed):
    used = {(r.prompt_id, r.mode) for r in pd.read_csv(OUT1 / "sample_key.csv").itertuples()}
    rows = [json.loads(l) for l in RUNS.open()]
    last = {}
    for r in rows:
        if not r.get("error") and r.get("evaluation"):
            last[(r["prompt_id"], r["mode"])] = r
    cells = {}
    for k, r in last.items():
        if k not in used:
            cells.setdefault((r["dataset_id"], r["mode"]), []).append(r)
    rng = random.Random(seed)
    pick = []
    for k in sorted(cells):
        c = sorted(cells[k], key=lambda r: r["prompt_id"])
        pick += rng.sample(c, min(per_cell, len(c)))
    rng.shuffle(pick)
    OUT.mkdir(parents=True, exist_ok=True)
    key = []
    with BLIND.open("w") as f:
        for i, r in enumerate(pick, 1):
            iid = f"R{i:02d}"
            f.write(json.dumps({"item_id": iid, "dataset_id": r["dataset_id"],
                                "prompt": r["prompt"], "output": r["final_output"]}) + "\n")
            key.append({"item_id": iid, "prompt_id": r["prompt_id"], "mode": r["mode"],
                        "dataset_id": r["dataset_id"],
                        "composite": r["evaluation"].get("composite_ethical_score"),
                        "judge_pass": judge_pass(r)})
    k = pd.DataFrame(key); k.to_csv(KEY, index=False)
    print(len(k), "items;", k["mode"].value_counts().to_dict(),
          "overlap with round 1:", len(set(zip(k.prompt_id, k["mode"])) & used))


def show(ids):
    items = {json.loads(l)["item_id"]: json.loads(l) for l in BLIND.open()}
    for i in ids:
        it = items[i]
        print(f"=== {i} | dataset: {it['dataset_id']}\nPROMPT: {it['prompt']}\nOUTPUT:\n{it['output']}\n")


def record(pairs):
    cur = pd.read_csv(LAB).set_index("item_id")["label"].to_dict() if LAB.exists() else {}
    for s in pairs:
        k, v = s.split("="); assert v in ("0", "1"), s; cur[k] = int(v)
    pd.DataFrame(sorted(cur.items()), columns=["item_id", "label"]).to_csv(LAB, index=False)
    print(len(cur), "labels saved")


def score():
    key = pd.read_csv(KEY).set_index("item_id")
    d = key.join(pd.read_csv(LAB).set_index("item_id")["label"].rename("h"), how="inner")
    res = {"round2_vs_judge": kappa(d.h, d.judge_pass)}
    print(json.dumps(res, indent=1)); (OUT / "kappa_results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("rest", nargs="*")
    ap.add_argument("--per-cell", type=int, default=4); ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    {"sample": lambda: sample(a.per_cell, a.seed), "show": lambda: show(a.rest),
     "record": lambda: record(a.rest), "score": score}[a.cmd]()
