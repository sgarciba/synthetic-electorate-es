"""
Stage 5. Vote: compare each persona's answer with the respondent's real vote intention (INTENCIONGR).

Reads:  data/outputs/votes_<run>.json, data/processed/persona_sample.parquet

Same three questions as the media evaluation (metrics.py), for each layer:
  1. Is each person right?           Cohen's kappa (+ accuracy, macro-F1), vs two baselines
  2. Is the overall mix right?       Jensen-Shannon divergence, overall and within age / sex
  3. Does it exaggerate group gaps?  Cramér's V of the vote by age / sex, LLM / real

The personas were drawn with probability proportional to PESO, so they already represent the
weighted population: no weights are applied here.

Usage:
    python -m synthetic_electorate.evaluate.votes                       # default run (answers.RUN)
    python -m synthetic_electorate.evaluate.votes data/outputs/x.json   # any votes file
"""

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from synthetic_electorate.evaluate.metrics import GROUPS, cramers_v, fmt, js, verdict
from synthetic_electorate.paths import OUTPUTS, PROCESSED


DEFAULT_RUN = "gpt-4o-mini_T0.3"     # same as generate/answers.py RUN

TARGETS = {
    "kappa":    0.40,   # pass if kappa >= 0.40 ("moderate" agreement)
    "js":       0.10,   # pass if JS <= 0.10
    "v_ratio":  1.5,    # pass if V(LLM) / V(real) <= 1.5
}

# Recalled 2023 vote -> the same answer in the 2026 options (for the "same as 2023" baseline).
# Sumar does not stand in 2026, so it has no equivalent.
RECALL_TO_2026 = {
    "CCa": "Coalición Canaria-Municipalistas Primero Canarias",
    "UPN": "UPN-PP",
    "No votó": "No votaría",
    "Nulo": "Voto nulo",
}


def load_data(path):
    """One row per persona: real intention, recalled vote, age group, sex and the answer per layer."""
    with open(path, encoding="utf-8") as f:
        votes = pd.DataFrame(json.load(f)).T
    votes.index = votes.index.astype(int)

    real = pd.read_parquet(PROCESSED / "persona_sample.parquet")
    real.index = real["REGISTRO_ID"].astype(int)
    real = real[["INTENCIONGR", "RECUERDO"] + list(GROUPS)]
    real = real[real["INTENCIONGR"] != "N.C."]                # no answer: nothing to compare with

    data = real.join(votes, how="inner")
    data["BASE_MOST_COMMON"] = data["INTENCIONGR"].mode()[0]
    data["BASE_2023"] = data["RECUERDO"].map(lambda r: RECALL_TO_2026.get(r, r))
    return data


def evaluate(data, col):
    """All metrics for one column of answers (a layer or a baseline)."""
    m = data.dropna(subset=[col])
    truth, guess = m["INTENCIONGR"].astype(str), m[col].astype(str)
    cats = sorted(set(truth) | set(guess))

    out = {
        "n": len(m),
        "accuracy": accuracy_score(truth, guess),
        "macro_f1": f1_score(truth, guess, average="macro", zero_division=0),
        "kappa": cohen_kappa_score(truth, guess),
        "js": {"overall": js(truth, guess, cats)},
        "v": {},
    }
    for group in GROUPS:
        per_group = {g: js(sub["INTENCIONGR"], sub[col], cats) for g, sub in m.groupby(group, observed=True)}
        sizes = m[group].value_counts()
        out["js"][group] = sum(v * sizes[g] for g, v in per_group.items()) / sizes[list(per_group)].sum()
        v_real, v_llm = cramers_v(m[group], truth), cramers_v(m[group], guess)
        out["v"][group] = (v_real, v_llm, v_llm / v_real if v_real and v_llm is not None else None)
    return out


def main(path=None):
    path = Path(path) if path else OUTPUTS / f"votes_{DEFAULT_RUN}.json"
    data = load_data(path)
    layers = sorted(c.removeprefix("VOTO_") for c in data.columns if c.startswith("VOTO_L"))

    print(f"\nVote: LLM vs real intention ({len(data)} personas, {path.name})")
    print(f"Targets: kappa >= {TARGETS['kappa']}, JS <= {TARGETS['js']}, V ratio <= {TARGETS['v_ratio']}x\n")

    print("Baselines")
    for col, name in [("BASE_MOST_COMMON", f"always '{data['BASE_MOST_COMMON'].iloc[0]}'"),
                      ("BASE_2023", "same as 2023 vote")]:
        r = evaluate(data, col)
        print(f"  {name:<26} kappa {r['kappa']:.2f}, accuracy {r['accuracy']:.0%}, macro-F1 {r['macro_f1']:.2f}")
    print()

    passed_layers = []
    for layer in layers:
        r = evaluate(data, "VOTO_" + layer)
        checks = []
        print(f"{layer}, n = {r['n']}")

        v = verdict(r["kappa"], TARGETS["kappa"], higher_is_better=True)
        checks.append(v)
        print(f"  [{v:<4}] 1. Each person   kappa {r['kappa']:.2f}, accuracy {r['accuracy']:.0%}, "
              f"macro-F1 {r['macro_f1']:.2f}")

        for key, label in [("overall", "overall")] + [(g, f"within {GROUPS[g]}") for g in GROUPS]:
            v = verdict(r["js"][key], TARGETS["js"], higher_is_better=False)
            checks.append(v)
            print(f"  [{v:<4}] 2. Overall mix   JS {r['js'][key]:.2f} {label}")

        for g, (v_r, v_l, ratio) in r["v"].items():
            v = verdict(ratio, TARGETS["v_ratio"], higher_is_better=False)
            checks.append(v)
            print(f"  [{v:<4}] 3. Group gaps    {GROUPS[g]}: V real {fmt(v_r)}, LLM {fmt(v_l)}, "
                  f"ratio {fmt(ratio, '{:.1f}x')}")

        ok = all(c == "PASS" for c in checks)
        if ok:
            passed_layers.append(layer)
        print(f"  {layer}: {'PASS' if ok else 'FAIL'} ({checks.count('PASS')}/{len(checks)} checks)\n")

    print(f"Layers that pass every check: {', '.join(passed_layers) if passed_layers else 'none'}")
    return passed_layers


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
