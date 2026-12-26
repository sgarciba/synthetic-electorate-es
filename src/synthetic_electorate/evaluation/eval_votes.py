"""
Vote: compare each persona's answer with the respondent's real vote intention (INTENCIONGR).
Used by pipeline.py (step "evaluate").

Same three questions as the media evaluation (eval_media.py), for each layer:
  1. Is each person right?           Cohen's kappa (+ accuracy, macro-F1), vs two baselines
  2. Is the overall mix right?       Jensen-Shannon divergence, overall and within age / sex
  3. Does it exaggerate group gaps?  Cramér's V of the vote by age / sex, LLM / real

The personas were drawn with probability proportional to PESO, so they already represent the
weighted population: no weights are applied here.
"""

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from synthetic_electorate.evaluation.eval_media import js, mean_js_within, v_ratio


# Recalled 2023 vote -> the same answer in the 2026 options (for the "same as 2023" baseline).
# Sumar does not stand in 2026, so it has no equivalent.
RECALL_TO_2026 = {
    "CCa": "Coalición Canaria-Municipalistas Primero Canarias",
    "UPN": "UPN-PP",
    "No votó": "No votaría",
    "Nulo": "Voto nulo",
}


def evaluate(data, col, groups):
    """All the numbers for one column of answers (a layer or a baseline)."""
    m = data.dropna(subset=[col]).copy()
    m["TRUTH"] = m["INTENCIONGR"].astype(str)
    m["GUESS"] = m[col].astype(str)
    cats = sorted(set(m["TRUTH"]) | set(m["GUESS"]))

    result = {
        "n": len(m),
        "kappa": cohen_kappa_score(m["TRUTH"], m["GUESS"]),
        "accuracy": accuracy_score(m["TRUTH"], m["GUESS"]),
        "macro_f1": f1_score(m["TRUTH"], m["GUESS"], average="macro", zero_division=0),
        "js": js(m["TRUTH"], m["GUESS"], cats),
    }
    for group, name in groups.items():
        result["js_" + name] = mean_js_within(m, "TRUTH", "GUESS", group, cats)
    for group, name in groups.items():
        result["v_ratio_" + name] = v_ratio(m[group], m["TRUTH"], m["GUESS"])
    return result


def report(data, layers, groups, targets):
    """Print one table: two baselines and every layer, with PASS / FAIL per layer."""
    data = data.copy()
    data["ALWAYS_MOST_COMMON"] = data["INTENCIONGR"].mode()[0]
    data["SAME_AS_2023"] = data["RECUERDO"].replace(RECALL_TO_2026)

    rows = {
        "always " + data["INTENCIONGR"].mode()[0]: evaluate(data, "ALWAYS_MOST_COMMON", groups),
        "same as 2023": evaluate(data, "SAME_AS_2023", groups),
    }
    for layer in layers:
        rows[layer] = evaluate(data, "VOTO_" + layer, groups)
    table = pd.DataFrame(rows).T.astype(float)

    # A layer passes only if every check meets its target
    js_cols = [c for c in table.columns if c.startswith("js")]
    v_cols = [c for c in table.columns if c.startswith("v_ratio")]
    passed = ((table["kappa"] >= targets["kappa"])
              & (table[js_cols] <= targets["js"]).all(axis=1)
              & (table[v_cols] <= targets["v_ratio"]).all(axis=1))
    table["result"] = passed.map({True: "PASS", False: "FAIL"})
    table.iloc[:2, -1] = "(baseline)"

    print(f"\nVote: LLM vs real intention ({len(data)} personas)")
    print(f"Targets: kappa >= {targets['kappa']}, every JS <= {targets['js']}, "
          f"every V ratio <= {targets['v_ratio']}\n")
    print(table.round(2).to_string())

    return [layer for layer in layers if table.loc[layer, "result"] == "PASS"]
