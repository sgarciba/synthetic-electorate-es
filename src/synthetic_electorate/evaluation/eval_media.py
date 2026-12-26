"""
Media habits: compare the LLM's guesses (MEDIO_1_LLM, MEDIO_2_LLM, REDES_LLM) with the real answers.
Used by pipeline.py (step "evaluate").

Three questions, for each variable:
  1. Is each person right?           Cohen's kappa (+ accuracy), vs always giving the most common answer
  2. Is the overall mix right?       Jensen-Shannon divergence (0 = identical, 1 = completely different)
  3. Does it exaggerate group gaps?  Cramér's V real vs LLM, by age and by sex (ratio 1.0 = faithful)
"""

import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats.contingency import association
from sklearn.metrics import accuracy_score, cohen_kappa_score


def js(real, llm, cats):
    """Jensen-Shannon divergence between two answer columns, over the same categories."""
    p = real.value_counts(normalize=True).reindex(cats, fill_value=0)
    q = llm.value_counts(normalize=True).reindex(cats, fill_value=0)
    return jensenshannon(p, q, base=2) ** 2


def mean_js_within(m, real_col, llm_col, group, cats):
    """JS within each group (e.g. each age band), averaged with the group sizes as weights."""
    total = 0
    for g, sub in m.groupby(group, observed=True):
        total += js(sub[real_col], sub[llm_col], cats) * len(sub)
    return total / len(m)


def cramers_v(groups, answers):
    """Cramér's V; None if there is nothing to compare (one group or one answer only)."""
    table = pd.crosstab(groups, answers)
    if min(table.shape) < 2:
        return None
    return association(table, method="cramer")


def v_ratio(group_col, real, llm):
    """How much stronger the group gap is in the LLM answers than in the real ones (1.0 = same)."""
    v_real = cramers_v(group_col, real)
    v_llm = cramers_v(group_col, llm)
    if not v_real or v_llm is None:
        return None
    return v_llm / v_real


def evaluate(data, col, groups):
    """All the numbers for one media variable."""
    m = data.dropna(subset=[col, col + "_LLM"])          # drop real N.S. / N.C.
    real, llm = m[col], m[col + "_LLM"]
    cats = sorted(set(real) | set(llm))

    result = {
        "n": len(m),
        "kappa": cohen_kappa_score(real, llm),
        "accuracy": accuracy_score(real, llm),
        "most_common": real.value_counts(normalize=True).iloc[0],   # accuracy of always guessing it
        "js": js(real, llm, cats),
    }
    for group, name in groups.items():
        result["js_" + name] = mean_js_within(m, col, col + "_LLM", group, cats)

    if col == "REDES":   # group gaps: only people who name a network, in both answers
        m = m[(m[col] != "No procede") & (m[col + "_LLM"] != "No procede")]
    for group, name in groups.items():
        result["v_ratio_" + name] = v_ratio(m[group], m[col], m[col + "_LLM"])
    return result


def report(data, variables, groups, targets):
    """Print one table: one row per media variable, with PASS / FAIL. True only if all pass."""
    rows = {}
    for col in variables:
        rows[col] = evaluate(data, col, groups)
    table = pd.DataFrame(rows).T.astype(float)

    # A variable passes only if every check meets its target (a check that can't be computed fails)
    js_cols = [c for c in table.columns if c.startswith("js")]
    v_cols = [c for c in table.columns if c.startswith("v_ratio")]
    passed = ((table["kappa"] >= targets["kappa"])
              & (table[js_cols] <= targets["js"]).all(axis=1)
              & (table[v_cols] <= targets["v_ratio"]).all(axis=1))
    table["result"] = passed.map({True: "PASS", False: "FAIL"})

    print(f"\nMedia habits: LLM vs real answers ({len(data)} personas)")
    print(f"Targets: kappa >= {targets['kappa']}, every JS <= {targets['js']}, "
          f"every V ratio <= {targets['v_ratio']}\n")
    print(table.round(2).to_string())

    return bool(passed.all())
