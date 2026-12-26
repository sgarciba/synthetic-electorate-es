"""
Stage 5. Media habits: compare the LLM's guesses with the real survey answers.

Reads:  data/processed/persona_sample.parquet (real MEDIO_1, MEDIO_2, REDES)
        data/processed/personas_enrichment.csv (MEDIO_1_LLM, MEDIO_2_LLM, REDES_LLM)

Usage:
    python -m synthetic_electorate.eval_media
"""

import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats.contingency import association
from sklearn.metrics import accuracy_score, cohen_kappa_score

from synthetic_electorate.paths import PROCESSED


VARIABLES = {"MEDIO_1": "main source", "MEDIO_2": "second source", "REDES": "social network"}
GROUPS = {"EDADGRUPO": "age", "SEXO": "sex"}

TARGETS = {
    "kappa":    0.20,   # pass if kappa >= 0.20 (better than chance, "fair" agreement)
    "js":       0.10,   # pass if JS <= 0.10
    "v_ratio":  1.5,    # pass if V(LLM) / V(real) <= 1.5
}

def load_data():
    """Real answers + LLM guesses, one row per persona that has a guess."""
    real = pd.read_parquet(PROCESSED / "persona_sample.parquet")
    real["REGISTRO_ID"] = real["REGISTRO_ID"].astype(int)
    llm = pd.read_csv(PROCESSED / "personas_enrichment.csv")
    return real.merge(llm, on="REGISTRO_ID", how="inner")


def individual(m, col):
    """1. Is each person right?"""
    top_answer, top_share = next(iter(m[col].value_counts(normalize=True).items()))
    return {
        "accuracy": accuracy_score(m[col], m[col + "_LLM"]),
        "kappa": cohen_kappa_score(m[col], m[col + "_LLM"]),
        "baseline": top_share,
        "baseline_answer": top_answer,
    }


def js(real, llm, cats):
    """Jensen-Shannon divergence between two answer columns, over the same categories."""
    p = real.value_counts(normalize=True).reindex(cats, fill_value=0)
    q = llm.value_counts(normalize=True).reindex(cats, fill_value=0)
    return jensenshannon(p, q, base=2) ** 2


def mix(m, col):
    """2. Is the overall mix right? Overall, and averaged over groups (weighted by group size)."""
    cats = sorted(set(m[col]) | set(m[col + "_LLM"]))
    out = {"overall": js(m[col], m[col + "_LLM"], cats)}
    for group in GROUPS:
        per_group = {g: js(sub[col], sub[col + "_LLM"], cats)
                     for g, sub in m.groupby(group, observed=True)}
        sizes = m[group].value_counts()
        out[group] = sum(v * sizes[g] for g, v in per_group.items()) / sizes[list(per_group)].sum()
    return out


def cramers_v(groups, answers):
    """Cramér's V; None if there is nothing to compare (one group or one answer only)."""
    table = pd.crosstab(groups, answers)
    if min(table.shape) < 2:
        return None
    return association(table, method="cramer")


def stereotype(m, col):
    """3. Does it exaggerate group gaps? Cramér's V real vs LLM, for each grouping."""
    if col == "REDES":   # only people who name a network, in both answers
        m = m[(m[col] != "No procede") & (m[col + "_LLM"] != "No procede")]
    out = {}
    for group in GROUPS:
        v_real, v_llm = cramers_v(m[group], m[col]), cramers_v(m[group], m[col + "_LLM"])
        ratio = v_llm / v_real if v_real and v_llm is not None else None
        out[group] = (v_real, v_llm, ratio)
    return out


def fmt(x, pattern="{:.2f}"):
    return "–" if x is None else pattern.format(x)


def verdict(value, target, higher_is_better):
    """PASS / FAIL against a target; N/A when the value could not be computed."""
    if value is None:
        return "N/A"
    ok = value >= target if higher_is_better else value <= target
    return "PASS" if ok else "FAIL"


def main():
    data = load_data()
    print(f"\nMedia habits: LLM vs real answers ({len(data)} personas)")
    print(f"Targets: kappa >= {TARGETS['kappa']}, JS <= {TARGETS['js']}, V ratio <= {TARGETS['v_ratio']}x\n")

    results = []                                         # (variable, check, verdict)
    for col, name in VARIABLES.items():
        m = data.dropna(subset=[col, col + "_LLM"])        # drop real N.S. / N.C.
        ind, mx, st = individual(m, col), mix(m, col), stereotype(m, col)
        print(f"{col} ({name}), n = {len(m)}")

        # 1. Each person
        v = verdict(ind["kappa"], TARGETS["kappa"], higher_is_better=True)
        results.append((col, "kappa", v))
        print(f"  [{v:<4}] 1. Each person   kappa {ind['kappa']:.2f}, accuracy {ind['accuracy']:.0%}"
              f"  (always '{ind['baseline_answer']}': {ind['baseline']:.0%})")

        # 2. Overall mix: overall and within each grouping
        for key, label in [("overall", "overall")] + [(g, f"within {GROUPS[g]}") for g in GROUPS]:
            v = verdict(mx[key], TARGETS["js"], higher_is_better=False)
            results.append((col, f"JS {label}", v))
            print(f"  [{v:<4}] 2. Overall mix   JS {mx[key]:.2f} {label}")

        # 3. Group gaps
        for g, (v_r, v_l, r) in st.items():
            v = verdict(r, TARGETS["v_ratio"], higher_is_better=False)
            results.append((col, f"V ratio {GROUPS[g]}", v))
            print(f"  [{v:<4}] 3. Group gaps    {GROUPS[g]}: V real {fmt(v_r)}, LLM {fmt(v_l)}, "
                  f"ratio {fmt(r, '{:.1f}x')}")
        print()

    counts = {v: sum(1 for *_, x in results if x == v) for v in ("PASS", "FAIL", "N/A")}
    passed = counts["FAIL"] == 0 and counts["N/A"] == 0
    print(f"Overall: {'PASS' if passed else 'FAIL'}  "
          f"({counts['PASS']} passed, {counts['FAIL']} failed, {counts['N/A']} not computable)")
    return passed


if __name__ == "__main__":
    main()
