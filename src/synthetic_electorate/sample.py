"""
Draw the weighted, stratified subsample of respondents who become personas.
Used by pipeline.py (step "sample").
"""

import numpy as np


def allocate(df, n_sample, strata):
    """How many people each cell gets: its share of the (weighted) population.

    Largest-remainder rounding, so the cell sizes always add up to exactly n_sample.
    """
    share = df.groupby(strata, observed=True)["PESO"].sum() / df["PESO"].sum()
    expected_allocation = share * n_sample
    exact_allocation = np.floor(expected_allocation).astype(int)
    leftover = n_sample - exact_allocation.sum()
    biggest_remainders = (expected_allocation - exact_allocation).sort_values(ascending=False).index[:leftover]
    exact_allocation[biggest_remainders] += 1
    return exact_allocation


def draw(df, exact_allocation, strata, seed):
    """Within each cell, draw without replacement with probability ∝ PESO."""
    rng = np.random.default_rng(seed)
    picked = []
    for cell, group in df.groupby(strata, observed=True):
        n = int(exact_allocation.get(cell, 0))
        if n == 0:
            continue
        p = group["PESO"] / group["PESO"].sum()
        picked.extend(rng.choice(group.index, size=n, replace=False, p=p))
    return df.loc[picked]
