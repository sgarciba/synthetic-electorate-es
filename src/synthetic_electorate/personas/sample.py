"""
Stage 3a. Draw the weighted, stratified subsample of respondents who become personas.

Reads:  data/processed/respondents.parquet
Writes: data/processed/persona_sample.parquet

Usage:
    python -m synthetic_electorate.personas.sample
"""

import numpy as np
import pandas as pd

from synthetic_electorate.paths import PROCESSED


N_SAMPLE = 100                        # total personas to draw
STRAT_COLUMNS = ["EDADGRUPO", "SEXO"] # cells; each gets its PESO-weighted share of N_SAMPLE
SEED = 42                             # fixed seed = same sample every run


def allocate(df):
    """Step 1: how many people each cell gets: its share of the (weighted) population.

    Largest-remainder rounding, so the cell sizes always add up to exactly N_SAMPLE.
    """
    share = df.groupby(STRAT_COLUMNS, observed=True)["PESO"].sum() / df["PESO"].sum()
    expected_allocation = share * N_SAMPLE
    exact_allocation = np.floor(expected_allocation).astype(int)
    leftover = N_SAMPLE - exact_allocation.sum()
    biggest_remainders = (expected_allocation - exact_allocation).sort_values(ascending=False).index[:leftover]
    exact_allocation[biggest_remainders] += 1
    return exact_allocation


def draw(df, exact_allocation):
    """Step 2: within each cell, draw without replacement with probability ∝ PESO."""
    rng = np.random.default_rng(SEED)
    picked = []
    for cell, group in df.groupby(STRAT_COLUMNS, observed=True):
        n = int(exact_allocation.get(cell, 0))
        if n == 0:
            continue
        p = group["PESO"] / group["PESO"].sum()
        picked.extend(rng.choice(group.index, size=n, replace=False, p=p))
    return df.loc[picked]


def main():
    df = pd.read_parquet(PROCESSED / "respondents.parquet")

    exact_allocation = allocate(df)          # 1
    sample = draw(df, exact_allocation)      # 2

    # 3. Save (all columns kept, including SPLIT = train/test flag)
    sample.to_parquet(PROCESSED / "persona_sample.parquet", index=False)
    print(f"Saved {len(sample):,} personas to {PROCESSED / 'persona_sample.parquet'}")
    print(sample["SPLIT"].value_counts().to_string())
    return sample


if __name__ == "__main__":
    main()
