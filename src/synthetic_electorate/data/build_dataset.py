"""
Stage 1b. Build the analysis-ready respondent table from the approved variable map.

Reads:  data/interim/cis_3584.parquet, configs/variable_map.yaml
Writes: data/processed/respondents.parquet

Usage:
    python -m synthetic_electorate.data.build_dataset
"""

import json
import re

import numpy as np
import pandas as pd
import yaml

from synthetic_electorate.config import CONFIGS, INTERIM, PROCESSED


NOT_AN_ANSWER = re.compile(r"^(N\.S\.?|N\.C\.?|No procede\.?|No sabe, duda|N\.S\./No recuerda)$")
KEEP_AS_IS = {"INTENCIONGR", "VOTOSIMG"}          # target: 9998/9999 are real categories
NOT_CATEGORIES = {"EDADEXACTA", "ESCIDEOL", "PESO"}   # + every LIDERESVALORA_* (checked by prefix)
NO_PROCEDE_IS_ANSWER = {"REDES"}  # "No procede" = social media is not a main source, so it is kept

PARTY_BLOCS = ["IZQUIERDA", "CENTRO_IZQUIERDA", "CENTRO_DERECHA", "DERECHA"]
NATIONAL_BASE = PARTY_BLOCS + ["BLANCO", "OTRO_PARTIDO"]

TEST_SHARE = 0.2
SEED = 42


def load_inputs():
    """Read the variable map (YAML) and the codebook (JSON)."""
    with open(CONFIGS / "variable_map.yaml", encoding="utf-8") as f:
        vmap = yaml.safe_load(f)          # the YAML becomes nested Python dicts and lists
    with open(INTERIM / "cis_3584_codebook.json", encoding="utf-8") as f:
        codebook = json.load(f)["variables"]
    return vmap, codebook


def find_variables(node):
    """Collect every 'variable:' in the map, plus the selected leader items."""
    found = []
    if isinstance(node, dict):
        if node.get("variable"):                          # e.g. {"variable": "SEXO", ...}
            found.append(node["variable"])
        if "selected_items" in node:                      # LIDERESVALORA_1..4
            for item in node["selected_items"]:
                found += [item, item.replace("VALORA", "CONOCE")]   # + matching "knows the leader"
        for child in node.values():                       # go one level deeper
            found += find_variables(child)
    return found


def select_columns(vmap):
    """Step 1: read only the mapped columns."""
    cols = ["REGISTRO"] + list(dict.fromkeys(find_variables(vmap)))   # drop duplicates, keep order
    df = pd.read_parquet(INTERIM / "cis_3584.parquet", columns=cols)
    return df.rename(columns={"REGISTRO": "REGISTRO_ID"})


def set_missing(df, codebook):
    """Step 2: 'no real answer' codes become NaN (target left as is)."""
    df = df.copy()
    for col in df.columns:
        if col in KEEP_AS_IS or col not in codebook:
            continue
        labels = codebook[col]["values"]
        bad_codes = [float(code) for code, label in labels.items() if NOT_AN_ANSWER.match(label.strip())
                     and not (col in NO_PROCEDE_IS_ANSWER and label.startswith("No procede"))]
        if bad_codes:
            df[col] = df[col].mask(df[col].isin(bad_codes))
    return df


def map_code2values(df, codebook):
    """Replace codes with their Spanish labels, only for categorical columns."""
    df = df.copy()
    for col in df.columns:
        if (col in NOT_CATEGORIES or col.startswith("LIDERESVALORA_")
                or col not in codebook or not codebook[col]["values"]):
            continue
        labels = {float(code): label.replace("(NO LEER) ", "")              # drop the interviewer note
                  for code, label in codebook[col]["values"].items()}
        df[col] = df[col].map(labels)
    return df


def add_age_group(df, vmap):
    """Step 3: EDADGRUPO from EDADEXACTA, using CIS's 7 age groups."""
    bins = vmap["segments"]["age_group"]["cut_edges_right_inclusive"]
    labels = vmap["segments"]["age_group"]["bins"]
    df["EDADGRUPO"] = pd.cut(df["EDADEXACTA"], bins=bins, labels=labels)
    return df


def add_bloc(df, vmap):
    """Step 5: BLOQUE from INTENCIONGR (party name -> bloc), including non-party answers."""
    party_to_bloc = {}
    for key, info in vmap["target"]["vote_bloc"]["mapping"].items():
        party = key.split(" ", 1)[1]                      # "1602 EH Bildu" -> "EH Bildu"
        party_to_bloc[party] = info["bloc"]
    for key, bloc in vmap["target"]["vote_bloc"]["non_party_codes"].items():
        party = key.split(" ", 1)[1]                      # "9998 No sabe todavía" -> "No sabe todavía"
        party_to_bloc[party] = bloc
    df["BLOQUE"] = df["INTENCIONGR"].map(party_to_bloc)
    return df


def add_flags(df):
    """Step 6: which comparisons each respondent counts in."""
    df["TIENEPARTIDO"] = df["BLOQUE"].isin(PARTY_BLOCS)       # person-by-person check
    df["BASENACIONAL"] = df["BLOQUE"].isin(NATIONAL_BASE)     # national check vs Interior
    return df


def add_split(df):
    """Step 7: 20% test drawn within each BLOQUE (stratified); fixed seed = same split every run."""
    test_index = df.groupby("BLOQUE").sample(frac=TEST_SHARE, random_state=SEED).index
    df["SPLIT"] = np.where(df.index.isin(test_index), "test", "train")
    return df


def main():
    vmap, codebook = load_inputs()

    df = select_columns(vmap)               # 1
    df = set_missing(df, codebook)          # 2
    df = map_code2values(df, codebook)
    df = add_age_group(df, vmap)            # 3
    df = add_bloc(df, vmap)                 # 5
    df = add_flags(df)                      # 6
    df = add_split(df)                      # 7

    # 8. Save
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / "respondents.parquet", index=False)
    print(f"Saved {len(df):,} rows × {df.shape[1]} columns to {PROCESSED / 'respondents.parquet'}")
    return df


if __name__ == "__main__":
    main()
