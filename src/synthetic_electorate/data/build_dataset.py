"""
Stage 1b. Build the analysis-ready respondent table from the approved variable map.

Reads:  data/interim/cis_3584.parquet, configs/variable_map.yaml
Writes: data/processed/respondents.parquet
To do:  keep only mapped variables; derive EDAD_GRUPO, OCUPACION_GRUPO, BLOQUE;
        turn 'No procede' (0) and N.S./N.C. codes into missing; add an 80/20 train/test flag.
"""


import yaml
import pandas as pd
from synthetic_electorate.paths import CONFIGS, INTERIM
import json
import re

with open(CONFIGS / "variable_map.yaml", encoding="utf-8") as f:
    vmap = yaml.safe_load(f)          # the YAML becomes nested Python dicts and lists

with open(INTERIM / "cis_3584_codebook.json", encoding="utf-8") as f:
    codebook = json.load(f)["variables"] 
    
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

# 1. Filter selected columns
cols = ["REGISTRO"] + list(dict.fromkeys(find_variables(vmap)))   # drop duplicates, keep order
df = pd.read_parquet(INTERIM / "cis_3584.parquet", columns=cols)

df = df.rename(columns={'REGISTRO': 'REGISTRO_ID'})


# 2. Missing Values
NOT_AN_ANSWER = re.compile(r"^(N\.S\.?|N\.C\.?|No procede\.?|No sabe, duda|N\.S\./No recuerda)$")
KEEP_AS_IS = {"INTENCIONGR", "VOTOSIMG"}          # target: 9998/9999 are real categories

for col in df.columns:
    if col in KEEP_AS_IS or col not in codebook:
        continue
    labels = codebook[col]["values"]
    bad_codes = [float(code) for code, label in labels.items() if NOT_AN_ANSWER.match(label.strip())]
    if bad_codes:
        df[col] = df[col].mask(df[col].isin(bad_codes))   # matching cells become NaN

df.head()

(df.isna().sum()/len(df))


# 3. EDADGRUPO bins
df['EDADEXACTA'].value_counts(dropna=False).sort_index()
