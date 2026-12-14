"""
Stage 3b. Turn each sampled respondent into persona text, one text per layer (L1-L3, cumulative).

Reads:  data/processed/persona_sample.parquet, configs/persona_dic_sentences.json
Writes: data/processed/personas_summary.json  ({REGISTRO_ID: {"L1": ..., "L2": ..., "L3": ...}})
"""

import numpy as np
import pandas as pd
import json
from synthetic_electorate.paths import PROCESSED, CONFIGS


LAYERS = { # cumulative: L2 = L1 + L2 columns, etc.
    "L1": ["SEXO", "EDADEXACTA", "CCAA", "TAMUNI", "ESTUDIOS"],
    "L2": ["SEXO", "EDADEXACTA", "CCAA", "TAMUNI", "ESTUDIOS",
           "SITLAB", "CNO11R", "RELALAB", "CLASESUB", "INGRESHOG", "RELIGION", "ECIVIL"],
    "L3": ["SEXO", "EDADEXACTA", "CCAA", "TAMUNI", "ESTUDIOS",
           "SITLAB", "CNO11R", "RELALAB", "CLASESUB", "INGRESHOG", "RELIGION", "ECIVIL",
           "ESCIDEOL",
           "LIDERESVALORA_1", "LIDERESVALORA_2", "LIDERESVALORA_3", "LIDERESVALORA_4",
           "LIDERESCONOCE_1", "LIDERESCONOCE_2", "LIDERESCONOCE_3", "LIDERESCONOCE_4", "RECUERDO"],
}


with open(CONFIGS / "persona_dic_sentences.json", encoding="utf-8") as f:
    sentences = json.load(f)


def persona_summary(row, sentences=sentences):
    '''convert a pd Series to a persona summary'''
    summary = ""

    for col, entry in sentences.items():
        if col not in row.index:                 # skips "_about" (and any column not in the data)
            continue
        value = entry.get("values", {}).get(row[col], row[col])

        if isinstance(value, dict):         
            value = value[row["SEXO"]]
        if pd.isna(value):   
            continue
        if isinstance(value, float):  
            value = int(value)

        summary += entry["template"].format(value=value) + " "

    summary = summary.strip()                    
    return summary
        


def main():
    df = pd.read_parquet(PROCESSED / "persona_sample.parquet")
    df = df.set_index(df['REGISTRO_ID'].astype(int))   # 205087.0 -> 205087
    
    for layer, columns in LAYERS.items():
        df[layer] = df[columns].apply(persona_summary, axis=1)
    
    summary_df = df[list(LAYERS.keys())].copy()
    summary_df.to_json(PROCESSED / "personas_summary.json", orient="index", force_ascii=False)
    
if __name__ == "__main__":
    main()