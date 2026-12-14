"""
Stage 3b. Turn each sampled respondent into persona text, one text per layer (L1-L3, cumulative).

Reads:  data/processed/persona_sample.parquet, configs/persona_dic_sentences.json
Writes: data/processed/personas_summary.json  ({REGISTRO_ID: {"L1": ..., "L2": ..., "L3": ...}})
"""

import json

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from synthetic_electorate.paths import CONFIGS, PROCESSED, ROOT

load_dotenv(ROOT / ".env")   # puts OPENAI_API_KEY from .env into the environment
client = OpenAI()            # reads OPENAI_API_KEY from the environment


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

ENRICH_COLUMNS = ["GUSTOS", "ANTIPATIAS", "AFICIONES", "PERSONALIDAD"]

with open(CONFIGS / "persona_dic_sentences.json", encoding="utf-8") as f:
    sentences = json.load(f)


def persona_summary(row, sentences=sentences):
    '''convert a pd Series to a persona summary'''
    summary = ""

    for col, entry in sentences.items():
        if col not in row.index:                 # skips "_about" (and any column not in the data)
            continue
        value = row[col]
        if "values" in entry:                    # only mapped columns (lists can't be looked up)
            value = entry["values"].get(value, value)

        if isinstance(value, dict):         
            value = value[row["SEXO"]]
        if isinstance(value, list):              # ["a", "b", "c"] -> "a, b y c"
            value = value[0] if len(value) == 1 else ", ".join(value[:-1]) + " y " + value[-1]
        if pd.isna(value):   
            continue
        if isinstance(value, float):  
            value = int(value)

        summary += entry["template"].format(value=value) + " "

    summary = summary.strip()                    
    return summary


def enrichment(summary, max_values=3, model="gpt-4o", temperature=1):
    """include a list of new attributes invented by an LLM"""
    
    prompt = f"""
    Eres un asistente que completa perfiles de personas para un estudio sociológico. Te doy la descripción
    de una persona real, basada en una encuesta. Añade detalles de su vida cotidiana que sean
    coherentes con esa descripción.

    Descripción:
    {summary}

    Devuelve SOLO un JSON con estos cuatro campos, en español. Cada campo es una lista de
    {max_values} elementos cortos, en minúsculas y sin punto final:
    - "GUSTOS": cosas que le gustan (comida, música, lugares, etc.), no actividades.
    Ejemplo: ["la paella", "el flamenco", "los paseos por la playa"]
    - "ANTIPATIAS": cosas que no soporta. Ejemplo: ["el tráfico", "las colas", "los videojuegos"]
    - "AFICIONES": actividades de su tiempo libre. Ejemplo: ["el pádel", "la jardinería", "leer"]
    - "PERSONALIDAD": adjetivos en femenino, para completar "Eres una persona ...".
    Ejemplo: ["tranquila", "desconfiada", "trabajadora"]

    No incluyas nada sobre política, partidos, ideología ni voto.
    """
    
    response = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": prompt}],
    temperature=temperature,
    response_format={"type": "json_object"},   # the answer is always valid JSON
    )
    
    return json.loads(response.choices[0].message.content)


def main():
    df = pd.read_parquet(PROCESSED / "persona_sample.parquet")
    df = df.set_index(df['REGISTRO_ID'].astype(int))   # 205087.0 -> 205087
    
    for layer, columns in LAYERS.items():
        df[layer] = df[columns].apply(persona_summary, axis=1)
    
    answers = df["L3"].apply(enrichment, max_values=3)
    new_cols = pd.DataFrame(answers.tolist(), index=answers.index)
    df = df.join(new_cols)
    df["L4"] = df[LAYERS["L3"] + ENRICH_COLUMNS].apply(persona_summary, axis=1)
    
    summary_df = df[list(LAYERS.keys()) + ["L4"] + ENRICH_COLUMNS].copy()
    summary_df.to_json(PROCESSED / "personas_summary.json", orient="index", force_ascii=False)
    
if __name__ == "__main__":
    main()