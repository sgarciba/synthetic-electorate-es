"""
Stage 3b. Turn each sampled respondent into persona text, one text per layer (L1-L4, cumulative).
L1-L3 come from the survey answers; L4 adds the LLM's guesses of how the person gets political information.

Reads:  data/processed/persona_sample.parquet, configs/persona_dic_sentences.json
Writes: data/processed/personas_summary.json  ({REGISTRO_ID: {"L1": ..., "L2": ..., "L3": ..., "L4": ...}})
        data/processed/personas_enrichment.csv  (LLM predictions, one row per REGISTRO_ID)

Usage:
    python -m synthetic_electorate.personas
"""

import json

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from synthetic_electorate.paths import CONFIGS, INTERIM, PROCESSED, ROOT

load_dotenv(ROOT / ".env")   # puts OPENAI_API_KEY from .env into the environment
client = OpenAI()            # reads OPENAI_API_KEY from the environment


LAYERS = { # cumulative: L2 = L1 + L2 columns, etc.
    "L1": ["SEXO", "EDADEXACTA", "CCAA", "TAMUNI", "ESTUDIOS",
           "SITLAB", "CNO11R", "RELALAB", "CLASESUB", "INGRESHOG", "RELIGION", "ECIVIL"],
    "L2": ["SEXO", "EDADEXACTA", "CCAA", "TAMUNI", "ESTUDIOS",
           "SITLAB", "CNO11R", "RELALAB", "CLASESUB", "INGRESHOG", "RELIGION", "ECIVIL",
           "ESCIDEOL",                                                                      # New columns
           "LIDERESVALORA_1", "LIDERESVALORA_2", "LIDERESVALORA_3", "LIDERESVALORA_4",      # New columns
           "LIDERESCONOCE_1", "LIDERESCONOCE_2", "LIDERESCONOCE_3", "LIDERESCONOCE_4"],     # New columns
    "L3": ["SEXO", "EDADEXACTA", "CCAA", "TAMUNI", "ESTUDIOS",
           "SITLAB", "CNO11R", "RELALAB", "CLASESUB", "INGRESHOG", "RELIGION", "ECIVIL",
           "ESCIDEOL",
           "LIDERESVALORA_1", "LIDERESVALORA_2", "LIDERESVALORA_3", "LIDERESVALORA_4",
           "LIDERESCONOCE_1", "LIDERESCONOCE_2", "LIDERESCONOCE_3", "LIDERESCONOCE_4", 
           "RECUERDO"],                                                                     # New columns
}

ENRICH_COLUMNS = ["MEDIO_1_LLM", "MEDIO_2_LLM", "REDES_LLM"]
ENRICH_MODEL = "gpt-4o-mini"
ENRICH_TEMPERATURE = 0.7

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


def cis_options(variable, keep_no_procede=False):
    """Answer labels of a CIS variable, read from the codebook.

    Drops N.S. / N.C. (no real answer) and the "(NO LEER) " interviewer note.
    """
    with open(INTERIM / "cis_3584_codebook.json", encoding="utf-8") as f:
        labels = json.load(f)["variables"][variable]["values"].values()
    options = [label.replace("(NO LEER) ", "") for label in labels if label not in ("N.S.", "N.C.")]
    if not keep_no_procede:
        options = [o for o in options if o != "No procede"]
    return options


MEDIO_OPTIONS = cis_options("MEDIO_1")                          # same list as MEDIO_2
REDES_OPTIONS = cis_options("REDES", keep_no_procede=True)      # "No procede" = no social media as a source

ENRICH_SCHEMA = {                               # the model can only answer with these options
    "name": "fuentes_informacion",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "MEDIO_1_LLM": {"type": "string", "enum": MEDIO_OPTIONS},
            "MEDIO_2_LLM": {"type": "string", "enum": MEDIO_OPTIONS},
            "REDES_LLM": {"type": "string", "enum": REDES_OPTIONS},
        },
        "required": ENRICH_COLUMNS,
        "additionalProperties": False,
    },
}


def enrichment(summary, model=ENRICH_MODEL, temperature=ENRICH_TEMPERATURE):
    """Ask an LLM to guess how this person gets political information (CIS P1 / P1a)."""

    medio_text = "\n".join(f"    - {o}" for o in MEDIO_OPTIONS)
    redes_text = "\n".join(f"    - {o}" for o in REDES_OPTIONS)

    prompt = f"""
    Eres un asistente que completa perfiles de personas para un estudio sociológico. Te doy la descripción
    de una persona real, basada en una encuesta. Indica cómo se informa esta persona sobre política,
    de forma coherente con su descripción.

    Descripción:
    {summary}

    Devuelve SOLO un JSON con estos tres campos. Copia cada respuesta exactamente como aparece en su lista:
    - "MEDIO_1_LLM": el medio por el que más se informa sobre política y elecciones.
    - "MEDIO_2_LLM": el medio por el que se informa en segundo lugar. Debe ser distinto del primero,
      salvo que la respuesta sea "No se informa, no le interesa la política".
    Opciones para MEDIO_1_LLM y MEDIO_2_LLM:
{medio_text}
    - "REDES_LLM": la red social que más sigue para informarse sobre política y elecciones.
      Responde "No procede" si ni MEDIO_1_LLM ni MEDIO_2_LLM es "Redes sociales".
    Opciones para REDES_LLM:
{redes_text}
    """

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        response_format={"type": "json_schema", "json_schema": ENRICH_SCHEMA},
    )

    return json.loads(response.choices[0].message.content)


def main():
    df = pd.read_parquet(PROCESSED / "persona_sample.parquet")
    df = df.set_index(df['REGISTRO_ID'].astype(int))   # 205087.0 -> 205087

    for layer, columns in LAYERS.items():
        df[layer] = df[columns].apply(persona_summary, axis=1)

    # LLM guesses
    answers = df["L3"].apply(enrichment)
    new_cols = pd.DataFrame(answers.tolist(), index=answers.index)
    df = df.join(new_cols)
    df["L4"] = df[LAYERS["L3"] + ENRICH_COLUMNS].apply(persona_summary, axis=1)

    summary_df = df[list(LAYERS.keys()) + ["L4"]].copy()
    summary_df.to_json(PROCESSED / "personas_summary.json", orient="index", force_ascii=False)

    # LLM predictions as a table (join with persona_sample.parquet on REGISTRO_ID to compare)
    df[ENRICH_COLUMNS].to_csv(PROCESSED / "personas_enrichment.csv", index_label="REGISTRO_ID")
    print(f"Saved {len(df)} persona texts and guesses to {PROCESSED}")


if __name__ == "__main__":
    main()