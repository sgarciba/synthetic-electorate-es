"""
Turn a respondent's answers into persona text, and ask an LLM to guess their media habits (L4).
Used by pipeline.py (step "personas").
"""

import json
import pandas as pd
from synthetic_electorate.config import CODEBOOK_FILE


def persona_summary(row, sentences):
    """Convert a pd Series (one respondent, some columns) to persona text, using the sentence dictionary."""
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

    return summary.strip()


def cis_options(variable, keep_no_procede=False):
    """Answer labels of a CIS variable, read from the codebook.

    Drops N.S. / N.C. (no real answer) and the "(NO LEER) " interviewer note.
    """
    with open(CODEBOOK_FILE, encoding="utf-8") as f:
        labels = json.load(f)["variables"][variable]["values"].values()
    options = [label.replace("(NO LEER) ", "") for label in labels if label not in ("N.S.", "N.C.")]
    if not keep_no_procede:
        options = [o for o in options if o != "No procede"]
    return options


def enrichment_schema():
    """JSON schema that only allows the CIS answer options."""
    medio = list(cis_options("MEDIO_1"))                              # same list as MEDIO_2
    redes = list(cis_options("REDES", keep_no_procede=True))          # "No procede" = no social media as a source
    return {
        "name": "fuentes_informacion",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "MEDIO_1_LLM": {"type": "string", "enum": medio},
                "MEDIO_2_LLM": {"type": "string", "enum": medio},
                "REDES_LLM": {"type": "string", "enum": redes},
            },
            "required": ["MEDIO_1_LLM", "MEDIO_2_LLM", "REDES_LLM"],
            "additionalProperties": False,
        },
    }


def enrichment(client, summary, model, temperature):
    """Ask an LLM to guess how this person gets political information (CIS P1 / P1a)."""

    medio_text = "\n".join(f"    - {o}" for o in cis_options("MEDIO_1"))
    redes_text = "\n".join(f"    - {o}" for o in cis_options("REDES", keep_no_procede=True))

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
        response_format={"type": "json_schema", "json_schema": enrichment_schema()},
    )

    return json.loads(response.choices[0].message.content)
