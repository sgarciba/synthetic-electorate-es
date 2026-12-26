"""
Stage 4. Ask each persona the vote question.

Reads:  data/processed/personas_summary.json, configs/variable_map.yaml
Writes: data/outputs/votes_<model>_T<temperature>.json  (one file per run setting)

Usage:
    python -m synthetic_electorate.generate.answers
"""


import json
import pandas as pd
import yaml
import random
from dotenv import load_dotenv
from openai import OpenAI
from synthetic_electorate.paths import CONFIGS, PROCESSED, ROOT, OUTPUTS

load_dotenv(ROOT / ".env")   # puts OPENAI_API_KEY from .env into the environment
client = OpenAI()            # reads OPENAI_API_KEY from the environment

MODEL = "gpt-4o-mini"
TEMPERATURE = 0.3
SEED = 42
LAYERS_TO_ASK = ["L1", "L2", "L3", "L4"]
RUN = f"{MODEL}_T{TEMPERATURE}"         # names the output files of this setting


def load_inputs():
    """Read the variable map (YAML) and the codebook (JSON)."""
    with open(CONFIGS / "variable_map.yaml", encoding="utf-8") as f:
        vmap = yaml.safe_load(f)       
    with open(PROCESSED / "personas_summary.json", encoding="utf-8") as f:
        summaries = json.load(f)
        
    return vmap, summaries


def persona_response(persona, question, options, order_seed, model=MODEL, temperature=TEMPERATURE):
    """
    Reads: each persona summary
    Returns: the predicted party that this person will vote
    """

    # New order on every call, but the same order for the same persona and layer on every run
    rng = random.Random(order_seed)
    items = rng.sample(list(options.items()), k=len(options))
    options_text = "\n".join(f"{code}: {label}" for code, label in items)

    prompt = f"""
    Te están haciendo una encuesta. Responde como la persona descrita, según su situación y sus opiniones.

    Pregunta: {question}

    Opciones (código: respuesta):
    {options_text}

    Elige una sola opción y devuelve SOLO un JSON con su código numérico: {{"voto": <código>}}
    """
    
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": persona},
                  {"role": "user", "content": prompt}],
        temperature=temperature,
        response_format={"type": "json_object"},   # the answer is always valid JSON
        )
        
    return json.loads(response.choices[0].message.content)
    
def main():    
    
    vmap, summaries = load_inputs()
    
    # 1. Question
    question = 'En las próximas elecciones generales del 29 de noviembre 2026, ¿a qué partido votaría Ud.?'

    # 2. Options (possible answers)
    true_responses = vmap.get("target").get("vote_intention").get("values")
    options = {code: label for code, label in true_responses.items() if code != 9999}   # no N.C.

    # 3. Ask each persona, once per layer: one row per persona, a code and a party column per layer
    rows = {}
    for rid, layers in summaries.items():
        row = {}
        for layer in LAYERS_TO_ASK:
            if not layers.get(layer):                         # no text for this layer: skip
                continue
            answer = persona_response(layers[layer], question, options, f"{SEED}-{rid}-{layer}")
            try:
                code = int(answer["voto"])
            except (KeyError, TypeError, ValueError):        # malformed answer
                code = None
            row["VOTO_CODIGO_" + layer] = code
            row["VOTO_" + layer] = options.get(code)          # None if the code doesn't exist
        rows[rid] = row

    columns = [f"{c}_{layer}" for layer in LAYERS_TO_ASK for c in ("VOTO_CODIGO", "VOTO")]
    response_df = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=columns)

    # 5. Save answers
    out = OUTPUTS / f"votes_{RUN}.json"
    response_df.to_json(out, orient="index", force_ascii=False)
    print(f"Saved votes for {len(response_df)} personas to {out}")


if __name__ == "__main__":
    main()