"""
Stage 4. Ask each persona the vote question.

Reads:  data/processed/personas_summary.json, configs/variable_map.yaml
Writes: data/outputs/personas_votes.json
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

rng = random.Random(42)


def load_inputs():
    """Read the variable map (YAML) and the codebook (JSON)."""
    with open(CONFIGS / "variable_map.yaml", encoding="utf-8") as f:
        vmap = yaml.safe_load(f)       
    with open(PROCESSED / "personas_summary.json", encoding="utf-8") as f:
        summaries = json.load(f)
        
    return vmap, summaries


def persona_response(persona, question, options, model='gpt-4o-mini', temperature=0.3):
    """
    Reads: each persona summary
    Returns: the predicted party that this person will vote
    """

    items = rng.sample(list(options.items()), k=len(options))     # new order on every call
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

    # 3. Ask each persona, once per layer
    df = pd.DataFrame(summaries).T
    response_df = pd.DataFrame(index=df.index)

    for layer in df.columns[:4]:
        answers = df[layer].apply(persona_response, question=question, options=options)
        response_df["VOTO_CODIGO_" + layer] = answers.apply(lambda a: int(a["voto"]))
        response_df["VOTO_" + layer] = response_df["VOTO_CODIGO_" + layer].map(options)   # NaN if the code doesn't exist

    # 4. Save answers
    response_df.to_json(OUTPUTS / "personas_votes.json", orient="index", force_ascii=False)

if __name__ == "__main__":
    main()