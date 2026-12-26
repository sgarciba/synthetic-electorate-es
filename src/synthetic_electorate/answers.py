"""
Ask a persona the vote question and read the party code from the answer.
Used by pipeline.py (step "answers").
"""

import json
import random


def vote_options(vmap):
    """Possible answers {code: label}: the 2026 candidacies in INTENCIONGR, without N.C."""
    values = vmap["target"]["vote_intention"]["values"]
    return {code: label for code, label in values.items() if code != 9999}


def persona_response(client, persona, question, options, order_seed, model, temperature):
    """Ask one persona the question; returns the model's JSON answer, e.g. {"voto": 1}."""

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


def answer_code(answer):
    """The party code in the answer, or None if the answer is malformed."""
    try:
        return int(answer["voto"])
    except (KeyError, TypeError, ValueError):
        return None
