"""
The whole Stage 1 pipeline, in order. Each step reads what the previous one saved to disk, so any
step can be re-run on its own. Settings live in config.py; the step modules only hold functions.

    data      respondents.parquet         (data/build_dataset.py; not in the default run)
    eda       results/eda/                (eda/report.py; not in the default run)
    sample    persona_sample.parquet      (sample.py)
    personas  personas_summary.json       (personas.py; calls the LLM)
              personas_enrichment.csv
    answers   votes_<run>.json            (answers.py; calls the LLM)
    evaluate  printed PASS / FAIL report  (evaluation/)

Usage:
    python -m synthetic_electorate.pipeline                     # sample, personas, answers, evaluate
    python -m synthetic_electorate.pipeline data                # only these steps, in this order
    python -m synthetic_electorate.pipeline sample personas

The CIS files in data/interim/ come from a one-off step that is not part of this pipeline:
    python -m synthetic_electorate.data.prepare_cis --src data/raw/MD3584
"""

import json
import sys

import pandas as pd
import yaml
from dotenv import load_dotenv
from openai import OpenAI

from synthetic_electorate import config
from synthetic_electorate.config import (ENRICHMENT_FILE, OUTPUTS, RESPONDENTS_FILE, ROOT, SAMPLE_FILE,
                                         SENTENCES_FILE, SUMMARY_FILE, VARIABLE_MAP_FILE, VOTES_FILE)
from synthetic_electorate.answers import answer_code, persona_response, vote_options
from synthetic_electorate.evaluation import eval_media, eval_votes
from synthetic_electorate.personas import enrichment, persona_summary
from synthetic_electorate.sample import allocate, draw


def llm_client():
    """OpenAI client; the key is read from .env in the project root."""
    load_dotenv(ROOT / ".env")
    return OpenAI()


def step_data():
    """Build the respondent table from the CIS files and the variable map."""
    from synthetic_electorate.data import build_dataset
    build_dataset.main()


def step_eda():
    """Exploratory tables and figures (results/eda/)."""
    from synthetic_electorate.eda import report
    report.main()


def step_sample():
    """Draw the personas: a PESO-weighted, stratified sample of respondents."""
    df = pd.read_parquet(RESPONDENTS_FILE)
    allocation = allocate(df, config.N_SAMPLE, config.STRAT_COLUMNS)
    sample = draw(df, allocation, config.STRAT_COLUMNS, config.SEED)

    sample.to_parquet(SAMPLE_FILE, index=False)
    print(f"Saved {len(sample):,} personas ({sample['SPLIT'].value_counts().to_dict()})")


def step_personas():
    """Persona texts L1-L3 from the survey; L4 adds the LLM's guesses of their media habits."""
    df = pd.read_parquet(SAMPLE_FILE)
    df = df.set_index(df["REGISTRO_ID"].astype(int))          # 205087.0 -> 205087
    with open(SENTENCES_FILE, encoding="utf-8") as f:
        sentences = json.load(f)

    for layer, columns in config.LAYERS.items():
        df[layer] = df[columns].apply(persona_summary, axis=1, sentences=sentences)

    client = llm_client()
    guesses = df["L3"].apply(lambda text: enrichment(client, text, config.ENRICH_MODEL, config.ENRICH_TEMPERATURE))
    df = df.join(pd.DataFrame(guesses.tolist(), index=guesses.index))
    df["L4"] = df[config.LAYERS["L3"] + config.ENRICH_COLUMNS].apply(persona_summary, axis=1, sentences=sentences)

    df[list(config.LAYERS) + ["L4"]].to_json(SUMMARY_FILE, orient="index", force_ascii=False)
    df[config.ENRICH_COLUMNS].to_csv(ENRICHMENT_FILE, index_label="REGISTRO_ID")
    print(f"Saved {len(df):,} persona texts (L1-L4) and media guesses")


def step_answers():
    """Ask each persona the vote question, once per layer."""
    with open(VARIABLE_MAP_FILE, encoding="utf-8") as f:
        options = vote_options(yaml.safe_load(f))
    with open(SUMMARY_FILE, encoding="utf-8") as f:
        summaries = json.load(f)

    client = llm_client()
    rows = {}
    for rid, layers in summaries.items():
        row = {}
        for layer in config.LAYERS_TO_ASK:
            if not layers.get(layer):                          # no text for this layer: skip
                continue
            answer = persona_response(client, layers[layer], config.VOTE_QUESTION, options,
                                      f"{config.SEED}-{rid}-{layer}", config.VOTE_MODEL, config.VOTE_TEMPERATURE)
            code = answer_code(answer)
            row["VOTO_CODIGO_" + layer] = code
            row["VOTO_" + layer] = options.get(code)           # None if the code doesn't exist
        rows[rid] = row

    columns = [f"{c}_{layer}" for layer in config.LAYERS_TO_ASK for c in ("VOTO_CODIGO", "VOTO")]
    votes = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=columns)

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    votes.to_json(VOTES_FILE, orient="index", force_ascii=False)
    print(f"Saved votes for {len(votes):,} personas to {VOTES_FILE.name}")


def step_evaluate():
    """Compare media guesses and votes with the real answers; PASS / FAIL against the targets."""
    real = pd.read_parquet(SAMPLE_FILE)
    real.index = real["REGISTRO_ID"].astype(int)

    guesses = pd.read_csv(ENRICHMENT_FILE, index_col="REGISTRO_ID")
    media_ok = eval_media.report(real.join(guesses, how="inner"),
                                 config.MEDIA_VARIABLES, config.GROUPS, config.MEDIA_TARGETS)

    with open(VOTES_FILE, encoding="utf-8") as f:
        votes = pd.DataFrame(json.load(f)).T
    votes.index = votes.index.astype(int)
    known = real[real["INTENCIONGR"] != "N.C."]               # no answer: nothing to compare with
    vote_layers = eval_votes.report(known.join(votes, how="inner"), config.LAYERS_TO_ASK,
                                    config.GROUPS, config.VOTE_TARGETS)
    return media_ok and bool(vote_layers)


STEPS = {
    "data": step_data,
    "eda": step_eda,
    "sample": step_sample,
    "personas": step_personas,
    "answers": step_answers,
    "evaluate": step_evaluate,
}
DEFAULT_STEPS = ["sample", "personas", "answers", "evaluate"]


def main(steps=None):
    steps = steps or DEFAULT_STEPS
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        sys.exit(f"Unknown step(s): {', '.join(unknown)}. Choose from: {', '.join(STEPS)}")
    for name in steps:
        print(f"\n=== {name} ===")
        STEPS[name]()


if __name__ == "__main__":
    main(sys.argv[1:])
