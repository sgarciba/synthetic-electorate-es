"""
All the settings of the pipeline, in one place: folders, files, sample, layers, models and targets.
Change values here, not in the step modules.
"""
from pathlib import Path

# --- Folders --------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]   # synthetic-electorate-es/ (this file is src/synthetic_electorate/config.py)
DATA = ROOT / "data"
RAW = DATA / "raw"                           # CIS microdata, never edited
INTERIM = DATA / "interim"                   # CIS files as parquet + codebook
PROCESSED = DATA / "processed"               # respondents, personas
OUTPUTS = DATA / "outputs"                   # votes
CONFIGS = ROOT / "configs"                   # variable map, sentence dictionary
RESULTS = ROOT / "results"                   # EDA tables and figures

# --- Files each step reads and writes ------------------------------------------------------
RESPONDENTS_FILE = PROCESSED / "respondents.parquet"         # data
SAMPLE_FILE = PROCESSED / "persona_sample.parquet"           # sample
SUMMARY_FILE = PROCESSED / "personas_summary.json"           # personas: L1-L4 texts
ENRICHMENT_FILE = PROCESSED / "personas_enrichment.csv"      # personas: LLM media guesses
CODEBOOK_FILE = INTERIM / "cis_3584_codebook.json"
VARIABLE_MAP_FILE = CONFIGS / "variable_map.yaml"
SENTENCES_FILE = CONFIGS / "persona_dic_sentences.json"

# --- Sample (sample.py) ---------------------------------------------------------------------
N_SAMPLE = 1000                          # total personas to draw
STRAT_COLUMNS = ["EDADGRUPO", "SEXO"]    # cells; each gets its PESO-weighted share of N_SAMPLE
SEED = 42                                # fixed seed = same sample and same prompts every run

# --- Persona layers (personas.py) -----------------------------------------------------------
# Cumulative: each layer has the columns of the previous one plus its own.
L1_COLUMNS = ["SEXO", "EDADEXACTA", "CCAA", "TAMUNI", "ESTUDIOS",          # demographics
              "SITLAB", "CNO11R", "RELALAB", "CLASESUB", "INGRESHOG", "RELIGION", "ECIVIL"]  # social position
L2_COLUMNS = ["ESCIDEOL",                                                  # attitudes
              "LIDERESVALORA_1", "LIDERESVALORA_2", "LIDERESVALORA_3", "LIDERESVALORA_4",
              "LIDERESCONOCE_1", "LIDERESCONOCE_2", "LIDERESCONOCE_3", "LIDERESCONOCE_4"]
L3_COLUMNS = ["RECUERDO"]                                                  # 2023 vote

LAYERS = {
    "L1": L1_COLUMNS,
    "L2": L1_COLUMNS + L2_COLUMNS,
    "L3": L1_COLUMNS + L2_COLUMNS + L3_COLUMNS,
}

# L4 = L3 + the LLM's guesses of how the person gets political information
ENRICH_COLUMNS = ["MEDIO_1_LLM", "MEDIO_2_LLM", "REDES_LLM"]
ENRICH_MODEL = "gpt-5.4-mini"
ENRICH_TEMPERATURE = 0.7

# --- Vote question (answers.py) -------------------------------------------------------------
VOTE_QUESTION = "En las próximas elecciones generales del 29 de noviembre 2026, ¿a qué partido votaría Ud.?"
VOTE_MODEL = "gpt-5.4-mini"
VOTE_TEMPERATURE = 0.3
LAYERS_TO_ASK = ["L1", "L2", "L3", "L4"]
RUN = f"{VOTE_MODEL}_T{VOTE_TEMPERATURE}"     # names the votes file of this setting
VOTES_FILE = OUTPUTS / f"votes_{RUN}.json"     # answers

# --- Evaluation (evaluation/) ---------------------------------------------------------------
GROUPS = {"EDADGRUPO": "age", "SEXO": "sex"}
MEDIA_VARIABLES = {"MEDIO_1": "main source", "MEDIO_2": "second source", "REDES": "social network"}

MEDIA_TARGETS = {
    "kappa":    0.20,   # pass if kappa >= 0.20 (better than chance, "fair" agreement)
    "js":       0.10,   # pass if JS <= 0.10
    "v_ratio":  1.5,    # pass if V(LLM) / V(real) <= 1.5
}
VOTE_TARGETS = {
    "kappa":    0.40,   # pass if kappa >= 0.40 ("moderate" agreement)
    "js":       0.10,   # pass if JS <= 0.10
    "v_ratio":  1.5,    # pass if V(LLM) / V(real) <= 1.5
}
