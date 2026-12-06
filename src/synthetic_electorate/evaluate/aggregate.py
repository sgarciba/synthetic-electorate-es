"""
Stage 5a. Map answers to parties and blocs (same table as the survey and Interior results) and
build weighted distributions: national, by segment, per persona.

Reads:  data/processed/answers_<run>.parquet, data/processed/respondents.parquet,
        configs/variable_map.yaml, data/raw/interior_29n_national.csv (national level only)
Writes: results/<run>/distributions.parquet
"""
