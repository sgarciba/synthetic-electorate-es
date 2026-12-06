"""
Stage 3a. Draw the weighted, stratified subsample of respondents who become personas.

Reads:  data/processed/respondents.parquet, configs/sampling.yaml
Writes: data/processed/persona_sample.parquet
To do:  strata, sample size, how PESO is used, fixed seed; keep the train/test flag.
"""
