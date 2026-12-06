"""
Stage 1b. Build the analysis-ready respondent table from the approved variable map.

Reads:  data/interim/cis_3584.parquet, configs/variable_map.yaml
Writes: data/processed/respondents.parquet
To do:  keep only mapped variables; derive EDAD_GRUPO, OCUPACION_GRUPO, BLOQUE;
        turn 'No procede' (0) and N.S./N.C. codes into missing; add an 80/20 train/test flag.
"""
