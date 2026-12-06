"""
Stage 3. Assemble the final persona table: one row per sampled respondent, a column per layer
(and per enrichment condition).

Reads:  outputs of sample.py, layers.py, enrich.py
Writes: data/processed/personas.parquet
"""
