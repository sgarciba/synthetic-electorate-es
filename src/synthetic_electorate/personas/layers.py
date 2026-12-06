"""
Stage 3b. Turn each respondent's coded answers into Spanish persona text, layer by layer (L1-L4).

Reads:  data/processed/persona_sample.parquet, configs/layers.yaml
Writes: (used by build.py)
Rule:   the target (vote intention) never appears in the text; only real survey answers are used.
"""
