"""
Stage 3c (experimental arm). Add invented details (e.g. name, hobbies, personality) to personas.

Reads:  persona texts from layers.py, configs/enrichment.yaml
Writes: (used by build.py)
Purpose: test whether invented details reduce bias or increase variance, compared with the
         plain layers. Keep it a separate, switchable condition and log everything it generates.
"""
