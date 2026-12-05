# IndustReal PSR metrics

`psr_utils.py` ports the step conversion and the step metrics (F1, delay, procedure order similarity) of the official
IndustReal repository (`PSR/psr_utils.py`). `procedure_info.json` is the official step list (`PSR/procedure_info.json`).
Both are distributed under the Apache License 2.0 (`LICENSE`). `dam_lev` re-implements `weighted_levenshtein.dam_lev`
with uniform weights, so no C extension is needed.
