"""
Run the pipeline stages in order: processing -> eda -> personas -> generate -> evaluate.

Each stage reads only what the previous stage wrote to disk, so any stage can be re-run alone.
Planned CLI: python -m synthetic_electorate.pipeline --until personas  (or --only eda)
"""
