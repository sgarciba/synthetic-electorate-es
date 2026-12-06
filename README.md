# synthetic-electorate-es 🇪🇸 — Can LLM personas reproduce how Spain voted?

> **Stage 1: Persona creation & validation** for the 29 November 2026 Spanish general election (29N)

This project builds a **synthetic electorate**: one LLM persona for each respondent of the CIS pre-election survey. It then measures how faithfully those personas reproduce real vote choice, **nationally, by segment (age, gender, occupation) and person by person**.

It's the first stage of a larger project. Later stages use the validated personas as agents on a simulated social-media platform, to test how different feed algorithms affect party loyalty. Stage 1 answers the prior question: **can these personas be trusted at all?**

---

## Research questions

1. **Fidelity:** how closely does the synthetic vote distribution match the real one, nationally and within each segment?
2. **Information:** how much does fidelity improve as we give each persona more information about the person (demographics → social position → attitudes → past vote)?
3. **Gaps between groups:** does the LLM reproduce the real gaps between groups (men vs women, young vs old, workers vs professionals), or exaggerate them (stereotyping)?

---

## Data

| Source | What we use | Role |
|---|---|---|
| **CIS pre-election macro-survey, 2026 general election** (≈45k interviews) | Demographics, attitudes, recalled 2023 vote, **vote intention for 29N** | Persona attributes + ground truth (segment and individual level) |
| **CIS post-election survey, 2026** *(expected early 2027)* | Reported vote on 29N | Replacement ground truth: the pipeline is re-run when it's released |
| **Ministerio del Interior** | National vote share per party on 29N | Ground truth (national level) |

All CIS microdata is free and anonymised. Distributions are always computed with the **CIS sampling weights**, because the raw sample over-represents some recalled-vote groups.

---

## Method

### 1. Persona layers (the main experiment)

Each respondent becomes a second-person persona prompt (*"You are a 34-year-old woman from Valencia…"*). We add information in four cumulative layers:

| Layer | Adds | Example fields |
|---|---|---|
| **L1** | Demographics | sex, age, region, municipality size, education |
| **L2** | Social position | occupation, social class, income band, religion and how often they practise |
| **L3** | Attitudes | left–right self-placement (1–10), ratings of party leaders, main problems facing Spain |
| **L4** | Political history | recalled vote in 2023 |

Rules:
- The **target (29N vote intention) is never in the prompt**.
- **No invented fields** (hobbies, names, personality). They make the LLM fill gaps with stereotypes and would contaminate the validation.
- Respondents are split **80/20**: the 20% held out is used for final reporting.

### 2. Generation

For each persona × layer, ask: *"If the general election were held tomorrow, which party would you vote for?"* with a fixed list of parties plus "would not vote / don't know".

One model, zero-shot: `gpt-4o-mini`.

Temperature = 1.0 for the main experiment. It keeps the model's natural spread of answers; lower values push every persona onto its single most likely party. Every other model setting stays at its default.

Fixed settings: 5 answers per persona (needed to measure invariance), party order shuffled on every call (avoids position bias), prompts in Spanish (matches the survey wording), max 10 tokens, and one fixed, logged seed.

### 3. Validation at three levels

| Level | Compared with | Metrics |
|---|---|---|
| **National** | Interior Ministry vote shares | Cosine similarity, KL divergence, absolute error (pp) per party |
| **Segment** (age, gender, occupation) | Weighted CIS vote intention per segment | Cosine & KL per segment · gap between segments: Cohen's *d* synthetic vs real |
| **Individual** | Each respondent's own stated intention | Accuracy, macro-F1, Cohen's κ, confusion matrix |
| **Invariance** | The persona's own k samples | Standard deviation / share of answers picking the most common party |

Metric definitions:

- **Cosine similarity:** $\cos(P,Q)=\frac{\sum_i p_i q_i}{\lVert P\rVert\,\lVert Q\rVert}$. Target > 0.90.
- **KL divergence:** $D_{KL}(P\Vert Q)=\sum_i p_i \ln\frac{p_i}{q_i}$, with real data as $P$ and $\varepsilon=10^{-10}$. Target < 0.10.
- **Cohen's d:** $d=\frac{\bar x_A-\bar x_B}{s_{pooled}}$. Stereotyping if $d_{synthetic}\gg d_{real}$.
- **Cohen's κ:** $\kappa=\frac{p_o-p_e}{1-p_e}$, which is agreement beyond chance.

> Each level can pass or fail on its own. A model can match the national total while failing most individuals (errors cancel out), or get individuals right while exaggerating the gaps between groups. All levels are reported for every layer.

### 4. Sensitivity check: temperature

The main experiment varies the layers, not the temperature. As a robustness check, the best-performing layer (expected: L3) is re-run at **T = 0.3 and T = 0.7**. One figure shows the expected trade-off: lower temperature tends to raise individual accuracy (macro-F1) but squashes the spread within groups, which worsens distribution fidelity (KL) and inflates the gaps between groups.

---

## Results *(placeholder)*

| Layer | Cosine (nat.) | KL (nat.) | Mean KL (segments) | Macro-F1 | κ |
|---|---|---|---|---|---|
| L1 | – | – | – | – | – |
| L2 | – | – | – | – | – |
| L3 | – | – | – | – | – |
| L4 | – | – | – | – | – |

Hypothesis, based on prior work in Germany and the EU: L1 performs poorly and L4 performs well. The interesting finding is **how close L3 gets without recalled vote**.

**Temperature sensitivity** (best layer):

| Temperature | KL (nat.) | Mean KL (segments) | Macro-F1 | Invariance (SD) |
|---|---|---|---|---|
| 0.3 | – | – | – | – |
| 0.7 | – | – | – | – |
| 1.0 | – | – | – | – |

---

## Repository structure

```
synthetic-electorate-es/
├── data/
│   ├── raw/            # CIS microdata + Interior results (not committed)
│   ├── interim/        # cleaned, labelled parquet
│   └── processed/      # persona table + train/test split
├── src/
│   ├── data/           # download, parse, recode, weights
│   ├── personas/       # layer definitions → prompt builder
│   ├── generate/       # OpenAI client, caching, retries
│   └── evaluate/       # metrics: cosine, KL, d, κ, F1, invariance
├── notebooks/          # EDA + results figures
├── configs/            # layers.yaml, generation.yaml, parties.yaml
├── results/            # metrics tables + figures
└── README.md
```

## Quickstart *(planned)*

```bash
pip install -r requirements.txt
python -m src.data.download        # fetch CIS + Interior data into data/raw
python -m src.data.prepare         # clean, recode, weight, split
python -m src.generate.run --layer L3
python -m src.evaluate.run --layer L3
python -m src.generate.run --layer L3 --temperature 0.3   # sensitivity check
```

Every run logs the model version, prompt template hash, temperature, seed and timestamp. Generated answers are cached so a run never pays twice.

---

## Limitations

- **Vote intention ≠ vote.** Until the post-election survey is released, the segment and individual ground truth is pre-election intention, with undecided voters and late swings.
- **Knowledge cutoff.** A model trained after 29N may "know" the result; one trained before may not know new party brands. The model's cutoff is reported.
- **Survey biases are inherited.** Even weighted, the CIS sample is not the electorate. The national check against official results guards against simply copying survey bias.
- **Personas ≠ people.** Good fidelity on vote choice doesn't mean the personas are valid for other behaviours (Stage 2 tests this).

## Ethics

This project doesn't forecast elections or recommend votes. It evaluates a method. Parties are treated symmetrically in prompts and reporting, and no individual-level CIS data is redistributed.

## References

- Argyle et al. (2023). *Out of One, Many: Using Language Models to Simulate Human Samples.* Political Analysis.
- von der Heyde, Haensch & Wenz (2025). *Vox Populi, Vox AI? Using Large Language Models to Estimate German Vote Choice.* Social Science Computer Review.
- von der Heyde, Haensch & Wenz (2024). *United in Diversity? Contextual Biases in LLM-Based Predictions of the 2024 European Parliament Elections.* arXiv:2409.09045.
- Bisbee et al. (2024). *Synthetic Replacements for Human Survey Data? The Perils of Large Language Models.* Political Analysis.
- Barrie, C. *Generative AI for Social Science* (course materials, weeks 7–9).