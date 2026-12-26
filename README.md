# synthetic-electorate-es 🇪🇸 — Can LLM personas reproduce how Spain voted?

> **Stage 1: Persona creation & validation** for the 29 November 2026 Spanish general election (29N)

This project builds a **synthetic electorate**: one LLM persona for each respondent of the CIS pre-election survey. It then measures how faithfully those personas reproduce real vote choice, **nationally, by segment (age, gender, occupation) and person by person**.

It's the first stage of a larger project. Later stages use the validated personas as agents on a simulated social-media platform, to test how different feed algorithms affect party loyalty. Stage 1 answers the prior question: **can these personas be trusted at all?**

---

## Research questions

1. **Fidelity:** how closely does the synthetic vote distribution match the real one, nationally and within each segment?
2. **Information:** how much does fidelity improve as we give each persona more information about the person (demographics and social position → attitudes → past vote → LLM-invented details)?
3. **Gaps between groups:** does the LLM reproduce the real gaps between groups (men vs women, young vs old, workers vs professionals), or exaggerate them (stereotyping)?
4. **Invented details:** when the LLM fills in attributes the survey also measured (how people get political information), does it match reality or stereotype by age and sex?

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

Each respondent becomes a second-person persona prompt (*"You are a 34-year-old woman from Valencia…"*). Information is added in three cumulative layers built only from real survey answers, plus a fourth layer with details guessed by an LLM:

| Layer | Adds | Fields |
|---|---|---|
| **L1** | Demographics and social position | sex, age, region, municipality size, education, employment status, occupation, employment relation, social class, household income, religion, marital status |
| **L2** | Attitudes | left–right self-placement (1–10), ratings of 4 party leaders (or not knowing them) |
| **L3** | Political history | recalled vote in 2023 |
| **L4** | LLM-guessed details | how the person gets political information: main source, second source, social network |

Rules:
- The **target (29N vote intention) is never in the prompt**.
- **No invented fields in L1–L3**: only real survey answers. Invented details (as in Törnberg et al., 2023) are tested separately in L4.
- **How L4 is made:** `gpt-5.4-mini` (temperature 0.7) reads the L3 text and guesses the answers to the CIS questions on information sources (P1, P1a). It must choose from the CIS answer options, read from the codebook and enforced with a JSON schema. The guesses are saved as `MEDIO_1_LLM`, `MEDIO_2_LLM` and `REDES_LLM`, next to the real `MEDIO_1`, `MEDIO_2` and `REDES`, so they can be checked against what each person really said (section 5).
- Respondents are split **80/20**: the 20% held out is used for final reporting.

### 2. Generation

For each persona × layer, ask: *"En las próximas elecciones generales del 29 de noviembre 2026, ¿a qué partido votaría Ud.?"* The options are the 2026 candidacies in the CIS recode (`INTENCIONGR`), plus other party, blank vote, spoiled vote, would not vote and don't know yet.

One model, zero-shot: `gpt-5.4-mini` (the pilot used `gpt-4o-mini`). The persona text is the system message, and the question and options are the user message.

Temperature = **0.3**. The persona picks one code from a closed list, so this step needs a consistent choice, not varied text. The trade-off is that low values favour each persona's most likely party, which can narrow the spread of votes (see section 4).

Fixed settings: the model returns the numeric code of one option as JSON, which is mapped back to the party name. The party order is shuffled on every call with a fixed seed (reduces position bias), and prompts are in Spanish (matches the survey wording).

*Planned:* 5 answers per persona, needed to measure invariance. The pilot below uses 1.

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

The main experiment varies the layers, not the temperature: it runs at T = 0.3. As a robustness check, the best-performing survey layer (L3 in the pilot) will be re-run at **T = 0.7 and T = 1.0**. The expected trade-off is that lower temperature raises individual accuracy (macro-F1) but squashes the spread within groups, which worsens distribution fidelity (KL) and inflates the gaps between groups.

### 5. Media habits: are the LLM's guesses right?

The L4 guesses are compared with the real answers, for each of the three variables, with one question per level:

| Question | Metric | Target (`MEDIA_TARGETS` in `config.py`) |
|---|---|---|
| **Is each person right?** | Cohen's κ (with accuracy and the "always the most common answer" baseline) | κ ≥ 0.20 |
| **Is the overall mix right?** | Jensen–Shannon divergence (0 = identical, 1 = completely different), overall and averaged within age groups and within sex | JS ≤ 0.10 |
| **Does it exaggerate group gaps?** | Cramér's V of the answer by age and by sex, LLM ÷ real (1.0 = faithful, > 1 = stereotyping) | ratio ≤ 1.5 |

- **Jensen–Shannon rather than KL:** it is symmetric, bounded and does not break when the LLM never uses a category.
- **Social network gaps** are computed only for people who name a network, in both the real and the guessed answer.
- **Quality gate:** each check prints PASS, FAIL or N/A (not computable, e.g. only one group present). The overall verdict is PASS only if every check passes. Personas that fail should not be used in later stages.
- The targets are a first choice and still to be justified. They should be fixed before the large run, so the bar is not tuned to the results.

---

## Results

### First full run (1,000 personas): insights and recommendations

`gpt-5.4-mini`, one answer per persona and layer, enrichment T = 0.7, vote T = 0.3. 974 personas with a stated intention.

| | κ | Accuracy | JS overall | JS within age / sex | Gate |
|---|---|---|---|---|---|
| Baseline: always PSOE | 0.00 | 31% | 0.48 | 0.49 / 0.48 | – |
| Baseline: same as 2023 | 0.38 | 48% | 0.25 | 0.27 / 0.25 | – |
| L1 (demographics, social position) | 0.06 | 27% | 0.20 | 0.25 / 0.23 | FAIL |
| L2 (+ attitudes) | 0.41 | 54% | 0.18 | 0.20 / 0.18 | FAIL |
| **L3 (+ 2023 vote)** | **0.45** | **56%** | **0.09** | 0.12 / 0.10 | FAIL |
| L4 (+ media guesses) | 0.45 | 56% | 0.10 | 0.13 / 0.11 | FAIL |

**Insights**
- **Better than the baselines, not good enough for the gate.** L3 beats "same as 2023" on every measure, but the vote mix is just above the JS target within age and within sex.
- **Attitudes carry the signal.** Ideology and leader ratings take κ from 0.06 to 0.41. The 2023 vote adds a little more, and the media guesses add nothing.
- **The personas repeat the 2023 vote.** Loyal voters are 95% right, but people who change party are only 14% right, and they make 93% of the errors among 2023 party voters. First-time voters are not the problem: 5% of all errors.
- **Big parties are over-predicted.** PSOE 43% vs 31% real, PP 26% vs 17%. VOX, undecided voters and regional or new parties are under-predicted (Compromís 1 vs 15, EH Bildu 5 vs 11, Frente Amplio 0 vs 27).
- **2023 Sumar voters are lost.** The LLM sends them to PSOE or Podemos. It doesn't know Frente Amplio as Sumar's successor or link Valencian Sumar voters to Compromís.
- **Media guesses are stereotyped by age.** The age gap in news source is 2.2× the real one, and the second source is no better than chance (κ 0.03).

**Recommendations**
1. Describe the 2026 parties in the vote options (for example, Frente Amplio as Sumar's successor), and show only the parties that stand in the persona's region.
2. Add the unused leader ratings (`LIDERESVALORA_5–7`: Delgado, Rufián, Montero) to L2, and `PROBVOTO` (likelihood of voting) to help with undecided voters and non-voters.
3. Add the province (`PROV`), and add region to the evaluation groups. Small regions need oversampling.
4. Don't add `CERCANIA` or `SIMPATIA`: they are almost the vote itself.
5. Justify the gate targets, for example against the spread between real polls, before reporting PASS or FAIL as a finding.

### Pilot: individual level (100 personas)

*Run with the earlier layer design: L1 = demographics, L2 = + social position, L3 = + attitudes and 2023 vote, L4 = + LLM-invented likes, dislikes, hobbies and personality (`gpt-4o`, T = 1.0). These texts are no longer generated.*

One answer per persona and layer, `gpt-4o-mini`, T = 0.3. Compared with each respondent's own stated intention (`INTENCIONGR`), unweighted, train and test respondents together.

| Layer | Accuracy (all 100) | Accuracy (88 decided) | Macro-F1 | κ |
|---|---|---|---|---|
| L1 | 32% | 36% | 0.12 | 0.07 |
| L2 | 31% | 35% | 0.06 | 0.00 |
| **L3** | **67%** | **76%** | **0.36** | **0.57** |
| L4 | 66% | 75% | 0.40 | 0.56 |
| *Baseline: always PSOE* | 37% | 42% | 0.04 | 0.00 |
| *Baseline: same vote as 2023* | 55% | 63% | 0.28 | 0.46 |

"Decided" excludes the 12 respondents who answered "No sabe todavía".

- **Demographics and social position are not enough.** L1 and L2 score below always answering PSOE. L2 gives PSOE to 80 of 100 personas (real: 37) and VOX to none (real: 17).
- **L3 makes the difference, and does more than copy the 2023 vote.** It is right for all 55 respondents whose 2023 answer matches their current one, and for 12 of the other 45.
- **Enrichment shows no measurable gain.** L4 changes 11 votes compared with L3, for a net effect of −1.
- **Known errors:** L2–L4 never predict an undecided respondent, PSOE is over-predicted in every layer, and only 1 of the 10 former Sumar voters is right in L3.

With 100 personas, the margin of error on accuracy is about ±9 points, so these results are indicative only. Because L3 added attitudes and recalled vote together, the pilot could not say how much each one contributes; the new layers separate them.

The invented hobbies and personality traits were also very repetitive (*reflexiva* in 47% of personas, *senderismo* in 37%) and partly followed ideology (*tradicional* only at the far right). That is why L4 now guesses attributes the survey also measured: the guesses can be checked against the truth.

### Full validation *(pending)*

| Layer | Cosine (nat.) | KL (nat.) | Mean KL (segments) | Invariance (SD) |
|---|---|---|---|---|
| L1 | – | – | – | – |
| L2 | – | – | – | – |
| L3 | – | – | – | – |
| L4 | – | – | – | – |

**Temperature sensitivity** (best survey layer):

| Temperature | KL (nat.) | Mean KL (segments) | Macro-F1 | Invariance (SD) |
|---|---|---|---|---|
| 0.3 | – | – | – | – |
| 0.7 | – | – | – | – |
| 1.0 | – | – | – | – |

---

## Repository structure

```
synthetic-electorate-es/
├── data/                        # not committed
│   ├── raw/                     # CIS microdata + Interior results
│   ├── interim/                 # labelled parquet + codebook
│   ├── processed/               # respondents, persona sample, persona texts, LLM media guesses
│   └── outputs/                 # persona votes, one file per model and temperature
├── src/synthetic_electorate/
│   ├── data/                    # load CIS data, build the respondent table
│   ├── eda/                     # exploratory analysis
│   ├── config.py                # every setting: folders and files, sample size, layers, models, targets
│   ├── pipeline.py              # runs every step in order (the only entry point)
│   ├── sample.py                # who becomes a persona
│   ├── personas.py              # L1–L4 texts + LLM media guesses
│   ├── answers.py               # vote question
│   └── evaluation/              # eval_media.py (media guesses), eval_votes.py (votes), both PASS/FAIL
├── configs/                     # variable_map.yaml, persona_dic_sentences.json (column → sentence)
├── results/                     # EDA tables + figures
└── README.md
```

## Quickstart

Needs Python 3.11+, the CIS 3584 microdata in `data/raw/`, and a `.env` file in the project root with `OPENAI_API_KEY=...`.

```bash
pip install -r requirements.txt
pip install -e .
python -m synthetic_electorate.data.prepare_cis --src data/raw/MD3584   # once: CIS files into data/interim/
python -m synthetic_electorate.pipeline data                            # once: respondents.parquet
python -m synthetic_electorate.pipeline                                 # sample, personas, answers, evaluate
```

Steps can also be run on their own, in the order given, e.g. `python -m synthetic_electorate.pipeline evaluate` or `... pipeline sample personas`. The `data` step (rebuild respondents.parquet) and the `eda` step (exploratory tables and figures) are not part of the default run: run `... pipeline data` first on a fresh checkout. All settings are in `src/synthetic_electorate/config.py`.

`personas` and `answers` call the OpenAI API (`N_SAMPLE` × 1 and × 4 calls). Each run repeats every call and overwrites the previous output.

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
- Törnberg, P. et al. (2023). *Simulating Social Media Using Large Language Models to Evaluate Alternative News Feed Algorithms.* arXiv:2310.05984.
- Bisbee et al. (2024). *Synthetic Replacements for Human Survey Data? The Perils of Large Language Models.* Political Analysis.
- Barrie, C. *Generative AI for Social Science* (course materials, weeks 7–9).