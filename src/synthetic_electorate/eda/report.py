"""
Stage 2. Exploratory analysis of the respondent table. Nothing downstream reads its output.

Reads:  data/processed/respondents.parquet, data/interim/cis_3584_codebook.json (category order)
Writes: results/eda/tables/*.csv, results/eda/figures/*.png, results/eda/summary.md

What it covers (all shares weighted with PESO unless the column says n):
    1. Target: distribution of BLOQUE and INTENCIONGR
    2. Missing data per persona field
    3. Distribution of every persona field
    4. Bloc mix within each category of each field (the relationship with the target)
    5. Strength of each field's link with the bloc (weighted Cramér's V), by layer
    6. Mean ideology and leader ratings by bloc
    7. Baseline: how well a simple model predicts the bloc from L1, L1-L2, L1-L3, L1-L4
       (5-fold cross-validation on the TRAIN split only; the test split is not touched)
    8. Segment sizes (for the persona sampling design) and train/test balance

Usage:
    python -m synthetic_electorate.eda.report
"""

import json

import matplotlib

matplotlib.use("Agg")  # write files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from synthetic_electorate.config import INTERIM, PROCESSED, RESULTS

OUT = RESULTS / "eda"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

WEIGHT = "PESO"
MISSING_LABEL = "(sin dato)"

# Persona fields by layer (cumulative in the experiment: L2 = L1 + L2 fields, ...)
LAYERS = {
    "L1": ["SEXO", "EDADGRUPO", "CCAA", "TAMUNI", "ESTUDIOS"],
    "L2": ["SITLAB", "CNO11R", "RELALAB", "CLASESUB", "INGRESHOG", "RELIGION", "ECIVIL"],
    "L3": ["ESCIDEOL", "LIDERESVALORA_1", "LIDERESVALORA_2", "LIDERESVALORA_3", "LIDERESVALORA_4"],
    "L4": ["RECUERDO"],
}
FIELD_LAYER = {f: layer for layer, fields in LAYERS.items() for f in fields}
NUMERIC = {"EDADEXACTA", "ESCIDEOL", "LIDERESVALORA_1", "LIDERESVALORA_2", "LIDERESVALORA_3", "LIDERESVALORA_4"}
LEADERS = {"LIDERESVALORA_1": "Sánchez", "LIDERESVALORA_2": "Feijóo",
           "LIDERESVALORA_3": "Abascal", "LIDERESVALORA_4": "Colau"}

# Blocs, left to right, plus everything without a party pooled at the end.
BLOCS = ["IZQUIERDA", "CENTRO_IZQUIERDA", "CENTRO_DERECHA", "DERECHA"]
NO_PARTY = "SIN_PARTIDO"     # INDECISO, NC, BLANCO, NULO, NO_VOTARIA, OTRO_PARTIDO
BLOC_ORDER = BLOCS + [NO_PARTY]
BLOC_LABEL = {"IZQUIERDA": "Izquierda", "CENTRO_IZQUIERDA": "Centro-izquierda",
              "CENTRO_DERECHA": "Centro-derecha", "DERECHA": "Derecha", NO_PARTY: "Sin partido / otros"}

# Colours: diverging red (left) <-> blue (right), grey for no party. Validated with the
# dataviz palette checker (CVD adjacent ΔE 15.4, normal-vision 20.6; two light steps sit
# below 3:1 on white, so every figure prints its values and has a CSV twin).
BLOC_COLOR = {"IZQUIERDA": "#c62f30", "CENTRO_IZQUIERDA": "#f08a8a",
              "CENTRO_DERECHA": "#84b9f3", "DERECHA": "#1b64be", NO_PARTY: "#bdbdbd"}
BLOC_TEXT = {"IZQUIERDA": "#ffffff", "CENTRO_IZQUIERDA": "#191919",
             "CENTRO_DERECHA": "#191919", "DERECHA": "#ffffff", NO_PARTY: "#191919"}
LAYER_COLOR = {"L1": "#257de0", "L2": "#f47230", "L3": "#00b894", "L4": "#f2a600"}  # categorical slots 1-4
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ_BLUE = "Blues"


# --------------------------------------------------------------------------- helpers

def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.color": INK_2, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.dpi": 150, "savefig.bbox": "tight",
    })


def load():
    df = pd.read_parquet(PROCESSED / "respondents.parquet")
    df["BLOQUE5"] = df["BLOQUE"].where(df["BLOQUE"].isin(BLOCS), NO_PARTY)
    with open(INTERIM / "cis_3584_codebook.json", encoding="utf-8") as f:
        codebook = json.load(f)["variables"]
    return df, codebook


def category_order(field, values, codebook):
    """Order categories by their CIS code (keeps natural order, e.g. income bands)."""
    values = [v for v in values if v != MISSING_LABEL]
    if field == "EDADGRUPO":
        order = ["18-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+"]
    elif field in NUMERIC:
        order = sorted(values, key=float)
    else:
        code_of = {lab: float(code) for code, lab in codebook.get(field, {}).get("values", {}).items()}
        order = sorted(values, key=lambda v: code_of.get(v, 1e9))
    return [v for v in order if v in values] + [MISSING_LABEL]


def as_category(s):
    """Field as text categories with missing made explicit."""
    if s.name in NUMERIC:
        s = s.map(lambda x: f"{int(x)}" if pd.notna(x) else np.nan)
    return s.astype("object").where(s.notna(), MISSING_LABEL).astype(str)


def wshare(df, by, col, weight=WEIGHT):
    """Weighted % of `col` within each value of `by` (rows sum to 100)."""
    t = df.groupby([by, col], observed=True)[weight].sum().unstack(col, fill_value=0)
    return t.div(t.sum(axis=1), axis=0) * 100


def cramers_v(table):
    """Cramér's V of a contingency table (no continuity correction)."""
    table = table.loc[table.sum(axis=1) > 0, table.sum(axis=0) > 0]
    n = table.values.sum()
    chi2 = chi2_contingency(table.values, correction=False)[0]
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else np.nan


def short(text, n=48):
    """Shorten a long category label at a word boundary."""
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"


def save_csv(df, name, index=False):
    df.to_csv(TABLES / f"{name}.csv", index=index, float_format="%.2f")


def finish(fig, name, source="Fuente: CIS, estudio 3584 (oct. 2026). Porcentajes ponderados con PESO.", y=-0.02):
    fig.text(0.0, y, source, fontsize=8, color=INK_2, ha="left", va="top", transform=fig.transFigure)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


# --------------------------------------------------------------------------- 1. target

def target_tables(df):
    n = len(df)
    bloc = (df.groupby("BLOQUE")[WEIGHT].sum() / df[WEIGHT].sum() * 100).rename("weighted_pct")
    bloc = pd.concat([df["BLOQUE"].value_counts().rename("n"), bloc], axis=1).sort_values("weighted_pct", ascending=False)
    save_csv(bloc.rename_axis("BLOQUE").reset_index(), "01_target_bloque")

    party = (df.groupby("INTENCIONGR")[WEIGHT].sum() / df[WEIGHT].sum() * 100).rename("weighted_pct")
    party = pd.concat([df["INTENCIONGR"].value_counts().rename("n"), party], axis=1)
    party = party.join(df.groupby("INTENCIONGR")["BLOQUE"].first()).sort_values("weighted_pct", ascending=False)
    save_csv(party.rename_axis("INTENCIONGR").reset_index(), "01_target_partido")

    # Figure: one bar per bloc (natural left->right order), non-party answers after a gap.
    order = BLOCS + ["OTRO_PARTIDO", "BLANCO", "NULO", "NO_VOTARIA", "INDECISO", "NC"]
    vals = bloc["weighted_pct"].reindex(order).fillna(0)
    labels = {**BLOC_LABEL, "OTRO_PARTIDO": "Otro partido", "BLANCO": "En blanco", "NULO": "Nulo",
              "NO_VOTARIA": "No votaría", "INDECISO": "Indeciso/a", "NC": "No contesta"}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    y = np.arange(len(order))[::-1]
    colors = [BLOC_COLOR.get(k, BLOC_COLOR[NO_PARTY]) for k in order]
    ax.barh(y, vals.values, height=0.62, color=colors, edgecolor="white", linewidth=1.5)
    for yi, v in zip(y, vals.values):
        ax.text(v + 0.4, yi, f"{v:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [labels[k] for k in order])
    ax.set_xlim(0, vals.max() * 1.15)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(f"Intención de voto al 29N agrupada por bloque (N = {n:,})", loc="left", fontsize=12, color=INK)
    finish(fig, "01_target_bloque")
    return bloc


# --------------------------------------------------------------------------- 2. missing data

def missing_table(df):
    fields = [f for fs in LAYERS.values() for f in fs]
    miss = pd.DataFrame({
        "field": fields,
        "layer": [FIELD_LAYER[f] for f in fields],
        "pct_missing": [df[f].isna().mean() * 100 for f in fields],
    })
    notes = {"RELALAB": "solo se pregunta a quien trabaja",
             "LIDERESVALORA_4": "Colau: solo se preguntó desde el 21 oct.",
             "INGRESHOG": "N.S./N.C.", "CLASESUB": "N.S./N.C."}
    miss["note"] = miss["field"].map(notes).fillna("")
    save_csv(miss, "02_missing_by_field")

    m = miss.sort_values("pct_missing")
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    y = np.arange(len(m))
    ax.barh(y, m["pct_missing"], height=0.62, color="#257de0", edgecolor="white", linewidth=1.5)
    for yi, v in zip(y, m["pct_missing"]):
        ax.text(v + 0.8, yi, f"{v:.1f}%", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [f"{f}  ({l})" for f, l in zip(m["field"], m["layer"])])
    ax.set_xlim(0, max(100, m["pct_missing"].max() * 1.1))
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Datos que faltan por campo (% de entrevistados, sin ponderar)", loc="left", fontsize=12)
    finish(fig, "02_missing_by_field", source="Fuente: CIS, estudio 3584. RELALAB falta por diseño (solo ocupados); "
                                              "Colau (LIDERESVALORA_4) solo desde el 21 oct.")
    return miss


# --------------------------------------------------------------------------- 3-4. distributions & bloc mix

def field_tables_and_figures(df, codebook):
    dist_rows, mix_rows, assoc_rows = [], [], []
    fields = [f for fs in LAYERS.values() for f in fs]
    party = df[df["TIENEPARTIDO"]]

    for i, field in enumerate(fields, start=1):
        cat = as_category(df[field])
        order = category_order(field, cat.unique(), codebook)
        d = df.assign(_cat=cat)

        # 3. distribution of the field
        dist = pd.DataFrame({
            "n": d["_cat"].value_counts(),
            "weighted_pct": d.groupby("_cat")[WEIGHT].sum() / d[WEIGHT].sum() * 100,
        }).reindex(order).dropna(how="all").fillna(0)
        for c, r in dist.iterrows():
            dist_rows.append({"layer": FIELD_LAYER[field], "field": field, "category": c,
                              "n": int(r["n"]), "weighted_pct": r["weighted_pct"]})

        # 4. bloc mix within each category (everyone; no-party answers pooled)
        mix = wshare(d, "_cat", "BLOQUE5").reindex(index=dist.index, columns=BLOC_ORDER).fillna(0)
        for c, r in mix.iterrows():
            mix_rows.append({"layer": FIELD_LAYER[field], "field": field, "category": c,
                             "n": int(dist.loc[c, "n"]), **{b: r[b] for b in BLOC_ORDER}})

        # 5. association with the bloc (party voters only; missing kept as its own category)
        pc = as_category(party[field])
        table = party.assign(_cat=pc).groupby(["_cat", "BLOQUE"])[WEIGHT].sum().unstack(fill_value=0)
        table = table / table.values.sum() * len(party)     # weighted counts rescaled to the real n
        assoc_rows.append({"layer": FIELD_LAYER[field], "field": field, "cramers_v": cramers_v(table),
                           "n_party_voters": len(party), "pct_missing": df[field].isna().mean() * 100})

        plot_bloc_mix(field, dist, mix, i)

    save_csv(pd.DataFrame(dist_rows), "03_field_distributions")
    save_csv(pd.DataFrame(mix_rows), "04_bloc_mix_by_field")
    assoc = pd.DataFrame(assoc_rows).sort_values("cramers_v", ascending=False)
    save_csv(assoc, "05_association_with_bloc")
    return assoc


def plot_bloc_mix(field, dist, mix, i):
    """100% stacked bar per category: bloc mix, with the category's own weighted share in the label."""
    title_name = LEADERS.get(field, field)
    if field in LEADERS:
        title_name = f"Valoración de {LEADERS[field]} (1-10)"
    elif field == "ESCIDEOL":
        title_name = "Autoubicación izquierda-derecha (1-10)"
    h = 0.42 * len(mix) + 1.6
    fig, ax = plt.subplots(figsize=(9, h))
    y = np.arange(len(mix))[::-1]
    left = np.zeros(len(mix))
    for b in BLOC_ORDER:
        v = mix[b].values
        ax.barh(y, v, left=left, height=0.66, color=BLOC_COLOR[b], edgecolor="white", linewidth=1.5,
                label=BLOC_LABEL[b])
        for yi, l, w in zip(y, left, v):
            if w >= 7:      # label only where it fits
                ax.text(l + w / 2, yi, f"{w:.0f}", ha="center", va="center", fontsize=8, color=BLOC_TEXT[b])
        left += v
    ax.set_yticks(y, [f"{short(c)}  ·  {dist.loc[c, 'weighted_pct']:.1f}%" for c in mix.index], fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.tick_params(axis="x", length=0)
    for x in (25, 50, 75):
        ax.axvline(x, color=GRID, linewidth=0.6, zorder=0)
    ax.legend(ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8.5,
              handlelength=1.0, columnspacing=1.2, borderaxespad=0.3)
    ax.set_title(f"{title_name}: bloque de voto en cada categoría  [{FIELD_LAYER[field]}]",
                 loc="left", fontsize=11.5, pad=26)
    finish(fig, f"04_bloc_mix_{i:02d}_{field}",
           source="Fuente: CIS 3584. % ponderados con PESO. Tras cada categoría: su peso en la población.")


def plot_association(assoc):
    a = assoc.sort_values("cramers_v")
    fig, ax = plt.subplots(figsize=(7.5, 5.4))
    y = np.arange(len(a))
    ax.barh(y, a["cramers_v"], height=0.62, color=[LAYER_COLOR[l] for l in a["layer"]],
            edgecolor="white", linewidth=1.5)
    for yi, v in zip(y, a["cramers_v"]):
        ax.text(v + 0.006, yi, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, [f"{LEADERS.get(f, f)}  ({l})" for f, l in zip(a["field"], a["layer"])])
    ax.set_xlim(0, a["cramers_v"].max() * 1.15)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in LAYER_COLOR.values()]
    ax.legend(handles, LAYER_COLOR.keys(), ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False,
              borderaxespad=0.3)
    ax.set_title("Relación de cada campo con el bloque de voto (V de Cramér, 0 = ninguna, 1 = total)",
                 loc="left", fontsize=11.5, pad=26)
    finish(fig, "05_association_with_bloc",
           source="Fuente: CIS 3584. Solo quienes declaran partido; tablas ponderadas con PESO.")


# --------------------------------------------------------------------------- 6. numeric by bloc

def numeric_by_bloc(df):
    cols = ["ESCIDEOL"] + list(LEADERS)
    rows = []
    for b in BLOC_ORDER:
        g = df[df["BLOQUE5"] == b]
        row = {"BLOQUE": b, "n": len(g)}
        for c in cols:
            v = g[[c, WEIGHT]].dropna()
            row[c] = np.average(v[c], weights=v[WEIGHT]) if len(v) else np.nan
        rows.append(row)
    t = pd.DataFrame(rows)
    save_csv(t, "06_means_by_bloc")

    mat = t.set_index("BLOQUE")[cols]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    im = ax.imshow(mat.values, cmap=SEQ_BLUE, vmin=1, vmax=10, aspect="auto")
    for (r, c), v in np.ndenumerate(mat.values):
        ax.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=9.5, color="white" if v > 6 else INK)
    ax.set_xticks(range(len(cols)), ["Ideología\n(1 izq. - 10 der.)"] + [f"{n}\n(1-10)" for n in LEADERS.values()])
    ax.set_yticks(range(len(mat)), [BLOC_LABEL[b] for b in mat.index])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.suptitle("Media ponderada por bloque de voto", x=0.0, ha="left", fontsize=11.5)
    finish(fig, "06_means_by_bloc", y=-0.08)
    return t


# --------------------------------------------------------------------------- 7. baseline per layer

def layer_baseline(df):
    """Weighted multinomial logistic regression, 5-fold CV on TRAIN party voters only."""
    data = df[(df["SPLIT"] == "train") & df["TIENEPARTIDO"]].reset_index(drop=True)
    y = data["BLOQUE"].values
    w = data[WEIGHT].values
    # L1 uses exact age (personas will state it) rather than the age group
    layer_fields = {k: [f if f != "EDADGRUPO" else "EDADEXACTA" for f in v] for k, v in LAYERS.items()}

    results = []
    majority = pd.Series(w, index=y).groupby(level=0).sum().idxmax()
    results.append({"model": "Siempre el bloque mayoritario", "features": 0,
                    "accuracy": accuracy_score(y, [majority] * len(y), sample_weight=w),
                    "macro_f1": f1_score(y, [majority] * len(y), average="macro", sample_weight=w, zero_division=0)})

    cumulative = []
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for layer, fields in layer_fields.items():
        cumulative += fields
        num = [f for f in cumulative if f in NUMERIC]
        cat = [f for f in cumulative if f not in NUMERIC]
        pre = ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
            ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value=MISSING_LABEL),
                                  OneHotEncoder(handle_unknown="ignore", min_frequency=20)), cat),
        ])
        model = Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=3000, C=1.0))])
        X = data[cumulative].copy()
        for c in cat:
            X[c] = X[c].astype("object")
        pred = np.empty(len(y), dtype=object)
        for tr, te in folds.split(X, y):
            model.fit(X.iloc[tr], y[tr], lr__sample_weight=w[tr])
            pred[te] = model.predict(X.iloc[te])
        results.append({"model": f"Regresión logística, {'+'.join(list(layer_fields)[:list(layer_fields).index(layer) + 1])}",
                        "features": len(cumulative),
                        "accuracy": accuracy_score(y, pred, sample_weight=w),
                        "macro_f1": f1_score(y, pred, average="macro", sample_weight=w)})
    res = pd.DataFrame(results)
    res["n_train_party_voters"] = len(data)
    save_csv(res, "07_layer_baseline")

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    r = res.iloc[1:]
    x = np.arange(len(r))
    ax.bar(x, r["macro_f1"], width=0.55, color="#257de0", edgecolor="white", linewidth=1.5)
    for xi, v in zip(x, r["macro_f1"]):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=9.5, color=INK)
    base = res.iloc[0]["macro_f1"]
    ax.axhline(base, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_xticks(x, ["L1", "L1+L2", "L1+L2+L3", "L1+L2+L3+L4"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Macro-F1 (4 bloques)")
    for yv in (0.25, 0.5, 0.75):
        ax.axhline(yv, color=GRID, linewidth=0.6, zorder=0)
    ax.tick_params(length=0)
    ax.set_title("Referencia: cuánto predice un modelo sencillo el bloque con cada capa\n"
                 f"Línea discontinua: predecir siempre el bloque mayoritario ({base:.2f})",
                 loc="left", fontsize=11.5, pad=12)
    finish(fig, "07_layer_baseline", source="Fuente: CIS 3584. Validación cruzada (5 partes) solo en el 80% de "
                                            "entrenamiento, quienes declaran partido; ponderado con PESO.")
    return res


# --------------------------------------------------------------------------- 8. segments & split

def segments_and_split(df):
    seg = (df.groupby(["EDADGRUPO", "SEXO"], observed=True)
             .agg(n=(WEIGHT, "size"), weighted=(WEIGHT, "sum")).reset_index())
    seg["weighted_pct"] = seg["weighted"] / df[WEIGHT].sum() * 100
    seg["n_party_voters"] = df[df["TIENEPARTIDO"]].groupby(["EDADGRUPO", "SEXO"], observed=True).size().values
    save_csv(seg.drop(columns="weighted"), "08_segment_sizes_age_sex")

    occ = pd.DataFrame({"n": df["CNO11R"].fillna(MISSING_LABEL).value_counts(),
                        "weighted_pct": df.assign(c=df["CNO11R"].fillna(MISSING_LABEL)).groupby("c")[WEIGHT].sum()
                        / df[WEIGHT].sum() * 100}).sort_values("n", ascending=False)
    save_csv(occ.rename_axis("CNO11R").reset_index(), "08_segment_sizes_occupation")

    split = wshare(df, "SPLIT", "BLOQUE").T.reindex(columns=["train", "test"])
    split["diff_pp"] = split["test"] - split["train"]
    counts = df["SPLIT"].value_counts()
    save_csv(split.rename_axis("BLOQUE").reset_index(), "08_split_balance")
    return seg, occ, split, counts


# --------------------------------------------------------------------------- summary

def write_summary(bloc, miss, assoc, means, base, seg, split, counts):
    def md(t, cols=None, floatfmt=1):
        t = t[cols] if cols else t
        head = "| " + " | ".join(map(str, t.columns)) + " |\n|" + "---|" * len(t.columns) + "\n"
        fmt = lambda v: f"{v:.{floatfmt}f}" if isinstance(v, float) else str(v)
        return head + "".join("| " + " | ".join(fmt(v) for v in row) + " |\n" for row in t.itertuples(index=False))

    a = assoc.copy()
    a["field"] = a["field"].map(lambda f: LEADERS.get(f, f))
    best_by_layer = a.groupby("layer")["cramers_v"].max()
    lines = [
        "# EDA: CIS 3584 respondents\n",
        "Generated by `python -m synthetic_electorate.eda.report`. All % are weighted with PESO "
        f"unless the column says n. N = {int(counts.sum()):,} (train {counts.get('train', 0):,}, "
        f"test {counts.get('test', 0):,}).\n",
        "## 1. Target (BLOQUE)\n", md(bloc.reset_index().rename(columns={"index": "BLOQUE"}), floatfmt=1),
        "\n## 2. Missing data (% of respondents)\n",
        md(miss[miss["pct_missing"] > 0.05].sort_values("pct_missing", ascending=False), floatfmt=1),
        "\n## 5. Link with the bloc (weighted Cramér's V, party voters)\n",
        md(a[["layer", "field", "cramers_v"]], floatfmt=2),
        "\nStrongest single field per layer: "
        + ", ".join(f"{l} {v:.2f}" for l, v in best_by_layer.items()) + "\n",
        "\n## 6. Weighted means by bloc\n", md(means.rename(columns=LEADERS), floatfmt=2),
        "\n## 7. Baseline model per layer (5-fold CV, train party voters)\n",
        md(base[["model", "features", "accuracy", "macro_f1"]], floatfmt=3),
        "\n## 8. Smallest age × sex cells (party voters)\n",
        md(seg.sort_values("n_party_voters").head(4)[["EDADGRUPO", "SEXO", "n", "n_party_voters"]]),
        "\n## 8. Train/test balance (weighted % by BLOQUE)\n",
        md(split.reset_index(), floatfmt=1),
        "\n## Files\n- `tables/`: every number above and more, as CSV\n- `figures/`: one PNG per analysis; "
        "`04_bloc_mix_*` has one figure per persona field\n",
    ]
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    for d in (TABLES, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
    setup_style()
    df, codebook = load()

    bloc = target_tables(df)                                  # 1
    miss = missing_table(df)                                  # 2
    assoc = field_tables_and_figures(df, codebook)            # 3, 4, 5
    plot_association(assoc)
    means = numeric_by_bloc(df)                               # 6
    base = layer_baseline(df)                                 # 7
    seg, occ, split, counts = segments_and_split(df)          # 8
    write_summary(bloc, miss, assoc, means, base, seg, split, counts)

    print(f"EDA written to {OUT}: {len(list(TABLES.glob('*.csv')))} tables, "
          f"{len(list(FIGURES.glob('*.png')))} figures, summary.md")


if __name__ == "__main__":
    main()
