"""
src/synthetic_electorate/data/prepare_cis.py

Read a CIS microdata study and save an analysis-ready copy to data/interim/:

    data/raw/MD3XXX/ or MD3XXX.zip         <- downloaded by hand from cis.es (never edited)
    data/interim/cis_3XXX.parquet          <- codes as numbers (for modelling)
    data/interim/cis_3XXX_labelled.parquet <- codes replaced by their Spanish labels (for reading / prompts)
    data/interim/cis_3XXX_codebook.json    <- variable labels, value labels, missing codes, weight

Input can be any of:
    --src data/raw/MD3584.zip      a CIS zip (extracted to a temp dir; data/raw is never written to)
    --src data/raw/MD3584/         an already-extracted folder
    --src data/raw/MD3584/3584.sav a single .sav file

Inside a zip/folder the SPSS .sav is preferred. If there is none (older studies),
the ASCII data DAxxxx is read using the SPSS syntax ESxxxx (fixed-width column
positions, variable labels, value labels, missing values). --ascii forces that path.

Usage:
    python -m synthetic_electorate.data.prepare_cis --src data/raw/MD3584

Requires: pip install -r requirements.txt && pip install -e .
"""
from __future__ import annotations

import argparse
import json
import re
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pyreadstat

from synthetic_electorate.config import INTERIM, RAW  # absolute, work from any folder

DEFAULT_WEIGHT = "PESO"
# UTF-8 first; CIS syntax files declare windows-1252 (a superset of Latin-1 for
# printable chars); plain Latin-1 last because it never fails to decode.
ENCODINGS = ("utf-8", "cp1252", "latin-1")


@dataclass
class CISStudy:
    """Data plus the metadata we need, independent of which file format it came from."""

    study: str
    data: pd.DataFrame
    var_labels: dict[str, str | None]
    value_labels: dict[str, dict[float, str]]
    missing_values: dict[str, list[float]] = field(default_factory=dict)
    weight: str | None = None
    source: str = ""


# --------------------------------------------------------------------------- input


def find_inputs(src: Path, tmp: Path) -> tuple[str, Path | None, Path | None, Path | None]:
    """Resolve `src` (zip / folder / .sav) to (study, sav, ascii_data, syntax). Never writes to src."""
    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as zf:
            zf.extractall(tmp)  # temp dir, so data/raw stays untouched
        folder, stem = tmp, src.stem
    elif src.is_file() and src.suffix.lower() == ".sav":
        return _study_id(src.stem), src, None, None
    elif src.is_dir():
        folder, stem = src, src.name
    else:
        raise FileNotFoundError(f"{src} is not a .zip, a .sav or a folder")

    savs = sorted(folder.rglob("*.sav"))
    das = sorted(p for p in folder.rglob("DA*") if p.is_file() and p.suffix == "")
    ess = sorted(p for p in folder.rglob("ES*") if p.is_file() and p.suffix == "")
    study = _study_id(stem)
    return study, (savs[0] if savs else None), (das[0] if das else None), (ess[0] if ess else None)


def _study_id(name: str) -> str:
    m = re.search(r"\d{4}", name)
    if not m:
        raise ValueError(f"Cannot find a 4-digit CIS study number in {name!r}")
    return m.group(0)


def read_text(path: Path) -> tuple[str, str]:
    """Decode a text file trying UTF-8, then cp1252, then Latin-1. Returns (text, encoding)."""
    raw = path.read_bytes()
    for enc in ENCODINGS:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    raise AssertionError("unreachable: latin-1 decodes any byte string")


# --------------------------------------------------------------------------- .sav


def read_cis_sav(sav_path: Path, study: str) -> CISStudy:
    """Read the .sav with its metadata, keeping user-missing codes as plain values."""
    df = meta = None
    for enc in (None, *ENCODINGS):  # None = let pyreadstat use the file's declared encoding
        try:
            df, meta = pyreadstat.read_sav(
                sav_path, apply_value_formats=False, user_missing=True, encoding=enc
            )
            break
        except (UnicodeDecodeError, pyreadstat.ReadstatError):
            continue
    if df is None:
        raise RuntimeError(f"Could not decode {sav_path} with any of {ENCODINGS}")

    # pyreadstat reports discrete missing codes as ranges with lo == hi.
    missing: dict[str, list] = {}
    for c, ranges in (meta.missing_ranges or {}).items():
        missing[c] = [
            r["lo"] if r["lo"] == r["hi"] else f"{_code_key(r['lo'])} THRU {_code_key(r['hi'])}" for r in ranges
        ]
    return CISStudy(
        study=study,
        data=df,
        var_labels=dict(meta.column_names_to_labels),
        value_labels=dict(meta.variable_value_labels),
        missing_values=missing,
        weight=DEFAULT_WEIGHT if DEFAULT_WEIGHT in df.columns else None,
        source=f"{sav_path.name} (encoding {meta.file_encoding})",
    )


# --------------------------------------------------------------------------- ASCII + syntax

# '...' with '' as an escaped quote
_QUOTED = r"'((?:[^']|'')*)'"


def _section(syntax: str, name: str) -> str:
    """Text of an SPSS command from `name` up to its terminating '.' line/char."""
    m = re.search(rf"^{name}\b(.*?)(?:^\s*\.\s*$|\.\s*$)", syntax, re.M | re.S | re.I)
    return m.group(1) if m else ""


def parse_spss_syntax(syntax: str) -> dict:
    """Parse the parts of a CIS ESxxxx file we need.

    Returns {"columns": [(name, start, end, decimals)], "var_labels", "value_labels",
             "missing_values", "weight", "data_file"}.
    """
    # DATA LIST FILE='DA3584' / VAR start-end(dec) VAR start ...
    dl = re.search(r"^DATA LIST\s+FILE\s*=\s*'([^']+)'(.*?)\.\s*$", syntax, re.M | re.S | re.I)
    if not dl:
        raise ValueError("No DATA LIST command in syntax file")
    columns = []
    for name, start, end, dec, fmt in re.findall(
        r"([A-Za-z@#$][\w.@#$]*)\s+(\d+)(?:\s*-\s*(\d+))?(?:\s*\((\d+)\))?(?:\s*\((A)\))?", dl.group(2)
    ):
        if fmt:
            raise NotImplementedError(f"String column {name} (A format) not supported yet")
        columns.append((name, int(start), int(end or start), int(dec or 0)))

    # VARIABLE LABELS VAR 'label' /VAR 'label' ...
    var_labels = {
        n: lab.replace("''", "'")
        for n, lab in re.findall(rf"/?\s*([A-Za-z@#$][\w.@#$]*)\s+{_QUOTED}", _section(syntax, "VARIABLE LABELS"))
    }

    # VALUE LABELS VAR [VAR ...] code 'label' ... /VAR ...
    value_labels: dict[str, dict[float, str]] = {}
    for block in re.split(r"(?m)^\s*/", _section(syntax, "VALUE LABELS")):
        names = re.match(r"\s*((?:[A-Za-z@#$][\w.@#$]*\s+)*)", block + " ").group(1).split()
        pairs = {float(code): lab.replace("''", "'").strip() for code, lab in re.findall(rf"(-?[\d.]+)\s+{_QUOTED}", block)}
        for n in names:
            if pairs:
                value_labels[n] = pairs

    # MISSING VALUES VAR (v1, v2) VAR (lo THRU hi) ...
    missing: dict[str, list] = {}
    for names, vals in re.findall(r"((?:[A-Za-z@#$][\w.@#$]*\s*)+)\(([^)]*)\)", _section(syntax, "MISSING VALUES")):
        if "THRU" in vals.upper():  # keep ranges as text, e.g. "97 THRU 99"
            parsed = [" ".join(vals.split())]
        else:
            parsed = [float(v) for v in re.split(r"[,\s]+", vals.strip()) if v]
        for n in names.split():
            missing[n] = parsed

    w = re.search(r"^WEIGHT BY\s+(\S+?)\s*\.", syntax, re.M | re.I)
    return {
        "columns": columns,
        "var_labels": var_labels,
        "value_labels": value_labels,
        "missing_values": missing,
        "weight": w.group(1) if w else None,
        "data_file": dl.group(1),
    }


def read_cis_ascii(da_path: Path, es_path: Path, study: str) -> CISStudy:
    """Read fixed-width DAxxxx using the positions in ESxxxx."""
    syntax, enc = read_text(es_path)
    spec = parse_spss_syntax(syntax)
    names = [c[0] for c in spec["columns"]]
    colspecs = [(s - 1, e) for _, s, e, _ in spec["columns"]]  # SPSS is 1-based, inclusive
    raw = pd.read_fwf(da_path, colspecs=colspecs, names=names, dtype=str, header=None, encoding="latin-1")

    data = {}
    for name, _, _, dec in spec["columns"]:
        # CIS writes decimals with a comma (PESO "0,77877"); SPSS's DATA LIST reads that too.
        s = raw[name].str.strip().str.replace(",", ".", regex=False).replace("", pd.NA)
        num = pd.to_numeric(s, errors="coerce")
        bad = s.notna() & num.isna()
        if bad.any():
            raise ValueError(f"{name}: {int(bad.sum())} non-numeric values, e.g. {s[bad].iloc[0]!r}")
        if dec:  # SPSS implied decimals apply only when the field has no explicit '.'
            implied = s.notna() & ~s.fillna("").str.contains(".", regex=False)
            num = num.where(~implied, num / 10**dec)
        data[name] = num.astype("float64")
    df = pd.DataFrame(data)

    return CISStudy(
        study=study,
        data=df,
        var_labels={n: spec["var_labels"].get(n) for n in names},
        value_labels=spec["value_labels"],
        missing_values=spec["missing_values"],
        weight=spec["weight"] or (DEFAULT_WEIGHT if DEFAULT_WEIGHT in df.columns else None),
        source=f"{da_path.name} + {es_path.name} (syntax encoding {enc})",
    )


# --------------------------------------------------------------------------- outputs


def _code_key(k) -> str:
    return str(int(k)) if float(k).is_integer() else str(k)


def build_codebook(s: CISStudy) -> dict:
    """Variable label, value labels and missing codes for every column, JSON-friendly."""
    return {
        "_meta": {"study": s.study, "source": s.source, "n_rows": len(s.data), "weight": s.weight},
        "variables": {
            col: {
                "label": s.var_labels.get(col),
                "values": {_code_key(k): v for k, v in s.value_labels.get(col, {}).items()},
                "missing": [_code_key(v) if not isinstance(v, str) else v for v in s.missing_values.get(col, [])],
            }
            for col in s.data.columns
        },
    }


def apply_labels(s: CISStudy) -> pd.DataFrame:
    """Copy of the data where coded columns show their Spanish labels (e.g. 1 -> 'Hombre')."""
    labelled = s.data.copy()
    for col, mapping in s.value_labels.items():
        if col in labelled.columns:
            # Unlabelled codes (e.g. age 35) are kept as their code, written "35" not "35.0".
            labelled[col] = pd.Series(
                [mapping.get(v, _code_key(v)) if pd.notna(v) else pd.NA for v in labelled[col]],
                index=labelled.index, dtype="string",
            )
    return labelled


def load(src: Path, force_ascii: bool = False) -> CISStudy:
    with tempfile.TemporaryDirectory() as tmp:
        study, sav, da, es = find_inputs(src, Path(tmp))
        if sav and not force_ascii:
            return read_cis_sav(sav, study)
        if da and es:
            return read_cis_ascii(da, es, study)
        raise FileNotFoundError(
            f"{src}: need a .sav, or both DA{study} (ASCII data) and ES{study} (SPSS syntax). "
            f"Found sav={sav}, DA={da}, ES={es}."
        )


def main(src: Path, force_ascii: bool = False, out_dir: Path = INTERIM) -> CISStudy:
    s = load(src, force_ascii)
    out_dir.mkdir(parents=True, exist_ok=True)
    s.data.to_parquet(out_dir / f"cis_{s.study}.parquet", index=False)
    apply_labels(s).to_parquet(out_dir / f"cis_{s.study}_labelled.parquet", index=False)
    (out_dir / f"cis_{s.study}_codebook.json").write_text(
        json.dumps(build_codebook(s), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Study {s.study} from {s.source}")
    print(f"  {len(s.data):,} respondents × {s.data.shape[1]} variables")
    print(f"  {sum(c in s.data for c in s.value_labels)} variables with value labels, "
          f"{len(s.missing_values)} with declared missing codes")
    if s.weight:
        w = s.data[s.weight]
        print(f"  weight: {s.weight} ({s.var_labels.get(s.weight)}); "
              f"sum={w.sum():,.1f} min={w.min():.3f} max={w.max():.3f}")
    else:
        print(f"⚠ No weight variable found (looked for WEIGHT BY in syntax and {DEFAULT_WEIGHT}).")
    print(f"  wrote {out_dir}/cis_{s.study}{{,_labelled}}.parquet and cis_{s.study}_codebook.json")
    return s


def weighted_share(df: pd.DataFrame, col: str, by: str | None = None, weight: str = DEFAULT_WEIGHT) -> pd.DataFrame:
    """Weighted % distribution of `col`, optionally within each group of `by`.

    Always use this (not value_counts) for vote distributions: the CIS sample
    is non-proportional and must be weighted. The weight is PESO in CIS studies
    (codebook["_meta"]["weight"]); pass weight=None explicitly for unweighted shares.
    """
    if weight is None:
        w = pd.Series(1.0, index=df.index)
    elif weight in df.columns:
        w = df[weight]
    else:
        raise KeyError(f"Weight column {weight!r} not in data; pass weight=None for unweighted shares.")
    keys = [by, col] if by else [col]
    totals = w.groupby([df[k] for k in keys]).sum()
    if by:
        return (totals / totals.groupby(level=0).transform("sum") * 100).unstack(col).round(1)
    return (totals / totals.sum() * 100).round(1).to_frame("%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True, help="MDxxxx.zip, an extracted MDxxxx/ folder, or a .sav")
    parser.add_argument("--ascii", action="store_true", help="Ignore any .sav and read DAxxxx + ESxxxx")
    args = parser.parse_args()
    main(args.src, force_ascii=args.ascii)
