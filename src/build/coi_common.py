"""Shared loaders for the full-scale analysis (public data only).

Everything a meeting needs: its roster, the funded applications assigned to it, each reviewer's papers, and
three text representations (TF-IDF, SPECTER2, MedCPT) of papers and applications.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import EMB, IN, OUT  # noqa: E402

MEASURES = ("tfidf", "specter2", "medcpt")
SCHOOL_RULES = [  # roster text -> school type, compared with RePORTER's organization type
    (r"SCHOOL OF MEDICINE|COLLEGE OF MEDICINE|MEDICAL SCHOOL|SCHOOL OF MED\b|MEDICAL COLLEGE", "MEDICINE"),
    (r"SCHOOL OF PUBLIC HEALTH|COLLEGE OF PUBLIC HEALTH|SCHOOL OF GLOBAL PUBLIC HEALTH", "PUBLIC HEALTH"),
    (
        r"ARTS AND SCIENCES|COLLEGE OF SCIENCE|SCHOOL OF SCIENCE|COLLEGE OF LIBERAL ARTS|COLLEGE OF NATURAL "
        r"SCIENCES",
        "ARTS AND SCIENCES",
    ),
    (r"SCHOOL OF ENGINEERING|COLLEGE OF ENGINEERING", "ENGINEERING"),
    (r"SCHOOL OF PHARMACY|COLLEGE OF PHARMACY", "PHARMACY"),
    (r"SCHOOL OF NURSING|COLLEGE OF NURSING", "NURSING"),
    (r"SCHOOL OF DENT|COLLEGE OF DENT", "DENTISTRY"),
    (r"VETERINARY", "VETERINARY"),
]
ORG_TYPE = {
    "SCHOOLS OF MEDICINE": "MEDICINE",
    "SCHOOLS OF PUBLIC HEALTH": "PUBLIC HEALTH",
    "SCHOOLS OF ARTS AND SCIENCES": "ARTS AND SCIENCES",
    "BIOMED ENGR/COL ENGR/ENGR STA": "ENGINEERING",
    "SCHOOLS OF PHARMACY": "PHARMACY",
    "SCHOOLS OF NURSING": "NURSING",
    "SCHOOLS OF DENTISTRY/ORAL HYGN": "DENTISTRY",
    "SCHOOLS OF VETERINARY MEDICINE": "VETERINARY",
}


def school_of(text: str) -> str:
    for pat, lab in SCHOOL_RULES:
        if re.search(pat, text or ""):
            return lab
    return ""


def abstract(inv) -> str:
    if not isinstance(inv, str) or not inv:
        return ""
    try:
        d = json.loads(inv)
    except ValueError:
        return ""
    return " ".join(w for _, w in sorted((p, w) for w, ps in d.items() for p in ps))


def load_ror() -> dict:
    out = {}
    for f in sorted((IN).glob("ror_cache*.json")):
        out.update(json.loads(f.read_text()))
    return out


def load_rosters(ror: dict) -> pd.DataFrame:
    r = pd.read_csv(IN / "rosters.csv", dtype=str).fillna("")
    r = r[r["section"].isin(["CHAIRPERSON", "MEMBERS"])].copy()
    r["date"] = pd.to_datetime(r["date"])
    r["temp"] = r["temp"] == "True"
    key = (r["institution"] + ", " + r["city"] + ", " + r["state"]).str.replace(r"(, )+$", "", regex=True)
    r["ror"] = key.map(lambda k: ror.get(k, {}).get("id", ""))
    r["ror_rule"] = key.map(lambda k: ror.get(k, {}).get("rule", ""))
    r["school"] = (r["title"] + " | " + r["middle"] + " | " + r["institution"]).str.upper().map(school_of)
    r["last_first"] = (
        r["last"].str.upper().str.strip() + "|" + r["first"].str.upper().str.split().str[0].fillna("")
    )
    return r.drop_duplicates(["agenda", "person"])


def load_awards(ror: dict, meetings: pd.DataFrame) -> pd.DataFrame:
    a = pd.read_parquet(IN / "awards.parquet")
    a = a.drop_duplicates("project_num").copy()
    org = (a["org"].fillna("") + ", " + a["org_state"].fillna("")).str.strip(", ")
    a["org_ror"] = org.map(lambda k: ror.get(k, {}).get("id", ""))
    a["org_ror_rule"] = org.map(lambda k: ror.get(k, {}).get("rule", ""))
    a["school"] = a["org_type"].fillna("").map(lambda t: ORG_TYPE.get(t, ""))
    n, st = (
        pd.to_datetime(a["notice"]),
        pd.to_datetime(a["budget_start"]),
    )  # start of the current competing segment; for renewals "start" is the original project start
    m, y, sm = n.dt.month, n.dt.year, st.dt.month
    a["cyc"], a["cyc_year"] = 0, 0
    rules = [
        (m.isin([10, 11, 12]), 2, y),
        (m.isin([1, 2, 3]) & sm.between(4, 9), 6, y - 1),
        (m.isin([1, 2, 3]) & ~sm.between(4, 9), 2, y - 1),
        (m.isin([4, 5]), 6, y - 1),
        ((m == 6) & (sm >= 7), 10, y - 1),
        ((m == 6) & (sm < 7), 6, y - 1),
        (m.isin([7, 8, 9]), 10, y - 1),
    ]
    for mask, c, yy in rules:
        a.loc[mask, "cyc"], a.loc[mask, "cyc_year"] = c, yy[mask]
    mt = meetings[~meetings["ambiguous"]]
    a = a.merge(
        mt[["agenda", "code", "date", "cyc", "cyc_year"]],
        left_on=["srg_key", "cyc", "cyc_year"],
        right_on=["code", "cyc", "cyc_year"],
    )
    a["mdate"] = pd.to_datetime(a["date"])
    a["text_title"], a["text_abs"] = a["title"].fillna(""), a["abstract"].fillna("")
    a["pi_names"] = a["all_pi_names"].map(
        lambda v: {
            f"{(x.split('|')[1] or '').upper().strip()}|"
            f"{((x.split('|')[0] or '').upper().split() or [''])[0]}"
            for x in v
        }
    )
    return a


def load_meetings() -> pd.DataFrame:
    m = pd.read_csv(IN / "meetings.csv", dtype={"agenda": str})
    m["ambiguous"] = m["ambiguous"].astype(str) == "True"
    return m


def load_people(a: pd.DataFrame):
    pl = pd.read_csv(IN / "pi_oa.csv", dtype=str)
    pi_oa = pl.groupby("pi_id")["oa_id"].agg(set).to_dict()
    a["pi_oa"] = a["all_pi_ids"].map(
        lambda ids: (
            set().union(*[pi_oa.get(str(int(i)), set()) for i in ids if i is not None and not pd.isna(i)])
            if len(ids)
            else set()
        )
    )
    rm = pd.read_csv(OUT / "reviewer_match.csv", dtype=str)
    rev_ids = rm.groupby("person")["author_id"].agg(set).to_dict()
    return rev_ids


def load_works(rev_ids: dict, extra_ids: set = frozenset()) -> tuple:
    """Papers of reviewers and PIs: the paper table, each reviewer's rows, and each OpenAlex author's rows.

    Author lists are flattened batch by batch in Arrow, so consortium papers with thousands of authors never
    become Python objects.
    """
    import pyarrow as pa
    import pyarrow.compute as pc

    f = pq.ParquetFile(OUT / "reviewer_works.parquet")
    w = f.read(
        columns=[
            "work_id",
            "publication_date",
            "publication_year",
            "type",
            "authors_count",
            "title",
            "abstract_inverted_index",
        ]
    ).to_pandas()
    w["_src"] = np.arange(len(w))
    w = w.drop_duplicates("work_id")
    w["date"] = pd.to_datetime(w["publication_date"], errors="coerce").values.astype("datetime64[D]")
    w = w[~pd.isna(w["date"])].reset_index(drop=True)
    w["research"] = w["type"].isin(["article", "preprint"])
    w["prof_ok"] = w["research"] & (w["authors_count"].fillna(0) <= 50) & (w["publication_year"] >= 2008)
    src_to_row = np.full(f.metadata.num_rows, -1, dtype=np.int64)
    src_to_row[w["_src"].values] = np.arange(len(w))
    want = pa.array(sorted(set().union(*rev_ids.values()) | set(extra_ids)), type=pa.string())
    rows, aids, off = [], [], 0
    for b in f.iter_batches(columns=["author_ids"], batch_size=200_000):
        col = b.column(0)
        flat, parent = pc.list_flatten(col), pc.list_parent_indices(col)
        keep = pc.is_in(flat.cast(pa.string()), value_set=want)
        r = src_to_row[parent.filter(keep).to_numpy() + off]
        a = flat.filter(keep).to_numpy(zero_copy_only=False)
        ok = r >= 0
        rows.append(r[ok])
        aids.append(a[ok])
        off += len(col)
    ex = (
        pd.DataFrame({"row": np.concatenate(rows), "aid": np.concatenate(aids)})
        .drop_duplicates()
        .sort_values(["aid", "row"])
    )
    keys, starts = np.unique(ex["aid"].values, return_index=True)
    by_aid = dict(zip(keys, np.split(ex["row"].values.astype(np.int64), starts[1:]), strict=False))
    by_person = {
        p: np.unique(np.concatenate([by_aid.get(i, np.array([], dtype=int)) for i in ids]))
        if ids
        else np.array([], dtype=int)
        for p, ids in rev_ids.items()
    }
    return w.drop(columns=["_src"]), by_person, by_aid


def load_embeddings(model: str, w: pd.DataFrame, a: pd.DataFrame):
    """Return (paper matrix aligned to w rows with NaN rows where missing, app matrix aligned to a rows),
    float16."""
    d = EMB / model
    t = pd.concat(
        [pq.read_table(f).to_pandas() for f in sorted(d.glob("works-*.parquet"))], ignore_index=True
    )
    idx = pd.Series(np.arange(len(t)), index=t["id"].values)
    W = np.zeros((len(w), 768), dtype=np.float16)
    have = np.zeros(len(w), dtype=bool)
    pos = idx.reindex(w["work_id"].values)
    ok = pos.notna().values
    W[ok] = np.stack(t["embedding"].values[pos[ok].astype(int).values])
    have[ok] = True
    ta = pq.read_table(d / "apps.parquet").to_pandas()
    ia = pd.Series(np.arange(len(ta)), index=ta["id"].values).reindex(a["project_num"].values)
    A = np.stack(ta["embedding"].values[ia.fillna(0).astype(int).values]).astype(np.float16)
    A[ia.isna().values] = 0
    return W, have, A


def tfidf(w: pd.DataFrame, a: pd.DataFrame, rows_needed: np.ndarray):
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = (
        w["title"].fillna("").values[rows_needed]
        + " "
        + np.array([abstract(x) for x in w["abstract_inverted_index"].values[rows_needed]], dtype=object)
    )
    apps = (a["text_title"] + " " + a["text_abs"]).values
    rng = np.random.default_rng(0)
    fit_idx = rng.choice(len(texts), size=min(len(texts), 1_500_000), replace=False)
    vec = TfidfVectorizer(
        stop_words="english", sublinear_tf=True, min_df=5, max_df=0.5, max_features=500_000, dtype=np.float32
    )
    vec.fit(np.concatenate([texts[fit_idx], apps]))
    Wt = vec.transform(texts).tocsr()
    At = vec.transform(apps).tocsr()
    return Wt, At
