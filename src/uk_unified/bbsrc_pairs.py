"""Fit score and shared papers of every BBSRC committee member with every funded application of the committee.

    uv run python -I src/uk_unified/bbsrc_pairs.py match | works | embed | use

The input of uk_use_unified.py. It needs the scores of members who were not at an application's meeting, so it
covers everyone on the rosters of 2017RM1 to 2024RM1 and everyone on the archived committee pages, for the
applications of 2018RM1 to 2022RM1. Run the stages match, works and embed of build/bbsrc_fit.py first: their
tables (work_bbsrc/out) are reused, and only the members they do not hold are matched and embedded here.
mrc_pairs.py runs this file for the MRC boards.

Reads work_bbsrc/in/{rosters.csv, core.csv, apps.parquet} and work_bbsrc/out; writes work/uk_unified/in/bbsrc.

match   only member keys absent from out/people.csv. A new key whose name key (surname | first word of the first
        name) equals that of a member already matched takes that member's OpenAlex ids (alias.csv); the others
        are matched as in build/bbsrc_fit.py (people_new.csv, match_new.csv).
works   works since 2008 of the newly matched ids (works_new.parquet).
embed   SPECTER2 for those of them that are not in out/emb_works.parquet (emb_works_new.parquet).
use     use_pairs_all.parquet and members.csv. One row per application, member and organization key of the
        member: app, round, committee, person (member key), nkey (name key), okey (organization key), and
        sim          fit score: mean of the three highest cosine similarities between the application and the
                     member's papers of the five years before the deadline, papers shared with the applicants
                     left out; missing with fewer than three such papers
        n_prof       number of papers behind the score
        co           a research paper of at most 20 authors with an applicant in the three years before the
                     deadline; co20_people lists the applicants concerned, coany_people the same for papers of
                     any size (keys A|<Gateway to Research person id>)
        self         the member's name key is that of an applicant
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bbsrc_dates as bd  # noqa: E402
from paths import OPENALEX, WORK, WORK_BBSRC  # noqa: E402

G = WORK_BBSRC
U = WORK / "uk_unified" / "in" / "bbsrc"
OA = f"{OPENALEX}/data/parquet"
STAGE = sys.argv[1]
APP_ROUNDS = [f"{y}RM{k}" for y in range(2018, 2023) for k in (1, 2, 3)][:13]  # 2018RM1 to 2022RM1
ROSTER_ROUNDS = [f"{y}RM{k}" for y in range(2017, 2025) for k in (1, 2, 3)][:22]  # 2017RM1 to 2024RM1
STOP = set(
    "UNIVERSITY OF THE AT AND FOR IN SCHOOL MEDICINE MEDICAL COLLEGE CENTER CENTRE HOSPITAL INSTITUTE HEALTH"
    " SCIENCE SCIENCES SYSTEM CAMPUS RESEARCH DEPARTMENT DIVISION DE LA INC FOUNDATION CLINIC LTD LIMITED".split()
)
ALIAS = {
    "SRUC": "Scotland's Rural College",
    "NIAB": "National Institute of Agricultural Botany",
    "UCL": "University College London",
    "ROSLIN INSTITUTE": "University of Edinburgh",
    "EMBL": "European Bioinformatics Institute European Molecular Biology Laboratory",
    "NOTTINGHAM UNIVERSITY": "University of Nottingham",
    "QUEEN'S UNIVERSITY OF BELFAST": "Queen's University Belfast",
}


def due_of(rd: str) -> np.datetime64:
    return np.datetime64(bd.due(rd), "D")


def asc(s: str) -> str:
    return unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()


def toks(s: str) -> frozenset:
    s = asc(s).upper().replace("'S", "S")
    return frozenset(t for t in re.sub(r"[^A-Z ]", " ", s).split() if t not in STOP and len(t) > 1)


def org_text(s: str) -> str:
    u = asc(s).upper()
    return s + " " + " ".join(v for k, v in ALIAS.items() if k in u)


def org_key(s: str) -> str:
    s = asc(s).upper()
    for k, v in ALIAS.items():
        if k in s and k not in ("EMBL",):
            s = v
    return " ".join(sorted(toks(s)))


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z' -]", " ", asc(s).lower())).strip()


def people() -> tuple:
    ros = pd.read_csv(G / "in" / "rosters.csv", dtype=str).fillna("")
    ros = ros[ros["round"].isin(ROSTER_ROUNDS)].copy()
    ros["year"] = ros["round"].str[:4].astype(int)
    if (G / "in" / "core.csv").exists():  # members on the public committee page (captures)
        core = pd.read_csv(G / "in" / "core.csv", dtype=str).fillna("")
        core = core.assign(
            round="core", role="core", meeting_date="", year=core["captured"].str[:4].astype(int)
        )
        ros = pd.concat([ros, core[list(ros.columns)]], ignore_index=True)
    ros["person"] = "R|" + ros["last"].map(norm) + "|" + ros["first"].map(norm)
    apps = pd.read_parquet(G / "in" / "apps.parquet")
    apps = apps[apps["round"].isin(APP_ROUNDS)].reset_index(drop=True)
    rows = []
    for _, a in apps.iterrows():
        ppl = json.loads(a["people"])
        if not ppl:  # no Gateway to Research record: the PI names on the awards sheet ("Last, First")
            ppl = [
                {"id": "", "last": s.split(",")[0], "first": s.split(",")[-1], "orcid": ""}
                for s in a["sheet_pis"]
            ]
        for x in ppl:
            key = "A|" + (x["id"] or norm(x["last"]) + "|" + norm(x["first"]))
            rows.append(
                (
                    a["app"],
                    key,
                    x["last"],
                    x["first"],
                    x.get("orcid") or "",
                    " | ".join(a["institutions"]),
                    int(a["round"][:4]),
                )
            )
    ap = pd.DataFrame(rows, columns=["app", "person", "last", "first", "orcid", "org", "year"])
    return ros, apps, ap


def name_key(last: str, first: str) -> str:
    return norm(last) + "|" + (norm(first).split(" ") or [""])[0]


if STAGE == "match":
    import duckdb

    U.mkdir(parents=True, exist_ok=True)
    (G / "tmp").mkdir(exist_ok=True)
    ros, apps, ap = people()
    old = pd.read_csv(G / "out" / "people.csv", dtype=str).fillna("")
    old = old[old["person"].str.startswith("R|")]
    old_nk = (
        old.assign(nkey=[name_key(x, y) for x, y in zip(old["last"], old["first"], strict=False)])
        .groupby("nkey")["person"]
        .agg(lambda s: sorted(set(s)))
        .to_dict()
    )
    R = (
        ros.groupby("person")
        .agg(
            last=("last", "first"),
            first=("first", "first"),
            org=("organisation", lambda s: " | ".join(sorted(set(s)))),
            y0=("year", "min"),
            y1=("year", "max"),
        )
        .reset_index()
    )
    R = R[~R["person"].isin(set(old["person"]))].copy()
    R["nkey"] = [name_key(x, y) for x, y in zip(R["last"], R["first"], strict=False)]
    al = R[R["nkey"].isin(old_nk)]
    pd.DataFrame(
        [(p, q) for p, k in zip(al["person"], al["nkey"], strict=False) for q in old_nk[k]],
        columns=["person", "alias_of"],
    ).to_csv(U / "alias.csv", index=False)
    R = R[~R["nkey"].isin(old_nk)].drop(columns="nkey")
    R["orcid"] = ""
    pp = R.reset_index(drop=True)
    pp["last_norm"] = pp["last"].map(norm)
    pp["first_norm"] = pp["first"].map(lambda s: (norm(s).split(" ") or [""])[0])
    pp["last_word"] = pp["last_norm"].str.split(" ").str[-1]
    pp["first_initial"] = pp["first_norm"].str[:1]
    pp["orcid_url"] = ""
    pp.to_csv(U / "people_new.csv", index=False)
    con = duckdb.connect()
    con.execute(
        f"SET threads TO 24; SET memory_limit='120GB'; SET temp_directory='{G}/tmp'; SET"
        " preserve_insertion_order=false"
    )
    con.execute(
        "CREATE TABLE rv AS SELECT person, last_norm, last_word, first_norm, first_initial, orcid_url FROM"
        f" read_csv('{U}/people_new.csv', all_varchar=true)"
    )
    con.execute(f"""
    CREATE TABLE au AS
    SELECT id, display_name, orcid, works_count, affiliations,
           trim(regexp_replace(regexp_replace(lower(strip_accents(display_name)), '[^a-z'' -]', ' ', 'g'), ' +', ' ', 'g')) AS dn
    FROM read_parquet('{OA}/authors/*/*.parquet')
    WHERE works_count >= 3
      AND (regexp_extract(trim(regexp_replace(lower(strip_accents(display_name)), '[^a-z'' -]', ' ', 'g')), '([^ ]+)$', 1) IN (SELECT last_word FROM rv)
           OR orcid IN (SELECT orcid_url FROM rv WHERE orcid_url <> ''))
    """)
    c = con.execute("""
      SELECT person, author_id, any_value(display_name) AS display_name, any_value(orcid) AS orcid, any_value(works_count) AS works_count,
             bool_or(by_orcid) AS by_orcid, list(inst_name) AS insts, list(y_min) AS y0s, list(y_max) AS y1s
      FROM (
        SELECT rv.person, replace(au.id, 'https://openalex.org/', '') AS author_id, au.display_name, au.orcid, au.works_count,
               coalesce(rv.orcid_url <> '' AND au.orcid = rv.orcid_url, false) AS by_orcid,
               a.institution.display_name AS inst_name, list_min(a.years) AS y_min, list_max(a.years) AS y_max
        FROM rv JOIN au ON (rv.orcid_url <> '' AND au.orcid = rv.orcid_url)
             OR ((au.dn = rv.last_norm OR au.dn LIKE '% ' || rv.last_norm) AND substr(au.dn, 1, 1) = rv.first_initial
                 AND (split_part(au.dn, ' ', 1) = rv.first_norm OR length(split_part(au.dn, ' ', 1)) = 1))
        LEFT JOIN LATERAL (SELECT unnest(au.affiliations) AS a) t ON true
      ) GROUP BY person, author_id
    """).df()
    info = (
        pp.assign(rt=pp["org"].map(lambda s: toks(org_text(s))))
        .set_index("person")[["first_norm", "rt", "y0", "y1"]]
        .to_dict("index")
    )
    rows, cache = [], {}
    for person, aid, dn, wc, byo, insts, y0s, y1s in zip(
        c["person"],
        c["author_id"],
        c["display_name"],
        c["works_count"],
        c["by_orcid"],
        c["insts"],
        c["y0s"],
        c["y1s"],
        strict=False,
    ):
        r = info[person]
        full = (norm(dn).split(" ")[0] if dn else "") == r["first_norm"]
        best, hit = 0, False
        for name, a0, a1 in zip(
            insts if insts is not None else [],
            y0s if y0s is not None else [],
            y1s if y1s is not None else [],
            strict=False,
        ):
            if not name:
                continue
            t = cache.get(name)
            if t is None:
                t = cache[name] = toks(name)
            if t and t <= r["rt"] and (a1 or 0) >= r["y0"] - 4 and (a0 or 9999) <= r["y1"] + 1:
                hit, best = True, max(best, len(t))
        byo = bool(byo) if byo is not None and byo == byo else False
        if hit or byo:
            rows.append((person, aid, dn, int(wc or 0), full, best, byo))
    a = pd.DataFrame(
        rows,
        columns=["person", "author_id", "display_name", "works_count", "first_full", "best_tok", "by_orcid"],
    )
    a["score"] = (
        10 * a["by_orcid"].astype(int)
        + 2 * a["first_full"].astype(int)
        + 0.2 * a["best_tok"]
        + np.log10(a["works_count"].clip(lower=1)) / 10
    )
    a = a.sort_values(["person", "score"], ascending=[True, False])
    a["rank"] = a.groupby("person").cumcount() + 1
    top = a[(a["rank"] == 1) | ((a["rank"] <= 3) & a["first_full"] & (a["works_count"] >= 10))].copy()
    top.to_csv(U / "match_new.csv", index=False)
    m = top[top["rank"] == 1]
    s = [
        (
            f"new member keys {len(pp) + len(al)} | take the ids of an already processed member with the same"
            f" name key {len(al)} | sent to matching {len(pp)} | matched {len(m)}"
        ),
        (
            f"matched with full first name {int(m['first_full'].sum())} | ids kept {len(top)} | median works"
            f" {m['works_count'].median()}"
        ),
    ]
    (U / "match_new_summary.txt").write_text("\n".join(s) + "\n")
    print("\n".join(s))

elif STAGE == "works":
    import duckdb

    P = f"{OA}/works/*/*.parquet"
    con = duckdb.connect()
    con.execute(
        f"SET threads TO 32; SET memory_limit='200GB'; SET temp_directory='{G}/tmp'; SET"
        " preserve_insertion_order=false"
    )
    con.execute(
        "CREATE TABLE ids AS SELECT DISTINCT 'https://openalex.org/' || author_id AS aid FROM"
        f" read_csv('{U}/match_new.csv', all_varchar=true)"
    )
    con.execute(
        f"""CREATE TABLE hits AS SELECT DISTINCT w.id FROM (SELECT id, unnest(authorships).author.id AS aid FROM read_parquet('{P}') WHERE publication_year >= 2008) w
                    SEMI JOIN ids ON w.aid = ids.aid"""
    )
    print("works found", con.execute("SELECT count(*) FROM hits").fetchone()[0], flush=True)
    con.execute(f"""
    COPY (
      SELECT replace(id, 'https://openalex.org/', '') AS work_id, publication_date, publication_year, type, title, authors_count,
             list_transform(authorships, lambda x: replace(x.author.id, 'https://openalex.org/', '')) AS author_ids, abstract_inverted_index
      FROM read_parquet('{P}') w SEMI JOIN hits ON w.id = hits.id
      WHERE publication_year >= 2008
    ) TO '{U}/works_new.parquet' (FORMAT parquet)
    """)

elif STAGE == "embed":
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    import torch.nn.functional as F
    from adapters import AutoAdapterModel
    from transformers import AutoTokenizer

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(
        "allenai/specter2_base", revision="3447645e1def9117997203454fa4495937bfbd83"
    )
    model = AutoAdapterModel.from_pretrained(
        "allenai/specter2_base", revision="3447645e1def9117997203454fa4495937bfbd83"
    )
    model.load_adapter(
        "allenai/specter2",
        source="hf",
        load_as="specter2",
        set_active=True,
        revision="2081559630a80fc5851d8f798a05ba81e9468089",
    )
    assert list(model.active_adapters.flatten()) == ["specter2"]
    model.eval().to(dev)

    def abstract(inv) -> str:
        if not isinstance(inv, str) or not inv:
            return ""
        try:
            d = json.loads(inv)
        except ValueError:
            return ""
        return " ".join(w for _, w in sorted((p, w) for w, ps in d.items() for p in ps))

    def encode(titles, abstracts):
        emb = np.zeros((len(titles), 768), dtype=np.float16)
        order = np.argsort([len(t) + len(a) for t, a in zip(titles, abstracts, strict=False)])
        for s in range(0, len(order), 256):
            idx = order[s : s + 256]
            enc = tok(
                [titles[i] + tok.sep_token + abstracts[i] for i in idx],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
                return_token_type_ids=False,
            )
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                v = model(**enc).last_hidden_state[:, 0, :]
            emb[idx] = F.normalize(v.float(), dim=1).half().cpu().numpy()
        return emb

    def write(path, ids, emb):
        pq.write_table(
            pa.table(
                {
                    "id": pa.array(ids),
                    "embedding": pa.FixedSizeListArray.from_arrays(pa.array(emb.reshape(-1)), 768),
                }
            ),
            path,
            compression="zstd",
        )

    w = pq.read_table(
        U / "works_new.parquet",
        columns=["work_id", "type", "authors_count", "publication_year", "title", "abstract_inverted_index"],
    ).to_pandas()
    w = w[
        w["type"].isin(["article", "preprint"])
        & (w["authors_count"].fillna(0) <= 50)
        & (w["publication_year"] >= 2008)
    ].drop_duplicates("work_id")
    done = set(pq.read_table(G / "out" / "emb_works.parquet", columns=["id"]).column("id").to_pylist())
    n_all = len(w)
    w = w[~w["work_id"].isin(done)]
    write(
        U / "emb_works_new.parquet",
        w["work_id"].tolist(),
        encode(w["title"].fillna("").tolist(), [abstract(x) for x in w["abstract_inverted_index"]]),
    )
    print(
        "works of the new ids that qualify",
        n_all,
        "| already embedded",
        n_all - len(w),
        "| embedded now",
        len(w),
    )

elif STAGE == "use":
    import pyarrow.parquet as pq

    U.mkdir(parents=True, exist_ok=True)
    ros, apps, ap = people()
    mt = pd.read_csv(G / "out" / "match.csv", dtype=str)
    if (U / "match_new.csv").exists():
        mt = pd.concat([mt, pd.read_csv(U / "match_new.csv", dtype=str)], ignore_index=True)
    orc = set(mt.loc[mt["by_orcid"] == "True", "person"])  # an ORCID match stands alone
    mt = mt[~mt["person"].isin(orc) | (mt["by_orcid"] == "True")]
    ids_of = mt.groupby("person")["author_id"].agg(set).to_dict()
    if (U / "alias.csv").exists():  # a new spelling of an already processed member
        for p, g in pd.read_csv(U / "alias.csv", dtype=str).groupby("person"):
            v = set().union(*[ids_of.get(q, set()) for q in g["alias_of"]])
            if v:
                ids_of[p] = v
    cols = ["work_id", "publication_date", "publication_year", "type", "authors_count", "author_ids"]
    w = pq.read_table(G / "out" / "works.parquet", columns=cols).to_pandas()
    if (U / "works_new.parquet").exists():
        w = pd.concat(
            [w, pq.read_table(U / "works_new.parquet", columns=cols).to_pandas()], ignore_index=True
        )
    w = w.drop_duplicates("work_id")
    w["date"] = pd.to_datetime(w["publication_date"], errors="coerce").values.astype("datetime64[D]")
    w = w[~pd.isna(w["date"])].reset_index(drop=True)
    research = w["type"].isin(["article", "preprint"]).values
    prof_ok = research & (w["authors_count"].fillna(0) <= 50).values & (w["publication_year"] >= 2008).values
    small = (w["authors_count"].fillna(0) <= 20).values
    wdate = w["date"].values
    want = set().union(*ids_of.values())
    by_aid: dict = {}
    for i, ids in enumerate(w["author_ids"].values):
        for x in ids:
            if x in want:
                by_aid.setdefault(x, []).append(i)
    by_aid = {k: np.array(v) for k, v in by_aid.items()}
    empty = np.array([], dtype=int)

    def rows_of(person: str) -> np.ndarray:
        v = [by_aid.get(i, empty) for i in ids_of.get(person, ())]
        return np.unique(np.concatenate(v)) if v else empty

    t = pq.read_table(G / "out" / "emb_works.parquet").to_pandas()
    if (U / "emb_works_new.parquet").exists():
        t = pd.concat([t, pq.read_table(U / "emb_works_new.parquet").to_pandas()], ignore_index=True)
    assert t["id"].is_unique
    pos = pd.Series(np.arange(len(t)), index=t["id"].values).reindex(w["work_id"].values)
    have = pos.notna().values
    W = np.zeros((len(w), 768), dtype=np.float32)
    W[have] = np.stack(t["embedding"].values[pos[have].astype(int).values]).astype(np.float32)
    ta = pq.read_table(G / "out" / "emb_apps.parquet").to_pandas()
    Aemb = dict(zip(ta["id"], [np.asarray(x, dtype=np.float32) for x in ta["embedding"]], strict=False))

    app_people = ap.groupby("app")["person"].agg(lambda s: sorted(set(s))).to_dict()
    app_names = (
        ap.assign(k=ap["last"].map(norm) + "|" + ap["first"].map(lambda s: (norm(s).split(" ") or [""])[0]))
        .groupby("app")["k"]
        .agg(set)
        .to_dict()
    )
    ros["okey"] = ros["organisation"].map(org_key)
    ros["nkey"] = ros["last"].map(norm) + "|" + ros["first"].map(lambda s: (norm(s).split(" ") or [""])[0])
    member_rows = {p: rows_of(p) for p in ros["person"].unique()}
    allc = {c: g.drop_duplicates(["person", "okey"]) for c, g in ros.groupby("committee")}
    rec = []
    for _, a in apps.iterrows():
        if len(a["abstract"] or "") < 200:
            continue
        due = due_of(a["round"])
        lo5, lo3 = due - np.timedelta64(5 * 365 + 1, "D"), due - np.timedelta64(3 * 365 + 1, "D")
        prow = [(p, rows_of(p)) for p in app_people.get(a["app"], [])]
        shared = np.unique(np.concatenate([r for _, r in prow])) if prow else empty
        av, names, g = Aemb[a["app"]], app_names.get(a["app"], set()), allc[a["committee"]]
        for person, okey, nkey in zip(g["person"], g["okey"], g["nkey"], strict=False):
            v = member_rows[person]
            v = v[(wdate[v] >= lo5) & (wdate[v] < due)] if len(v) else empty
            sh = v[np.isin(v, shared)] if len(v) else empty
            co = bool((research[sh] & small[sh] & (wdate[sh] >= lo3)).any()) if len(sh) else False
            prof = v[prof_ok[v] & have[v] & ~np.isin(v, shared)] if len(v) else empty
            sim = float(np.sort(W[prof] @ av)[-3:].mean()) if len(prof) >= 3 else np.nan
            co20, coany = [], []
            cand = (
                sh[research[sh] & (wdate[sh] >= lo3)] if len(sh) else empty
            )  # research papers of the three years, any size
            if len(cand):
                for p, r in prow:
                    hit = cand[np.isin(cand, r)]
                    if len(hit):
                        coany.append(p)
                        if small[hit].any():
                            co20.append(p)
            assert co == bool(co20) and set(co20) <= set(coany)
            rec.append(
                (
                    a["app"],
                    a["round"],
                    a["committee"],
                    person,
                    nkey,
                    okey,
                    sim,
                    co,
                    nkey in names,
                    len(prof),
                    co20,
                    coany,
                )
            )
    Up = pd.DataFrame(
        rec,
        columns=[
            "app",
            "round",
            "committee",
            "person",
            "nkey",
            "okey",
            "sim",
            "co",
            "self",
            "n_prof",
            "co20_people",
            "coany_people",
        ],
    )
    Up["n_prof"] = Up["n_prof"].astype("int32")
    Up.to_parquet(U / "use_pairs_all.parquet", index=False)
    mem = ros.drop_duplicates("person")[["person", "nkey"]].copy()
    mem["n_ids"] = mem["person"].map(lambda p: len(ids_of.get(p, ())))
    mem["n_works"] = mem["person"].map(lambda p: len(member_rows[p]))
    mem.to_csv(U / "members.csv", index=False)
    print(
        f"applications {Up['app'].nunique()} | member rows {len(Up)} | scored"
        f" {int(Up['sim'].notna().sum())} | members {Up['person'].nunique()} | with an OpenAlex id"
        f" {int((mem['n_ids'] > 0).sum())} of {len(mem)} | pairs with co20"
        f" {int(Up['co20_people'].map(len).gt(0).sum())} | coany"
        f" {int(Up['coany_people'].map(len).gt(0).sum())}"
    )
