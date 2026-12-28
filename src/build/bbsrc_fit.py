"""Fit loss from gaming at BBSRC research committees (public data only).

    uv run python -I src/build/bbsrc_fit.py match | works | embed | price

Inputs in work_bbsrc/in: rosters.csv (bbsrc_rosters.py) and apps.parquet (bbsrc_apps.py), rounds 2018RM1 to
2022RM1.

match   OpenAlex author ids for committee members and for each application's PI and co-investigators: same
        surname, a compatible first name, and an OpenAlex affiliation whose distinctive words all appear in the
        organization text (the member's organization on the list, or the application's institutions), as for the
        NIH rosters. An ORCID on the Gateway to Research record takes precedence.
works   All works since 2008 by the matched authors.
embed   SPECTER2 (base + proximity adapter) for those works (articles and preprints, at most 50 authors) and for
        each application's title and abstract.
price   Fit score of each member of the committee meeting for each application: mean of the three highest cosine
        similarities between the application and the member's papers from the five years before the round's
        deadline, leaving out papers shared with the applicants. Ranked applications have at least five scored
        members. A member is eligible when the member shares no organization with the application, has no
        research paper with at most 20 authors with an applicant in the three years before the deadline, and is
        not an applicant. Panel fit is the mean fit score of the three best-fitting eligible members. Gaming
        recuses every member at the organization of the best-fitting eligible member; the fit loss is the fall
        in panel fit in SD of fit score among the application's scored members. The rule as written recuses the
        members with one of those ties. Applications from a member of the meeting are left out. A roster line
        that names an organization in another spelling than the awards is keyed as the awards spell it
        (bbsrc_orgs.py).

Deadlines come from bbsrc_dates.py. match, works and embed do not depend on them and write work_bbsrc/out; price
reads those tables and writes work_bbsrc/out_pub.
"""

import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import bbsrc_dates as bd  # noqa: E402
from bbsrc_orgs import LISTED, listed  # noqa: E402
from paths import IN_BBSRC as IN  # noqa: E402
from paths import OPENALEX  # noqa: E402
from paths import OUT_BBSRC as OUT  # noqa: E402
from paths import TMP_BBSRC as TMP  # noqa: E402

OA = f"{OPENALEX}/data/parquet"
STAGE = sys.argv[1]
ROUNDS = [f"{y}RM{k}" for y in range(2018, 2023) for k in (1, 2, 3)][:13]  # 2018RM1 to 2022RM1
DEST = bd.OUT  # the price stage writes here; OUT keeps the tables that do not depend on the date
STOP = set(
    [
        "UNIVERSITY",
        "OF",
        "THE",
        "AT",
        "AND",
        "FOR",
        "IN",
        "SCHOOL",
        "MEDICINE",
        "MEDICAL",
        "COLLEGE",
        "CENTER",
        "CENTRE",
        "HOSPITAL",
        "INSTITUTE",
        "HEALTH",
        "SCIENCE",
        "SCIENCES",
        "SYSTEM",
        "CAMPUS",
        "RESEARCH",
        "DEPARTMENT",
        "DIVISION",
        "DE",
        "LA",
        "INC",
        "FOUNDATION",
        "CLINIC",
        "LTD",
        "LIMITED",
    ]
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
    ros = pd.read_csv(IN / "rosters.csv", dtype=str).fillna("")
    ros = ros[ros["round"].isin(ROUNDS)].copy()
    ros["person"] = "R|" + ros["last"].map(norm) + "|" + ros["first"].map(norm)
    apps = pd.read_parquet(IN / "apps.parquet")
    apps = apps[apps["round"].isin(ROUNDS)].reset_index(drop=True)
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


if STAGE == "match":
    import duckdb

    ros, apps, ap = people()
    R = (
        ros.assign(year=ros["round"].str[:4].astype(int))
        .groupby("person")
        .agg(
            last=("last", "first"),
            first=("first", "first"),
            org=("organisation", lambda s: " | ".join(sorted(set(s)))),
            y0=("year", "min"),
            y1=("year", "max"),
        )
        .reset_index()
    )
    R["orcid"] = ""
    A = (
        ap.groupby("person")
        .agg(
            last=("last", "first"),
            first=("first", "first"),
            org=("org", lambda s: " | ".join(sorted(set(s)))),
            y0=("year", "min"),
            y1=("year", "max"),
            orcid=("orcid", "max"),
        )
        .reset_index()
    )
    pp = pd.concat([R, A], ignore_index=True)
    pp["last_norm"] = pp["last"].map(norm)
    pp["first_norm"] = pp["first"].map(lambda s: (norm(s).split(" ") or [""])[0])
    pp["last_word"] = pp["last_norm"].str.split(" ").str[-1]
    pp["first_initial"] = pp["first_norm"].str[:1]
    pp["orcid_url"] = pp["orcid"].map(lambda o: "https://orcid.org/" + o if o else "")
    pp.to_csv(OUT / "people.csv", index=False)
    con = duckdb.connect()
    con.execute(
        f"SET threads TO 24; SET memory_limit='120GB'; SET temp_directory='{TMP}'; SET "
        "preserve_insertion_order=false"
    )
    con.execute(
        "CREATE TABLE rv AS SELECT person, last_norm, last_word, first_norm, first_initial, orcid_url FROM "
        f"read_csv('{OUT}/people.csv', all_varchar=true)"
    )
    con.execute(f"""
    CREATE TABLE au AS
    SELECT id, display_name, orcid, works_count, affiliations,
           trim(regexp_replace(regexp_replace(lower(strip_accents(display_name)), '[^a-z'' -]', ' ', 'g'),
             ' +', ' ', 'g')) AS dn
    FROM read_parquet('{OA}/authors/*/*.parquet')
    WHERE works_count >= 3
      AND (regexp_extract(trim(regexp_replace(lower(strip_accents(display_name)), '[^a-z'' -]', ' ', 'g')),
        '([^ ]+)$', 1) IN (SELECT last_word FROM rv)
           OR orcid IN (SELECT orcid_url FROM rv WHERE orcid_url <> ''))
    """)
    c = con.execute("""
      SELECT person, author_id, any_value(display_name) AS display_name, any_value(orcid) AS orcid,
        any_value(works_count) AS works_count,
             bool_or(by_orcid) AS by_orcid, list(inst_name) AS insts, list(y_min) AS y0s, list(y_max) AS y1s
      FROM (
        SELECT rv.person, replace(au.id, 'https://openalex.org/', '') AS author_id, au.display_name,
          au.orcid, au.works_count,
               coalesce(rv.orcid_url <> '' AND au.orcid = rv.orcid_url, false) AS by_orcid,
               a.institution.display_name AS inst_name, list_min(a.years) AS y_min, list_max(a.years) AS y_max
        FROM rv JOIN au ON (rv.orcid_url <> '' AND au.orcid = rv.orcid_url)
             OR ((au.dn = rv.last_norm OR au.dn LIKE '% ' || rv.last_norm) AND substr(au.dn, 1, 1) =
               rv.first_initial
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
    top.to_csv(OUT / "match.csv", index=False)
    m = top[top["rank"] == 1]
    isr = pp["person"].str.startswith("R|")
    s = [
        f"committee members {int(isr.sum())} | matched {m['person'].str.startswith('R|').sum()}",
        f"applicants {int((~isr).sum())} | matched {m['person'].str.startswith('A|').sum()} | by ORCID "
        f"{int(m['by_orcid'].sum())}",
        f"matched with full first name {int(m['first_full'].sum())} | ids kept {len(top)} | median works "
        f"{m['works_count'].median()}",
    ]
    (OUT / "match_summary.txt").write_text("\n".join(s) + "\n")
    print("\n".join(s))

elif STAGE == "works":
    import duckdb

    P = f"{OA}/works/*/*.parquet"
    con = duckdb.connect()
    con.execute(
        f"SET threads TO 32; SET memory_limit='200GB'; SET temp_directory='{TMP}'; SET "
        "preserve_insertion_order=false"
    )
    con.execute(
        "CREATE TABLE ids AS SELECT DISTINCT 'https://openalex.org/' || author_id AS aid FROM "
        f"read_csv('{OUT}/match.csv', all_varchar=true)"
    )
    con.execute(f"""CREATE TABLE hits AS SELECT DISTINCT w.id
                    FROM (SELECT id, unnest(authorships).author.id AS aid FROM read_parquet('{P}')
                    WHERE publication_year >= 2008) w
                    SEMI JOIN ids ON w.aid = ids.aid""")
    print("works found", con.execute("SELECT count(*) FROM hits").fetchone()[0], flush=True)
    con.execute(f"""
    COPY (
      SELECT replace(id, 'https://openalex.org/', '') AS work_id, publication_date, publication_year, type,
        title, authors_count,
             list_transform(authorships, lambda x: replace(x.author.id, 'https://openalex.org/', '')) AS
               author_ids, abstract_inverted_index
      FROM read_parquet('{P}') w SEMI JOIN hits ON w.id = hits.id
      WHERE publication_year >= 2008
    ) TO '{OUT}/works.parquet' (FORMAT parquet)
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
        OUT / "works.parquet",
        columns=["work_id", "type", "authors_count", "publication_year", "title", "abstract_inverted_index"],
    ).to_pandas()
    w = w[
        w["type"].isin(["article", "preprint"])
        & (w["authors_count"].fillna(0) <= 50)
        & (w["publication_year"] >= 2008)
    ].drop_duplicates("work_id")
    write(
        OUT / "emb_works.parquet",
        w["work_id"].tolist(),
        encode(w["title"].fillna("").tolist(), [abstract(x) for x in w["abstract_inverted_index"]]),
    )
    a = pd.read_parquet(IN / "apps.parquet")
    write(
        OUT / "emb_apps.parquet",
        a["app"].tolist(),
        encode(a["title"].fillna("").tolist(), a["abstract"].fillna("").tolist()),
    )
    print("works", len(w), "apps", len(a))

elif STAGE == "price":
    import pyarrow.parquet as pq

    ros, apps, ap = people()
    mt = pd.read_csv(OUT / "match.csv", dtype=str)
    orc = set(mt.loc[mt["by_orcid"] == "True", "person"])  # an ORCID match stands alone
    mt = mt[~mt["person"].isin(orc) | (mt["by_orcid"] == "True")]
    ids_of = mt.groupby("person")["author_id"].agg(set).to_dict()
    w = (
        pq.read_table(
            OUT / "works.parquet",
            columns=[
                "work_id",
                "publication_date",
                "publication_year",
                "type",
                "authors_count",
                "author_ids",
            ],
        )
        .to_pandas()
        .drop_duplicates("work_id")
    )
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

    t = pq.read_table(OUT / "emb_works.parquet").to_pandas()
    pos = pd.Series(np.arange(len(t)), index=t["id"].values).reindex(w["work_id"].values)
    have = pos.notna().values
    W = np.zeros((len(w), 768), dtype=np.float32)
    W[have] = np.stack(t["embedding"].values[pos[have].astype(int).values]).astype(np.float32)
    ta = pq.read_table(OUT / "emb_apps.parquet").to_pandas()
    Aemb = dict(zip(ta["id"], [np.asarray(x, dtype=np.float32) for x in ta["embedding"]], strict=False))

    app_people = ap.groupby("app")["person"].agg(list).to_dict()
    app_names = (
        ap.assign(k=ap["last"].map(norm) + "|" + ap["first"].map(lambda s: (norm(s).split(" ") or [""])[0]))
        .groupby("app")["k"]
        .agg(set)
        .to_dict()
    )
    assert set(LISTED) <= set(ros["organisation"]), sorted(set(LISTED) - set(ros["organisation"]))
    ros["okey"] = ros["organisation"].map(lambda s: org_key(listed(s)))  # the awards' spelling of the line
    ros["nkey"] = ros["last"].map(norm) + "|" + ros["first"].map(lambda s: (norm(s).split(" ") or [""])[0])
    rost = {k: g for k, g in ros.groupby(["round", "committee"])}
    member_rows = {p: rows_of(p) for p in ros["person"].unique()}

    def top3(x: np.ndarray) -> float:
        return float(x[:3].mean()) if len(x) >= 3 else np.nan

    pairs, out = [], []
    for _, a in apps.iterrows():
        g = rost.get((a["round"], a["committee"]))
        if g is None or len(a["abstract"] or "") < 200:
            continue
        due = due_of(a["round"])
        lo5, lo3 = due - np.timedelta64(5 * 365 + 1, "D"), due - np.timedelta64(3 * 365 + 1, "D")
        shared = [rows_of(p) for p in app_people.get(a["app"], [])]
        shared = np.unique(np.concatenate(shared)) if shared else empty
        av, okeys, names = (
            Aemb[a["app"]],
            {org_key(x) for x in a["institutions"]},
            app_names.get(a["app"], set()),
        )
        rec = []
        for person, okey, nkey, role in zip(g["person"], g["okey"], g["nkey"], g["role"], strict=False):
            v = member_rows[person]
            v = v[(wdate[v] >= lo5) & (wdate[v] < due)] if len(v) else empty
            sh = v[np.isin(v, shared)] if len(v) else empty
            co = bool((research[sh] & small[sh] & (wdate[sh] >= lo3)).any()) if len(sh) else False
            prof = v[prof_ok[v] & have[v] & ~np.isin(v, shared)] if len(v) else empty
            sim = float(np.sort(W[prof] @ av)[-3:].mean()) if len(prof) >= 3 else np.nan
            inst = bool(okey) and okey in okeys
            rec.append(
                (
                    a["app"],
                    a["round"],
                    a["committee"],
                    person,
                    role,
                    okey,
                    sim,
                    inst,
                    co,
                    nkey in names,
                    len(prof),
                )
            )
        pairs += rec
        X = (
            pd.DataFrame(
                rec,
                columns=[
                    "app",
                    "round",
                    "committee",
                    "person",
                    "role",
                    "okey",
                    "sim",
                    "inst",
                    "co",
                    "self",
                    "n_prof",
                ],
            )
            .dropna(subset=["sim"])
            .sort_values("sim", ascending=False)
        )
        if len(X) < 5 or any(
            r[9] for r in rec
        ):  # an application from a member of the meeting is left out, as at NIH
            continue
        sim, tie, ok = X["sim"].to_numpy(), (X["inst"] | X["co"] | X["self"]).to_numpy(), X["okey"].to_numpy()
        el = ~tie
        before = top3(sim[el])
        if el.any():
            tg = int(np.flatnonzero(el)[0])
            gone = (ok == ok[tg]) if ok[tg] else (np.arange(len(sim)) == tg)
            after, n_gone = top3(sim[el & ~gone]), int(gone.sum())
        else:
            after, n_gone = np.nan, 0
        out.append(
            {
                "app": a["app"],
                "round": a["round"],
                "committee": a["committee"],
                "n": len(sim),
                "n_listed": len(g),
                "roster_sd": sim.std(ddof=1),
                "roster_median": np.median(sim),
                "panel_before": before,
                "panel_after": after,
                "n_recused": n_gone,
                "panel_all": top3(sim),
                "panel_rule": top3(sim[~tie]),
                "rule_flags_top3": bool(tie[:3].any()),
                "any_tie": bool(tie.any()),
                "n_inst": len(a["institutions"]),
            }
        )
    Pp = pd.DataFrame(
        pairs,
        columns=[
            "app",
            "round",
            "committee",
            "person",
            "role",
            "okey",
            "sim",
            "inst",
            "co",
            "self",
            "n_prof",
        ],
    )
    DEST.mkdir(parents=True, exist_ok=True)
    Pp.to_parquet(DEST / "pairs.parquet", index=False)
    A = pd.DataFrame(out)
    A["gaming_loss"] = (A["panel_before"] - A["panel_after"]) / A["roster_sd"]
    A["rule_loss"] = (A["panel_all"] - A["panel_rule"]) / A["roster_sd"]
    A["margin"] = (A["panel_before"] - A["roster_median"]) / A["roster_sd"]
    A.to_parquet(DEST / "price_by_application.parquet", index=False)

    def dist(s: pd.Series) -> str:
        s = s.dropna()
        q = s.quantile([0.25, 0.5, 0.75, 0.9])
        return (
            f"n {len(s)} | median {q[0.5]:.2f} | p25 {q[0.25]:.2f} | p75 {q[0.75]:.2f} | p90 {q[0.9]:.2f} | "
            f"mean {s.mean():.2f}"
        )

    members = Pp.drop_duplicates(["round", "committee", "person"])
    log = [
        f"rounds {apps['round'].nunique()} | committee meetings "
        f"{apps.groupby(['round', 'committee']).ngroups} | funded applications {len(apps)} | with an "
        f"abstract {int((apps['abstract'].str.len() >= 200).sum())}",
        f"member seats {len(members)} | members {Pp['person'].nunique()} | seats with a fit score for at "
        "least one application "
        f"{int(Pp.dropna(subset=['sim']).drop_duplicates(['round', 'committee', 'person']).shape[0])}",
        f"ranked applications {len(A)} | scored members per application: median {A['n'].median():.0f} "
        f"(listed {A['n_listed'].median():.0f})",
        f"applications with a target and three eligible members left {int(A['gaming_loss'].notna().sum())}",
        "gaming fit loss (roster SD): " + dist(A["gaming_loss"]),
        "members recused per gaming: " + dist(A.loc[A["gaming_loss"].notna(), "n_recused"].astype(float)),
        "panel fit above the roster median (roster SD): " + dist(A["margin"]),
        "rule as written flags one of the three best-fitting members: "
        f"{100 * A['rule_flags_top3'].mean():.1f}% of ranked applications "
        f"({int(A['rule_flags_top3'].sum())})",
        "rule-as-written fit loss where it does (roster SD): "
        + dist(A.loc[A["rule_flags_top3"], "rule_loss"]),
        f"pairs with a shared organisation {int(Pp['inst'].sum())} | coauthored paper {int(Pp['co'].sum())} "
        f"| member is an applicant {int(Pp['self'].sum())} of {len(Pp)}",
        "gaming fit loss by round (median): "
        + ", ".join(f"{k} {v:.2f}" for k, v in A.groupby("round")["gaming_loss"].median().items()),
    ]
    (DEST / "price_summary.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
