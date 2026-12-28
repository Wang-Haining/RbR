"""Every article and preprint since 2008 with at most 50 authors by any linked NIH PI, from the full OpenAlex snapshot.

    uv run python -I scan_works.py TASK NTASKS   ->  works/part_TASK.parquet

Author ids: every OpenAlex author linked to an NIH PI (pi_links_all.csv and pi_oa.csv); with NEW_LINKS=2, the author records of
link2/new_links.parquet (parts numbered from 32). One filter for everybody, the one of the reviewer
profiles (coi_common.prof_ok): type article or preprint, at most 50 authors, published 2008 on. Reads no roster and no review outcome."""
import glob, os, sys, time
import duckdb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base import OPENALEX, T, W
task, ntask = int(sys.argv[1]), int(sys.argv[2])
files = sorted(glob.glob(f"{OPENALEX}/data/parquet/works/*/*.parquet"))
size = {f: os.path.getsize(f) for f in files}
bins = [[0, []] for _ in range(ntask)]
for f in sorted(files, key=lambda f: -size[f]):
    b = min(bins, key=lambda b: b[0])
    b[0] += size[f]
    b[1].append(f)
mine = bins[task][1]
os.makedirs(f"{T}/works", exist_ok=True)
os.makedirs(f"{T}/tmp/scan_{task}", exist_ok=True)
con = duckdb.connect()
con.execute(f"SET threads TO 8; SET memory_limit='48GB'; SET temp_directory='{T}/tmp/scan_{task}'; SET preserve_insertion_order=false")
NEW = os.environ.get("NEW_LINKS", "")        # 1 or 2: only the author records of link2/new_links.parquet; parts numbered from 16 (1) or from 32 (2)
OFF = 32 if NEW == "2" else 16 if NEW else 0
if NEW == "2":
    con.execute(f"CREATE TABLE ids AS SELECT DISTINCT 'https://openalex.org/' || oa_id AS aid FROM read_parquet('{T}/link2/new_links.parquet')")
elif NEW:
    con.execute(f"CREATE TABLE ids AS SELECT DISTINCT 'https://openalex.org/' || oa_id AS aid FROM read_parquet('{T}/link2/new_links.parquet')")
else:
    con.execute(f"""CREATE TABLE ids AS SELECT DISTINCT 'https://openalex.org/' || oa_id AS aid FROM (
        SELECT oa_id FROM read_csv('{W}/in/pi_links_all.csv', all_varchar=true)
        UNION ALL SELECT oa_id FROM read_csv('{W}/in/pi_oa.csv', all_varchar=true))""")
print("author ids", con.execute("SELECT count(*) FROM ids").fetchone()[0], "| files", len(mine), "of", len(files), "| GB", round(sum(size[f] for f in mine) / 1e9, 1), flush=True)
FILT = "w.publication_year >= 2008 AND w.type IN ('article', 'preprint') AND coalesce(w.authors_count, 0) <= 50"
con.execute("""CREATE TABLE W(work_id VARCHAR, publication_date DATE, publication_year INTEGER, type VARCHAR, authors_count INTEGER, author_ids VARCHAR[],
    title VARCHAR, abstract_inverted_index VARCHAR, topic VARCHAR, subfield VARCHAR, field VARCHAR, domain VARCHAR, keywords VARCHAR[], topics VARCHAR[])""")
t0 = time.time()
for k, f in enumerate(mine):
    con.execute(f"""CREATE OR REPLACE TEMP TABLE H AS SELECT DISTINCT id FROM
        (SELECT w.id, unnest(w.authorships).author.id AS aid FROM read_parquet('{f}') w WHERE {FILT}) WHERE aid IN (SELECT aid FROM ids)""")
    con.execute(f"""INSERT INTO W SELECT replace(w.id, 'https://openalex.org/', ''), w.publication_date, w.publication_year, w.type, w.authors_count,
        list_transform(w.authorships, lambda x: replace(x.author.id, 'https://openalex.org/', '')),
        w.title, CAST(w.abstract_inverted_index AS VARCHAR), w.primary_topic.display_name, w.primary_topic.subfield.display_name,
        w.primary_topic.field.display_name, w.primary_topic.domain.display_name,
        list_transform(w.keywords, lambda x: x.display_name), list_transform(list_slice(w.topics, 1, 3), lambda x: x.display_name)
        FROM read_parquet('{f}') w WHERE {FILT} AND w.id IN (SELECT id FROM H)""")
    if k % 20 == 0:
        print(k, f"{time.time() - t0:.0f}s", con.execute("SELECT count(*) FROM W").fetchone()[0], flush=True)
con.execute(f"COPY W TO '{T}/works/part_{task + OFF:02d}.parquet' (FORMAT parquet, COMPRESSION zstd)")
r = con.execute("SELECT count(*), count(DISTINCT work_id), count(abstract_inverted_index), sum((title IS NOT NULL AND title <> '')::INT), min(publication_date), max(publication_date) FROM W").fetchone()
print("works", r[0], "distinct", r[1], "with abstract", r[2], "with title", r[3], "dates", r[4], r[5], f"| {time.time() - t0:.0f}s", flush=True)
