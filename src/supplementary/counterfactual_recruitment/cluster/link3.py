"""Links added for this analysis, and a check of the linking rule on scientists whose author record is already known.

    uv run python -I link3.py   ->  link2/new_links.parquet (pi_id, oa_id, n_ack).  Prints counts only.

Rule (that of the first build of the links): an OpenAlex author record is linked to a PI when it is an author of a paper that acknowledges the PI's
own NIH award and carries the PI's surname and first initial. Here it is run for every PI of the award files (linkall), so that an author record
claimed by two PIs is dropped whoever they are; a record already linked to another person is dropped; and a pair whose spelled-out first names
contradict each other is dropped."""
import glob
import numpy as np, pandas as pd
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from base import T, W
H = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{T}/linkall/hits_*.parquet"))], ignore_index=True)
TG = pd.read_parquet(f"{T}/linkall/targets.parquet")
fn = TG.sort_values("fn", key=lambda s: -s.str.len()).drop_duplicates("pi_id").set_index("pi_id")["fn"]
old = pd.concat([pd.read_csv(f"{W}/in/pi_links_all.csv", dtype=str)[["pi_id", "oa_id"]], pd.read_csv(f"{W}/in/pi_oa.csv", dtype=str)[["pi_id", "oa_id"]]]).drop_duplicates()
old["pi_id"] = old["pi_id"].astype("int64")
old_pairs = set(zip(old.pi_id, old.oa_id)); old_owner = old.groupby("oa_id").pi_id.nunique(); linked_old = set(old.pi_id)
print("hit rows (PI, author record, paper)", len(H), "| PIs", H.pi_id.nunique(), "| author records", H.oa_id.nunique(), "| PIs in the award files", TG.pi_id.nunique())
afn = H[H.afn.str.len() > 1].groupby(["pi_id", "oa_id"]).afn.agg(lambda s: s.value_counts().index[0])
L = H.groupby(["pi_id", "oa_id"]).work_id.nunique().rename("n_ack").reset_index()
L = L.merge(afn.rename("afn").reset_index(), on=["pi_id", "oa_id"], how="left")
L["afn"] = L["afn"].fillna("")
L["fn"] = L.pi_id.map(fn).fillna("")
both = (L.afn.str.len() > 1) & (L.fn.str.len() > 1)
agree = np.array([a.startswith(b) or b.startswith(a) for a, b in zip(L.afn, L.fn)])
L["name"] = np.where(~both, "initial only", np.where(agree, "first names agree", "first names differ"))
L["claims"] = L.oa_id.map(L.groupby("oa_id").pi_id.nunique())
L["known"] = [(p, o) in old_pairs for p, o in zip(L.pi_id, L.oa_id)]
L["taken_by_other"] = L.oa_id.isin(old_owner.index) & ~L.known
L["ackb"] = pd.cut(L.n_ack, [0, 1, 4, 10**6], labels=["1 paper", "2-4 papers", "5 or more"])
print("pairs (PI, author record)", len(L), "| author records claimed by two or more PIs", int((L.claims > 1).sum()), "pairs")

print("=" * 20, "check on PIs who already had a link (first build)")
V = L[L.pi_id.isin(linked_old)]
vp = set(V.pi_id)
print("  PIs with a link in the first build:", len(linked_old), "| the rule returns at least one author record for", len(vp), f"({len(vp) / len(linked_old):.3f})")
hit_known = set(V.pi_id[V.known])
print("  the rule returns a record of the first build for", len(hit_known), f"({len(hit_known) / len(linked_old):.3f} of all, {len(hit_known) / max(1, len(vp)):.3f} of those with any record)")
U = V[(V.claims == 1)]
print("  pairs returned for these PIs:", len(V), "| after dropping records claimed by two PIs:", len(U), "| of them in the first build:", int(U.known.sum()), f"({U.known.mean():.3f})",
      "| not in the first build:", int((~U.known).sum()), "of which linked to another person there:", int(U.taken_by_other.sum()))
print(pd.crosstab(U.ackb, U.name, values=U.known, aggfunc="mean").round(3).to_string())
print(pd.crosstab(U.ackb, U.name).to_string())
U2 = U[~U.taken_by_other & (U.name != "first names differ")]
print("  after also dropping records linked to another person and contradicting first names:", len(U2), "| in the first build:", f"{U2.known.mean():.3f}",
      "| by papers:", U2.groupby("ackb", observed=True).known.agg(["size", "mean"]).round(3).to_dict("index"))
print("  first names, where both are spelled out, among pairs in the first build:", pd.Series(U.name[U.known & (U.name != "initial only")]).value_counts(normalize=True).round(4).to_dict(),
      "| among pairs not in the first build:", pd.Series(U.name[~U.known & (U.name != "initial only")]).value_counts(normalize=True).round(4).to_dict())
# a not-in-first-build record of a linked PI: a second profile of the same person, or another person? Persons with exactly one returned record
one = U2.groupby("pi_id").filter(lambda d: len(d) == 1)
print("  PIs for whom the rule returns exactly one record:", len(one), "| it is a record of the first build:", f"{one.known.mean():.3f}", "| by papers:", one.groupby("ackb", observed=True).known.agg(["size", "mean"]).round(3).to_dict("index"))

print("=" * 20, "links added")
CD = pd.read_parquet(f"{T}/tab/cands.parquet", columns=["pi_id"]); AP = pd.read_parquet(f"{T}/tab/apps.parquet", columns=["copi"])
tg_c, tg_o = set(CD.pi_id.astype("int64")) - linked_old, set(AP.copi.astype("int64")) - linked_old
N = L[L.pi_id.isin(tg_c | tg_o)]
print("  scientists without a link: award-eligible", len(tg_c), "| observed co-PIs", len(tg_o), "| pairs returned", len(N), "| persons", N.pi_id.nunique())
for nm, m in [("record claimed by two or more PIs", N.claims > 1), ("record already linked to another person", N.taken_by_other), ("first names differ", N.name == "first names differ")]:
    print(f"    dropped, {nm}: {int(m.sum())} pairs")
K = N[(N.claims == 1) & ~N.taken_by_other & (N.name != "first names differ")]
print("  kept pairs", len(K), "| persons", K.pi_id.nunique(), "| by papers", K.ackb.value_counts().to_dict(), "| names", K.name.value_counts().to_dict())
got = set(K.pi_id)
print("  newly linked: award-eligible", len(got & tg_c), "of", len(tg_c), "| observed co-PIs", len(got & tg_o), "of", len(tg_o))
q = K.groupby("pi_id").agg(records=("oa_id", "size"), acks=("n_ack", "sum"))
print("  author records per newly linked person:", q.records.value_counts().sort_index().head(6).to_dict(), "| persons resting on a single acknowledging paper:", int((q.acks == 1).sum()))
K[["pi_id", "oa_id", "n_ack"]].to_parquet(f"{T}/link2/new_links.parquet", index=False)
