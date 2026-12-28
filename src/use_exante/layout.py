"""One layout for every estimate: counts with Wilson intervals, the adjusted excess, and both scales, by band of fit."""

# ruff: noqa: E731, E741

import numpy as np
import pandas as pd
from shared import M, wilson


def lines(
    label: str, D: pd.DataFrame, F: dict, bands: tuple = ("1-3", "4-10", "11+"), arm: str = "on"
) -> list:
    """D: units of compared applications; F: M.fit of them."""
    out, apps = [], F["apps"]
    for b in bands:
        r = {"analysis": label, "band": b, "applications": apps, "study_sections": F["nsec"]}
        for g, name in ((arm, "listed"), ("off", "off_roster")):
            x = D[(D["unit"] == g) & (D["band"] == b)]
            n, k = len(x), int(x["hit"].sum())
            p, lo, hi = wilson(k, n)
            r |= {
                f"{name}_n": n,
                f"{name}_hits": k,
                f"{name}_per_1000": 1000 * p,
                f"{name}_lo": 1000 * lo,
                f"{name}_hi": 1000 * hi,
            }
        u = M.per_unit(F, f"{arm}:{b}")
        m = r["listed_n"] / apps
        r |= {
            "excess_per_1000_institutions": u["estimate"],
            "institutions_lo": u["lo"],
            "institutions_hi": u["hi"],
            "listed_per_application": m,
            "excess_per_1000_applications": u["estimate"] * m,
            "applications_lo": u["lo"] * m,
            "applications_hi": u["hi"] * m,
        }
        out.append(r)
    return out


def show(R: pd.DataFrame, bands: tuple = ("1-3",)) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    x = R[R["band"].isin(bands)].copy()
    f = lambda a, l, h: [f"{u:.2f} ({v:.2f}, {w:.2f})" for u, v, w in zip(x[a], x[l], x[h], strict=True)]
    y = pd.DataFrame(
        {
            "analysis": x["analysis"],
            "band": x["band"],
            "apps": x["applications"],
            "listed": [f"{k}/{n}" for k, n in zip(x["listed_hits"], x["listed_n"], strict=True)],
            "off": [f"{k}/{n}" for k, n in zip(x["off_roster_hits"], x["off_roster_n"], strict=True)],
            "listed per 1,000": x["listed_per_1000"].round(2),
            "off per 1,000": x["off_roster_per_1000"].round(2),
            "excess per 1,000 institutions": f(
                "excess_per_1000_institutions", "institutions_lo", "institutions_hi"
            ),
            "excess per 1,000 applications": f(
                "excess_per_1000_applications", "applications_lo", "applications_hi"
            ),
        }
    )
    print(y.to_string(index=False))


def difference(label: str, F: dict, m: float, G: dict, k: float, band: str) -> dict:
    """G minus F in one band, from shared resamples, on both scales."""
    i, j = F["names"].index(f"on:{band}"), G["names"].index(f"on:{band}")
    a = M.summary(G["beta"][j] - F["beta"][i], G["bb"][:, j] - F["bb"][:, i])
    b = M.summary(G["beta"][j] * k - F["beta"][i] * m, G["bb"][:, j] * k - F["bb"][:, i] * m)
    return {
        "analysis": label,
        "band": band,
        "applications": F["apps"],
        "excess_per_1000_institutions": a["estimate"],
        "institutions_lo": a["lo"],
        "institutions_hi": a["hi"],
        "excess_per_1000_applications": b["estimate"],
        "applications_lo": b["lo"],
        "applications_hi": b["hi"],
    }


__all__ = ["difference", "lines", "np", "show"]
