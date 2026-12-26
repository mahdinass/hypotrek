"""Is there signal in what behaviour.py found? Every pattern is checked against luck, and against batteries nobody tuned on.

usage: patterns.py OUT_DIR   (the folder that behaviour.py wrote)
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from behaviour import KINDS

SHUFFLES = 10_000


def rank(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank().to_numpy()


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def partial(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Rank correlation of x and y once z is accounted for."""
    a, b, c = spearman(x, y), spearman(x, z), spearman(y, z)
    return (a - b * c) / math.sqrt((1 - b * b) * (1 - c * c))


def auc(score: np.ndarray, yes: np.ndarray) -> float:
    r = rank(score)
    n = yes.sum()
    return float((r[yes].sum() - n * (n + 1) / 2) / (n * (~yes).sum())) if 0 < n < len(yes) else math.nan


def p_of_t(t: np.ndarray, df: int) -> np.ndarray:
    """Two-sided p-values by integration, to need no scipy."""
    grid = np.linspace(0, 200, 400_001)
    dens = (1 + grid**2 / df) ** (-(df + 1) / 2)
    cum = np.concatenate([[0], np.cumsum((dens[1:] + dens[:-1]) / 2)])
    return 1 - np.interp(np.abs(t), grid, cum / cum[-1])


def clear(p: np.ndarray, share: float = 0.05) -> np.ndarray:
    """Which are clear when all are tested at once (Benjamini and Hochberg)."""
    order = np.argsort(p)
    ok = p[order] <= share * np.arange(1, len(p) + 1) / len(p)
    out = np.zeros(len(p), bool)
    if ok.any():
        out[order[: np.nonzero(ok)[0].max() + 1]] = True
    return out


def profile(t: pd.DataFrame) -> pd.DataFrame:
    """Each change as a few numbers that can be compared between models."""
    out = pd.DataFrame(index=t["model"] + " " + t["without"])
    out["loss"] = (t["loss"] / t["whole"]).to_numpy()
    out["tail minus body"] = t["tail_minus_body_relative"].to_numpy()
    out["spread"] = np.log(t["seed_spread_ratio"]).to_numpy()
    out["bias"] = (t["bias_shift"] / t["whole"]).to_numpy()
    return out


def main() -> None:
    folder = Path(sys.argv[1])
    t, pairs = pd.read_csv(folder / "table.csv"), pd.read_csv(folder / "pairs.csv")
    one = t[~t["without"].str.contains(r"\+") & (t["without"] != "start")]
    val, hid = (one[one["batteries"] == x].reset_index(drop=True) for x in ("val", "hidden"))
    print(f"## Do the marks return on other batteries? {len(val)} changes")
    pv, ph = profile(val), profile(hid)
    for k in pv:
        each = [
            spearman(pv[k].to_numpy()[val["model"] == m], ph[k].to_numpy()[val["model"] == m])
            for m in val["model"].unique()
        ]
        same = (np.sign(pv[k]) == np.sign(ph[k])).mean()
        print(
            f"{k:16s} rank correlation {spearman(pv[k], ph[k]):+.2f}, by model {np.round(each, 2)}, same sign {same:.0%}"
        )
    z = {
        n: x["tail_minus_body_relative"] / x["tail_minus_body_relative_se"]
        for n, x in (("v", val), ("h", hid))
    }
    sure = (z["v"].abs() > 3) & (z["h"].abs() > 3)
    same = np.sign(z["v"]) == np.sign(z["h"])
    print(
        f"tail or body: clear over seeds on both sets in {sure.sum()}, the same way in {(sure & same).sum()} of them"
    )
    zb = val["tail_minus_body_relative"] / val["tail_minus_body_relative_battery_se"]
    print(
        f"tail or body: clear when the batteries are drawn again (|z|>2): {(zb.abs() > 2).sum()} of {len(zb)}"
    )

    print(
        "\n## Does the verdict itself hold on other batteries? The line is a tenth of the whole improvement on each set"
    )
    lv, lh = (x["loss"] - x["whole"] / 10 for x in (val, hid))
    same = (lv > 0) == (lh > 0)
    far = lh.abs() > 2 * hid["loss_se"]
    print(
        f"matters or not: the same verdict in {same.sum()} of {len(same)}; a clearly different one in {(~same & far).sum()}"
    )
    over_seeds = lv.abs() > 2 * val["loss_se"]
    over_batteries = lv.abs() > 2 * np.hypot(val["loss_battery_se"], val["loss_se"])
    for name, x in (("over seeds", over_seeds), ("over seeds and batteries", over_batteries)):
        print(
            f"  clear {name} on val: {x.sum()}, same verdict on hidden {(x & same).sum()}; not clear {(~x).sum()}, same {(~x & same).sum()}"
        )
    for i in np.nonzero(~same.to_numpy())[0]:
        a, b = val.iloc[i], hid.iloc[i]
        print(
            f"  {a['model']} {a['without']}: {a['loss'] / a['whole']:+.0%} on val (seeds {a['loss_se'] / a['whole']:.0%}, batteries "
            f"{a['loss_battery_se'] / a['whole']:.0%}), {b['loss'] / b['whole']:+.0%} on hidden"
        )

    print("\n## Do similar changes leave similar marks in other models?")
    for name, prof in (("val", pv), ("hidden", ph)):
        kind = {x: k for k, xs in KINDS.items() for x in xs}
        x = ((prof.rank() - prof.rank().mean()) / prof.rank().std()).to_numpy()
        labels = np.array([kind.get(i, i) for i in prof.index])
        model = np.array([i.split()[0] for i in prof.index])
        i, j = map(
            np.array,
            zip(*(q for q in itertools.combinations(range(len(x)), 2) if model[q[0]] != model[q[1]])),
        )
        for part, cols in (
            ("all four", [0, 1, 2, 3]),
            ("without the overall loss", [1, 2, 3]),
            ("tail and bias only", [1, 3]),
        ):
            d = np.sqrt(((x[i][:, cols] - x[j][:, cols]) ** 2).sum(1))
            alike = labels[i] == labels[j]
            real, r, luck = d[alike].mean(), np.random.default_rng(0), []
            for _ in range(SHUFFLES // 4):
                s = labels.copy()
                for m in set(model):
                    s[model == m] = r.permutation(s[model == m])
                luck.append(d[s[i] == s[j]].mean())
            print(
                f"{name}, {part}: distance {real:.2f} between {alike.sum()} pairs of the same kind, {d[~alike].mean():.2f} "
                f"between others, p {np.mean(np.array(luck) <= real):.3f}"
            )

    if pairs.empty:
        return
    print(f"\n## Pairs: {len(pairs)}")
    for part in ("val", "hidden"):
        i, se = pairs[f"interaction_{part}"].to_numpy(), pairs[f"interaction_{part}_se"].to_numpy()
        p = p_of_t(i / se, int(pairs["seeds"].min()) - 1)
        pairs[f"clear_{part}"] = clear(p) & (np.abs(i) > 0.05)
        size = np.minimum(np.abs(pairs[f"loss_a_{part}"]), np.abs(pairs[f"loss_b_{part}"])).to_numpy()
        print(
            f"{part}: real interactions (clear and over 5% of the improvement): {pairs[f'clear_{part}'].sum()}"
        )
        for m in [*pairs["model"].unique(), "all"]:
            q = (pairs["model"] == m).to_numpy() | (m == "all")
            yes = pairs[f"clear_{part}"].to_numpy()[q]
            line = f"  {m:4s} {yes.sum():3d} of {q.sum():3d}"
            for name in (f"overlap_{part}", f"overlap_centred_{part}"):
                o = np.abs(pairs[name].to_numpy()[q])
                line += f" | |{name}|: finds them with AUC {auc(o, yes):.2f}, rank corr with size {spearman(o, np.abs(i[q])):+.2f}"
                line += f", beyond effect size {partial(o, np.abs(i[q]), size[q]):+.2f}"
            print(line + f" | the smaller effect of the two: AUC {auc(size[q], yes):.2f}")
        o = pairs[f"overlap_{part}"]
        high = o > 0.7
        print(
            f"  overlap over 0.7: {high.sum()} pairs, {(high & pairs[f'clear_{part}']).sum()} with a real interaction; "
            f"others {(~high).sum()}, {(~high & pairs[f'clear_{part}']).sum()}"
        )
        red = np.sign(i)
        print(
            f"  of the real ones, {((red < 0) & pairs[f'clear_{part}']).sum()} overlap (less lost than the sum), "
            f"{((red > 0) & pairs[f'clear_{part}']).sum()} back each other up (more lost than the sum)"
        )
    both = pairs["clear_val"] & pairs["clear_hidden"]
    same = np.sign(pairs["interaction_val"]) == np.sign(pairs["interaction_hidden"])
    print(
        f"clear on both sets: {both.sum()}, same direction {(both & same).sum()}; of those clear on val, same sign on hidden "
        f"{(pairs['clear_val'] & same).sum()} of {pairs['clear_val'].sum()}"
    )
    print(
        f"interaction, val against hidden: rank correlation {spearman(pairs['interaction_val'], pairs['interaction_hidden']):+.2f}"
    )
    print(f"overlap, val against hidden: {spearman(pairs['overlap_val'], pairs['overlap_hidden']):+.2f}")
    pairs.to_csv(folder / "pairs_marked.csv", index=False)


if __name__ == "__main__":
    main()
