#!/usr/bin/env python3
"""Draw the two nomos benchmark plates from one JSON file of benchmark results.

Every plotted value, and every count, mean or win/loss total written on the plates, is
computed from that file. Headline totals are recomputed from the per-dataset rows and
checked against the stored summary before anything is drawn, and a title that states a
finding is checked against the numbers it rests on.

    python3 figures/make_figures.py

reads figures_v250_provenance.json from the folder this script is in and writes there;
--provenance and --out-dir change either.

Writes fig1_nomos_benchmark_plate and fig2_nomos_scaling_calibration as 300-dpi PNG and
vector PDF. Needs matplotlib and numpy. Text is set in DejaVu Sans, which matplotlib
ships, so the same matplotlib version draws the same files on any machine.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

NEW, MID, OLD, INC = "#22337F", "#5B8DD6", "#8E949E", "#E0921A"
MID_TXT, OLD_TXT, INC_TXT, BAD = "#2F62AD", "#5F646D", "#8F5B08", "#B83227"
INK, MUTED, RULE, BAND, CLEAR = "#1E1E1E", "#565B64", "#C9CDD4", "#F4F5F8", "#E9ECF6"
FS, FS_SMALL, FS_TITLE = 8.4, 7.8, 9.8
TIE = 0.02  # an accuracy within 2% of the best incumbent counts as a tie

RUNS = {"new": "v2_5_0", "mid": "v2_4_0", "old": "v2_2_0"}
NAME = {"new": "v2.5.0", "mid": "v2.4.0", "old": "v2.2.0"}
TONE = {"new": NEW, "mid": MID_TXT, "old": OLD_TXT}

GROUPS = [
    ("DREAM4, simulated", ["dream4_net1", "dream4_net2", "dream4_net3", "dream4_net4", "dream4_net5"]),
    ("DREAM5, simulated and microarray",
     ["dream5_net1_insilico", "dream5_net3_ecoli", "dream5_net4_scerevisiae"]),
    ("Single-cell and Perturb-seq",
     ["frangieh2021_melanoma_cite", "papalexi2021_thp1_eccite", "replogle2022_k562_essential",
      "neurips2021_bmmc_multidonor", "jackson2020_yeast_sc"]),
]
SIMULATED = GROUPS[0][1] + ["dream5_net1_insilico"]
ECOLI, SCER = r"$\it{E.\/coli}$", r"$\it{S.\/cerevisiae}$"
ROW = {
    "dream4_net1": "Network 1", "dream4_net2": "Network 2", "dream4_net3": "Network 3",
    "dream4_net4": "Network 4", "dream4_net5": "Network 5",
    "dream5_net1_insilico": "Network 1, simulated", "dream5_net3_ecoli": ECOLI, "dream5_net4_scerevisiae": SCER,
    "frangieh2021_melanoma_cite": "Frangieh, melanoma", "papalexi2021_thp1_eccite": "Papalexi, THP-1",
    "replogle2022_k562_essential": "Replogle, K562", "neurips2021_bmmc_multidonor": "NeurIPS, bone marrow",
    "jackson2020_yeast_sc": "Jackson, yeast",
}
METHOD = {"CellOracleRidge": "CellOracle ridge"}  # other methods are shown under their own names
BMMC = "neurips2021_bmmc_multidonor"
FOLD = [("auprc_ratio", "mean_auprc_ratio", ("AUPRC",)), ("epr", "mean_epr", ("overall",)),
        ("wT_epr", "mean_wT_epr", ("per", "target")), ("wR_epr", "mean_wR_epr", ("per", "regulator"))]
FRAC = [("dir_acc", "mean_dir_acc", ("Edge", "direction")), ("auroc", "mean_auroc", ("overall",)),
        ("wT_auroc", "mean_wT_auroc", ("per", "target")), ("wR_auroc", "mean_wR_auroc", ("per", "regulator"))]


# ---------------------------------------------------------------- data

class Results:
    def __init__(self, path):
        d = json.loads(Path(path).read_text())
        self.d = d
        self.run = {r: d[f"{tag}_same_harness"] for r, tag in RUNS.items()}
        self.inc, self.best = d["open_incumbents_batch1"], d["best_incumbent_per_dataset"]
        self.ids = [k for _, ks in GROUPS for k in ks]
        self.real = [k for k in self.ids if k not in SIMULATED]
        self.gpu = d["hardware"].split()[1]
        self.gib = {r: x["peak_vram_gib"] if "peak_vram_gib" in x else x["peak_vram_mb"] / 1024 for r, x in self.run.items()}
        self.wall = {r: sum(x["wall_sec"] for x in run["per_dataset"].values()) for r, run in self.run.items()}
        for r in self.run.values():
            assert set(r["per_dataset"]) == set(self.ids) == set(self.best)
        self._check()

    def v(self, run, key, metric):
        return self.run[run]["per_dataset"][key][metric]

    def short(self, key):
        """Dataset name that reads alone, without its group."""
        return f"DREAM{key[5]} net {ROW[key].split(',')[0][-1]}" if key in SIMULATED else ROW[key]

    def mean(self, run, metric, keys=None):
        return float(np.mean([self.v(run, k, metric) for k in keys or self.ids]))

    def change(self, metric, keys=None):
        return np.array([self.v("new", k, metric) - self.v("mid", k, metric) for k in keys or self.ids])

    def outcome(self, key, metric, run="new"):
        """Win, tie or loss against the best incumbent; a tie is a difference within 2% (or 0.01)."""
        a, b = self.v(run, key, metric), self.best[key][BEST[metric]]
        tol = max(0.01, TIE * max(abs(a), abs(b)))
        return "win" if a - b > tol else "loss" if b - a > tol else "tie"

    def tally(self, metric, run="new"):
        o = [self.outcome(k, metric, run) for k in self.ids]
        return o.count("win"), o.count("tie"), o.count("loss")

    def _check(self):
        for r, data in self.run.items():
            for metric, field, _ in FOLD + FRAC:
                assert abs(self.mean(r, metric) - data["summary"][field]) < 2e-4, (r, field)
            for metric, field in (("epr", "wtl_epr_vs_best_inc"), ("auprc_ratio", "wtl_apr_vs_best_inc")):
                assert "/".join(map(str, self.tally(metric, r))) == data["summary"][field], (r, field)
            stored = data["open13_fit_wall_sec"] if "open13_fit_wall_sec" in data else data["fit_wall_total_s"]
            assert abs(self.wall[r] - stored) < 0.2, r
            assert all(self.v(r, k, "dir_n_pairs") == n for k, n in self.d["dir_n_pairs_all13"].items())
        assert abs(self.mean("new", "dir_acc", self.real) - self.run["new"]["summary"]["real7_dir_acc"]) < 2e-4
        for k in self.ids:
            ok = {m: r for m, r in self.inc[k]["methods"].items() if r["status"] == "ok"}
            assert ok and {r["status"] for r in self.inc[k]["methods"].values()} <= {"ok", "timeout"}
            for metric, best in BEST.items():
                top = max(ok, key=lambda m: ok[m][metric])
                assert abs(ok[top][metric] - self.best[k][best]) < 1e-9, (k, metric)
                assert abs(ok[self.best[k][best + "_method"]][metric] - ok[top][metric]) < 1e-9, (k, metric)


BEST = {"epr": "best_epr", "auprc_ratio": "best_apr"}


def boot_mean_ci(x, n=20000, seed=0):
    """95% bootstrap interval of a mean, resampling datasets."""
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def wilson(k, n, z=1.96):
    p, c = k / n, z * z / n
    mid, half = (p + c / 2) / (1 + c), z * np.sqrt(p * (1 - p) / n + c / (4 * n)) / (1 + c)
    return mid - half, mid + half


def some(n, one, many):
    return f"{n} {one if n == 1 else many}"


def signed(x, digits=None):
    digits = (1 if abs(x) >= 1 else 2) if digits is None else digits
    s = f"{x:+.{digits}f}"
    return (s if float(s) else "0").replace("-", "\u2212")


# ---------------------------------------------------------------- drawing helpers

def set_style():
    fam = "DejaVu Sans"
    mpl.rcParams.update({
        "font.family": fam, "mathtext.fontset": "custom", "mathtext.rm": fam, "mathtext.it": f"{fam}:italic", "mathtext.cal": fam,
        "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL,
        "axes.linewidth": 0.8, "axes.edgecolor": "#3A3A3A", "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": "#3A3A3A", "ytick.color": "#3A3A3A", "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "axes.grid": False, "legend.frameon": False,
        "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True})


class Page:
    """Axes and text placed in inches from the top-left corner."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w, h))

    def axes(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], facecolor="none", **kw)

    def canvas(self, x, y, w, h):
        """Axes measured in inches, y downwards, for tables."""
        ax = self.axes(x, y, w, h)
        ax.set(xlim=(0, w), ylim=(h, 0)); ax.axis("off")
        return ax

    def text(self, x, y, s, **kw):
        kw.setdefault("va", "baseline")
        return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def title(self, x, y, letter, s, *notes):
        self.text(x, y, letter, fontsize=13, fontweight="bold")
        self.text(x + 0.22, y, s, fontsize=FS_TITLE)
        for i, note in enumerate(notes):
            self.text(x + 0.22, y + 0.19 + 0.155 * i, note, fontsize=FS_SMALL, color=MUTED)

    def key(self, x, y, items, gap=0.26):
        """Marker and name pairs on one line."""
        r = self.fig.canvas.get_renderer()
        for draw, label, color in items:
            ax = self.axes(x, y - 0.115, 0.15, 0.15)
            ax.set(xlim=(-1, 1), ylim=(-1, 1)); ax.axis("off")
            draw(ax, 0, 0)
            t = self.text(x + 0.2, y, label, color=color, fontsize=FS)
            x = t.get_window_extent(r).x1 / self.fig.dpi + gap


def m_new(ax, x, y, s=24, **kw):
    ax.scatter(x, y, s=s, color=NEW, edgecolor="white", linewidth=0.4, zorder=6, clip_on=False, **kw)


def m_mid(ax, x, y, s=54, **kw):
    ax.scatter(x, y, s=s, facecolor="none", edgecolor=MID, linewidth=1.5, zorder=5.6, clip_on=False, **kw)


def m_old(ax, x, y, s=92, **kw):
    """An open square around the ring, so that three equal values are all visible."""
    ax.scatter(x, y, s=s, marker="s", facecolor="none", edgecolor=OLD, linewidth=1.1, zorder=5.4, clip_on=False, **kw)


def m_inc(ax, x, y, s=190, **kw):
    """A tick taller than the other marks: the bar to beat, visible where a version ties with it."""
    ax.scatter(x, y, s=s, marker="|", color=INC, linewidth=2.4, zorder=5.8, clip_on=False, **kw)


MARK = {"new": m_new, "mid": m_mid, "old": m_old}


def log_ticks(axis, ticks, fmt=lambda v: f"{v:g}"):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    axis.set_minor_locator(NullLocator()); axis.set_minor_formatter(NullFormatter())


def bare_y(ax):
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])


# ---------------------------------------------------------------- figure 1

def fig1_datasets(pg, R, x, y, unit=0.228):
    """A: every dataset against the best incumbent on that dataset, by two measures."""
    slots, bands, pos = [], [], 0.0
    for name, keys in GROUPS:
        bands.append((name, pos, pos + 1 + len(keys)))
        slots += [(k, pos + 1.45 + i) for i, k in enumerate(keys)]
        pos += 1 + len(keys) + 0.35
    total = pos - 0.35
    W, H, lab = pg.w - 2 * x, total * unit, 1.5
    back = pg.canvas(x, y, W, H); back.set_ylim(total, 0); back.set_zorder(-1)
    for name, a, b in bands:
        back.add_patch(Rectangle((0, a), W, b - a, fc=BAND, ec="none"))
        back.text(0.07, a + 0.55, name, fontsize=FS_SMALL, fontweight="bold", color=MUTED, va="center")
    for k, yy in slots:
        back.text(lab, yy, ROW[k], ha="right", va="center", fontsize=FS)
    tone = {"win": NEW, "tie": MUTED, "loss": BAD}
    blocks = [("epr", lab + 0.14, 1.98, (1.7, 50), [2, 5, 10, 20, 40], "Early precision ratio"),
              ("auprc_ratio", lab + 3.96, 1.66, (1.0, 33), [1, 2, 5, 10, 20], "AUPRC ratio")]
    for metric, x0, w, lim, ticks, label in blocks:
        ax = pg.axes(x + x0, y, w, H)
        ax.set_xscale("log"); ax.set_xlim(*lim); ax.set_ylim(total, 0); bare_y(ax)
        name_x, gain_x = x0 + w + 0.12, x0 + w + 1.55
        for k, yy in slots:
            best, new, out = R.best[k][BEST[metric]], R.v("new", k, metric), R.outcome(k, metric)
            ax.plot([best, new], [yy, yy], color=tone[out], lw=2.4, alpha=0.32, solid_capstyle="butt", zorder=2)
            m_inc(ax, best, yy)
            for run in ("old", "mid", "new"):
                MARK[run](ax, R.v(run, k, metric), yy)
            m = R.best[k][BEST[metric] + "_method"]
            back.text(name_x, yy, METHOD.get(m, m), color=INC_TXT, va="center", fontsize=FS_SMALL)
            back.text(gain_x, yy, signed(new - best), color=tone[out], ha="right", va="center", fontsize=FS_SMALL,
                      fontweight="normal" if out == "tie" else "bold")
        head = bands[0][1] + 0.55
        back.text(name_x, head, "Best incumbent", fontsize=FS_SMALL, color=MUTED, va="center")
        back.text(gain_x, head, "Gain", fontsize=FS_SMALL, color=MUTED, ha="right", va="center")
        log_ticks(ax.xaxis, ticks); ax.set_xlabel(f"{label}, fold over random (log scale)", labelpad=3)
    n = len(R.ids)
    (w, t, l), (aw, at, al) = R.tally("epr"), R.tally("auprc_ratio")
    (mw, mt, ml), (maw, mat, mal) = R.tally("epr", "mid"), R.tally("auprc_ratio", "mid")
    assert l == 0 and w + t == n and mt == ml == mat == 0
    gain = [R.v("new", k, "epr") - R.best[k]["best_epr"] for k in R.ids]
    lo, hi = boot_mean_ci(gain)
    pg.title(x, y - 0.5, "A", f"Early precision beats the best incumbent on {w} of {n} benchmarks and ties on the other {t}",
             f"Mean early precision ratio {R.mean('new', 'epr'):.1f} against {np.mean([R.best[k]['best_epr'] for k in R.ids]):.1f} "
             f"for the best incumbent on each dataset: mean gain {signed(np.mean(gain))} (95% CI {lo:.1f} to {hi:.1f}). Tie: within {100 * TIE:.0f}%.",
             f"On AUPRC, {some(aw, 'win', 'wins')}, {some(at, 'tie', 'ties')} and {some(al, 'loss', 'losses')}. v2.4.0 won all {mw} on early precision, "
             f"and {maw} on AUPRC with {some(mal, 'loss', 'losses')}.")
    return y + H


def dumbbell(ax, yy, val, name, fmt, pw, shift=0.0):
    """One row: three versions on an axis, with the last two printed at the right."""
    tr, up = ax.get_yaxis_transform(), val["new"] >= val["mid"]
    ax.plot([val["mid"], val["new"]], [yy, yy], color=NEW if up else BAD, lw=2.4, alpha=0.32, solid_capstyle="butt", zorder=2)
    for r in ("old", "mid", "new"):
        MARK[r](ax, val[r], yy)
    ax.text(-(0.09 + shift) / pw, yy, name, transform=tr, ha="right", va="center", fontsize=FS)
    for x, text, color, weight in ((0.49, f"{val['mid']:{fmt}}", MID_TXT, "normal"), (0.62, "\u2192", MUTED, "normal"),
                                   (NUM, f"{val['new']:{fmt}}", NEW if up else BAD, "bold")):
        ax.text(1 + x / pw, yy, text, transform=tr, ha="center" if text == "\u2192" else "right", va="center",
                fontsize=FS_SMALL, color=color, fontweight=weight)


LAB, NUM = 1.38, 1.08  # inches left of the axis for names, right of it for the two printed values


def fig1_direction(pg, R, x, y, w, unit=0.205):
    """B: share of regulator-to-regulator links pointed the right way, on the real datasets."""
    pw = w - LAB - NUM
    order = sorted(R.real, key=lambda k: -R.v("new", k, "dir_acc"))
    rows = [(ROW[k].split(",")[0].replace("NeurIPS", "Bone marrow"), [k]) for k in order]
    rows += [(f"Mean, {len(R.real)} real", R.real), (f"Mean, {len(SIMULATED)} simulated", SIMULATED),
             (f"Mean, all {len(R.ids)}", R.ids)]
    ys = [0.55 + i + 0.3 * (i >= len(order)) for i in range(len(rows))]
    H = (ys[-1] + 0.6) * unit
    ax = pg.axes(x + LAB, y, pw, H)
    ax.set_xlim(0.34, 1.03); ax.set_ylim(ys[-1] + 0.6, 0); bare_y(ax)
    ax.axvspan(0.34, 0.5, color="#F7E3DF", lw=0, zorder=0)
    ax.axvline(0.5, color=BAD, lw=0.9, zorder=1)
    tr, clear = ax.get_yaxis_transform(), 0
    for yy, (name, keys) in zip(ys, rows):
        single = len(keys) == 1
        dumbbell(ax, yy, {r: R.mean(r, "dir_acc", keys) for r in RUNS}, name, ".3f", pw, shift=0.46 * single)
        if single:
            n = R.v("new", keys[0], "dir_n_pairs")
            right = R.v("new", keys[0], "dir_acc") * n
            assert abs(2 * right - round(2 * right)) < 2e-4 * n + 1e-9 and n == R.v("mid", keys[0], "dir_n_pairs")
            lo, hi = wilson(right, n)
            clear += lo > 0.5
            ax.plot([lo, hi], [yy, yy], color=NEW, lw=1.0, zorder=3.5, solid_capstyle="butt")
            ax.text(-0.09 / pw, yy, f"{n:,}", transform=tr, ha="right", va="center", fontsize=FS_SMALL, color=MUTED)
    ax.text(-0.09 / pw, -0.2, "Links", transform=tr, ha="right", va="center", fontsize=FS_SMALL, color=MUTED)
    ax.plot([-LAB / pw, 1 + NUM / pw], [len(order) + 0.2] * 2, color=RULE, lw=0.8, transform=tr, clip_on=False)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Share of links pointed the right way", labelpad=3)
    below = {r: sum(R.v(r, k, "dir_acc") < 0.5 for k in R.real) for r in RUNS}
    real, sim = R.change("dir_acc", R.real).mean(), R.change("dir_acc", SIMULATED).mean()
    assert below["new"] == below["mid"] == 0 < below["old"] and real < 0 < sim
    pg.title(x, y - 0.74, "B", f"Direction stays above chance on all {len(R.real)} real sets",
             f"95% CI (thin line) clears chance on {clear} of {len(R.real)}. v2.2.0 was",
             f"below chance (red zone) on {below['old']}. Since v2.4.0 the mean",
             f"slips {-real:.3f} on real data and gains {sim:.3f} on simulated.")
    return y + H


def fig1_marrow(pg, R, x, y, w, unit=0.205):
    """D: ranking accuracy on the many-lineage bone marrow data."""
    pw = w - LAB - NUM
    fold = [("auprc_ratio", "AUPRC"), ("epr", "Early precision"), ("wT_epr", "\u2026 per target"), ("wR_epr", "\u2026 per regulator")]
    frac = [("auroc", "AUROC"), ("wT_auroc", "\u2026 per target"), ("wR_auroc", "\u2026 per regulator")]
    gap, y0, val = 0.46, y, {}
    for rows, lim, ticks, fmt, label in ((fold, (1.7, 10.4), [2, 4, 6, 8, 10], ".2f", "Fold over random"),
                                         (frac, (0.48, 0.71), [0.5, 0.6, 0.7], ".3f", "Area under the curve (0.5 = chance)")):
        ax = pg.axes(x + LAB, y0, pw, len(rows) * unit)
        ax.set_xlim(*lim); ax.set_ylim(len(rows), 0); bare_y(ax)
        for i, (m, name) in enumerate(rows):
            val[m] = {r: R.v(r, BMMC, m) for r in RUNS}
            dumbbell(ax, i + 0.5, val[m], name, fmt, pw)
        ax.set_xticks(ticks); ax.set_xlabel(label, labelpad=2)
        y0 += len(rows) * unit + gap
    up = [m for m, v in val.items() if v["new"] > v["mid"]]
    reg = val["wR_epr"]
    assert set(val) - set(up) == {"wT_auroc"} and reg["mid"] < reg["old"] < reg["new"]
    pg.title(x, y - 0.5, "D", f"Bone marrow: {len(up)} of {len(val)} ranking measures rise",
             "Early precision per regulator, down in v2.4.0, now passes",
             f"v2.2.0 ({reg['new']:.1f} against {reg['old']:.1f}). AUROC per target slips.")
    return y0 - gap


GAIN_MAP = LinearSegmentedColormap.from_list("gain", ["#A62B20", "#E9A79F", "#FFFFFF", "#A9B9E6", "#22337F"])


def fig1_changes(pg, R, x, y, w, unit=0.228):
    """C: v2.5.0 minus v2.4.0 on every dataset and measure, then the means of all three versions."""
    lab, gap = 1.36, 0.08
    cw = (w - lab - gap) / 8
    cols = [(m, f, h, lab + i * cw, True) for i, (m, f, h) in enumerate(FOLD)]
    cols += [(m, f, h, lab + gap + (4 + i) * cw, False) for i, (m, f, h) in enumerate(FRAC)]
    head, sep = 0.8, 0.09
    H = head + len(R.ids) * unit + 2 * sep + 0.42 + 3 * unit
    ax = pg.canvas(x, y, w, H)
    for x0, text, sub in ((lab, "Change, %", "Early precision"), (lab + gap + 4 * cw, "Change, points (1 = 0.01)", "AUROC")):
        for a, b, yy, label, kw in ((0, 4, 0.09, text, dict(fontweight="bold", color=MUTED)), (1, 4, 0.36, sub, dict(color=INK))):
            ax.text(x0 + (a + b) / 2 * cw, yy, label, ha="center", va="baseline", fontsize=FS_SMALL, **kw)
            ax.plot([x0 + a * cw + 0.05, x0 + b * cw - 0.05], [yy + 0.07] * 2, color=RULE, lw=0.8)
    for m, _, lines, x0, _ in cols:
        for i, line in enumerate(lines):
            ax.text(x0 + cw / 2, head - 0.06 - 0.13 * (len(lines) - 1 - i), line, ha="center", va="baseline",
                    fontsize=7.2, color=INK)
    yy = head
    for _, keys in GROUPS:
        for k in keys:
            ax.text(lab - 0.07, yy + unit / 2, R.short(k), ha="right", va="center_baseline", fontsize=FS)
            for m, _, _, x0, rel in cols:
                a, b = R.v("mid", k, m), R.v("new", k, m)
                val = 100 * (b / a - 1) if rel else 100 * (b - a)
                shade = np.clip(val / (30 if rel else 10), -1, 1)
                ax.add_patch(Rectangle((x0 + 0.01, yy + 0.01), cw - 0.02, unit - 0.02, fc=GAIN_MAP(0.5 + shade / 2), ec="#E3E5EA",
                                       lw=0.4))
                ax.text(x0 + cw / 2, yy + unit / 2, signed(val, 0 if abs(val) >= 9.95 else 1), ha="center",
                        va="center_baseline", fontsize=FS_SMALL, color="white" if abs(shade) > 0.62 else INK)
            yy += unit
        yy += sep
    yy += 0.24
    ax.text(0, yy - 0.05, f"Mean of {len(R.ids)}", ha="left", va="baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED)
    ax.plot([0, w], [yy] * 2, color=RULE, lw=0.8)
    for r in ("old", "mid", "new"):
        ax.text(lab - 0.07, yy + unit / 2 + 0.02, f"nomos {NAME[r]}", ha="right", va="center_baseline", fontsize=FS, color=TONE[r],
                fontweight="bold" if r == "new" else "normal")
        for m, _, _, x0, rel in cols:
            worse = r == "new" and R.mean("new", m) < R.mean("mid", m)
            ax.text(x0 + cw / 2, yy + unit / 2 + 0.02, f"{R.mean(r, m):.{2 if rel else 3}f}", ha="center", va="center_baseline",
                    fontsize=FS_SMALL, color=BAD if worse else TONE[r], fontweight="bold" if r == "new" else "normal")
        yy += unit
    ci = {m: boot_mean_ci(R.change(m)) for m, *_ in cols}
    rises = [k for k in R.ids if R.v("new", k, "auprc_ratio") > R.v("mid", k, "auprc_ratio")]
    dream5 = GROUPS[1][1]
    assert set(R.ids) - set(rises) == set(dream5) and all(R.v("new", k, "epr") < R.v("mid", k, "epr") for k in dream5)
    assert ci["auprc_ratio"][0] > 0 and all(ci[m][0] < 0 < ci[m][1] for m in ci if m != "auprc_ratio")
    a, e = ci["auprc_ratio"], ci["epr"]
    pg.title(x, y - 0.5, "C", f"Since v2.4.0, AUPRC rises on {len(rises)} of {len(R.ids)} but DREAM5 slips",
             f"Mean AUPRC ratio {signed(R.change('auprc_ratio').mean(), 2)} (95% CI {signed(a[0], 2)} to {signed(a[1], 2)}). Early precision "
             f"{signed(R.change('epr').mean(), 2)} ({signed(e[0], 2)} to",
             f"{signed(e[1], 2)}) and the other means could be noise. Blue: v2.5.0 better; red: worse.")
    return y + H


def make_fig1(R):
    pg = Page(9.0, 12.56)
    x, n_inc = 0.14, len(next(iter(R.inc.values()))["methods"])
    pg.text(x, 0.3, f"nomos v2.5.0 on {len(R.ids)} open gene-network benchmarks", fontsize=13, fontweight="bold")
    pg.key(x + 0.01, 0.56, [(m_new, "nomos v2.5.0", NEW), (m_mid, "nomos v2.4.0", MID_TXT), (m_old, "nomos v2.2.0", OLD_TXT),
                            (m_inc, f"Best incumbent on each dataset (of {n_inc}; some timed out)", INC_TXT)])
    bottom = fig1_datasets(pg, R, x, 1.52)
    y2, left = bottom + 1.48, 3.62
    b = fig1_direction(pg, R, x, y2, left)
    d = fig1_marrow(pg, R, x, b + 1.2, left)
    c = fig1_changes(pg, R, x + left + 0.2, y2 - 0.24, pg.w - 2 * x - left - 0.2, unit=0.262)
    assert max(c, d + 0.42) < pg.h - 0.05, (c, d, pg.h)
    return pg.fig


# ---------------------------------------------------------------- figure 2

ROW_H = 0.185
PINK, PINK_TXT = "#F5D5D0", "#8E1F16"


def nice(n):
    return f"{n:,}"


class Table:
    """Rows of coloured cells, placed in inches; y is the top of the first row."""

    def __init__(self, pg, x, y, w, h):
        self.ax, self.w, self.h, self.x, self.y = pg.canvas(x, y, w, h), w, h, x, y

    def cell(self, x, y, w, text, state, h=ROW_H, size=7.6):
        """state: good, partly (some true links missed), bad, or none (not run)."""
        if state == "none":
            self.ax.plot([x + w / 2 - 0.04, x + w / 2 + 0.04], [y + h / 2] * 2, color=RULE, lw=0.9)
            return
        fill, tone = {"good": (CLEAR, NEW), "partly": (PINK, PINK_TXT), "bad": (BAD, "white")}[state]
        self.ax.add_patch(Rectangle((x + 0.01, y + 0.01), w - 0.02, h - 0.02, fc=fill, ec="none"))
        self.ax.text(x + w / 2, y + h / 2, text, ha="center", va="center_baseline", fontsize=size, color=tone,
                     fontweight="bold" if state == "bad" else "normal")

    def false(self, x, y, w, n, **kw):
        self.cell(x, y, w, "" if n is None else nice(n), "none" if n is None else "bad" if n else "good", **kw)

    def label(self, x, y, text, **kw):
        kw = {"ha": "right", "fontsize": FS, "color": INK, **kw}
        self.ax.text(x, y + ROW_H / 2, text, va="center_baseline", **kw)

    def head(self, x, y, text, **kw):
        kw = {"ha": "center", "fontsize": FS_SMALL, "color": MUTED, **kw}
        for i, line in enumerate(reversed(text.split("\n"))):
            self.ax.text(x, y - 0.05 - 0.125 * i, line, va="baseline", **kw)

    def version(self, x, y, run):
        self.head(x, y, NAME[run], fontsize=FS, fontweight="bold", color=TONE[run])


def first_ints(text):
    return tuple(int(v) for v in text.split(" ")[0].split("/"))


def core_nulls(R):
    """Row label, links tested in one run, false calls by version (the worst format, size or order)."""
    tests = [("Depth rises 10-fold across cells", ["c1_depth_ramp_10x_raw", "c1_depth_ramp_10x_norm_log1p", "c1_depth_ramp_10x_binary_01"]),
             ("Half the cells at one-third depth", ["c1_thinning_5050_3x_raw", "c1_thinning_5050_3x_norm_log1p", "c1_thinning_5050_3x_binary_01"]),
             ("Every cell at equal depth", ["c1_equal_depth_simplex_raw", "c1_equal_depth_simplex_norm_log1p"]),
             ("Real Norman depths, worst of 3 draws", ["c1_norman_full11855_dp_raw"]),
             ("Random, 4,000 to 20,000 cells", ["c5_ladder_nb_4000x2000", "c5_ladder_nb_10000x2500", "c5_ladder_nb_20000x2500"]),
             ("Random, 36,601 genes", ["c5_wide_36601_counts"]),
             ("Sham perturbation, both orders", ["c4_role_swap_null"])]
    rows, used = [], set()
    for name, keys in tests:
        out, size = {}, set()
        for run in RUNS:
            got = []
            for k in keys:
                v = R.run[run]["null_guards"][k]
                got += [first_ints(t) for t in (v.values() if isinstance(v, dict) else [v])]
            out[run] = max(g[0] for g in got); size |= {g[1] for g in got}
        assert len(size) == 1 or name.startswith("Random"), name
        used |= set(keys)
        rows.append((name, max(size), out))
    rest = set(R.run["new"]["null_guards"]) - used
    assert rest == {"c2_row_shuffle_papalexi", "c2_col_shuffle_papalexi", "c3_5seed_papalexi"}, rest
    return rows


def fig2_core(pg, R, x, y, w):
    """A: false calls where no links exist, and calls that change when the same data are run again."""
    lab, cw = 2.42, 0.47
    rows, st = core_nulls(R), R.d["nonvacuous_dream5_net1_c2_c3"]
    order = ("old", "mid", "new")
    flips = [(name, [max(v) if isinstance(v, list) else v for v in (st[RUNS[r]][key] for r in order)])
             for name, key in (("Five random seeds", "seed_flips"), ("Cells shuffled", "row_flips"), ("Genes shuffled", "col_flips"))]
    gap = 0.42
    T = Table(pg, x, y, w, (len(rows) + len(flips) + 1) * ROW_H + gap)
    cx = [lab + i * cw for i in range(3)]
    for c, run in zip(cx, order):
        T.version(c + cw / 2, 0, run)
    T.head(w, 0, "Links tested", ha="right")
    for i, (name, n, out) in enumerate(rows):
        T.label(lab - 0.08, i * ROW_H, name)
        for c, run in zip(cx, order):
            T.false(c, i * ROW_H, cw, out[run])
        T.label(w, i * ROW_H, f"{n} regulators" if name.startswith("Sham") else nice(n), fontsize=FS_SMALL, color=MUTED)
    y2 = len(rows) * ROW_H + gap
    T.ax.text(0, y2 - 0.07, "Links whose call changes when DREAM5 network 1 is rerun", va="baseline", fontsize=FS_SMALL,
              fontweight="bold", color=MUTED)
    for i, (name, vals) in enumerate(flips):
        T.label(lab - 0.08, y2 + i * ROW_H, name)
        for c, v in zip(cx, vals):
            T.false(c, y2 + i * ROW_H, cw, v)
    T.label(lab - 0.08, y2 + len(flips) * ROW_H, "Links called in the first run", color=MUTED)
    for c, r in zip(cx, order):
        T.label(c + cw / 2, y2 + len(flips) * ROW_H, nice(st[RUNS[r]]["calls"]), ha="center", fontsize=7.6, color=MUTED)
    new, guards = st[RUNS["new"]], R.run["new"]["null_guards"]
    assert new["calls"] > 0 and set(new["seed_calls"]) == {new["calls"]}
    assert not any(v for r in rows for v in r[2].values()) and not any(v for f in flips for v in f[1])
    again = [guards[k] for k in guards if k.endswith("_papalexi")]
    assert all(t.startswith("flips=0/") or t.startswith("calls=[0, 0, 0, 0, 0]") for t in again)
    pg.title(x, y - 0.66, "A", "No false calls in the core null tests, no unstable calls",
             "Links called where none exist (sham: regulators whose weights shift).",
             f"{len(guards) - len(again)} tests, the worst in each row; {len(again)} reruns of Papalexi are unchanged too.")
    return y + T.h


def power(v):
    """A small number as 2.6 x 10^-14, a large one as 9.9."""
    if v >= 0.1:
        return f"{v:.1f}"
    m, e = f"{v:.1e}".split("e")
    return f"{m} \u00d7 10$^{{\\minus {-int(e)}}}$"


def fig2_flip(pg, R, x, y, w, unit=0.23):
    """B: the largest change in any link weight when the data are multiplied by -1."""
    d = R.d["class4_sign_negation_symmetry"]
    n = d["v2_5_0"]
    rows = [("DREAM4 network 1", d["v2_4_0_dream4_max_abs_diff"], n["dream4_net1_max_abs_diff"]),
            ("Centered random data", d["v2_4_0_gaussian_max_abs_diff"], n["centered_gaussian_max_abs_diff"]),
            ("DREAM5 network 1, one gene", d["v2_4_0_dream5_flip_offcol_max_abs_diff"], n["dream5_net1_single_target_flip_offcol_max_abs_diff"])]
    lab, num = 1.94, 1.28
    pw = w - lab - num
    ax = pg.axes(x + lab, y, pw, len(rows) * unit)
    ax.set_xscale("log"); ax.set_xlim(6e-16, 60); ax.set_ylim(len(rows), 0); bare_y(ax)
    tr = ax.get_yaxis_transform()
    for i, (name, a, b) in enumerate(rows):
        ax.plot([b, a], [i + 0.5] * 2, color=NEW, lw=2.4, alpha=0.32, solid_capstyle="butt", zorder=2)
        m_mid(ax, a, i + 0.5); m_new(ax, b, i + 0.5)
        ax.text(-0.09 / pw, i + 0.5, name, transform=tr, ha="right", va="center_baseline", fontsize=FS)
        ax.text(1 + 0.36 / pw, i + 0.5, power(a), transform=tr, ha="right", va="center_baseline", fontsize=FS_SMALL, color=MID_TXT)
        ax.text(1 + 0.47 / pw, i + 0.5, "\u2192", transform=tr, ha="center", va="center_baseline", fontsize=FS_SMALL, color=MUTED)
        ax.text(1 + 0.58 / pw, i + 0.5, power(b), transform=tr, ha="left", va="center_baseline", fontsize=FS_SMALL, color=NEW, fontweight="bold")
    ax.xaxis.set_major_locator(FixedLocator([1e-15, 1e-10, 1e-5, 1])); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["10$^{\\minus 15}$", "10$^{\\minus 10}$", "10$^{\\minus 5}$", "1"])
    ax.set_xlabel("Largest change in any link weight (log scale)", labelpad=1)
    assert all(b < 1e-12 < 1 < a for _, a, b in rows[:2]) and rows[2][2] < 1e-3 * rows[2][1]
    pg.title(x, y - 0.6, "B", "Flipping the sign of all the data no longer changes the network",
             "Top two: every value times \u22121; what is left is rounding error. Bottom: one",
             "target gene flipped, effect on the others: small, but not zero.")
    return y + len(rows) * unit


def fig2_signed(pg, R, x, y, w):
    """C: perturbation data centered or scaled so that values can be negative, with no true effects."""
    d = {r: R.d["paired_signed_arm_depth_34cfg_l4"][RUNS[r]]["nulls"] for r in ("mid", "new")}
    kinds = [("clr", "CLR"), ("row_centered_lp", "Zero-\nmean"), ("per_cell_zscore_lp", "Cell\nz-score"), (None, "Other")]
    rows = [(umi, ratio) for umi, ratios in ((2000, ("0.5", "1.0", "2.0")), (400, ("0.5", "2.0"))) for ratio in ratios]
    lab, gap = 1.46, 0.08
    cw = (w - lab - gap) / 8
    T = Table(pg, x, y, w, len(rows) * ROW_H)
    named = [k for k, _ in kinds if k]
    total, count = {r: {2000: 0, 400: 0} for r in d}, {2000: 0, 400: 0}
    for v, run in enumerate(("mid", "new")):
        x0 = lab + v * (4 * cw + gap)
        T.version(x0 + 2 * cw, -0.27, run)
        for j, (key, name) in enumerate(kinds):
            T.head(x0 + (j + 0.5) * cw, 0, name, fontsize=7.4)
            for i, (umi, ratio) in enumerate(rows):
                head = f"L{umi}_r{ratio}_"
                got = [n for k, n in d[run].items() if k.startswith(head) and (k[len(head):] == key if key else k[len(head):] not in named)]
                T.false(x0 + j * cw, i * ROW_H, cw, max(got), size=7.2)
                total[run][umi] += sum(got); count[umi] += len(got) * (run == "new")
    assert set(d["mid"]) == set(d["new"]) and sum(count.values()) == len(d["new"])
    T.head(lab - 0.07, 0, "Relative depth of\nperturbed cells", ha="right")
    for i, (umi, ratio) in enumerate(rows):
        T.label(lab - 0.07, i * ROW_H, f"{float(ratio):g}\u00d7, {nice(umi)} UMI")
    a, b = total["mid"], total["new"]
    assert b[2000] == 0 < a[2000] and b[400] > a[400]
    pg.title(x, y - 0.98, "C", "Signed perturbation data: clean at 2,000 UMI, worse at 400",
             f"{sum(count.values())} null tests on data with negative values. At 2,000 UMI per cell ({count[2000]} tests),",
             f"{a[2000]} false calls fall to {b[2000]}; at 400 UMI ({count[400]} tests), {a[400]} rise to {b[400]}.")
    return y + T.h


def fig2_hidden(pg, R, x, y, w):
    """D: links called because a hidden factor or shared programs move genes together."""
    d = {r: R.d["paired_hidden_factor_original_l4"][RUNS[r]] for r in ("mid", "new")}
    broad = {r: v["broad_confounder_raw_cp10k_log1p_total_fp"] + v["gauss_1factor_3k_40k_20runs_total_fp"]
             + sum(v["binary_2state_counts"]) + sum(v["polish_a_G34_k14"]) for r, v in d.items()}  # each drives 30% of genes or more
    rank = {r: R.d["paired_shared_programs_original_l4"][RUNS[r]] for r in d}
    genes = {"g480": 500, "g980": 1000}
    narrow = [(f"{k.split('_k')[1]} of {nice(genes[k.split('_')[0]])} genes", k) for k in d["new"]["narrow_factors"]]
    strips = [("Gaussian data, 180 genes", "Genes driven", [(k[1:], k) for k in d["new"]["small_module_k_gauss"]], "small_module_k_gauss", 0.36),
              ("Sparse shared programs", "Programs\nShare of genes",
               [("{}\n{}%".format(*k[1:].split("_f")), k) for k in d["new"]["sparse_programs"]], "sparse_programs", 0.48),
              ("Dense programs, worst of 3", "Programs", [(k[1:], k) for k in rank["new"]], None, 0.36)]
    base = (len(narrow) + 1) * ROW_H + np.cumsum([s_[-1] for s_ in strips]) - ROW_H  # top of each strip
    lab, gap = 1.94, 0.08
    block = (w - lab - gap) / 2
    T = Table(pg, x, y, w, base[-1] + ROW_H)
    total = {r: 0 for r in d}
    for v, run in enumerate(("mid", "new")):
        x0 = lab + v * (block + gap); cw = block / 3
        T.version(x0 + block / 2, -0.15, run)
        for j, (key, name) in enumerate((("raw", "Raw"), ("cp10k", "CP10k"), ("log1p", "Log"))):
            T.head(x0 + (j + 0.5) * cw, 0, name)
            for i, (_, k) in enumerate(narrow):
                n = d[run]["narrow_factors"][k][key]; total[run] += n
                T.false(x0 + j * cw, i * ROW_H, cw, n)
        T.false(x0, len(narrow) * ROW_H, block, broad[run]); total[run] += broad[run]
        for y0, (_, _, cells, key, _) in zip(base, strips):
            cw2 = block / len(cells)
            for j, (name, k) in enumerate(cells):
                T.head(x0 + (j + 0.5) * cw2, y0 + 0.02, name, fontsize=7.2)
                n = d[run][key][k] if key else max(rank[run][k])
                total[run] += n if key else sum(rank[run][k])
                T.false(x0 + j * cw2, y0, cw2, n)
    for i, (name, _) in enumerate(narrow):
        T.label(lab - 0.08, i * ROW_H, name)
    T.label(lab - 0.08, len(narrow) * ROW_H, "30% of genes or more")
    for y0, (name, what, *_) in zip(base, strips):
        T.label(lab - 0.08, y0, name)
        T.head(lab - 0.08, y0 + 0.02, what, ha="right", fontsize=7.2)
    extra = total["new"] - total["mid"]
    small = [sum(d[r]["small_module_k_gauss"].values()) for r in ("mid", "new")]
    assert 0 < extra < 0.02 * total["mid"] and not broad["new"] and small[1] - small[0] == extra
    pg.title(x, y - 0.8, "D", "Narrow hidden factors still cause false calls, as in v2.4.0",
             "One hidden factor drives a regulator and the genes listed. All tests here:",
             f"{nice(total['mid'])} false calls in v2.4.0, {nice(total['new'])} in v2.5.0; the {extra} extra are on Gaussian data.")
    return y + T.h


def fig2_planted(pg, R, x, y, w):
    """E: planted links found; false calls are printed only where there are any."""
    hid = {r: R.d["paired_hidden_factor_original_l4"][RUNS[r]] for r in ("mid", "new")}
    clr = {r: R.d["paired_signed_arm_depth_34cfg_l4"][RUNS[r]]["planted_clr_r0.5"] for r in hid}
    sizes = [int(k[1:]) for k in hid["new"]["dense_target_true_regulon"]]
    rows = [("8 targets holding 20% of counts", 8, {r: [(v["tp"], v["fp"]) for v in h["umi_closure_20pct"].values()] for r, h in hid.items()}),
            ("CLR perturbations, 0.5\u00d7 depth", clr["new"]["total_true"], {r: [(c["tp"], c["fp"])] for r, c in clr.items()})]
    assert clr["mid"]["total_true"] == clr["new"]["total_true"]
    lab, gap = 1.94, 0.08
    block = (w - lab - gap) / 2
    top = 0.36 + 0.07
    T = Table(pg, x, y, w, top + len(rows) * ROW_H)
    state = lambda lo, hi, n: "good" if lo == n else "partly" if hi else "bad"
    false = {r: 0 for r in hid}
    for v, run in enumerate(("mid", "new")):
        x0 = lab + v * (block + gap)
        T.version(x0 + block / 2, 0.02, run)
        cw = block / len(sizes)
        for j, n in enumerate(sizes):
            r = hid[run]["dense_target_true_regulon"][f"k{n}"]; false[run] += r["fp"]
            T.head(x0 + (j + 0.5) * cw, 0.36 - ROW_H + 0.02, str(n), fontsize=7.2)
            T.cell(x0 + j * cw, 0.36 - ROW_H, cw, str(r["tp"]), state(r["tp"], r["tp"], n), size=7.2)
        for i, (_, n, got) in enumerate(rows):
            lo, hi = min(g[0] for g in got[run]), max(g[0] for g in got[run])
            bad = max(g[1] for g in got[run]); false[run] += sum(g[1] for g in got[run])
            text = (f"{lo}" if lo == hi else f"{lo}\u2013{hi}") + f" of {n}" + (f", {bad} false" if bad else "")
            T.cell(x0, top + i * ROW_H, block, text, "bad" if bad else state(lo, hi, n))
    T.label(lab - 0.08, 0.36 - ROW_H, "One regulator, targets found")
    T.head(lab - 0.08, 0.36 - ROW_H + 0.02, "Targets planted", ha="right", fontsize=7.2)
    for i, (name, *_) in enumerate(rows):
        T.label(lab - 0.08, top + i * ROW_H, name)
    found = {n: hid["new"]["dense_target_true_regulon"][f"k{n}"]["tp"] for n in sizes}
    miss = min(n for n in sizes if found[n] < 0.1 * n)
    assert false["new"] == false["mid"] == 0 and all(found[n] == n for n in sizes if n < miss) and all(found[n] < 0.1 * n for n in sizes if n >= miss)
    pg.title(x, y - 0.66, "E", f"Planted links: regulons of {miss} or more are still missed",
             f"No false calls in either version. Top: one regulator with {min(sizes)} to {max(sizes)} targets.",
             f"Pink: some links missed; red: none found. CLR rises from {clr['mid']['tp']} to {clr['new']['tp']} of {clr['new']['total_true']}.")
    return y + T.h


def fig2_scaling(pg, R, x, y, w):
    """F: run time and memory from ten thousand to a million cells, then two whole-transcriptome panels."""
    d = R.d["scaling_ladder_1m_l4"]
    rows = {r: d[f"{tag}_paired"] for r, tag in RUNS.items()}
    for a, b, c in zip(*rows.values()):  # the same matrices in all three versions
        assert a["N"] == b["N"] == c["N"] and a["nnz"] == b["nnz"] == c["nnz"]
    cells, genes, regs = [r["N"] for r in rows["new"]], rows["old"][-1]["G"], rows["old"][-1]["T"]
    gap, h = 0.43, 1.05
    pw = (w - 0.3 - 2 * gap) / 3
    fields = [("wall_sec", "Run time (s, log)", (4, 480), [5, 20, 100, 400]), ("peak_vram_gib", "GPU memory (GiB)", (0, 3.9), [0, 1, 2, 3]),
              ("host_vmhwm_gib", "RAM (GiB)", (0, 18), [0, 5, 10, 15])]
    for j, (f, title, lim, ticks) in enumerate(fields):
        ax = pg.axes(x + 0.3 + j * (pw + gap), y, pw, h)
        ax.set_xscale("log"); ax.set_xlim(6.5e3, 1.6e6); ax.set_ylim(*lim)
        if j == 0:
            ax.set_yscale("log"); log_ticks(ax.yaxis, ticks)
        else:
            ax.set_yticks(ticks)
        for run, col, lw in (("old", OLD, 1.1), ("mid", MID, 1.4), ("new", NEW, 1.8)):
            v = [r[f] for r in rows[run]]
            ax.plot(cells, v, color=col, lw=lw, zorder=2)
            MARK[run](ax, cells, v)
        log_ticks(ax.xaxis, [1e4, 1e5, 1e6], lambda v: "1M" if v >= 1e6 else f"{v / 1e3:.0f}k")
        ax.tick_params(axis="x", labelsize=7.2, pad=2); ax.tick_params(axis="y", labelsize=7.2, pad=2)
        ax.set_title(title, fontsize=FS_SMALL, loc="left", pad=5, x=-0.1)
        ax.set_xlabel("Cells", labelpad=1, fontsize=FS_SMALL)
    # values at the largest size, then the whole-transcriptome panels
    order = [(f"{cells[-1] / 1e6:.0f}M \u00d7 {nice(genes)}", regs, rows["mid"][-1], rows["new"][-1])]
    order += [(f"{r['shape'][0] / 1e3:.0f}k \u00d7 {nice(r['shape'][1])}", r["tfs"], r["v2_4_0"], r["v2_5_0"])
              for r in d["wide_paired_same_matrix_v240_vs_v250"].values()]
    yt = y + h + 0.92
    T = Table(pg, x, yt, w, len(order) * ROW_H)
    cols = [("Time (s)", "wall_sec", 1.80, 0), ("GPU (GiB)", "peak_vram_gib", 2.56, 2), ("RAM (GiB)", "host_vmhwm_gib", 3.38, 2)]
    T.head(0, 0, "Cells \u00d7 genes", ha="left"); T.head(1.4, 0, "Regulators", ha="right")
    for name, _, cx, _ in cols:
        T.head(cx, 0, name)
    for i, (name, n_reg, o, n) in enumerate(order):
        assert o["null_calls"] == n["null_calls"] == 0
        T.label(0, i * ROW_H, name, ha="left"); T.label(1.4, i * ROW_H, nice(n_reg))
        for _, f, cx, digits in cols:
            a, b = f"{o[f]:.{digits}f}", f"{n[f]:.{digits}f}"
            T.label(cx, i * ROW_H, "\u2192", ha="center", color=MUTED, fontsize=FS_SMALL)
            T.label(cx - 0.08, i * ROW_H, a, color=MID_TXT, fontsize=FS_SMALL)
            T.label(cx + 0.08, i * ROW_H, b, ha="left", fontsize=FS_SMALL, fontweight="bold", color=INK if a == b else BAD if n[f] > o[f] else NEW)
    ratio = lambda f, a, b: [p[f] / q[f] for p, q in zip(rows[a], rows[b])]
    slower, older = ratio("wall_sec", "new", "mid"), ratio("wall_sec", "old", "new")
    last = {f: 1 - ratio(f, "new", "mid")[-1] for f, *_ in fields}
    wide = [1 - n["wall_sec"] / o["wall_sec"] for *_, o, n in order[1:]]
    assert not any(r["null_calls"] for run in rows.values() for r in run)
    assert 0.44 < last["peak_vram_gib"] < 0.5 and 0.44 < last["host_vmhwm_gib"] < 0.5 and last["wall_sec"] < 0
    assert min(slower) > 1 and min(older) > 1 and min(wide) > 0 and max(ratio("host_vmhwm_gib", "new", "old")) < 1
    assert all(o["peak_vram_gib"] == n["peak_vram_gib"] for *_, o, n in order[1:])
    pg.title(x, y - 0.95, "F", f"At 1M cells, memory nearly halves; time rises {-100 * last['wall_sec']:.0f}%",
             f"Null data, {nice(genes)} genes, {R.gpu} GPU, single runs, no false calls.",
             f"Runs take {100 * (min(slower) - 1):.0f} to {100 * (max(slower) - 1):.0f}% longer than in v2.4.0. v2.2.0 took {min(older):.1f} to",
             f"{max(older):.1f} times as long as v2.5.0, with more RAM at every size.")
    pg.text(x, yt - 0.27, f"With more genes, {100 * min(wide):.0f} to {100 * max(wide):.0f}% less time and the same GPU memory.", fontsize=FS_SMALL, color=MUTED)
    return yt + T.h


def fig2_runtimes(pg, R, x, y, w, unit=0.17):
    """G: run time on each benchmark, slowest first."""
    order = sorted(R.ids, key=lambda k: -R.v("mid", k, "wall_sec"))
    lab, num = 1.38, 1.0
    pw = w - lab - num
    ax = pg.axes(x + lab, y, pw, len(order) * unit)
    ax.set_xscale("log"); ax.set_xlim(0.28, 170); ax.set_ylim(len(order), 0); bare_y(ax)
    tr = ax.get_yaxis_transform()
    for i, k in enumerate(order):
        val = {r: R.v(r, k, "wall_sec") for r in RUNS}
        up = val["new"] < val["mid"]
        ax.plot([val["mid"], val["new"]], [i + 0.5] * 2, color=NEW if up else BAD, lw=2.4, alpha=0.32, solid_capstyle="butt", zorder=2)
        m_old(ax, val["old"], i + 0.5, s=66); m_mid(ax, val["mid"], i + 0.5, s=40); m_new(ax, val["new"], i + 0.5, s=18)
        ax.text(-0.09 / pw, i + 0.5, R.short(k), transform=tr, ha="right", va="center_baseline", fontsize=FS_SMALL)
        digits = lambda v: 0 if v >= 10 else 1 if v >= 1 else 2
        for off, v, col, wt in ((0.46, val["mid"], MID_TXT, "normal"), (num - 0.02, val["new"], NEW if up else BAD, "bold")):
            ax.text(1 + off / pw, i + 0.5, f"{v:.{digits(v)}f}", transform=tr, ha="right", va="center_baseline", fontsize=FS_SMALL,
                    color=col, fontweight=wt)
        ax.text(1 + 0.58 / pw, i + 0.5, "\u2192", transform=tr, ha="center", va="center_baseline", fontsize=FS_SMALL, color=MUTED)
    log_ticks(ax.xaxis, [0.5, 2, 10, 50]); ax.set_xlabel("Run time (s, log scale)", labelpad=2)
    slow = [R.short(k).split(",")[0] for k in order if R.v("new", k, "wall_sec") > R.v("mid", k, "wall_sec")]
    t, g = R.wall, R.gib
    assert len(slow) == 2 and g["new"] < g["mid"] < g["old"]
    pg.title(x, y - 0.74, "G", f"Benchmarks: {t['mid'] / t['new']:.1f} times faster, less GPU memory",
             f"{t['mid']:.0f} \u2192 {t['new']:.0f} s in all; {' and '.join(slow)} are slower.",
             f"Peak GPU memory {g['mid']:.2f} \u2192 {g['new']:.2f} GiB. v2.2.0 took {t['old']:.0f} s",
             f"and {g['old']:.2f} GiB: {t['old'] / t['new']:.1f} times the time, {g['old'] / g['new']:.1f} times the memory.")
    return y + len(order) * unit


def fig2_real_calls(pg, R, x, y, w, unit=0.22):
    """H: links called on the benchmarks, and the share the reference network does not hold."""
    keys = [k for k in R.ids if R.v("new", k, "fdr_calls")]
    assert set(keys) == {k for k in R.ids if R.v("mid", k, "fdr_calls")}
    keys.sort(key=lambda k: R.v("new", k, "fdr_fdp"))
    lab, num = 1.34, 1.0
    pw = w - lab - num
    ax = pg.axes(x + lab, y, pw, len(keys) * unit); ax.set_xlim(0, 1); ax.set_ylim(len(keys), 0); bare_y(ax)
    tr = ax.get_yaxis_transform()
    for i, k in enumerate(keys):
        val = {r: R.v(r, k, "fdr_fdp") for r in RUNS}
        n = {r: int(R.v(r, k, "fdr_calls")) for r in RUNS}
        lo, hi = wilson(val["new"] * n["new"], n["new"])
        ax.plot([lo, hi], [i + 0.5] * 2, color=NEW, lw=1.0, zorder=3.5)
        for r in ("old", "mid", "new"):
            MARK[r](ax, val[r], i + 0.5)
        ax.text(-0.09 / pw, i + 0.5, R.short(k), transform=tr, ha="right", va="center_baseline", fontsize=FS_SMALL)
        for off, r, wt in ((0.46, "mid", "normal"), (num - 0.02, "new", "bold")):
            ax.text(1 + off / pw, i + 0.5, f"{n[r]}", transform=tr, ha="right", va="center_baseline", fontsize=FS_SMALL, color=TONE[r], fontweight=wt)
        ax.text(1 + 0.58 / pw, i + 0.5, "\u2192", transform=tr, ha="center", va="center_baseline", fontsize=FS_SMALL, color=MUTED)
    ax.text(1 + num / 2 / pw + 0.1, -0.22, "Links called", transform=tr, ha="center", va="center", fontsize=FS_SMALL, color=MUTED)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "50%", "100%"])
    ax.set_xlabel("Called links not in the reference (95% CI)", labelpad=2, x=0.4)
    most = sum(R.v("new", k, "fdr_fdp") > 0.5 for k in keys)
    worse = [R.short(k).split(", ")[0].replace("NeurIPS", "bone marrow") for k in keys if R.v("new", k, "fdr_fdp") > R.v("mid", k, "fdr_fdp")]
    assert len(worse) == 2 and all(R.v("new", k, "fdr_fdp") >= R.v("mid", k, "fdr_fdp") for k in keys)
    pg.title(x, y - 0.78, "H", "Called links: most are not in the reference",
             f"True on {most} of the {len(keys)} benchmarks with calls; the other {len(R.ids) - len(keys)}",
             "have none. References are incomplete. The share rises",
             f"slightly from v2.4.0 on {' and '.join(worse)}.")
    return y + len(keys) * unit


def fig2_norman(pg, R, x, y, w):
    """I: perturbation prediction on Norman 2019, same matrix for both versions."""
    d = R.d["norman2019_paired_2085g_l4"]
    old, new, add = d["v2_4_0"], d["v2_5_0"], d["matched_additive_double_r"]
    rows = [("Controls only", "ctrl_only_log1p"), ("With single perturbations", "ctrl_singles_log1p_fdr0"),
            ("\u2026 with error control", "ctrl_singles_log1p_fdr1"), ("\u2026 on raw counts", "ctrl_singles_raw_fdr0")]
    assert {k for k, v in new.items() if isinstance(v, dict)} == {k for _, k in rows}
    T = Table(pg, x, y, w, (len(rows) + 1) * ROW_H)
    cs, cd, ct = 2.05, 2.66, 3.36
    T.head(cs, 0, "Single"); T.head(cd, 0, "Double"); T.head((cs + cd) / 2, -0.15, "Correlation, both versions"); T.head(ct, 0, "Time (s)")
    for i, (name, k) in enumerate(rows):
        o, n = old[k], new[k]
        assert o["single_r"] == n["single_r"] and o["double_r"] == n["double_r"] and o.get("calls") == n.get("calls")
        T.label(1.72, i * ROW_H, name)
        T.label(cs, i * ROW_H, f"{n['single_r']:.3f}", ha="center"); T.label(cd, i * ROW_H, f"{n['double_r']:.3f}", ha="center")
        a, b = (f"{v['wall_sec']:.{0 if v['wall_sec'] >= 100 else 1}f}" for v in (o, n))
        T.label(ct, i * ROW_H, "\u2192", ha="center", color=MUTED, fontsize=FS_SMALL)
        T.label(ct - 0.1, i * ROW_H, a, color=MID_TXT, fontsize=FS_SMALL)
        T.label(ct + 0.1, i * ROW_H, b, ha="left", color=NEW if n["wall_sec"] < o["wall_sec"] else BAD, fontweight="bold", fontsize=FS_SMALL)
    T.label(1.72, len(rows) * ROW_H, "Sum of the two singles", color=INC_TXT)
    T.cell(cs - 0.2, len(rows) * ROW_H, 0.4, "", "none")
    T.label(cd, len(rows) * ROW_H, f"{add:.3f}", ha="center", color=INC_TXT, fontweight="bold")
    best = max(new[k]["double_r"] for _, k in rows)
    assert add > best and new["ctrl_singles_log1p_fdr1"]["wall_sec"] < old["ctrl_singles_log1p_fdr1"]["wall_sec"]
    pg.title(x, y - 0.9, "I", "Norman 2019: still below simple addition",
             f"{d['n_doubles']} held-out double perturbations. Adding the two measured",
             f"single effects scores {add:.3f}; nomos at best {best:.3f}, as in v2.4.0.",
             "The raw-count fit is scored against effects on the log scale.")
    return y + T.h


def fig2_constants(pg, R, x, y, w):
    """J: how far accuracy moves when each new constant is halved or doubled."""
    d = R.d["c3_constant_sensitivity_all13"]
    new, left, gone = d["constants"].values(), d["open_cliffs"], len(d["retired_cliffs"])
    assert left == len(d["open_cliff_names"]) == 1
    lab = 1.94
    pw = w - lab - 0.1
    fields = [("Early precision, mean of 13", "mean_epr_pct"), ("\u2026 worst benchmark", "max_ds_epr_pct"), ("AUPRC, bone marrow", "bmmc_apr_pct")]
    ax = pg.axes(x + lab, y, pw, 0.2 * len(fields)); ax.set_xlim(0, 8); ax.set_ylim(len(fields), 0); bare_y(ax)
    top = {}
    for i, (name, f) in enumerate(fields):
        v = [max(abs(c[side][f]) for side in ("half", "double")) for c in new]; top[f] = max(v)
        ax.scatter(v, [i + 0.5] * len(v), s=26, color=NEW, alpha=0.55, linewidth=0, clip_on=False, zorder=3)
        ax.text(-0.12 / pw, i + 0.5, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=FS)
    ax.set_xticks([0, 2, 4, 6, 8]); ax.set_xlabel("Largest change (%)", labelpad=2)
    assert max(top.values()) < 8 and top["mean_epr_pct"] < 1.35
    pg.title(x, y - 0.57, "J", "New constants: mean accuracy moves under 1.4%",
             f"Each of the {len(new)} new constants (dots), halved or doubled. Of the",
             f"older ones, {gone} are now derived and {left} is still sensitive.")
    return y + 0.2 * len(fields)


def make_fig2(R):
    pg = Page(9.0, 14.9)
    x, wl = 0.14, 4.62
    xr = x + wl + 0.26
    wr = pg.w - xr - 0.14
    pg.text(x, 0.3, "Calibration, stability and scaling of nomos v2.5.0", fontsize=13, fontweight="bold")
    pg.key(x + 0.01, 0.56, [(m_new, "nomos v2.5.0", NEW), (m_mid, "nomos v2.4.0", MID_TXT), (m_old, "nomos v2.2.0 (A, F, G, H)", OLD_TXT)])
    pg.text(xr, 0.56, "Red numbers in F to I: v2.5.0 worse than v2.4.0.", fontsize=FS, color=BAD)
    a = fig2_core(pg, R, x, 1.68, wl)
    b = fig2_flip(pg, R, x, a + 0.98, wl)
    c = fig2_signed(pg, R, x, b + 1.66, wl)
    d = fig2_hidden(pg, R, x, c + 1.2, wl)
    e = fig2_planted(pg, R, x, d + 1.06, wl)
    f = fig2_scaling(pg, R, xr, 1.97, wr)
    g = fig2_runtimes(pg, R, xr, f + 1.14, wr)
    h = fig2_real_calls(pg, R, xr, g + 1.42, wr)
    i = fig2_norman(pg, R, xr, h + 1.54, wr)
    j = fig2_constants(pg, R, xr, i + 0.95, wr)
    assert max(e, j + 0.4) < pg.h - 0.05, (e, j, pg.h)
    return pg.fig


# ---------------------------------------------------------------- main

FIGS = {"fig1_nomos_benchmark_plate": make_fig1, "fig2_nomos_scaling_calibration": make_fig2}


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--provenance", type=Path, default=here / "figures_v250_provenance.json",
                    help="benchmark results JSON (default: figures_v250_provenance.json beside this script)")
    ap.add_argument("--out-dir", type=Path, default=here, help="where to write the plates (default: beside this script)")
    a = ap.parse_args()
    set_style()
    R = Results(a.provenance)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name, make in FIGS.items():
        fig = make(R)
        fig.savefig(a.out_dir / f"{name}.png", dpi=300)
        fig.savefig(a.out_dir / f"{name}.pdf", metadata={"CreationDate": None})
        plt.close(fig)
        print(f"wrote {name}.png and {name}.pdf")


if __name__ == "__main__":
    main()
