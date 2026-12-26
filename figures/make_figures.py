#!/usr/bin/env python3
"""Draw the two nomos benchmark plates from the benchmark results stored beside this script.

Every plotted value, and every count, mean or win/loss total written on the plates, is
computed from those files. Headline totals are recomputed from the per-dataset rows and
checked against the stored summary before anything is drawn, and a title that states a
finding is checked against the numbers it rests on.

    python3 figures/make_figures.py

reads figures_v260_provenance.json from the folder this script is in and writes there.
The hidden-factor and planted-regulon tests and the DREAM5 network 1 reruns were repeated for
v2.6.0 only, and v2.2.0 was timed on the scaling matrices earlier; those older columns come
from figures_v250_provenance.json, the results file of the v2.5.0 release. --provenance,
--previous and --out-dir change these paths.

Writes fig1_nomos_benchmark_plate and fig2_nomos_scaling_calibration as 300-dpi PNG and
vector PDF. Needs matplotlib and numpy. Text is set in DejaVu Sans, which matplotlib
ships, so the same matplotlib version draws the same files on any machine.
"""
from __future__ import annotations

import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

NEW, MID, OLD, INC = "#22337F", "#5B8DD6", "#8E949E", "#E0921A"
MID_TXT, OLD_TXT, INC_TXT, BAD = "#2F62AD", "#5F646D", "#8F5B08", "#B83227"
INK, MUTED, RULE, BAND, CLEAR = "#1E1E1E", "#565B64", "#C9CDD4", "#F4F5F8", "#E9ECF6"
FS, FS_SMALL, FS_TITLE = 8.4, 7.8, 9.8
TIE = 0.02  # an accuracy within 2% of the best incumbent counts as a tie

RUNS = {"new": "v2_6_0", "mid": "v2_5_0", "old": "v2_2_0"}
NAME = {"new": "v2.6.0", "mid": "v2.5.0", "old": "v2.2.0"}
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
    def __init__(self, path, previous):
        d, p = json.loads(Path(path).read_text()), json.loads(Path(previous).read_text())
        self.d, self.prev = d, p
        self.run = {r: d[f"{tag}_same_harness"] for r, tag in RUNS.items()}
        self.inc, self.best = d["open_incumbents_batch1"], d["best_incumbent_per_dataset"]
        self.pairs = d["dir_n_pairs_all13"]
        self.ids = [k for _, ks in GROUPS for k in ks]
        self.real = [k for k in self.ids if k not in SIMULATED]
        self.gpu = self.run["new"]["hardware"].split()[1]
        self.gib = {r: x["peak_vram_mb"] / 1024 for r, x in self.run.items()}
        self.wall = {r: sum(x["wall_sec"] for x in run["per_dataset"].values()) for r, run in self.run.items()}
        for r in self.run.values():
            assert set(r["per_dataset"]) == set(self.ids) == set(self.best) == set(self.pairs)
        for k in ("v2_5_0_same_harness", "v2_2_0_same_harness", "best_incumbent_per_dataset", "dir_n_pairs_all13"):
            assert d[k] == p[k], k  # the two files describe the same earlier runs
        self._check()

    def v(self, run, key, metric):
        value = self.run[run]["per_dataset"][key][metric]
        if metric != "dir_acc":
            return value
        exact = round(2 * value * self.pairs[key]) / (2 * self.pairs[key])  # a tied link counts as half right
        assert abs(exact - value) < 1e-4, (run, key)  # stored to four decimals
        return exact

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
            assert all(x.get("dir_n_pairs", self.pairs[k]) == self.pairs[k] for k, x in data["per_dataset"].items())
        new = self.run["new"]
        assert abs(self.mean("new", "dir_acc", self.real) - new["summary"]["real7_dir_acc"]) < 2e-4
        assert abs(self.mean("new", "dir_acc", SIMULATED) - new["summary"]["dream6_dir_acc"]) < 2e-4
        for metric, (mean, lo, hi) in new["bootstrap_95ci_vs_v250"].items():
            assert np.allclose([self.change(metric).mean(), *boot_mean_ci(self.change(metric))], [mean, lo, hi], atol=1.5e-3), metric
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


def fixed(v, digits):
    """A stored value rounded half up, as in the README tables."""
    return str(Decimal(str(v)).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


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
    assert l == 0 and w + t == n and R.tally("epr", "mid") == (w, t, l) and R.tally("auprc_ratio", "mid") == (aw, at, al)
    assert R.tally("epr", "old") == (n, 0, 0)
    gain = [R.v("new", k, "epr") - R.best[k]["best_epr"] for k in R.ids]
    lo, hi = boot_mean_ci(gain)
    pg.title(x, y - 0.5, "A", f"Early precision beats the best incumbent on {w} of {n} benchmarks and ties on the other {t}",
             f"Mean early precision ratio {R.mean('new', 'epr'):.2f} against {np.mean([R.best[k]['best_epr'] for k in R.ids]):.2f} "
             f"for the best incumbent on each dataset: mean gain {signed(np.mean(gain), 2)} (95% CI {lo:.1f} to {hi:.1f}). Tie: within {100 * TIE:.0f}%.",
             f"On AUPRC, {some(aw, 'win', 'wins')}, {some(at, 'tie', 'ties')} and {some(al, 'loss', 'losses')}. The counts are the same as in v2.5.0; "
             f"v2.2.0 won all {n} on early precision.")
    return y + H


def fig1_direction(pg, R, x, y, w, unit=0.205):
    """B: share of regulator-to-regulator links pointed the right way, on the real datasets."""
    lab, num = 1.38, 1.08  # inches left of the axis for names, right of it for the score and its interval
    pw = w - lab - num
    order = sorted(R.real, key=lambda k: -R.v("new", k, "dir_acc"))
    rows = [(ROW[k].split(",")[0].replace("NeurIPS", "Bone marrow"), [k]) for k in order]
    rows += [(f"Mean, {len(R.real)} real", R.real), (f"{len(SIMULATED)} simulated", SIMULATED), (f"all {len(R.ids)}", R.ids)]
    ys = [0.55 + i + 0.3 * (i >= len(order)) for i in range(len(rows))]
    H = (ys[-1] + 0.6) * unit
    ax = pg.axes(x + lab, y, pw, H)
    ax.set_xlim(0.34, 1.03); ax.set_ylim(ys[-1] + 0.6, 0); bare_y(ax)
    ax.axvspan(0.34, 0.5, color="#F7E3DF", lw=0, zorder=0)
    ax.axvline(0.5, color=BAD, lw=0.9, zorder=1)
    tr, clear = ax.get_yaxis_transform(), 0
    side = dict(transform=tr, va="center", fontsize=FS_SMALL)
    for yy, (name, keys) in zip(ys, rows):
        score, n = R.mean("new", "dir_acc", keys), sum(R.pairs[k] for k in keys)
        for r in ("old", "mid", "new"):
            MARK[r](ax, R.mean(r, "dir_acc", keys), yy)
        ax.text(-0.55 / pw, yy, name, transform=tr, ha="right", va="center", fontsize=FS)
        ax.text(-0.09 / pw, yy, f"{n:,}", ha="right", color=MUTED, **side)
        ax.text(1 + 0.47 / pw, yy, f"{score:.3f}", ha="right", color=NEW, fontweight="bold", **side)
        if len(keys) == 1:
            lo, hi = wilson(score * n, n)
            clear += lo > 0.5
            ax.plot([lo, hi], [yy, yy], color=NEW, lw=1.0, zorder=3.5, solid_capstyle="butt")
            ax.text(1 + num / pw, yy, f"{lo:.2f}\u2013{hi:.2f}", ha="right", color=MUTED, **side)
    for xx, text in ((-0.09, "Links"), (pw + 0.47, NAME["new"]), (pw + num, "95% CI")):
        ax.text(xx / pw, -0.2, text, ha="right", color=MUTED, **side)
    ax.plot([-lab / pw, 1 + num / pw], [len(order) + 0.2] * 2, color=RULE, lw=0.8, transform=tr, clip_on=False)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Share of links pointed the right way", labelpad=3)
    below = {r: sum(R.v(r, k, "dir_acc") < 0.5 for k in R.real) for r in RUNS}
    assert below["new"] == below["mid"] == 0 < below["old"] and not R.change("dir_acc", R.real).any()
    pg.title(x, y - 0.74, "B", f"Direction stays above chance on all {len(R.real)} real sets",
             f"The 95% CI (thin line) clears chance on {clear} of {len(R.real)}.",
             f"v2.2.0 was below chance (red zone) on {below['old']}. All {len(R.real)}",
             "scores are the same as in v2.5.0.")
    return y + H


def fig1_time(pg, R, x, y, w, unit=0.36):
    """D: run time of the whole benchmark set in the three versions."""
    lab, num = 0.98, 0.62
    pw = w - lab - num
    ax = pg.axes(x + lab, y, pw, 3 * unit)
    top = max(R.wall.values())
    ax.set_xlim(0, top); ax.set_ylim(3, 0)
    ax.set_yticks([]); ax.spines["left"].set_position(("data", 0))
    tr = ax.get_yaxis_transform()
    for i, (r, color) in enumerate((("old", OLD), ("mid", MID), ("new", NEW))):
        bold = "bold" if r == "new" else "normal"
        ax.barh(i + 0.5, R.wall[r], height=0.62, color=color, zorder=2)
        ax.text(-0.09 / pw, i + 0.5, f"nomos {NAME[r]}", transform=tr, ha="right", va="center_baseline", fontsize=FS, color=TONE[r], fontweight=bold)
        ax.annotate(f"{R.wall[r]:.1f} s", (R.wall[r], i + 0.5), (5, 0), textcoords="offset points", va="center_baseline", fontsize=FS,
                    color=TONE[r], fontweight=bold)
    ax.set_xticks([0, 100, 200]); ax.set_xlabel(f"Run time, all {len(R.ids)} benchmarks (s)", labelpad=3)
    t, each = R.wall, [R.v("mid", k, "wall_sec") / R.v("new", k, "wall_sec") for k in R.ids]
    assert min(each) > 1
    pg.title(x, y - 0.58, "D", f"All {len(R.ids)} benchmarks run in {t['new']:.0f} s, down from {t['mid']:.0f} s",
             f"{t['mid'] / t['new']:.2f} times faster than v2.5.0 and {t['old'] / t['new']:.2f} times faster than",
             f"v2.2.0; every dataset is {min(each):.2f} to {max(each):.2f} times faster.")
    return y + 3 * unit


def ink_on(fill):
    """Black or white text, whichever has more contrast with the fill."""
    rgb = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(fill)]
    return "white" if 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 0.2 else INK


GAIN_MAP = LinearSegmentedColormap.from_list("gain", ["#A62B20", "#E9A79F", "#FFFFFF", "#A9B9E6", "#22337F"])
FULL = (6, 1)  # changes drawn at full color: percent, and points


def fig1_changes(pg, R, x, y, w, unit=0.228):
    """C: v2.6.0 minus v2.5.0 on every dataset and measure, then the means of all three versions."""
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
    yy, change = head, {}
    for _, keys in GROUPS:
        for k in keys:
            ax.text(lab - 0.07, yy + unit / 2, R.short(k), ha="right", va="center_baseline", fontsize=FS)
            for m, _, _, x0, rel in cols:
                a, b = R.v("mid", k, m), R.v("new", k, m)
                val = change[k, m] = 100 * (b / a - 1) if rel else 100 * (b - a)
                fill = GAIN_MAP(0.5 + np.clip(val / FULL[not rel], -1, 1) / 2)
                ax.add_patch(Rectangle((x0 + 0.01, yy + 0.01), cw - 0.02, unit - 0.02, fc=fill, ec="#E3E5EA", lw=0.4))
                if (k, m) == (BMMC, "wR_epr"):
                    ax.add_patch(Rectangle((x0 + 0.01, yy + 0.01), cw - 0.02, unit - 0.02, fc="none", ec=INK, lw=1.4, zorder=4))
                ax.text(x0 + cw / 2, yy + unit / 2, signed(val, 1), ha="center",
                        va="center_baseline", fontsize=FS_SMALL, color=ink_on(fill[:3]), zorder=5)
            yy += unit
        yy += sep
    yy += 0.24
    ax.text(0, yy - 0.05, f"Mean of {len(R.ids)}", ha="left", va="baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED)
    ax.plot([0, w], [yy] * 2, color=RULE, lw=0.8)
    for r in ("old", "mid", "new"):
        ax.text(lab - 0.07, yy + unit / 2 + 0.02, f"nomos {NAME[r]}", ha="right", va="center_baseline", fontsize=FS, color=TONE[r],
                fontweight="bold" if r == "new" else "normal")
        for m, _, _, x0, rel in cols:
            text = {q: f"{R.mean(q, m):.{2 if rel else 3}f}" for q in RUNS}
            worse = r == "new" and float(text["new"]) < float(text["mid"])
            ax.text(x0 + cw / 2, yy + unit / 2 + 0.02, text[r], ha="center", va="center_baseline",
                    fontsize=FS_SMALL, color=BAD if worse else TONE[r], fontweight="bold" if r == "new" else "normal")
        yy += unit
    ci = {m: boot_mean_ci(R.change(m)) for m, *_ in cols}
    share = {m: rel for m, _, _, _, rel in cols}
    worst = max((c for c in change if share[c[1]]), key=lambda c: abs(change[c]))
    beyond = [m for m in ci if not ci[m][0] < 0 < ci[m][1]]
    assert worst == (BMMC, "wR_epr") and change[worst] < 0 and beyond == ["wR_auroc"] and ci["wR_auroc"][1] < 0
    assert max(abs(v) for c, v in change.items() if not share[c[1]]) < 1.1
    e, reg = ci["epr"], [R.v(r, BMMC, "wR_epr") for r in ("mid", "new", "old")]
    pg.title(x, y - 0.66, "C", f"Accuracy is level with v2.5.0; the largest change is a {-change[worst]:.0f}% drop",
             f"Outlined: bone marrow, {reg[0]:.2f} to {reg[1]:.2f} (v2.2.0: {reg[2]:.2f}), traded for faster single-precision",
             f"arithmetic. Mean early precision {signed(R.change('epr').mean(), 2)} (95% CI {signed(e[0], 2)} to {signed(e[1], 2)}). Of the eight means,",
             f"only AUROC per regulator moves beyond noise ({signed(R.change('wR_auroc').mean(), 4)}). Full color: {FULL[0]}% or {FULL[1]} point.")
    return y + H


def make_fig1(R):
    pg = Page(9.0, 12.72)
    x, n_inc = 0.14, len(next(iter(R.inc.values()))["methods"])
    pg.text(x, 0.3, f"nomos v2.6.0 on {len(R.ids)} open gene-network benchmarks", fontsize=13, fontweight="bold")
    pg.key(x + 0.01, 0.56, [(m_new, "nomos v2.6.0", NEW), (m_mid, "nomos v2.5.0", MID_TXT), (m_old, "nomos v2.2.0", OLD_TXT),
                            (m_inc, f"Best incumbent on each dataset (of {n_inc}; some timed out)", INC_TXT)])
    bottom = fig1_datasets(pg, R, x, 1.52)
    y2, left = bottom + 1.48, 3.62
    b = fig1_direction(pg, R, x, y2, left)
    d = fig1_time(pg, R, x, b + 1.42, left)
    c = fig1_changes(pg, R, x + left + 0.2, y2 - 0.08, pg.w - 2 * x - left - 0.2, unit=0.262)
    assert max(c, d + 0.42) < pg.h - 0.05, (c, d, pg.h)
    return pg.fig


# ---------------------------------------------------------------- figure 2

ROW_H = 0.185
PINK, PINK_TXT = "#F5D5D0", "#8E1F16"
PAIR = ("mid", "new")


def nice(n):
    return f"{n:,}"


class Table:
    """Rows of colored cells, placed in inches; y is the top of the first row."""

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
    """Row label, what was tested in one run, false calls by version (the worst format, size or order)."""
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
        rows.append((name, f"{max(size)} regulators" if name.startswith("Sham") else nice(max(size)), out))
    rest = set(R.run["new"]["null_guards"]) - used
    assert rest == {"c2_row_shuffle_papalexi", "c2_col_shuffle_papalexi", "c3_5seed_papalexi"}, rest
    n_core, extra = len(used), R.d["adversarial_invariance_and_nulls"]
    for name, stem in (("Depth rises 10-fold, two more sizes", "ramp10x_N"), ("Ten batches of unequal variance", "batch10_N")):
        got = {int(k[len(stem):]): v["calls"] for k, v in extra.items() if k.startswith(stem)}
        assert len(got) == 2
        calls = max(np.max(v) for v in got.values())
        rows.append((name, f"to {nice(max(got))} cells", {"old": None, "mid": None, "new": int(calls)}))
    return rows, n_core


def fig2_core(pg, R, x, y, w):
    """A: false calls where no links exist, and calls that change when the same data are run again."""
    lab, cw = 2.42, 0.47
    (rows, n_core), order = core_nulls(R), ("old", "mid", "new")
    before, now = R.prev["nonvacuous_dream5_net1_c2_c3"], R.d["nonvacuous_dream5_net1_c2_c3"]
    st = {r: {"calls": before[RUNS[r]]["seed_calls"], **{k: before[RUNS[r]][k] for k in ("seed_flips", "row_flips", "col_flips")}} for r in ("old", "mid")}
    st["new"] = {"calls": now["calls_5seeds"], **{k: now[k] for k in ("seed_flips", "row_flips", "col_flips")}}
    flips = [(name, [int(np.max(st[r][key])) for r in order])
             for name, key in (("Five random seeds", "seed_flips"), ("Cells shuffled", "row_flips"), ("Genes shuffled", "col_flips"))]
    gap = 0.42
    T = Table(pg, x, y, w, (len(rows) + len(flips) + 1) * ROW_H + gap)
    cx = [lab + i * cw for i in range(3)]
    for c, run in zip(cx, order):
        T.version(c + cw / 2, 0, run)
    T.head(w, 0, "Links tested", ha="right")
    for i, (name, size, out) in enumerate(rows):
        T.label(lab - 0.08, i * ROW_H, name)
        for c, run in zip(cx, order):
            T.false(c, i * ROW_H, cw, out[run])
        T.label(w, i * ROW_H, size, fontsize=FS_SMALL, color=MUTED)
    y2 = len(rows) * ROW_H + gap
    T.ax.text(0, y2 - 0.07, "Links whose call changes when DREAM5 network 1 is rerun", va="baseline", fontsize=FS_SMALL,
              fontweight="bold", color=MUTED)
    for i, (name, vals) in enumerate(flips):
        T.label(lab - 0.08, y2 + i * ROW_H, name)
        for c, v in zip(cx, vals):
            T.false(c, y2 + i * ROW_H, cw, v)
    T.label(lab - 0.08, y2 + len(flips) * ROW_H, "Links called in every run", color=MUTED)
    for c, r in zip(cx, order):
        assert len(set(st[r]["calls"])) == 1 and st[r]["calls"][0] > 0
        T.label(c + cw / 2, y2 + len(flips) * ROW_H, nice(st[r]["calls"][0]), ha="center", fontsize=7.6, color=MUTED)
    guards = R.run["new"]["null_guards"]
    assert not any(v for r in rows for v in r[2].values()) and not any(v for f in flips for v in f[1])
    again = [guards[k] for k in guards if k.endswith("_papalexi")]
    assert all(t.startswith("flips=0/") or t.startswith("calls=[0, 0, 0, 0, 0]") for t in again) and n_core + len(again) == len(guards)
    pg.title(x, y - 0.66, "A", "No false calls in the core null tests, no unstable calls",
             "Links called where none exist (sham: regulators whose weights shift).",
             f"{n_core} core tests, worst in each row, and two new (\u2013: not run). Papalexi reruns agree.")
    return y + T.h


def power(v):
    """A small number as 2.6 x 10^-14, a large one as 9.9."""
    if v >= 0.1:
        return f"{v:.1f}"
    m, e = f"{v:.1e}".split("e")
    return f"{m} \u00d7 10$^{{\\minus {-int(e)}}}$"


def fig2_flip(pg, R, x, y, w, unit=0.21):
    """B: how far the result moves when signs are flipped or genes are rescaled."""
    d = R.d["adversarial_invariance_and_nulls"]
    rows = [("DREAM4 network 1, all \u00d7 \u22121", d["dream4_net1_neg_X"]),
            ("Random data, all \u00d7 \u22121", d["gauss_neg_X"]),
            ("Random data, one regulator \u00d7 \u22121", max(d["gauss_1tf_off_row"], d["gauss_1tf_flipped_row"])),
            ("Two genes \u00d7 10$^{12}$ and \u00d7 10$^{\\minus 9}$", d["boxcox_1col_1e12_1e-9"]),
            ("DREAM5 network 1, one target \u00d7 \u22121", d["dream5_1target_flip_off_col"])]
    lab, num = 2.42, 0.86
    pw = w - lab - num
    ax = pg.axes(x + lab, y, pw, len(rows) * unit)
    ax.set_xscale("log"); ax.set_xlim(3e-16, 1); ax.set_ylim(len(rows), 0); bare_y(ax)
    tr = ax.get_yaxis_transform()
    for i, (name, v) in enumerate(rows):
        ax.axhline(i + 0.5, color="#E3E5EA", lw=0.8, zorder=1)
        m_new(ax, v, i + 0.5)
        ax.text(-0.08 / pw, i + 0.5, name, transform=tr, ha="right", va="center_baseline", fontsize=FS)
        ax.text(1 + num / pw, i + 0.5, power(v), transform=tr, ha="right", va="center_baseline", fontsize=FS_SMALL, color=NEW, fontweight="bold")
    ax.xaxis.set_major_locator(FixedLocator([1e-15, 1e-10, 1e-5, 1])); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["10$^{\\minus 15}$", "10$^{\\minus 10}$", "10$^{\\minus 5}$", "1"])
    ax.set_xlabel("Largest change (log scale)", labelpad=1)
    assert all(v < 1e-13 for _, v in rows[:-1]) and 1e-4 < rows[-1][1] < 1e-3
    pg.title(x, y - 0.5, "B", "Flipping signs or rescaling genes barely changes the result",
             "Change in link weights, or in the Box-Cox step alone for the two rescaled",
             "genes. Only the DREAM5 flip exceeds rounding error, on other targets\u2019 links.")
    return y + len(rows) * unit


def fig2_signed(pg, R, x, y, w):
    """C: false calls on perturbation data transformed so that values can be negative, with no true effects."""
    d = R.d["paired_signed_arm_depth_l4"]
    tag = {"mid": "v250", "new": "v260"}
    low = {r: d["low_L400_seed42"][tag[r]] for r in PAIR}
    kinds = [("clr", "CLR"), ("row_centered_lp", "Zero-\nmean"), ("per_cell_zscore_lp", "Cell\nz-score"), ("pearson", "Pearson\nresid.")]
    ratios = [("0.5", "0.5\u00d7"), ("2.0", "2\u00d7")]
    assert set(low["mid"]) == set(low["new"]) == {f"{k}_r{q}" for k, _ in kinds for q, _ in ratios}
    seeds = d["unseen_10seeds_818_827"]
    each = {q: seeds[f"per_cell_zscore_lp_r{q}"] for q, _ in ratios}
    rest = {k: v for k, v in seeds.items() if not k.startswith("per_cell_zscore")}
    lab, gap, gap2 = 1.62, 0.08, 0.42
    block = (w - lab - gap) / 2
    y2 = 3 * ROW_H + gap2
    T = Table(pg, x, y, w, y2 + 3 * ROW_H)
    T.label(lab - 0.07, 0, "24 tests, 2,000 UMI")
    for i, (_, q) in enumerate(ratios):
        T.label(lab - 0.07, (i + 1) * ROW_H, f"{q} depth, 400 UMI")
        T.label(lab - 0.07, y2 + i * ROW_H, f"Cell z-score, {q} depth")
    T.label(lab - 0.07, y2 + 2 * ROW_H, "CLR and zero-mean")
    T.ax.text(0, y2 - 0.07, "Ten new random seeds at 2,000 UMI, one box per seed", va="baseline", fontsize=FS_SMALL, fontweight="bold", color=MUTED)
    for v, r in enumerate(PAIR):
        x0 = lab + v * (block + gap); cw = block / 4
        T.version(x0 + block / 2, -0.27, r)
        T.false(x0, 0, block, d["std_L2000_24nulls_fp"][tag[r]])
        for j, (key, name) in enumerate(kinds):
            T.head(x0 + (j + 0.5) * cw, 0, name, fontsize=7.2)
            for i, (q, _) in enumerate(ratios):
                T.false(x0 + j * cw, (i + 1) * ROW_H, cw, low[r][f"{key}_r{q}"], size=7.2)
        for i, (q, _) in enumerate(ratios):
            got = each[q][f"{tag[r]}_counts"]
            assert len(got) == 10 and sum(got) == each[q][f"{tag[r]}_total"]
            for j, n in enumerate(got):
                T.false(x0 + j * block / 10, y2 + i * ROW_H, block / 10, n, size=7.2)
        T.false(x0, y2 + 2 * ROW_H, block, sum(v_[f"{tag[r]}_total"] for v_ in rest.values()))
    a, b = (sum(low[r].values()) for r in PAIR)
    za, zb = ([sum(each[q][f"{tag[r]}_counts"]) for q, _ in ratios] for r in PAIR)
    assert b < a and max(low["new"][f"clr_r{q}"] for q, _ in ratios) == max(low["new"].values()) and zb[0] < za[0] and zb[1] == za[1]
    pg.title(x, y - 0.98, "C", "Signed perturbation data: fewer false calls; CLR fails at 400 UMI",
             f"False calls on data with no true effects. At 400 UMI (one seed), {a} fall to {b}.",
             f"On new seeds, z-scores go from {za[0]} to {zb[0]} at 0.5\u00d7 depth and stay at {zb[1]} at 2\u00d7.")
    return y + T.h


def fig2_hidden(pg, R, x, y, w):
    """D: links called because a hidden factor or shared programs move genes together."""
    d = {"mid": R.prev["paired_hidden_factor_original_l4"][RUNS["mid"]], "new": R.d["paired_hidden_factor_original_l4"]}
    rank = {"mid": R.prev["paired_shared_programs_original_l4"][RUNS["mid"]], "new": R.d["paired_shared_programs_rank_l4"]}
    broad = {r: v["broad_confounder_raw_cp10k_log1p_total_fp"] + v["gauss_1factor_3k_40k_20runs_total_fp"]
             + sum(v["binary_2state_counts"]) + sum(v["polish_a_G34_k14"]) for r, v in d.items()}  # each drives 30% of genes or more
    for part in ("narrow_factors", "sparse_programs", "small_module_k_gauss"):
        assert set(d["mid"][part]) == set(d["new"][part]), part
    assert set(rank["mid"]) == set(rank["new"])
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
    for v, run in enumerate(PAIR):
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
    fewer, dense = total["mid"] - total["new"], [sum(map(sum, rank[r].values())) for r in PAIR]
    assert not broad["new"] and fewer == dense[0] - dense[1] > 0 == dense[1]
    assert all(d["mid"][part] == d["new"][part] for part in ("narrow_factors", "sparse_programs", "small_module_k_gauss"))
    pg.title(x, y - 0.8, "D", "Narrow hidden factors still cause false calls, as in v2.5.0",
             "One hidden factor drives a regulator and the genes listed. All tests here:",
             f"{nice(total['mid'])} false calls in v2.5.0, {nice(total['new'])} in v2.6.0; the {fewer} fewer are in dense programs.")
    return y + T.h


def fig2_planted(pg, R, x, y, w):
    """E: planted links found, with false calls printed where there are any."""
    hid = {"mid": R.prev["paired_hidden_factor_original_l4"][RUNS["mid"]], "new": R.d["paired_hidden_factor_original_l4"]}
    d, tag = R.d["paired_signed_arm_depth_l4"], {"mid": "v250", "new": "v260"}
    planted = R.prev["paired_signed_arm_depth_34cfg_l4"][RUNS["mid"]]["planted_clr_r0.5"]["total_true"]
    fresh = d["unseen_5seeds_planted_clr_818_822"]
    for r in PAIR:
        assert [sum(c) for c in zip(*fresh[tag[r]])] == fresh[f"{tag[r]}_tp_fp"]
    n_seed = len(fresh["v260"])
    sizes = [int(k[1:]) for k in hid["new"]["dense_target_true_regulon"]]
    rows = [("8 targets holding 20% of counts", 8, {r: [(v["tp"], v["fp"]) for v in h["umi_closure_20pct"].values()] for r, h in hid.items()}),
            ("CLR, 0.5\u00d7 depth", planted, {r: [d["std_L2000_planted_clr_r0.5"][tag[r]]] for r in PAIR}),
            ("CLR, 2\u00d7 depth", planted, {r: [d["std_L2000_planted_clr_r2.0"][tag[r]]] for r in PAIR}),
            (f"CLR, {'five' if n_seed == 5 else n_seed} new seeds", planted * n_seed, {r: [fresh[f"{tag[r]}_tp_fp"]] for r in PAIR})]
    lab, gap = 1.94, 0.08
    block = (w - lab - gap) / 2
    top = 0.36 + 0.07
    T = Table(pg, x, y, w, top + len(rows) * ROW_H)
    state = lambda lo, hi, n: "good" if lo == n else "partly" if hi else "bad"
    false = {r: 0 for r in hid}
    for v, run in enumerate(PAIR):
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
            assert hi <= n
            text = (f"{lo}" if lo == hi else f"{lo}\u2013{hi}") + f" of {n}" + (f", {bad} false" if bad else "")
            T.cell(x0, top + i * ROW_H, block, text, "bad" if bad else state(lo, hi, n))
    T.label(lab - 0.08, 0.36 - ROW_H, "One regulator, targets found")
    T.head(lab - 0.08, 0.36 - ROW_H + 0.02, "Targets planted", ha="right", fontsize=7.2)
    for i, (name, *_) in enumerate(rows):
        T.label(lab - 0.08, top + i * ROW_H, name)
    found = {n: hid["new"]["dense_target_true_regulon"][f"k{n}"]["tp"] for n in sizes}
    miss = min(n for n in sizes if found[n] < 0.1 * n)
    assert false == {"mid": 1, "new": 0} and all(found[n] == n for n in sizes if n < miss) and all(found[n] < 0.1 * n for n in sizes if n >= miss)
    pg.title(x, y - 0.66, "E", f"Planted links: regulons of {miss} or more are still missed",
             f"Top: one regulator with {min(sizes)} to {max(sizes)} targets. CLR: perturbation data. Pink: some",
             "links missed; red: none found, or a false call. v2.6.0 makes no false calls.")
    return y + T.h


def seconds(v):
    return fixed(v, 2 if v < 1 else 1)


def fig2_scaling(pg, R, x, y, w):
    """F: run time from ten thousand to a million cells, then time and memory at every size."""
    d, old = R.d["scaling_ladder_paired_l4"], R.prev["scaling_ladder_1m_l4"]["v2_2_0_paired"]
    tag = {"mid": "v250", "new": "v260"}
    ladder = sorted((int(k[len("ladder_"):-1]) * 1000, v) for k, v in d.items() if k.startswith("ladder_"))
    wide = [(k.split("_")[1], int(k.split("_")[3]), v) for k, v in d.items() if k.startswith("wide_")]
    assert len(ladder) + len(wide) == len(d) - 1  # everything but the note
    genes = {r["G"] for r in old}.pop()
    assert [(n, v["nnz"]) for n, v in ladder] == [(r["N"], r["nnz"]) for r in old]  # v2.2.0 ran on the same matrices
    cells, h = [n for n, _ in ladder], 1.75
    time = {"old": [r["wall_sec"] for r in old], **{r: [v[tag[r]]["wall_s"] for _, v in ladder] for r in PAIR}}
    ax = pg.axes(x + 0.42, y, w - 0.42 - 0.62, h)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(7.5e3, 1.25e6); ax.set_ylim(4, 330)
    for r, col, lw in (("old", OLD, 1.1), ("mid", MID, 1.4), ("new", NEW, 1.8)):
        ax.plot(cells, time[r], color=col, lw=lw, zorder=2)
        MARK[r](ax, cells, time[r])
        ax.annotate(f"{time[r][-1]:.1f} s", (cells[-1], time[r][-1]), (11, 3 if r == "old" else -1), textcoords="offset points", va="center_baseline",
                    fontsize=FS, color=TONE[r], fontweight="bold" if r == "new" else "normal", annotation_clip=False)
    log_ticks(ax.xaxis, cells, lambda v: "1M" if v >= 1e6 else f"{v / 1e3:.0f}k"); log_ticks(ax.yaxis, [5, 20, 50, 200])
    ax.set_xlabel(f"Cells, with {nice(genes)} genes (log scale)", labelpad=2); ax.set_ylabel("Run time (s, log scale)", labelpad=3)
    rows = [(f"{'1M' if n >= 1e6 else f'{n / 1e3:.0f}k'} \u00d7 {nice(genes)}", v) for n, v in ladder]
    rows += [(f"{n} \u00d7 {nice(g)}", v) for n, g, v in wide]
    yt = y + h + 0.86
    T = Table(pg, x, yt, w, len(rows) * ROW_H)
    cols = [("Time (s)", "wall_s", 1.84, 1), ("GPU (GiB)", "vram_gib", 2.56, 2), ("RAM (GiB)", "rss_gib", 3.36, 2)]
    T.head(0, 0, "Cells \u00d7 genes", ha="left"); T.head(1.34, 0, "Speed-up", ha="right")
    for name, _, cx, _ in cols:
        T.head(cx, 0, name)
    for i, (name, v) in enumerate(rows):
        o, n = v[tag["mid"]], v[tag["new"]]
        assert o["calls"] == n["calls"] == 0 and n["wall_s"] < o["wall_s"]
        T.label(0, i * ROW_H, name, ha="left")
        T.label(1.34, i * ROW_H, f"{o['wall_s'] / n['wall_s']:.2f}\u00d7", color=NEW, fontsize=FS_SMALL, fontweight="bold")
        for _, f, cx, digits in cols:
            a, b = fixed(o[f], digits), fixed(n[f], digits)
            T.label(cx, i * ROW_H, "\u2192", ha="center", color=MUTED, fontsize=FS_SMALL)
            T.label(cx - 0.08, i * ROW_H, a, color=MID_TXT, fontsize=FS_SMALL)
            T.label(cx + 0.08, i * ROW_H, b, ha="left", fontsize=FS_SMALL, fontweight="bold", color=INK if a == b else BAD if n[f] > o[f] else NEW)
    big, ten = ladder[-1][1], dict((f"{n}x{g}", v) for n, g, v in wide)["10kx20000"]
    assert all(abs(big["v260"][f] - big["v250"][f]) < 0.01 for f in ("vram_gib", "rss_gib")) and cells[-1] == 1e6
    pg.title(x, y - 0.78, "F", f"1M cells in {time['new'][-1]:.0f} s: {time['mid'][-1] / time['new'][-1]:.1f} times faster, same memory",
             f"Data with no links, one {R.gpu} GPU, single runs, no false calls.",
             f"v2.2.0, timed earlier on the same matrices, took {time['old'][-1] / time['new'][-1]:.2f} times",
             "as long as v2.6.0 at 1M cells.")
    pg.text(x, yt - 0.27, f"Red: more than v2.5.0. 10k \u00d7 20,000 needs {ten['v250']['vram_gib'] - ten['v260']['vram_gib']:.2f} GiB less GPU memory.", fontsize=FS_SMALL, color=MUTED)
    return yt + T.h


def fig2_runtimes(pg, R, x, y, w, unit=0.195):
    """G: run time on each benchmark, slowest first."""
    order = sorted(R.ids, key=lambda k: -R.v("mid", k, "wall_sec"))
    lab, num = 1.38, 1.0
    pw = w - lab - num
    ax = pg.axes(x + lab, y, pw, len(order) * unit)
    ax.set_xscale("log"); ax.set_xlim(0.2, 170); ax.set_ylim(len(order), 0); bare_y(ax)
    tr = ax.get_yaxis_transform()
    for i, k in enumerate(order):
        val = {r: R.v(r, k, "wall_sec") for r in RUNS}
        assert val["new"] < val["mid"]
        ax.plot([val["mid"], val["new"]], [i + 0.5] * 2, color=NEW, lw=2.4, alpha=0.32, solid_capstyle="butt", zorder=2)
        m_old(ax, val["old"], i + 0.5, s=66); m_mid(ax, val["mid"], i + 0.5, s=40); m_new(ax, val["new"], i + 0.5, s=18)
        ax.text(-0.09 / pw, i + 0.5, R.short(k), transform=tr, ha="right", va="center_baseline", fontsize=FS_SMALL)
        for off, v, col, wt in ((0.46, val["mid"], MID_TXT, "normal"), (num - 0.02, val["new"], NEW, "bold")):
            ax.text(1 + off / pw, i + 0.5, seconds(v), transform=tr, ha="right", va="center_baseline", fontsize=FS_SMALL,
                    color=col, fontweight=wt)
        ax.text(1 + 0.58 / pw, i + 0.5, "\u2192", transform=tr, ha="center", va="center_baseline", fontsize=FS_SMALL, color=MUTED)
    log_ticks(ax.xaxis, [0.5, 2, 10, 50]); ax.set_xlabel("Run time (s, log scale)", labelpad=2)
    t, g = R.wall, R.gib
    assert g["mid"] < g["new"] < g["old"]
    pg.title(x, y - 0.6, "G", f"Every benchmark is faster: {t['mid']:.0f} \u2192 {t['new']:.0f} s in all",
             f"v2.2.0 took {t['old']:.0f} s. Peak GPU memory is {g['new']:.2f} GiB, slightly",
             f"more than in v2.5.0 ({g['mid']:.2f}) and far less than in v2.2.0 ({g['old']:.2f}).")
    return y + len(order) * unit


def fig2_real_calls(pg, R, x, y, w, unit=0.22):
    """H: links called on the benchmarks, and the share the reference network does not hold."""
    keys = sorted((k for k in R.ids if R.v("new", k, "fdr_calls")), key=lambda k: R.v("new", k, "fdr_fdp"))
    for r in ("mid", "old"):
        assert all(R.v(r, k, f) == R.v("new", k, f) for k in R.ids for f in ("fdr_calls", "fdr_fdp"))
    lab, num = 1.38, 0.62
    pw = w - lab - num
    ax = pg.axes(x + lab, y, pw, len(keys) * unit); ax.set_xlim(0, 1); ax.set_ylim(len(keys), 0); bare_y(ax)
    tr = ax.get_yaxis_transform()
    for i, k in enumerate(keys):
        n, share = int(R.v("new", k, "fdr_calls")), R.v("new", k, "fdr_fdp")
        out = round(share * n)
        assert abs(share * n - out) < 1e-3 * n
        ax.plot(wilson(out, n), [i + 0.5] * 2, color=NEW, lw=1.0, zorder=3.5)
        m_new(ax, share, i + 0.5)
        ax.text(-0.09 / pw, i + 0.5, R.short(k), transform=tr, ha="right", va="center_baseline", fontsize=FS_SMALL)
        ax.text(1 + num / pw, i + 0.5, f"{out} of {n}", transform=tr, ha="right", va="center_baseline", fontsize=FS_SMALL, color=NEW, fontweight="bold")
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "50%", "100%"])
    ax.set_xlabel("Called links not in the reference (95% CI)", labelpad=2)
    most = sum(R.v("new", k, "fdr_fdp") > 0.5 for k in keys)
    pg.title(x, y - 0.58, "H", "Called links: most are not in the reference",
             f"True on {most} of the {len(keys)} benchmarks with calls; the other {len(R.ids) - len(keys)} have",
             "none. References are incomplete. All three versions agree.")
    return y + len(keys) * unit


def fig2_norman(pg, R, x, y, w):
    """I: perturbation prediction on Norman 2019, same matrix for both versions."""
    d = R.d["norman2019_paired_2085g_l4"]
    old, new, add = d["v250"], d["v260"], d["additive_double_r"]
    rows = [("Controls only", "ctrl_only"), ("With single perturbations", "ctrl_singles_nofdr"),
            ("\u2026 on raw counts", "ctrl_singles_raw"), ("\u2026 with error control", "ctrl_singles_fdr")]
    assert set(new) == set(old) == {k for _, k in rows}
    T = Table(pg, x, y, w, (len(rows) + 1) * ROW_H)
    cs, cd, ct = 2.05, 2.66, 3.36
    T.head(cs, 0, "Single"); T.head(cd, 0, "Double"); T.head((cs + cd) / 2, -0.15, "Correlation, both versions"); T.head(ct, 0, "Time (s)")
    for i, (name, k) in enumerate(rows):
        o, n = old[k], new[k]
        assert o["single_r"] == n["single_r"] and o["double_r"] == n["double_r"] and o["calls"] == n["calls"] and n["wall_s"] < o["wall_s"]
        T.label(1.72, i * ROW_H, name)
        T.label(cs, i * ROW_H, f"{n['single_r']:.3f}", ha="center"); T.label(cd, i * ROW_H, f"{n['double_r']:.3f}", ha="center")
        T.label(ct, i * ROW_H, "\u2192", ha="center", color=MUTED, fontsize=FS_SMALL)
        T.label(ct - 0.08, i * ROW_H, fixed(o["wall_s"], 1), color=MID_TXT, fontsize=FS_SMALL)
        T.label(ct + 0.08, i * ROW_H, fixed(n["wall_s"], 1), ha="left", color=NEW, fontweight="bold", fontsize=FS_SMALL)
    T.label(1.72, len(rows) * ROW_H, "Sum of the two singles", color=INC_TXT)
    T.cell(cs - 0.2, len(rows) * ROW_H, 0.4, "", "none")
    T.label(cd, len(rows) * ROW_H, f"{add:.3f}", ha="center", color=INC_TXT, fontweight="bold")
    best, fdr = max(v["double_r"] for v in new.values()), (old["ctrl_singles_fdr"], new["ctrl_singles_fdr"])
    assert add > best and 1 - fdr[1]["wall_s"] / fdr[0]["wall_s"] < 0.01
    pg.title(x, y - 0.9, "I", "Norman 2019: still below simple addition",
             f"{d['n_doubles']} held-out double perturbations. Adding the two measured",
             f"single effects scores {add:.3f}; nomos at best {best:.3f}. With error control",
             f"both versions call the same {nice(fdr[1]['calls'])} links in about the same time.")
    return y + T.h


def fig2_constants(pg, R, x, y, w):
    """J: how far accuracy moves when the constant added in this version is halved or doubled."""
    d = R.d["constant_sensitivity_all13"]
    (c,), left = d["v260_new_literals"].values(), d["open_sensitive_constants"]
    rows = [("Early precision, mean of 13", "mean_epr_pct", "%", 3), ("\u2026 worst benchmark", "max_ds_epr_pct", "%", 2),
            (f"Direction, mean of {len(R.real)} real", "r7_dir_pp", " points", 1)]
    T = Table(pg, x, y, w, len(rows) * ROW_H)
    T.head(2.45, 0, "Halved"); T.head(3.3, 0, "Doubled")
    for i, (name, f, unit, digits) in enumerate(rows):
        T.label(1.94, i * ROW_H, name)
        for cx, side in ((2.45, "0.5x"), (3.3, "2.0x")):
            v = c[f"{side}_{f}"]
            T.label(cx, i * ROW_H, (signed(v, digits) if f != "max_ds_epr_pct" else f"{v:.{digits}f}") + unit, ha="center", fontsize=FS_SMALL)
    assert left == 1 and max(abs(c[f"{side}_{f}"]) for side in ("0.5x", "2.0x") for _, f, _, _ in rows) < 0.15
    pg.title(x, y - 0.58, "J", "The new constant barely matters; an older one does",
             "Change in accuracy when the new constant is halved or doubled.",
             f"Of the older constants, {left} is still sensitive.")
    return y + T.h


def make_fig2(R):
    pg = Page(9.0, 16.1)
    x, wl = 0.14, 4.62
    xr = x + wl + 0.26
    wr = pg.w - xr - 0.14
    pg.text(x, 0.3, "Calibration, stability and scaling of nomos v2.6.0", fontsize=13, fontweight="bold")
    pg.key(x + 0.01, 0.56, [(m_new, "nomos v2.6.0", NEW), (m_mid, "nomos v2.5.0", MID_TXT), (m_old, "nomos v2.2.0", OLD_TXT)])
    a = fig2_core(pg, R, x, 1.68, wl)
    b = fig2_flip(pg, R, x, a + 0.88, wl)
    c = fig2_signed(pg, R, x, b + 1.62, wl)
    d = fig2_hidden(pg, R, x, c + 1.2, wl)
    e = fig2_planted(pg, R, x, d + 1.06, wl)
    f = fig2_scaling(pg, R, xr, 1.8, wr)
    g = fig2_runtimes(pg, R, xr, f + 1.08, wr)
    h = fig2_real_calls(pg, R, xr, g + 1.32, wr)
    i = fig2_norman(pg, R, xr, h + 1.62, wr)
    j = fig2_constants(pg, R, xr, i + 1.12, wr)
    assert max(e, j) < pg.h - 0.05, (e, j, pg.h)
    return pg.fig


# ---------------------------------------------------------------- main

FIGS = {"fig1_nomos_benchmark_plate": make_fig1, "fig2_nomos_scaling_calibration": make_fig2}


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--provenance", type=Path, default=here / "figures_v260_provenance.json",
                    help="benchmark results JSON (default: figures_v260_provenance.json beside this script)")
    ap.add_argument("--previous", type=Path, default=here / "figures_v250_provenance.json",
                    help="results JSON of the previous release (default: figures_v250_provenance.json beside this script)")
    ap.add_argument("--out-dir", type=Path, default=here, help="where to write the plates (default: beside this script)")
    a = ap.parse_args()
    set_style()
    R = Results(a.provenance, a.previous)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name, make in FIGS.items():
        fig = make(R)
        fig.savefig(a.out_dir / f"{name}.png", dpi=300)
        fig.savefig(a.out_dir / f"{name}.pdf", metadata={"CreationDate": None})
        plt.close(fig)
        print(f"wrote {name}.png and {name}.pdf")


if __name__ == "__main__":
    main()
