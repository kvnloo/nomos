#!/usr/bin/env python3
"""Draw the two nomos benchmark plates from one JSON file of benchmark results.

Every plotted value, and every count, mean or win/loss total written on the plates, is
computed from that file. Headline totals are recomputed from the per-dataset rows and
checked against the stored summary before anything is drawn.

    python3 figures/make_figures.py

reads figures_v220_provenance.json from the folder this script is in and writes there;
--provenance and --out-dir change either.

Writes fig1_nomos_benchmark_plate and fig2_nomos_scaling_calibration as 300-dpi PNG and
vector PDF. Needs matplotlib and numpy. Text is set in DejaVu Sans, which matplotlib
ships, so the same matplotlib version draws the same files on any machine.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator

NEW, OLD, INC = "#2B3A8C", "#8A8F98", "#E0921A"
INC_TXT, OLD_TXT, BAD = "#96600A", "#5F646D", "#B83227"
INK, MUTED, RULE, BAND, CLEAR, PARTLY = "#1E1E1E", "#565B64", "#C9CDD4", "#F4F5F8", "#E9ECF6", "#F5D5D0"
HALO = [pe.withStroke(linewidth=2.4, foreground="white")]
FS, FS_TICK, FS_SMALL, FS_TITLE = 7.0, 6.7, 6.4, 8.0
TIE = 0.02  # an accuracy within 2% of the best incumbent counts as a tie

GROUPS = [
    ("DREAM4, simulated", ["dream4_net1", "dream4_net2", "dream4_net3", "dream4_net4", "dream4_net5"]),
    ("DREAM5, simulated and microarray",
     ["dream5_net1_insilico", "dream5_net3_ecoli", "dream5_net4_scerevisiae"]),
    ("Single-cell and Perturb-seq",
     ["frangieh2021_melanoma_cite", "papalexi2021_thp1_eccite", "replogle2022_k562_essential",
      "neurips2021_bmmc_multidonor", "jackson2020_yeast_sc"]),
]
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


# ---------------------------------------------------------------- data

RUN = {"new": "v2_2_0", "old": "v2_1_3"}


class Results:
    def __init__(self, path):
        d = json.loads(Path(path).read_text())
        both = lambda section: {run: d[section][tag] for run, tag in RUN.items()}
        self.new, self.old = (d[f"{RUN[run]}_same_harness"] for run in ("new", "old"))
        self.inc = d["open_incumbents_batch1"]
        self.best = d["best_incumbent_per_dataset"]
        self.hidden = {run: d[f"confounder_and_identifiability_{tag}"] for run, tag in RUN.items()}
        self.extra = both("overdispersed_nb_and_closure_nulls")
        self.programs = both("scaling_rank_k_10k_l4")
        self.wide_programs = d["genomewide_k6_10panels_v2_2_0"]
        self.wide_programs_old = d.get("genomewide_k6_10panels_v2_1_3")
        self.planted = both("umi_monotone_11pt_and_planted_stress")
        self.repeat = self._repeat(**both("nonvacuous_dream5_net1_c2_c3"))
        self._scaling(d, both)
        self.ids = [k for _, ks in GROUPS for k in ks]
        self.methods = sorted({m for k in self.ids for m in self.inc[k]["methods"]}, key=str.lower)
        assert set(self.ids) == set(self.new["per_dataset"]) == set(self.old["per_dataset"]) == set(self.best)
        self._check()

    @staticmethod
    def _repeat(old, new):
        """Links whose call changed, calls per seed and true calls, when DREAM5 network 1 is run again."""
        seeds, cells, genes = (old[f"{k}_dream5_net1"] for k in ("c3_5seed", "c2_row_shuffle", "c2_col_shuffle"))
        assert new["seed_min_jacc"] == 1 and set(new["seed_calls"]) == {new["calls"]} and new["calls"] > 0
        assert len(new["seed_calls"]) == len(seeds["calls"]) == 5 and old["calls"] in seeds["calls"]
        out = {"old": dict(seeds=seeds["max_flips"], cells=cells["flips"], genes=genes["flips"], by_seed=seeds["calls"]),
               "new": dict(seeds=max(new["seed_flips"]), cells=new["row_flips"], genes=new["col_flips"],
                           by_seed=new["seed_calls"])}
        for run, r in (("old", old), ("new", new)):
            assert abs(1 - r["tp"] / r["calls"] - r["fdp"]) < 1e-3
            out[run].update(calls=r["calls"], true=r["tp"])
        return out

    def _scaling(self, d, both):
        """Runs on simulated data without links, from both versions, under one set of field names."""
        size = lambda r: (r.get("N", r.get("n", r.get("n_cells"))), r.get("G", r.get("g")), r.get("T", r.get("t")))
        read = lambda r: dict(size=size(r), density=r.get("density"), time=r["wall_sec"], gpu=r["peak_vram_gib"],
                              ram=r.get("host_vmhwm_gib"), false=r["null_calls"])
        ladder, wide = d["scaling_ladder_1m_l4"], d["genomewide_and_human_transcriptome_l4"]
        assert wide["gpu"] == ladder["gpu"] == d["hardware"]
        self.gpu = re.match(r"NVIDIA (\S+)", d["hardware"]).group(1)
        self.ladder = {run: [read(r) for r in rows] for run, rows in both("scaling_ladder_1m_l4").items()}
        self.ladder_shape = tuple(int(re.search(rf"\b{k}=(\d+)", ladder["generator"]).group(1)) for k in "GTK")
        assert {r["size"][1:] for r in self.ladder["old"]} == {self.ladder_shape[:2]}
        old, new = wide["v2_1_3"].values(), wide["v2_2_0"]
        self.wide = {"old": {size(r): read(r) for r in old}, "new": {size(r): read(r) for r in new}}
        assert set(self.wide["old"]) == set(self.wide["new"]) and len(self.wide["new"]) == len(new) == len(old)

    def v(self, which, key, metric):
        return getattr(self, which)["per_dataset"][key][metric]

    def finished(self, method, metric):
        rows = {k: self.inc[k]["methods"][method] for k in self.ids}
        assert {r["status"] for r in rows.values()} <= {"ok", "timeout"}, method
        return {k: r[metric] for k, r in rows.items() if r["status"] == "ok"}

    def leaders(self, key):
        """Every incumbent that reaches the best incumbent early precision ratio on this dataset."""
        top = self.best[key]["best_epr"]
        return [m for m in self.methods if self.inc[key]["methods"][m]["status"] == "ok"
                and abs(self.inc[key]["methods"][m]["epr"] - top) < 1e-9]

    def outcome(self, key, metric="epr", best="best_epr"):
        """Win, tie or loss; a tie is a difference within 2% (or 0.01)."""
        a, b = self.v("new", key, metric), self.best[key][best]
        tol = max(0.01, TIE * max(abs(a), abs(b)))
        return "win" if a - b > tol else "loss" if b - a > tol else "tie"

    def tally(self, metric="epr", best="best_epr", keys=None):
        o = [self.outcome(k, metric, best) for k in keys or self.ids]
        return o.count("win"), o.count("tie"), o.count("loss")

    def _check(self):
        for run in (self.new, self.old):
            for field, metric in [("mean_epr", "epr"), ("mean_auprc_ratio", "auprc_ratio"), ("mean_auroc", "auroc"),
                                  ("mean_dir_acc", "dir_acc"), ("mean_wT_epr", "wT_epr"), ("mean_wR_epr", "wR_epr")]:
                got = np.mean([r[metric] for r in run["per_dataset"].values()])
                assert abs(got - run["summary"][field]) < 2e-4, (field, got)
            gain = np.mean([run["per_dataset"][k]["epr"] - self.best[k]["best_epr"] for k in self.ids])
            assert abs(gain - run["summary"]["mean_delta_epr_vs_best_inc"]) < 2e-4, gain
        assert abs(self.new["fit_wall_total_s"] - sum(self.v("new", k, "wall_sec") for k in self.ids)) < 0.2
        s = self.new["summary"]
        assert "/".join(map(str, self.tally())) == s["wtl_epr_vs_best_inc"]
        assert "/".join(map(str, self.tally("auprc_ratio", "best_apr"))) == s["wtl_apr_vs_best_inc"]
        for k in self.ids:
            ok = [r for r in self.inc[k]["methods"].values() if r["status"] == "ok"]
            for metric, best in (("epr", "best_epr"), ("auprc_ratio", "best_apr")):
                assert abs(max(r[metric] for r in ok) - self.best[k][best]) < 1e-9, (k, metric)
            assert self.leaders(k), k


def boot_mean_ci(x, n=20000, seed=0):
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def calls_tested(text):
    a, b = re.match(r"(\d+)/(\d+)", text).groups()
    return int(a), int(b)


def some(n, one, many):
    return f"{n} {one if n == 1 else many}"


def signed(x):
    return f"{x:+.1f}".replace("-", "\u2212") if abs(x) >= 1 else f"{x:+.2f}".replace("-", "\u2212")


def seconds(x):
    return f"{x:.1f} s" if x < 10 else f"{x:.0f} s"


# ---------------------------------------------------------------- drawing helpers

def set_style():
    fam = "DejaVu Sans"
    mpl.rcParams.update({
        "font.family": fam, "mathtext.fontset": "custom", "mathtext.rm": fam, "mathtext.it": f"{fam}:italic", "mathtext.cal": fam,
        "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "axes.linewidth": 0.75, "axes.edgecolor": "#3A3A3A", "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": "#3A3A3A", "ytick.color": "#3A3A3A", "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.75, "ytick.major.width": 0.75, "axes.grid": False, "legend.frameon": False,
        "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True})


class Page:
    """Axes and text placed in inches from the top-left corner."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w, h))

    def axes(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.w, 1 - (y + h) / self.h, w / self.w, h / self.h], facecolor="none", **kw)

    def text(self, x, y, s, **kw):
        kw.setdefault("va", "baseline")
        return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def title(self, x, y, letter, s):
        self.text(x, y, letter, fontsize=12, fontweight="bold")
        self.text(x + 0.2, y, s, fontsize=FS_TITLE)

    def key(self, x, y, items, gap=0.2):
        """Marker and name pairs on one line."""
        r = self.fig.canvas.get_renderer()
        for draw, label, color in items:
            ax = self.axes(x, y - 0.095, 0.13, 0.13)
            ax.set(xlim=(-1, 1), ylim=(-1, 1)); ax.axis("off")
            draw(ax, 0, 0)
            t = self.text(x + 0.17, y, label, color=color, fontsize=FS)
            x = t.get_window_extent(r).x1 / self.fig.dpi + gap


def m_new(ax, x, y, s=34, **kw):
    ax.scatter(x, y, s=s, color=NEW, edgecolor="white", linewidth=0.6, zorder=5, clip_on=False, **kw)


def m_old(ax, x, y, s=44, **kw):
    ax.scatter(x, y, s=s, facecolor="white", edgecolor=OLD, linewidth=1.2, zorder=4, clip_on=False, **kw)


def m_inc(ax, x, y, s=44, **kw):
    ax.scatter(x, y, s=s, marker="D", color=INC, edgecolor="white", linewidth=0.6, zorder=4.5, clip_on=False, **kw)


def log_ticks(axis, ticks, fmt=lambda v: f"{v:g}"):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    axis.set_minor_locator(NullLocator()); axis.set_minor_formatter(NullFormatter())


def xlabel_lines(ax, lines, drop=0.36, step=0.145):
    """Axis label drawn line by line, so labels of neighbouring panels share baselines (inches below the axis)."""
    h = ax.get_position().height * ax.figure.get_figheight()
    for i, line in enumerate(lines):
        ax.text(0.5, -(drop + i * step) / h, line, transform=ax.transAxes, ha="center", va="baseline", fontsize=FS)


def bare_y(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


# ---------------------------------------------------------------- figure 1

def fig1_datasets(pg, R, x, y):
    """A: every dataset, against the best incumbent on that dataset."""
    slots, bands, pos = [], [], 0.0
    for name, keys in GROUPS:
        bands.append((name, pos, pos + 1 + len(keys)))
        for i, k in enumerate(keys):
            slots.append((k, pos + 1.45 + i))
        pos += 1 + len(keys) + 0.35
    total = pos - 0.35
    lab_w, plot_w, col_w, h = 1.28, 1.86, 1.32, 3.72
    ax = pg.axes(x + lab_w, y, plot_w, h)
    lo_x, hi_x = 1.7, 47
    ax.set_xscale("log"); ax.set_xlim(lo_x, hi_x); ax.set_ylim(total, 0)
    per_x = np.log(hi_x / lo_x) / plot_w
    left, right = lo_x * np.exp(-lab_w * per_x), hi_x * np.exp(col_w * per_x)
    for name, a, b in bands:
        ax.add_patch(Rectangle((left, a), right - left, b - a, fc=BAND, ec="none", zorder=0, clip_on=False))
        head = ax.text(left * np.exp(0.06 * per_x), a + 0.52, name, fontsize=FS_SMALL, fontweight="bold", color=MUTED,
                       va="center")
        w, t, l = R.tally(keys=dict(GROUPS)[name])
        parts = [some(w, "win", "wins")] * (w > 0) + [some(t, "tie", "ties")] * (t > 0) + [some(l, "loss", "losses")] * (l > 0)
        ax.annotate(", ".join(parts), (1, 0.5), xycoords=head, xytext=(7, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=FS_SMALL, color=MUTED)
    c1, c2 = hi_x * np.exp(0.12 * per_x), hi_x * np.exp((col_w - 0.07) * per_x)
    tone = {"win": NEW, "tie": MUTED, "loss": BAD}
    for k, yy in slots:
        new, old, best = R.v("new", k, "epr"), R.v("old", k, "epr"), R.best[k]["best_epr"]
        out = R.outcome(k)
        ax.plot([best, new], [yy, yy], color=tone[out], lw=2.2, alpha=0.35, solid_capstyle="butt", zorder=2)
        m_old(ax, old, yy); m_inc(ax, best, yy); m_new(ax, new, yy)
        ax.text(lo_x * np.exp(-0.08 * per_x), yy, ROW[k], ha="right", va="center", fontsize=FS)
        ax.text(c1, yy, ", ".join(METHOD.get(m, m) for m in R.leaders(k)), color=INC_TXT, va="center",
                fontsize=FS_SMALL)
        gain = "0" if abs(new - best) < 5e-3 else signed(new - best)
        ax.text(c2, yy, f"tie ({gain})" if out == "tie" else gain, color=tone[out], ha="right", va="center",
                fontsize=FS_SMALL, fontweight="bold" if out != "tie" else "normal")
    ax.text(c1, bands[0][1] + 0.52, "Best incumbent", fontsize=FS_SMALL, color=MUTED, va="center")
    ax.text(c2, bands[0][1] + 0.52, "Gain", fontsize=FS_SMALL, color=MUTED, ha="right", va="center")
    log_ticks(ax.xaxis, [2, 5, 10, 20, 40]); ax.set_yticks([]); bare_y(ax)
    ax.set_xlabel("Early precision ratio, fold over random (log scale)")
    w, t, l = R.tally()
    d = np.array([R.v("new", k, "epr") - R.best[k]["best_epr"] for k in R.ids])
    lo, hi = boot_mean_ci(d)
    aw, at, al = R.tally("auprc_ratio", "best_apr")
    above = int((d > 0).sum())
    pg.title(x, y - 0.46, "A", "Higher early precision than the best incumbent on "
             + (f"all {len(d)} benchmarks" if above == len(d) else f"{above} of {len(d)} benchmarks"))
    pg.text(x + 0.2, y - 0.28, f"{w} wins, {some(t, 'tie', 'ties')} (within 2%), {some(l, 'loss', 'losses')}; on AUPRC ratio, "
            f"{aw} wins, {some(at, 'tie', 'ties')}, {some(al, 'loss', 'losses')}", fontsize=FS_SMALL, color=MUTED)
    pg.text(x + 0.2, y - 0.13, f"Mean gain {signed(d.mean())} (95% CI {lo:.1f} to {hi:.1f}), median "
            f"{signed(np.median(d))}", fontsize=FS_SMALL, color=MUTED)
    return dict(tally=(w, t, l), mean=d.mean(), median=np.median(d), ci=(lo, hi))


def fig1_means(pg, R, x, y):
    """B: means over the datasets each method finished, nomos on those same datasets."""
    n = len(R.ids)
    rows = [("Best incumbent", {k: R.best[k]["best_epr"] for k in R.ids}, {k: R.best[k]["best_apr"] for k in R.ids},
             "inc"),
            ("nomos v2.1.3", {k: R.v("old", k, "epr") for k in R.ids},
             {k: R.v("old", k, "auprc_ratio") for k in R.ids}, "old")]
    single = [(METHOD.get(m, m), R.finished(m, "epr"), R.finished(m, "auprc_ratio"), "inc") for m in R.methods]
    rows += sorted(single, key=lambda r: -np.mean(list(r[1].values())))
    ys = [0.65, 1.6] + [2.8 + i for i in range(len(single))]
    lab_w, cnt_w, w1, gap, h = 0.92, 0.46, 0.71, 0.32, 3.72
    out = []
    x0 = x + lab_w + cnt_w
    axs = [pg.axes(x0, y, w1, h), pg.axes(x0 + w1 + gap, y, w1, h)]
    lim = [(0, 19), (0, 16)]
    for j, (ax, metric) in enumerate(zip(axs, ("epr", "auprc_ratio"))):
        ax.set_xlim(*lim[j]); ax.set_ylim(10.45, -0.45)
        for yy, (name, e, a, kind) in zip(ys, rows):
            vals = e if j == 0 else a
            other = np.mean(list(vals.values())); mine = np.mean([R.v("new", k, metric) for k in vals])
            ax.plot([other, mine], [yy, yy], color=NEW if mine > other else BAD, lw=2.2, alpha=0.3,
                    solid_capstyle="butt", zorder=2)
            (m_old if kind == "old" else m_inc)(ax, other, yy); m_new(ax, mine, yy)
            out.append((name, metric, len(vals), other, mine))
            assert mine > other, f"title of panel B no longer holds for {name}"
            if yy < 2:
                ax.annotate(f"{other:.1f}", (other, yy), xytext=(-6, 0), textcoords="offset points", ha="right",
                            va="center", fontsize=FS_SMALL, color=OLD_TXT if kind == "old" else INC_TXT)
                ax.annotate(f"{mine:.1f}", (mine, yy), xytext=(5.5, 0), textcoords="offset points", ha="left",
                            va="center", fontsize=FS_SMALL, color=NEW, fontweight="bold")
        bare_y(ax); ax.set_yticks([])
        ax.xaxis.set_major_locator(FixedLocator([0, 5, 10, 15] if j == 0 else [0, 5, 10]))
        xlabel_lines(ax, (("Early precision", "ratio"), ("AUPRC", "ratio"))[j])
    lab = axs[0].get_yaxis_transform()
    for yy, (name, e, a, kind) in zip(ys, rows):
        axs[0].text(-(cnt_w + 0.08) / w1, yy, name, ha="right", va="center", transform=lab, fontsize=FS,
                    color=INK)
        axs[0].text(-0.08 / w1, yy, f"{len(e)}/{n}", ha="right", va="center", transform=lab, fontsize=FS_SMALL,
                    color=MUTED)
    axs[0].text(-0.08 / w1, -0.1, "Finished", ha="right", va="center", transform=lab, fontsize=FS_SMALL, color=MUTED)
    axs[0].plot([-(cnt_w + lab_w) / w1, (2 * w1 + gap) / w1], [2.2] * 2, color=RULE, lw=0.8, transform=lab,
                clip_on=False)
    pg.title(x, y - 0.46, "B", "Higher mean accuracy than every incumbent")
    pg.text(x + 0.2, y - 0.28, "Each row averages only the datasets that method", fontsize=FS_SMALL, color=MUTED)
    pg.text(x + 0.2, y - 0.13, "finished; the others timed out", fontsize=FS_SMALL, color=MUTED)
    return out


def fig1_measures(pg, R, x, y, h):
    """C: the six accuracy measures, v2.1.3 against v2.2.0."""
    fold = [("Overall early precision", "epr", "mean_epr"), ("Overall AUPRC ratio", "auprc_ratio", "mean_auprc_ratio"),
            ("Early precision per target", "wT_epr", "mean_wT_epr"),
            ("Early precision per regulator", "wR_epr", "mean_wR_epr")]
    prob = [("AUROC", "auroc", "mean_auroc"), ("Edge direction accuracy", "dir_acc", "mean_dir_acc")]
    lab_w, plot_w, n = 1.62, 1.5, len(R.ids)
    step = (h - 0.62) / 6
    a1 = pg.axes(x + lab_w, y, plot_w, 4 * step); a2 = pg.axes(x + lab_w, y + 4 * step + 0.62, plot_w, 2 * step)
    a1.set_xscale("log"); a1.set_xlim(1, 120); a2.set_xlim(0.44, 0.84)
    rec = []
    for ax, rows, fmt in ((a1, fold, "{:.1f}"), (a2, prob, "{:.2f}")):
        ax.set_ylim(len(rows), 0); bare_y(ax); ax.set_yticks([])
        tr = ax.get_yaxis_transform()
        for i, (name, metric, field) in enumerate(rows):
            yy = i + 0.56
            a, b = R.old["summary"][field], R.new["summary"][field]
            up = sum(R.v("new", k, metric) > R.v("old", k, metric) for k in R.ids)
            ax.plot([a, b], [yy, yy], color=NEW, lw=2.2, alpha=0.3, solid_capstyle="butt", zorder=2)
            m_old(ax, a, yy); m_new(ax, b, yy)
            ax.annotate(fmt.format(a), (a, yy), xytext=(-5.5, 0), textcoords="offset points", ha="right", va="center",
                        fontsize=FS_SMALL, color=OLD_TXT)
            ax.annotate(fmt.format(b), (b, yy), xytext=(5.5, 0), textcoords="offset points", ha="left", va="center",
                        fontsize=FS_SMALL, color=NEW, fontweight="bold")
            ax.text(-0.08 / plot_w, yy, name, transform=tr, ha="right", va="center", fontsize=FS)
            ax.text(1 + 0.4 / plot_w, yy, f"{up} of {n}", transform=tr, ha="center", va="center", fontsize=FS_SMALL,
                    color=INK)
            assert b > a, f"title of panel C no longer holds for {name}"
            rec.append((name, a, b, up))
    log_ticks(a1.xaxis, [1, 2, 5, 10, 20, 50]); a1.set_xlabel("Fold over random (log scale)", labelpad=2)
    a2.set_xticks([0.5, 0.6, 0.7, 0.8]); a2.set_xlabel("Fraction (0.5 = chance, 1 = perfect)", labelpad=2)
    a1.text(1 + 0.4 / plot_w, -0.06, "Datasets\nimproved", transform=a1.get_yaxis_transform(), ha="center",
            va="bottom", fontsize=FS_SMALL, color=MUTED, linespacing=1.05)
    top = max(R.ids, key=lambda k: R.v("new", k, "wR_epr"))
    rest = [np.mean([R.v(run, k, "wR_epr") for k in R.ids if k != top]) for run in ("old", "new")]
    assert rest[1] > rest[0]
    pg.title(x, y - 0.4, "C", "All six averages rose from v2.1.3")
    pg.text(x + 0.2, y - 0.23, f"Per regulator without {ROW[top].split(',')[0]}: {rest[0]:.1f} \u2192 {rest[1]:.1f}",
            fontsize=FS_SMALL, color=MUTED)
    rec.append(("per regulator without " + top, *rest))
    return rec


def fig1_scatter(pg, R, x, y, size):
    """D: v2.1.3 against v2.2.0 on every dataset."""
    ax = pg.axes(x, y, size[0], size[1])
    ax.set_xscale("log"); ax.set_yscale("log"); lim = (1.8, 58)
    ax.set_xlim(*lim); ax.set_ylim(*lim)
    ax.plot(lim, lim, color=OLD, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.annotate("no change", (30, 30), xytext=(4, -6), textcoords="offset points", ha="left", va="center",
                fontsize=FS_SMALL, color=MUTED)
    place = {  # label text and offset in points; None: named in the label of a neighbour
        "dream4_net1": None, "dream4_net4": ("DREAM4 nets 1, 4", -6, -2.5, "right"),
        "dream4_net2": ("DREAM4 net 2", -6, 0, "right"), "dream4_net3": ("DREAM4 net 3", 0, 8.5, "center"),
        "dream4_net5": ("DREAM4 net 5", -6, 2, "right"),
        "dream5_net1_insilico": ("DREAM5 net 1", -7, 3, "right"), "dream5_net3_ecoli": (ECOLI, 34, -3, "left"),
        "dream5_net4_scerevisiae": (SCER, -15, 12.5, "left"),
        "frangieh2021_melanoma_cite": ("Frangieh", -7, 3, "right"),
        "papalexi2021_thp1_eccite": ("Papalexi", 50, -3.5, "left"),
        "replogle2022_k562_essential": ("Replogle", -6, -3, "right"),
        "neurips2021_bmmc_multidonor": ("NeurIPS bone marrow", 7, -8, "left"),
        "jackson2020_yeast_sc": ("Jackson yeast", 9, -8, "left"),
    }
    show = {"frangieh2021_melanoma_cite", "dream5_net1_insilico", "neurips2021_bmmc_multidonor",
            "jackson2020_yeast_sc"}
    leader = {"dream5_net3_ecoli", "papalexi2021_thp1_eccite"}
    n_up = n_same = 0
    for k in R.ids:
        a, b = R.v("old", k, "epr"), R.v("new", k, "epr")
        n_up += b > a; n_same += b == a
        col, mark, size_ = (NEW, "o", 34) if b > a else (OLD, "s", 28) if b == a else (BAD, "v", 38)
        ax.scatter(a, b, s=size_, marker=mark, color=col, edgecolor="white", linewidth=0.6, zorder=4)
        if place[k]:
            text, dx, dy, ha = place[k]
            if k in show:
                text += f"\n{a:.1f} \u2192 {b:.1f}"
            ax.annotate(text, (a, b), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                        fontsize=FS_SMALL, color=BAD if b < a else INK, path_effects=HALO, zorder=3, linespacing=1.1,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=3.5)
                        if k in leader else None)
    for axis in (ax.xaxis, ax.yaxis):
        log_ticks(axis, [2, 5, 10, 20, 50])
    ax.set_xlabel("Early precision ratio, v2.1.3 (log scale)"); ax.set_ylabel("Early precision ratio, v2.2.0 (log scale)")
    down = len(R.ids) - n_up - n_same
    pg.title(x - 0.44, y - 0.2, "D", f"{n_up} of {len(R.ids)} datasets improved, " + f"{n_same} unchanged, " * (n_same > 0)
             + f"{down} fell")
    return n_up, n_same, down


def make_fig1(R):
    pg = Page(8.0, 9.03)
    pg.text(0.12, 0.27, f"nomos v2.2.0 on {len(R.ids)} open gene-network benchmarks", fontsize=11.5,
            fontweight="bold")
    pg.key(0.13, 0.5, [(m_new, "nomos v2.2.0", NEW), (m_old, "nomos v2.1.3", OLD_TXT),
                       (m_inc, "Incumbent methods", INC_TXT)])
    rec = {"A": fig1_datasets(pg, R, 0.12, 1.36), "B": fig1_means(pg, R, 4.7, 1.36)}
    y2 = 6.2
    rec["C"] = fig1_measures(pg, R, 0.12, y2 + 0.2, 2.15)
    rec["D"] = fig1_scatter(pg, R, 4.62, y2, (3.2, 2.35))
    return pg.fig, rec


# ---------------------------------------------------------------- figure 2

def ladder_label(key):
    cells, genes = map(int, re.search(r"(\d+)x(\d+)$", key).groups())
    return f"Random, {cells:,} cells \u00d7 {genes:,} genes"


WIDE = "c5_wide_36601_counts"
NULLS = [  # row label, {input format: result key}
    ("Depth rises 10-fold across cells", dict(raw="c1_depth_ramp_10x_raw", log="c1_depth_ramp_10x_norm_log1p",
                                              bin="c1_depth_ramp_10x_binary_01")),
    ("Half the cells at one-third depth", dict(raw="c1_thinning_5050_3x_raw", log="c1_thinning_5050_3x_norm_log1p",
                                               bin="c1_thinning_5050_3x_binary_01")),
    ("Every cell at equal depth", dict(raw="c1_equal_depth_simplex_raw", log="c1_equal_depth_simplex_norm_log1p")),
    ("Real Norman depths, worst of 3 draws", dict(raw="c1_norman_full11855_dp_raw")),
    *[(ladder_label(k), dict(raw=k)) for k in ("c5_ladder_nb_4000x2000", "c5_ladder_nb_10000x2500",
                                               "c5_ladder_nb_20000x2500")],
    (f"Random, {int(re.search('[0-9]{4,}', WIDE).group()):,} genes", dict(raw=WIDE)),
]
SHAM = ("Sham perturbation (weight shifts)", dict(raw="c4_role_swap_null"))  # regulators, not links


def null_cell(run, key):
    v = run["null_guards"][key]
    if isinstance(v, dict):  # both orders of a role swap
        pairs = [calls_tested(t) for t in v.values()]
        return sum(p[0] for p in pairs), sum(p[1] for p in pairs)
    return calls_tested(v)


def numbers(x):
    """Every number inside nested lists and dicts."""
    if isinstance(x, dict):
        x = list(x.values())
    return [n for v in x for n in numbers(v)] if isinstance(x, list) else [x]


def runs_in(key):
    return int(re.search(r"_(\d+)runs", key).group(1))


def find(d, start):
    return {k: v for k, v in d.items() if k.startswith(start)}


def harder_nulls(R):
    """Label, most false calls in one run of v2.1.3 (None: not run) and of v2.2.0, runs."""
    rows = []
    for name, start in [("Varying depth, 16,000 cells", "nb_grid_16k"), ("Constant depth", "nb_indep_no_depth"),
                        ("Each gene shuffled across cells", "gene_shuffled"),
                        ("One bursty, dominant gene", "bursty_dominant")]:
        old, new = find(R.extra["old"], start), find(R.extra["new"], start)
        assert not any(numbers(new)) and len(new) == 1, name  # totals over runs: zero means zero in each
        key, = new
        rows.append((name, max(numbers(old)), 0, runs_in(key) if "runs" in key else len(numbers(new))))
    for k in R.programs["new"]:
        old, new = R.programs["old"][k], R.programs["new"][k]
        assert len(old) == len(new)
        rows.append((f"{k[1:]} shared programs, 10,000 cells", max(old), max(new), len(new)))
    old_wp = max(r["null_calls"] for r in R.wide_programs_old) if R.wide_programs_old else None
    rows.append((f"{R.ladder_shape[2]} shared programs, to {max(r['g'] for r in R.wide_programs):,} genes", old_wp,
                 max(r["null_calls"] for r in R.wide_programs), len(R.wide_programs)))
    return rows


def hidden_factor(R):
    """Broad factors as (label, false calls old and new, runs), then the false calls by number of genes driven."""
    broad = lambda run, starts: [n for s in starts for n in numbers(find(R.hidden[run], s))]
    inputs, other = ["broad_confounder"], ["gauss_1factor", "binary_2state", "polish_a"]
    key = next(k for k in R.hidden["new"] if k.startswith("broad_confounder") and "runs" in k)
    gauss, = find(R.hidden["new"], "gauss_1factor")
    n_other = runs_in(gauss) + sum(len(numbers(find(R.hidden["new"], s))) for s in other[1:])
    rows = [("Many genes: raw, CP10k and log input", *(sum(broad(r, inputs)) for r in ("old", "new")), runs_in(key)),
            ("Many genes: other kinds of data", *(sum(broad(r, other)) for r in ("old", "new")), n_other)]
    few = {run: {int(k[1:]): n for k, n in R.hidden[run]["small_module_k_gauss"].items()} for run in RUN}
    assert list(few["old"]) == list(few["new"]) == sorted(few["new"])
    return rows, few


def planted_links(R):
    """Label, planted links, {version: (fewest found, most found, most false calls)}, runs."""
    old, new = R.planted["old"], R.planted["new"]
    rows = []

    def add(label, planted, runs):
        got = {run: (min(r[0] for r in rr), max(r[0] for r in rr), max(r[1] for r in rr)) for run, rr in runs.items()}
        assert len(runs["old"]) == len(runs["new"]) and all(g[1] <= planted for g in got.values()), label
        rows.append((label, planted, got, len(runs["new"])))

    pair = lambda r: (r["tp"], r["fp"])
    depth = {int(u): (pair(old["umi_monotone_11pt"][u]), pair(r)) for u, r in new["umi_monotone_11pt"].items()}
    closure = {run: [pair(r) for r in R.extra[run]["umi_closure_20pct"].values()] for run in RUN}
    targets = max(t[0] for row in depth.values() for t in row)
    assert sorted(depth) == list(depth)
    groups = []  # neighbouring depths at which both versions found the same number of links
    for u, (o, n) in depth.items():
        if groups and groups[-1][0] == (o[0], n[0]):
            groups[-1][1].append(u)
        else:
            groups.append(((o[0], n[0]), [u]))
    for _, us in groups:
        add(f"{targets} targets, {us[0]:,} to {us[-1]:,} UMI per cell", targets,
            {"old": [depth[u][0] for u in us], "new": [depth[u][1] for u in us]})
    add(f"{targets} targets holding {re.search('[0-9]+', 'umi_closure_20pct').group()}% of all UMI", targets, closure)
    for k in R.hidden["new"]["dense_target_true_regulon"]:
        add(f"One regulator, {k[1:]} targets", int(k[1:]),
            {run: [pair(R.hidden[run]["dense_target_true_regulon"][k])] for run in RUN})
    shapes = {}
    for k, r in new["stress_synthetic_depth_planted"].items():
        shapes.setdefault((r["n_planted"], int(re.match(r"n(\d+)_", k).group(1))), []).append(k)
    for (planted, cells), keys in shapes.items():
        add(f"One regulator, {planted} targets, {cells:,} cells", planted,
            {run: [t for k in keys for t in zip(R.planted[run]["stress_synthetic_depth_planted"][k]["tp"],
                                                R.planted[run]["stress_synthetic_depth_planted"][k]["fp"])] for run in RUN})
    for form, name in (("raw", "raw"), ("log1p", "log")):
        add(f"Two regulators, shared targets, {name}", 20,
            {run: [(r["tp_of_20"], r["fp"]) for k, r in R.planted[run]["stress_alt_two_parent"].items()
                   if k.endswith("_" + form)] for run in RUN})
    return rows


def fig2_nulls(pg, R, x, y):
    """A: false calls where no links exist, then with a hidden factor, then links found where some are planted."""
    lab_w, cell_w, gap, n_w, rh = 2.0, 0.335, 0.1, 0.62, 0.205
    block = 3 * cell_w
    fmts = [("raw", "Raw"), ("log", "Log"), ("bin", "0/1")]
    harder, (broad, few), planted = harder_nulls(R), hidden_factor(R), planted_links(R)
    sham_gap = 0.06
    y2 = (len(NULLS) + 1) * rh + sham_gap + 0.58
    y3 = y2 + len(harder) * rh + 0.58
    y3b = y3 + len(broad) * rh + 0.17
    y4 = y3b + rh + 0.72
    H, W = y4 + len(planted) * rh, lab_w + 2 * block + gap + n_w
    ax = pg.axes(x, y, W, H); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    starts = {"old": lab_w, "new": lab_w + block + gap}
    tests, fails = 0, {"old": 0, "new": 0}

    def cell(cx, cy, text, state, w=cell_w):
        """state: good, partly (some true links missed) or bad (false calls, or no true link found)."""
        fill, tone = {"good": (CLEAR, NEW), "partly": (PARTLY, "#8E1F16"), "bad": (BAD, "white")}[state]
        ax.add_patch(Rectangle((cx + 0.01, cy + 0.01), w - 0.02, rh - 0.02, fc=fill, ec="none"))
        ax.text(cx + w / 2, cy + rh / 2, text, ha="center", va="center_baseline", fontsize=FS_SMALL, color=tone,
                fontweight="bold" if state == "bad" else "normal")

    def dash(cx, cy):
        ax.plot([cx - 0.035, cx + 0.035], [cy + rh / 2] * 2, color=RULE, lw=0.9)

    def heads(y0, last, pairs=()):
        up = 0.045
        for cx, name in pairs:
            ax.text(cx, y0 - up, name, ha="center", va="baseline", fontsize=FS_SMALL, color=MUTED)
        if last:
            ax.text(W, y0 - up, last, ha="right", va="baseline", fontsize=FS_SMALL, color=MUTED)
        for run, name, col in (("old", "v2.1.3", OLD_TXT), ("new", "v2.2.0", NEW)):
            ax.text(starts[run] + block / 2, y0 - up - 0.14 * bool(pairs), name, ha="center", va="baseline", fontsize=FS,
                    fontweight="bold", color=col)

    def section(y0, name, says, up=0.0):
        ax.plot([0, W], [y0 - up - 0.45] * 2, color=RULE, lw=0.8)
        t = ax.text(0, y0 - up - 0.28, name, ha="left", va="baseline", fontsize=FS, fontweight="bold", color=INK)
        ax.annotate(says, (1, 0), xycoords=t, xytext=(6, 0), textcoords="offset points", ha="left", va="bottom",
                    fontsize=FS_SMALL, color=MUTED)

    def label(cy, name, last):
        ax.text(lab_w - 0.09, cy + rh / 2, name, ha="right", va="center_baseline", fontsize=FS)
        ax.text(W, cy + rh / 2, last, ha="right", va="center_baseline", fontsize=FS_SMALL, color=MUTED)

    # tests every version ran on the same data, one cell per input format
    heads(0, "Links tested", [(sx + (j + 0.5) * cell_w, lab) for sx in starts.values() for j, (_, lab) in enumerate(fmts)])
    for i, (name, keys) in enumerate(NULLS + [SHAM]):
        sham = i == len(NULLS)
        cy, size = i * rh + sham_gap * sham, set()
        for j, (f, _) in enumerate(fmts):
            for run in RUN:
                if f not in keys:
                    dash(starts[run] + (j + 0.5) * cell_w, cy)
                    continue
                val, tested = null_cell(getattr(R, run), keys[f]); size.add(tested)
                cell(starts[run] + j * cell_w, cy, f"{val:,}", "bad" if val else "good")
                fails[run] += val > 0
            tests += f in keys
        assert len(size) == 1, name
        label(cy, name, f"{size.pop():,}" + (" regulators" if sham else ""))
    assert fails["new"] == 0, "title of panel A no longer holds"

    worst = {"old": max(r[1] or 0 for r in harder), "new": max(r[2] for r in harder)}
    assert worst["new"] <= 1
    new_lbl = "none" if worst["new"] == 0 else f"at most {worst['new']:,}"
    section(y2, "Harder null tests", f"most false calls in any run: up to {worst['old']:,} in v2.1.3, {new_lbl} in v2.2.0")
    heads(y2, "Runs")
    for i, (name, old, new, runs) in enumerate(harder):
        for run, val in (("old", old), ("new", new)):
            if val is None:
                dash(starts[run] + block / 2, y2 + i * rh)
            else:
                cell(starts[run], y2 + i * rh, f"{val:,}", "bad" if val else "good", block)
        label(y2 + i * rh, name, f"{runs}")

    leaks = [k for k, n in few["new"].items() if n]
    assert leaks and not any(few["old"].values()) and not any(r[1] or r[2] for r in broad)
    section(y3, "A hidden factor mimics regulation", "v2.2.0 calls narrow-to-moderate factors (<= 18% of genes)")
    heads(y3, "Runs")
    for i, (name, old, new, runs) in enumerate(broad):
        for run, val in (("old", old), ("new", new)):
            cell(starts[run], y3 + i * rh, f"{val:,}", "bad" if val else "good", block)
        label(y3 + i * rh, name, f"{runs}")
    w = block / len(few["new"])
    for run in RUN:
        for j, (k, n) in enumerate(few[run].items()):
            ax.text(starts[run] + (j + 0.5) * w, y3b - 0.035, f"{k}", ha="center", va="baseline", fontsize=FS_SMALL, color=MUTED)
            cell(starts[run] + j * w, y3b, f"{n}", "bad" if n else "good", w)
    ax.text(lab_w - 0.09, y3b - 0.035, "Genes driven", ha="right", va="baseline", fontsize=FS_SMALL, color=MUTED)
    label(y3b, f"{min(few['new'])} to {max(few['new'])} genes", "1 each")

    one = {r[1]: r[2] for r in planted if r[0].startswith("One regulator") and r[1] in (8, 20, 40, 60, 120)}
    limit = min(n for n, got in one.items() if got["new"][1] == 0)
    assert all((got["new"][1] == 0) == (n >= limit) for n, got in one.items())
    section(y4, "Planted links", f"v2.2.0 has 0 FP throughout; dense {limit}+ regulons lose recall", up=0.14)
    w_found = 0.66
    heads(y4, "Runs", [p for sx in starts.values() for p in ((sx + w_found / 2, "Found"),
                                                             (sx + (w_found + block) / 2, "False"))])
    for i, (name, n, got, runs) in enumerate(planted):
        cy = y4 + i * rh
        for run in RUN:
            lo, hi, false = got[run]
            cell(starts[run], cy, f"{lo} of {n}" if lo == hi else f"{lo}\u2013{hi} of {n}",
                 "good" if lo == n else "partly" if hi else "bad", w_found)
            cell(starts[run] + w_found, cy, f"{false}", "bad" if false else "good", block - w_found)
        label(cy, name, f"{runs}")

    pg.title(x, y - 0.67, "A", f"v2.2.0 passes all {tests} core null tests; v2.1.3 failed {fails['old']}")
    pg.text(x + 0.2, y - 0.5, "Links called where none exist. Red: false calls, or no true link found;",
            fontsize=FS_SMALL, color=MUTED)
    pg.text(x + 0.2, y - 0.36, "pink: some true links missed; \u2013: not run", fontsize=FS_SMALL, color=MUTED)
    return dict(tests=tests, fails=fails, harder=harder, broad=broad, few=few, planted=planted, bottom=y + H)


def wilson(k, n, z=1.96):
    p, c = k / n, z * z / n
    mid, half = (p + c / 2) / (1 + c), z * np.sqrt(p * (1 - p) / n + c / (4 * n)) / (1 + c)
    return mid - half, mid + half


def fig2_repeat(pg, R, x, y):
    """B: calls that change when the same data are run again, and the share of calls that are true."""
    lab_w, w1, gap, w2, h = 0.86, 1.1, 0.24, 0.94, 0.86
    a1, a2 = pg.axes(x + lab_w, y, w1, h), pg.axes(x + lab_w + w1 + gap, y, w2, h)
    old, new = R.repeat["old"], R.repeat["new"]
    a1.set_xscale("log"); a1.set_xlim(0.28, 4e4); a1.set_ylim(3, 0); bare_y(a1); a1.set_yticks([])
    for i, (name, key) in enumerate([("Five seeds", "seeds"), ("Cells shuffled", "cells"), ("Genes shuffled", "genes")]):
        yy = i + 0.5
        a1.text(-0.08 / w1, yy, name, transform=a1.get_yaxis_transform(), ha="right", va="center", fontsize=FS)
        assert new[key] == 0 < old[key]
        a1.plot([0.45, old[key]], [yy, yy], color=NEW, lw=2.2, alpha=0.3, solid_capstyle="butt", zorder=2)
        m_new(a1, 0.45, yy); m_old(a1, old[key], yy)
        big = old[key] > 1000  # no room to the right of the marker
        a1.annotate(f"{old[key]:,}", (old[key], yy), xytext=(0, 5.5) if big else (6, 0), textcoords="offset points",
                    ha="center" if big else "left", va="bottom" if big else "center", fontsize=FS_SMALL, color=OLD_TXT)
    a1.xaxis.set_major_locator(FixedLocator([0.45, 10, 100, 1000, 10000]))
    a1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v < 1 else f"{v / 1e3:.0f}k" if v >= 1e3 else f"{v:.0f}"))
    a1.xaxis.set_minor_locator(NullLocator())
    a2.set_xlim(0, 100); a2.set_ylim(3, 0); bare_y(a2); a2.set_yticks([])
    share = {}
    for yy, run, r, mark, col, txt in ((0.95, "old", old, m_old, OLD, OLD_TXT), (2.45, "new", new, m_new, NEW, NEW)):
        share[run] = r["true"] / r["calls"]
        lo, hi = wilson(r["true"], r["calls"])
        a2.plot([100 * lo, 100 * hi], [yy, yy], color=col, lw=1.3, zorder=3)
        mark(a2, 100 * share[run], yy)
        left = share[run] < 0.5
        a2.annotate(f"{share[run]:.0%}, {r['true']:,} of {r['calls']:,}", (0 if left else 100, yy), xytext=(0, 5.5),
                    textcoords="offset points", ha="left" if left else "right", va="bottom", fontsize=FS_SMALL,
                    color=txt, fontweight="normal" if left else "bold")
    a2.set_xticks([0, 50, 100])
    xlabel_lines(a1, ("Links whose call changed", "(log scale)"), 0.33)
    xlabel_lines(a2, ("Calls that are true", "(%, 95% CI)"), 0.33)
    pg.title(x, y - 0.62, "B", "v2.2.0 makes the same calls every time")
    pg.text(x + 0.2, y - 0.45, f"DREAM5 network 1: v2.2.0 calls {new['calls']} links in every run;", fontsize=FS_SMALL,
            color=MUTED)
    pg.text(x + 0.2, y - 0.31, f"v2.1.3 calls {min(old['by_seed']):,} to {max(old['by_seed']):,} across five seeds",
            fontsize=FS_SMALL, color=MUTED)
    return dict(share=share, repeat=R.repeat)


def fig2_ladder(pg, R, x, y, w, gap, h):
    """C, top: run time and memory from ten thousand to a million cells."""
    a1, a2 = pg.axes(x, y, w, h), pg.axes(x + w + gap, y, w, h)
    cells = [r["size"][0] for r in R.ladder["new"]]
    assert cells == [r["size"][0] for r in R.ladder["old"]] and cells[-1] == 10 ** 6
    draw = [("old", "time", a1, m_old, OLD, 1.4, "-"), ("new", "time", a1, m_new, NEW, 2.0, "-"),
            ("old", "gpu", a2, m_old, OLD, 1.4, "-"), ("new", "gpu", a2, m_new, NEW, 2.0, "-"),
            ("new", "ram", a2, m_new, NEW, 1.2, (0, (2.5, 1.5)))]
    last = {}
    for run, field, ax, mark, col, lw, dashes in draw:
        v = [r[field] for r in R.ladder[run]]
        ax.plot(cells, v, color=col, lw=lw, ls=dashes, zorder=3); mark(ax, np.array(cells), np.array(v))
        last[run, field] = v[-1]
    for ax in (a1, a2):
        ax.set_xscale("log"); ax.set_xlim(6e3, 1.7e6)
        log_ticks(ax.xaxis, cells, lambda v: "1M" if v >= 1e6 else f"{v / 1e3:.0f}k")
        ax.set_xlabel("Cells (log scale)", labelpad=2)
    a1.set_yscale("log"); a1.set_ylim(3, 500); log_ticks(a1.yaxis, [5, 10, 50, 100, 500])
    a1.set_ylabel("Run time (s, log scale)", labelpad=2)
    a2.set_ylim(0, 9); a2.set_yticks([0, 2, 4, 6, 8]); a2.set_ylabel("Peak memory (GiB)", labelpad=3)
    slower = last["new", "time"] > last["old", "time"]
    for run, col, weight, above in (("new", NEW, "bold", slower), ("old", OLD_TXT, "normal", not slower)):
        a1.annotate(seconds(last[run, "time"]), (cells[-1], last[run, "time"]), xytext=(4, 6 if above else -6),
                    textcoords="offset points", ha="right" if above else "center", va="bottom" if above else "top",
                    fontsize=FS_SMALL, color=col, fontweight=weight)
    for run, field, name in (("new", "ram", "RAM"), ("new", "gpu", "GPU"), ("old", "gpu", "GPU")):
        a2.annotate(f"{name} {last[run, field]:.1f}", (cells[-1], last[run, field]), xytext=(4, 5.5),
                    textcoords="offset points", ha="right", va="bottom", fontsize=FS_SMALL,
                    color=NEW if run == "new" else OLD_TXT, fontweight="bold" if run == "new" else "normal")
    return last


def fig2_wide(pg, R, x, y, w, row_h=0.162):
    """C, middle: every run with more genes, v2.1.3 then v2.2.0, the worse values of v2.2.0 in red."""
    rows = sorted(R.wide["new"], key=lambda s: (s[2], s[0] * s[1]))
    ax = pg.axes(x, y, w, len(rows) * row_h); ax.set_xlim(0, w); ax.set_ylim(len(rows) * row_h, 0); ax.axis("off")
    x_reg, x_ram = 1.07, 2.48
    fmt_c = lambda v: f"{v / 1e6:.2f}M" if v >= 1e6 else (f"{v / 1e3:.0f}k" if v >= 10000 else f"{v:,}")
    cols = [(("Time", "(s)"), "time", 1.44, lambda v: f"{v:.0f}"), (("GPU", "(GiB)"), "gpu", 2.03, lambda v: f"{v:.1f}"),
            (("False", "calls"), "false", 2.97, fmt_c)]
    names = [(0, ("Cells \u00d7", "genes"), "left"), (x_reg, ("Regu-", "lators"), "right"), (x_ram, ("RAM", "(GiB)"), "center")]
    for tx, lines, ha in names + [(cx, lines, "center") for lines, _, cx, _ in cols]:
        for i, line in enumerate(lines):
            ax.text(tx, -0.17 + 0.12 * i, line, ha=ha, va="baseline", fontsize=FS_SMALL, color=MUTED)
    for i, size in enumerate(rows):
        o, n, yy = R.wide["old"][size], R.wide["new"][size], (i + 0.5) * row_h
        put = lambda tx, s, ha, **kw: ax.text(tx, yy, s, ha=ha, va="center_baseline", fontsize=FS_SMALL, **kw)
        put(0, f"{size[0] / 1e3:.0f}k \u00d7 {size[1]:,}", "left"); put(x_reg, f"{size[2]:,}", "right")
        put(x_ram, f"{n['ram']:.1f}", "center", color=NEW, fontweight="bold")
        for _, f, cx, fmt in cols:
            put(cx, "\u2192", "center", color=MUTED)
            put(cx - 0.068, fmt(o[f]), "right", color=OLD_TXT)
            put(cx + 0.068, fmt(n[f]), "left", color=BAD if n[f] > o[f] else NEW, fontweight="bold")
    return ([R.wide["new"][s]["time"] / R.wide["old"][s]["time"] for s in rows],
            max(abs(R.wide["new"][s]["density"] / R.wide["old"][s]["density"] - 1) for s in rows))


def fig2_runtimes(pg, R, x, y, w, row_h):
    """C, bottom: run time on each benchmark, slowest first."""
    order = sorted(R.ids, key=lambda k: -R.v("new", k, "wall_sec"))
    ax = pg.axes(x, y, w, len(order) * row_h)
    ax.set_xscale("log"); ax.set_xlim(0.15, 200); ax.set_ylim(len(order), 0); bare_y(ax); ax.set_yticks([])
    tr = ax.get_yaxis_transform()
    count = {"slower": 0, "faster": 0}
    for i, k in enumerate(order):
        a, b = R.v("old", k, "wall_sec"), R.v("new", k, "wall_sec")
        assert a != b
        change = "slower" if b > a else "faster"
        count[change] += 1
        tone = {"slower": BAD, "faster": NEW}[change]
        close = round(a) == round(b)  # never print two different times alike
        ax.plot([a, b], [i + 0.5] * 2, color=tone, lw=2.2, alpha=0.35, solid_capstyle="butt", zorder=2)
        m_old(ax, a, i + 0.5, s=30); m_new(ax, b, i + 0.5, s=24)
        name = ROW[k].replace(", simulated", "")
        name = name.replace("Network", "DREAM4 net" if k.startswith("dream4") else "DREAM5 net")
        ax.text(-0.07 / w, i + 0.5, name, transform=tr, ha="right", va="center_baseline", fontsize=FS_SMALL)
        for val, off, col, weight in ((a, 0.34, OLD_TXT, "normal"), (b, 0.76, tone, "bold")):
            ax.text(1 + off / w, i + 0.5, f"{val:.{int(close or val < 10)}f}", transform=tr, ha="right",
                    va="center_baseline", fontsize=FS_SMALL, color=col, fontweight=weight)
    for off, name, col in ((0.34, "v2.1.3", OLD_TXT), (0.76, "v2.2.0", NEW)):
        ax.text(1 + off / w, -0.05, name, transform=tr, ha="right", va="bottom", fontsize=FS_SMALL, color=col)
    log_ticks(ax.xaxis, [0.2, 1, 10, 100]); ax.set_xlabel("Run time (s, log scale)", labelpad=2)
    return count


def make_fig2(R):
    pg = Page(8.4, 10.62)
    pg.text(0.12, 0.27, "Calibration, stability and scaling of nomos v2.2.0", fontsize=11.5, fontweight="bold")
    pg.key(0.13, 0.5, [(m_new, "nomos v2.2.0", NEW), (m_old, "nomos v2.1.3", OLD_TXT)])
    rec = {"A": fig2_nulls(pg, R, 0.12, 1.55)}
    x = 5.08
    rec["B"] = fig2_repeat(pg, R, x, 1.5)
    small = dict(fontsize=FS_SMALL, color=MUTED)

    yc = 3.17
    genes, regs, programs = R.ladder_shape
    last = fig2_ladder(pg, R, x + 0.42, yc + 0.66, 1.1, 0.5, 1.08)
    called = {run: [r["false"] for r in rows] for run, rows in R.ladder.items()}
    ratio = [n["time"] / o["time"] for o, n in zip(R.ladder["old"], R.ladder["new"])]
    assert not any(called["new"]) and min(called["old"]) > 0 and min(ratio) > 1, "title of panel C no longer holds"
    pg.title(x, yc, "C", f"No false calls, at {min(ratio):.1f} to {max(ratio):.1f} times the run time")
    pg.text(x + 0.2, yc + 0.17, f"Null data, {programs} shared programs, {genes:,} genes, {regs} regulators,", **small)
    pg.text(x + 0.2, yc + 0.31, f"one {R.gpu} GPU; v2.1.3 is faster but called {min(called['old']):,} to {max(called['old']):,} links", **small)

    yw = yc + 2.4
    wide, density = fig2_wide(pg, R, x + 0.02, yw + 0.52, 3.2)
    assert min(wide) > 1 and not any(r["false"] for r in R.wide["new"].values())
    pg.text(x + 0.02, yw, f"More genes: {min(wide):.1f} to {max(wide):.0f} times as long (v2.1.3 \u2192 v2.2.0; red: worse).", **small)
    pg.text(x + 0.02, yw + 0.14, "Same generator across versions; RAM column shows v2.2.0 host peak.", **small)

    yd = yw + 1.72
    count = fig2_runtimes(pg, R, x + 1.27, yd + 0.42, 1.12, 0.152)
    total = {run: sum(R.v(run, k, "wall_sec") for k in R.ids) for run in RUN}
    gib = {run: getattr(R, run)["peak_vram_gib"] for run in RUN}
    pg.text(x + 0.02, yd, f"The {len(R.ids)} benchmarks: {total['old']:.0f} \u2192 {total['new']:.0f} s in all, {count['faster']} faster, "
            f"{count['slower']} slower (red);", **small)
    pg.text(x + 0.02, yd + 0.14, f"peak GPU memory {gib['old']:.1f} \u2192 {gib['new']:.1f} GiB", **small)
    rec["C"] = dict(last=last, ratio=ratio, wide=wide, density=density, total=total, gib=gib, count=count, called=called)
    return pg.fig, rec


# ---------------------------------------------------------------- main

FIGS = {"fig1_nomos_benchmark_plate": make_fig1, "fig2_nomos_scaling_calibration": make_fig2}


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--provenance", type=Path, default=here / "figures_v220_provenance.json",
                    help="benchmark results JSON (default: figures_v220_provenance.json beside this script)")
    ap.add_argument("--out-dir", type=Path, default=here, help="where to write the plates (default: beside this script)")
    a = ap.parse_args()
    set_style()
    R = Results(a.provenance)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for name, make in FIGS.items():
        fig, _ = make(R)
        fig.savefig(a.out_dir / f"{name}.png", dpi=300)
        fig.savefig(a.out_dir / f"{name}.pdf", metadata={"CreationDate": None})
        plt.close(fig)
        print(f"wrote {name}.png and {name}.pdf")


if __name__ == "__main__":
    main()
