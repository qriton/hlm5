#!/usr/bin/env python3
"""make_figures.py -- publication figures for the HLM5 paper (in-repo, portable).

Builds all data figures with one shared camera-ready style (serif + cm math,
9pt base / 8pt ticks / 8pt annotations at final print width, no in-figure
titles, bold (a)/(b) panel tags, neutral-ink annotations, thin spines).

Every number is read from a results/ artifact. Paths come from ``hlm5.io``
(``RESULTS_DIR`` for inputs, ``FIGURES_DIR`` for the design-size PDFs, and
``FIGURES_DIR/_preview`` for 200-dpi PNG previews of the same basename). The
figures are drawn at their final print size so LaTeX includes them at scale
1.00 and the fonts print at exactly 9pt/8pt.

Deterministic: the ``Agg`` backend and a fixed RNG ``SEED`` for the only
stochastic element (the multi-key strip-plot jitter).

  figure                     design size     input artifact(s)
  -------------------------- --------------- ---------------------------------
  fig-reachability-geometry  6.4 x 2.60 in   betastar.json, cert_envelope_synth.json
  fig-betastar               3.9 x 3.00 in   betastar.json
  fig-envelope-multikey      6.2 x 2.20 in   cert_envelope_multikey.json
  fig-certdosed              6.2 x 3.55 in   hlm5_1b_faithful_certdosed.json
  fig-certpredict            4.5 x 2.85 in   cert_counterfact_gpt2xl.jsonl,
                                             editors_counterfact_gpt2xl.jsonl
  fig-head-geometry          4.7 x 2.60 in   headgeom_metrics.json
  fig-notax-delta            3.8 x 2.55 in   g2a_no_tax.json, g3a_no_tax.json,
                                             notax_params.json
  fig-gate-selectivity       6.4 x 2.40 in   gate_roc.json
  fig-frontier               5.5 x 3.20 in   gpt2_table1_v2.json, rome_gpt2.json,
                                             rome_easyedit_gpt2.json

Run:  python scripts/make_figures.py     (repo root, CPU-only, no network)
"""
# ruff: noqa: E402 -- direct script execution bootstraps the repository root.

import json
import math
import sys
from pathlib import Path

REPO_ROOT_BOOTSTRAP = Path(__file__).resolve().parents[1]
if str(REPO_ROOT_BOOTSTRAP) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_BOOTSTRAP))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hlm5.io import RESULTS_DIR, FIGURES_DIR

PREVIEW_DIR = FIGURES_DIR / "_preview"

# ---- house palette (data ink only; all text is neutral INK) ------------------
TEAL = "#2E6F6A"    # primary series
STEEL = "#5B7C99"   # secondary
NAVY = "#1F3A5F"    # emphasis / dark
BRICK = "#A93C2E"   # reference lines / negative
GREY = "#8A8F94"    # de-emphasized marks
INK = "#222222"     # all annotation text

ANN = 8.0           # annotation font size (pt, at final print width)


def _upper_bound(row):
    """Read legacy string infinity and refreshed JSON-null as unbounded U."""
    value = row.get("U")
    return math.inf if value is None or isinstance(value, str) else float(value)


SEED = 20260703


# ==============================================================================
# shared academic style
# ==============================================================================
def style_rc():
    """One rcParams dict used by every figure. Figures are designed at their
    final print width, so these sizes are the printed sizes: 9pt base/labels,
    8pt ticks, serif + Computer Modern mathtext."""
    return {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 9.0,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,          # enabled per-axis where it aids reading
        "grid.color": "#b0b6bb",
        "grid.alpha": 0.4,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.7,
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "text.color": INK,
        "axes.labelcolor": INK,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }


def _panel_tag(ax, label):
    """Compact bold panel tag at the top-left corner of a panel (neutral ink)."""
    ax.text(0.0, 1.02, label, transform=ax.transAxes, fontsize=9,
            fontweight="bold", color=INK, ha="left", va="bottom")


def _load(name):
    with open(RESULTS_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def _load_jsonl(name):
    rows = []
    with open(RESULTS_DIR / name, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _finish(fig, stem):
    """Save at the exact design size (no bbox crop) so the PDF's physical
    width equals the width the paper includes it at -- fonts then print at
    exactly 9pt/8pt. A 200-dpi PNG preview of the same basename is written to
    FIGURES_DIR/_preview for eyeballing."""
    pdf = FIGURES_DIR / f"{stem}.pdf"
    png = PREVIEW_DIR / f"{stem}.png"
    fig.savefig(
        pdf,
        metadata={
            "Creator": "HLM5 make_figures.py",
            "Producer": "Matplotlib",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    fig.savefig(png, dpi=200, metadata={"Software": "HLM5 make_figures.py"})
    plt.close(fig)
    print(f"wrote {pdf}")
    print(f"wrote {png}")
    return pdf


# ==============================================================================
# FIGURE -- reachability geometry (two panels)     print width 6.4in
# ==============================================================================
def fig_reachability_geometry():
    """Choose the median-width finite interval, then use an archived hard blocker."""
    bs = _load("betastar.json")
    archive = _load("cert_envelope_synth.json")["envelope"]["per_target"]
    finite = sorted((r for r in bs["per_target"] if r["U"] is not None),
                    key=lambda r: (r["U"]-r["L"], r["target_id"]))
    chosen = finite[len(finite)//2]
    reach = next(r for r in archive if r["target_id"] == chosen["target_id"])
    lo, hi, best = chosen["L"], chosen["U"], chosen["beta_star"]
    reject = next(r for r in archive if r["token"] == " that")
    a, b = reject["blocker_a"], reject["blocker_b"]
    if not (reach["L"] == lo < best < hi == reach["U"] and a < 0 and b < 0):
        raise ValueError("Invalid reachability example")
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.4, 2.60))
    for ax in (left, right):
        ax.set_xlim(0, 60)
        ax.set_xticks(range(0,61,10))
        ax.set_xlabel(r"Effective strength $\beta_{\rm eff}$")
    left.set_ylim(0, 1)
    left.set_yticks([])
    left.spines["left"].set_visible(False)
    left.axvspan(lo, hi, ymin=.16, ymax=.86, color=TEAL, alpha=.10)
    left.hlines(.48, 0, 60, color=GREY, lw=.9)
    left.hlines(.48, lo, hi, color=TEAL, lw=3)
    left.plot([lo,hi],[.48,.48],"o",ms=6,mfc="white",mec=TEAL,mew=1.3)
    left.plot(best,.48,"o",color=NAVY,ms=6,mec="white")
    for x, label in ((lo, "L"), (hi, "U")):
        left.text(x, .34, rf"$ {label}={x:.2f}$", ha="center", fontsize=ANN)
    left.text((lo+hi)/2,.72,"Target ranks first",color=TEAL,fontsize=ANN,ha="center")
    left.text(best,.56,rf"$\beta^\star={best:.2f}$",fontsize=ANN,ha="center",color=NAVY)
    _panel_tag(left, '(a)  Target “'+reach["token"].strip()+'”')
    x = np.array([0.,60.])
    right.axhline(0,color=GREY,lw=.8)
    right.plot(x,a+x*b,color=BRICK,lw=1.7)
    right.plot(0,a,"o",ms=5,color=BRICK,clip_on=False)
    right.set_ylim(-4.2,.35)
    right.set_yticks([-4,-3,-2,-1,0])
    right.grid(True,axis="y")
    right.set_ylabel("Margin over comma (logits)")
    right.text(4,-3.6,"Comma always ranks\nabove the target",fontsize=ANN,
               va="bottom",ha="left",color=BRICK)
    _panel_tag(right, '(b)  Target “'+reject["token"].strip()+'”')
    fig.subplots_adjust(left=.04, right=.97, top=.86, bottom=.23,wspace=.35)
    return _finish(fig,"fig-reachability-geometry")


def fig_betastar():
    """Empirical cumulative distributions for the exact same reachable targets."""
    rows = _load("betastar.json")["per_target"]
    fig, ax = plt.subplots(figsize=(3.9,3.0))
    y = np.arange(1,len(rows)+1)/len(rows)
    for field,col,style,where,label in [
        ("worst_margin_heuristic",STEEL,"--",(.20,.83),"Heuristic"),
        ("worst_margin_beta_star",TEAL,"-",(.58,.27),"Grid search")]:
        x = np.sort([r[field] for r in rows])
        med = np.median(x)
        ax.step(x,y,where="post",color=col,lw=1.6,ls=style,zorder=3)
        ax.plot(med,.5,"o",color=col,ms=5,mec="white",mew=.7,zorder=4)
        ax.text(*where,f"{label}\nMedian {med:.2f}",color=col,fontsize=ANN,
                transform=ax.transAxes,ha="left",va="center")
    ax.axhline(.5,ls=":",color=GREY,lw=.85)
    ax.set_ylim(-.03,1.04)
    ax.set_xlim(-2,48)
    ax.set_yticks([0,.25,.5,.75,1],["0%","25%","50%","75%","100%"])
    ax.set_ylabel("Targets at or below margin")
    ax.set_xlabel("Worst competitor margin (logits)")
    ax.grid(True,axis="x")
    fig.tight_layout()
    return _finish(fig,"fig-betastar")


def fig_envelope_multikey():
    mk = _load("cert_envelope_multikey.json")
    keys = mk["keys"]
    agg = mk["aggregates"]["reachable_fraction"]
    mean, std = agg["mean"], agg["std"]                 # 0.7938, 0.0221

    rows = {"novel": 2, "real": 1, "generic": 0}
    row_names = {2: "novel entities", 1: "real entities", 0: "generic prefixes"}

    rng = np.random.default_rng(SEED)

    fig, ax = plt.subplots(figsize=(6.2, 2.20))

    ax.axvspan(mean - std, mean + std, color=STEEL, alpha=0.18, zorder=1)
    ax.plot([mean, mean], [-0.5, 2.42], color=TEAL, lw=1.2, ls="--", zorder=2)
    ax.text(mean, 2.52, rf"mean {mean:.3f} $\pm$ {std:.3f} (1 s.d.)",
            color=INK, fontsize=ANN, ha="center", va="bottom")

    ref = None
    for k in keys:
        y0 = rows[k["category"]]
        if k["is_original_key"]:
            ref = (k["reachable_fraction"], y0)
            continue
        jitter = rng.uniform(-0.18, 0.18)
        ax.plot(k["reachable_fraction"], y0 + jitter, "o", color=TEAL,
                ms=4.8, mec="white", mew=0.5, alpha=0.88, zorder=3)

    # reference key: navy diamond at row centre, labelled directly
    ax.plot(ref[0], ref[1], "D", color=NAVY, ms=6.5, mec="white", mew=0.7,
            zorder=5)
    ax.annotate(f"reference key {ref[0]:.3f}",
                xy=(ref[0], ref[1] - 0.07), xytext=(ref[0] - 0.0145, 1.46),
                color=INK, fontsize=ANN, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8,
                                shrinkA=3, shrinkB=2))

    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels([row_names[0], row_names[1], row_names[2]])
    ax.set_ylim(-0.5, 2.85)
    ax.set_xlim(0.725, 0.865)
    ax.set_xlabel("reachable fraction of target pool (1200 tokens per key)")
    ax.grid(True, axis="x")

    fig.tight_layout()
    return _finish(fig, "fig-envelope-multikey")


# ==============================================================================
# FIGURE -- per-fact certified dose windows          print width 6.2in
# ==============================================================================
def fig_certdosed():
    """Link the three measured outcomes to individual facts in the appendix."""
    cd = _load("hlm5_1b_faithful_certdosed.json")
    boost = cd["arms"]["global_repro"]["boost"]
    facts = sorted(cd["per_fact"],key=lambda r:r["i"])
    fig,(ax,matrix)=plt.subplots(2,1,figsize=(6.2,3.55),sharex=True,
                                 gridspec_kw={"height_ratios":[2.25,1]})
    cap=125.
    for i,r in enumerate(facts,1):
        if r["reachable"]:
            u=_upper_bound(r)
            ax.vlines(i,r["L"],min(cap,u),color=TEAL,lw=1.55)
            ax.plot(i,r["L"],"_",color=TEAL,ms=6)
            ax.plot(i,min(u,cap),"^" if u>cap else "_",color=TEAL,ms=5)
            ax.plot(i,r["beta_star"],"o",color=NAVY,ms=5.5,mec="white",mew=.6)
        else:
            ax.axvspan(i-.40,i+.40,color="#eff1f3",zorder=-1)
            if r["rescued"]:
                ax.plot(i,r["beta_star_synth"],"D",color=BRICK,ms=5.5,mec="white",mew=.6)
    ax.axhline(boost,color=BRICK,lw=1,ls="--")
    ax.text(.71,boost+2,f"Common strength {boost:g}",ha="left",va="bottom",
            fontsize=ANN,color=BRICK,bbox=dict(facecolor="white",edgecolor="none",pad=.7))
    ax.set_ylim(-6,132)
    ax.set_yticks([0,25,50,75,100,125])
    ax.set_ylabel(r"Edit strength $\beta$")
    ax.grid(True,axis="y")
    ax.tick_params(axis="x",bottom=False,labelbottom=False)
    for m,c,t in (("o",NAVY,"Individual strength"),("D",BRICK,"Synthesis rescue"),
                  ("^",TEAL,"Upper limit above 125")):
        ax.plot([],[],m,color=c,ms=4.5,label=t)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.005),ncol=3,fontsize=7.6,
              handlelength=.65,columnspacing=1.35)
    series=[("Common","flip_global"),("Individual","flip_cert_naive"),
            ("+ Synthesis","flip_cert_synth")]
    for j,(label,key) in enumerate(series):
        wins=[r[key] for r in facts]
        for i,win in enumerate(wins,1):
            matrix.plot(i,j,"o" if win else "x",ms=5.3,mew=1.25,color=TEAL if win else BRICK)
        matrix.text(1.015,j,f"{sum(wins)}/{len(wins)}",ha="left",va="center",
                    transform=matrix.get_yaxis_transform(),fontsize=ANN,fontweight="bold")
    matrix.set_yticks(range(3),[x[0] for x in series])
    matrix.set_ylim(2.5,-.5)
    matrix.set_xticks(range(1,1+len(facts)))
    matrix.set_xlim(.5,len(facts)+.5)
    matrix.set_xlabel("Fact number in Appendix D")
    matrix.tick_params(axis="y",length=0,pad=6)
    matrix.spines["left"].set_visible(False)
    fig.subplots_adjust(left=.164,right=.925,bottom=.155,top=.893,hspace=.095)
    return _finish(fig, "fig-certdosed")


def fig_certpredict():
    cert = {}
    for r in _load_jsonl("cert_counterfact_gpt2xl.jsonl"):
        if r.get("L") is not None:
            cert[r["case_id"]] = r["L"]

    editors = ("ROME", "FT", "GRACE")
    para = {e: {} for e in editors}
    for r in _load_jsonl("editors_counterfact_gpt2xl.jsonl"):
        e = r.get("editor")
        if e not in para or "error" in r or r.get("paraphrase_argmax") is None:
            continue
        para[e][r["case_id"]] = r["paraphrase_argmax"]

    shared = sorted(set(cert) & set.intersection(
        *[set(para[e]) for e in editors]))
    shared.sort(key=lambda c: (cert[c], c))            # easiest -> hardest
    n = len(shared)
    quart = [shared[i * n // 4:(i + 1) * n // 4] for i in range(4)]
    n_q = len(quart[0])

    means = {e: [float(np.mean([para[e][c] for c in q])) for q in quart]
             for e in editors}

    style = {
        "ROME": dict(color=TEAL, marker="o", ls="-"),
        "FT": dict(color=STEEL, marker="s", ls="--"),
        "GRACE": dict(color=NAVY, marker="^", ls=":"),
    }
    label_y = {"ROME": means["ROME"][3], "FT": 0.085, "GRACE": -0.005}

    fig, ax = plt.subplots(figsize=(4.5, 2.85))
    qx = [1, 2, 3, 4]
    for e in editors:
        st = style[e]
        ax.plot(qx, means[e], lw=1.7, ms=5.5, mec="white", mew=0.6, **st)
        ax.text(4.14, label_y[e], e, color=INK, fontsize=ANN,
                ha="left", va="center")

    ax.text(0.97, 0.955, rf"$n = {n_q}$ per quartile per editor",
            transform=ax.transAxes, color=INK, fontsize=ANN,
            ha="right", va="top")

    ax.set_xticks(qx)
    ax.set_xticklabels(["Q1\neasiest", "Q2", "Q3", "Q4\nhardest"])
    ax.set_xlim(0.72, 4.75)
    ax.set_ylim(-0.04, 0.92)
    ax.set_yticks(np.arange(0, 0.91, 0.2))
    ax.set_xlabel(r"quartile of pre-edit certificate difficulty $L$")
    ax.set_ylabel("paraphrase success (argmax)")
    ax.grid(True, axis="y")

    fig.tight_layout()
    return _finish(fig, "fig-certpredict")


# ==============================================================================
# FIGURE -- head-reachability by norm decile          print width 4.7in
# ==============================================================================
def fig_head_geometry():
    hg = _load("headgeom_metrics.json")["head_geometry"]
    vals = [100.0 * v for v in hg["reachable_by_norm_decile_lowtohigh"]]
    overall = 100.0 * hg["reachable_fraction"]           # 10.27

    deciles = np.arange(1, 11)

    fig, ax = plt.subplots(figsize=(4.7, 2.60))

    ax.bar(deciles, vals, width=0.72, color=TEAL, zorder=3)
    for d, v in zip(deciles, vals):
        ax.text(d, v + 0.6, f"{v:.1f}", color=INK, fontsize=ANN,
                ha="center", va="bottom")

    ax.axhline(overall, color=BRICK, lw=1.2, ls="--", zorder=2)
    ax.text(5.5, overall + 1.1, f"overall {overall:.2f}%", color=INK,
            fontsize=ANN, ha="center", va="bottom")

    ax.set_xticks(deciles)
    ax.set_xlim(0.35, 10.65)
    ax.set_ylim(0, 34)
    ax.set_yticks(np.arange(0, 31, 10))
    ax.set_xlabel(r"output-embedding norm decile (low $\rightarrow$ high)")
    ax.set_ylabel("head-reachable fraction (%)")
    ax.grid(True, axis="y")

    fig.tight_layout()
    return _finish(fig, "fig-head-geometry")


# ==============================================================================
# FIGURE -- signed co-training perplexity delta       print width 3.8in
#
# ppl delta = (hybrid - baseline) / baseline * 100, per scale, read from the
# G2a/G3a no-tax artifacts (cross-checked against notax_params.json val_ppl).
# Only the two observed differences are plotted.
# 136M: +0.018% (hybrid marginally worse); 1B: -0.116% (hybrid better).
# ==============================================================================
def fig_notax_delta():
    g2 = _load("g2a_no_tax.json")
    g3 = _load("g3a_no_tax.json")

    def pct(d):
        return (d["hybrid_val_ppl"] - d["baseline_val_ppl"]) \
            / d["baseline_val_ppl"] * 100.0

    scales = ["136M", "1B"]
    deltas = [pct(g2), pct(g3)]                          # +0.0184, -0.1158

    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(3.8, 2.55))

    ax.axhline(0, color="black", lw=0.8, zorder=3)

    for xi, d in zip(x, deltas):
        c = BRICK if d > 0 else TEAL          # positive = slight regression
        ax.plot([xi, xi], [0, d], color=c, lw=2.2, solid_capstyle="round",
                zorder=4)
        ax.plot(xi, d, "o", color=c, ms=8.0, mec="white", mew=0.8, zorder=5)
        va = "bottom" if d > 0 else "top"
        off = 0.012 if d > 0 else -0.012
        ax.text(xi, d + off, f"{d:+.3f}%".replace("-", "−"),
                color=INK, fontsize=ANN, ha="center", va=va, zorder=6)

    ax.text(.95,.94,"One seed per scale",transform=ax.transAxes,
            color=INK,fontsize=ANN,ha="right",va="top")

    ax.set_xticks(x)
    ax.set_xticklabels(scales)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-0.16, 0.16)
    ax.set_yticks([-0.12, -0.06, 0.0, 0.06, 0.12])
    ax.set_ylabel("co-training $\\Delta$PPL (%)")
    ax.set_xlabel("model scale")
    ax.grid(True, axis="y")

    fig.tight_layout()
    return _finish(fig, "fig-notax-delta")


# ==============================================================================
# FIGURE -- gate selectivity (two panels)             print width 6.4in
# ==============================================================================
def fig_gate_selectivity():
    """Figure 7 uses the original category counts and discrete test settings."""
    gr = _load("gate_roc.json")
    stats = gr["category_stats"]
    rates = gr["fire_rate_by_tau"]
    # Preserve the archived field name. All eight generic prompts entered ZCA.
    cats = [("Exact keys", "exact_key"), ("Paraphrases", "paraphrase"),
            ("Other relations", "other_relation"), ("Typos", "typo"),
            ("Calibration text", "random_heldout")]
    keys = [k for _, k in cats]
    n = [stats[k]["n"] for k in keys]
    n_off = sum(n[1:])
    tau = sorted(rates["exact_key"], key=float)
    if any(set(rates[k]) != set(tau) for k in keys):
        raise ValueError("Categories have different tested thresholds")
    exact = [rates["exact_key"][t] for t in tau]
    other = [sum(stats[k]["n"] * rates[k][t] for k in keys[1:]) / n_off
             for t in tau]
    # One row per category, one pair of unconnected markers per tested value.
    fig, (counts, fire) = plt.subplots(1, 2, figsize=(6.4, 2.40),
                                      gridspec_kw={"width_ratios": [0.87, 1.13]})
    y = np.arange(len(cats))[::-1]
    counts.barh(y, n, height=.54, color=[TEAL] + [STEEL]*3 + [GREY], zorder=2)
    for at, amount in zip(y, n):
        counts.text(amount+1, at, str(amount), ha="left", va="center", fontsize=ANN)
    counts.set_yticks(y, [name for name, _ in cats])
    counts.set_xticks([0, 10, 20, 30, 40])
    counts.set_xlim(0, 43)
    counts.set_xlabel("Number of prompts")
    counts.grid(True, axis="x")
    _panel_tag(counts, "(a)")

    tested = list(map(float, tau))
    fire.axvline(.95, color=GREY, ls="--", lw=.9, zorder=1)
    fire.scatter(tested, exact, color=TEAL, marker="o", s=21, zorder=4)
    fire.scatter(tested, other, color=BRICK, marker="s", s=17, zorder=4)
    fire.text(.48, .85, f"Exact keys  (n = {n[0]})", ha="center",
              va="center", fontsize=ANN, color=TEAL)
    fire.text(.48, .15, f"Other prompts  (n = {n_off})", ha="center",
              va="center", fontsize=ANN, color=BRICK)
    fire.text(.92, .50, "Deployed", rotation=90, ha="right", va="center", fontsize=ANN)
    fire.set_xlim(.00, 1.0)
    fire.set_ylim(-.085, 1.085)
    # Stagger the two closest tick labels without changing the horizontal scale.
    fire.set_xticks(tested, [("\n" if t == .10 else "") + f"{t:.2f}"
                             for t in tested], fontsize=7.5)
    fire.set_yticks([0, .5, 1], ["0%", "50%", "100%"])
    fire.set_xlabel("Tested threshold")
    fire.set_ylabel("Activation rate")
    fire.grid(True, axis="y")
    _panel_tag(fire, "(b)")
    fig.subplots_adjust(left=.18, right=.985, bottom=.31, top=.88, wspace=.66)
    return _finish(fig, "fig-gate-selectivity")


# ==============================================================================
# FIGURE -- edit-quality frontier (generalization x locality)  print width 5.5in
#
# Every method occupies the paraphrase-generalization / locality plane; the
# upper-right corner (high generalization AND high locality) stays empty -- each
# method trades one for the other. 95% bootstrap CI whiskers on both axes where
# the artifact stores them (the five gpt2_table1_v2 methods); the two ROME
# points store means only.
# ==============================================================================
def fig_frontier():
    t1 = _load("gpt2_table1_v2.json")["summary"]

    def triplet(m, k):
        v = t1[m][k]
        return v[0], v[1], v[2]           # mean, ci_lo, ci_hi

    # method -> (gen mean, gen lo, gen hi, loc mean, loc lo, loc hi | None)
    pts = {}
    for m in t1:
        gm, glo, ghi = triplet(m, "gen")
        lm, llo, lhi = triplet(m, "loc")
        pts[m] = (gm, glo, ghi, lm, llo, lhi)

    rome = _load("rome_gpt2.json")
    rome_ee = _load("rome_easyedit_gpt2.json")
    pts["ROME"] = (rome["generalization"], None, None,
                   rome["locality"], None, None)
    pts["ROME (EasyEdit)"] = (rome_ee["generalization"], None, None,
                              rome_ee["locality"], None, None)

    display = {
        "HLM5": "HLM5", "LogitBias": "logit-bias", "FT-full": "FT-full",
        "FT-L": "FT-L", "RAG": "RAG (eff 0.67)", "ROME": "ROME (18)",
        "ROME (EasyEdit)": "EasyEdit\nROME (12)",
    }
    # per-method label placement: (dx, dy, ha, va) -- offsets keep labels off
    # their own CI whiskers and off neighbouring points.
    lab = {
        "HLM5": (0.0, 0.030, "center", "bottom"),
        "LogitBias": (0.0, 0.032, "center", "bottom"),
        "FT-full": (0.0, 0.055, "center", "bottom"),
        "FT-L": (0.0, -0.062, "center", "top"),
        "RAG": (0.0, 0.050, "center", "bottom"),
        "ROME": (-0.018, 0.0, "right", "center"),
        "ROME (EasyEdit)": (0.005, -0.06, "center", "top"),
    }
    emphasis = "HLM5"

    fig, ax = plt.subplots(figsize=(5.5, 3.20))

    for m, (gm, glo, ghi, lm, llo, lhi) in pts.items():
        is_hero = (m == emphasis)
        col = NAVY if is_hero else TEAL
        ms = 9.5 if is_hero else 7.0
        if glo is not None:
            ax.errorbar(gm, lm,
                        xerr=[[gm - glo], [ghi - gm]],
                        yerr=[[lm - llo], [lhi - lm]],
                        fmt="none", ecolor=GREY, elinewidth=0.9,
                        capsize=2.2, capthick=0.9, zorder=3)
        ax.plot(gm, lm, "D" if m.startswith("ROME") else "o", color=col, ms=ms, mec="white", mew=0.9,
                zorder=5 if is_hero else 4)
        dx, dy, ha, va = lab[m]
        fw = "bold" if is_hero else "normal"
        ax.text(gm + dx, lm + dy, display[m], color=INK, fontsize=ANN,
                ha=ha, va=va, fontweight=fw, zorder=6)

    ax.text(.975,.993,"GPT-2 (124M)",transform=ax.transAxes,ha="right",
            va="top",color=INK,fontsize=ANN)

    ax.set_xlim(0.15, 1.08)
    ax.set_ylim(0.0, 1.10)
    ax.set_xticks(np.arange(0.2, 1.01, 0.2))
    ax.set_yticks(np.arange(0.0, 1.01, 0.2))
    ax.set_xlabel("paraphrase generalization")
    ax.set_ylabel("locality (specificity)")
    ax.grid(True, axis="both")

    fig.tight_layout()
    return _finish(fig, "fig-frontier")


# ==============================================================================
def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(style_rc()):
        fig_reachability_geometry()
        fig_betastar()
        fig_envelope_multikey()
        fig_certdosed()
        fig_certpredict()
        fig_head_geometry()
        fig_notax_delta()
        fig_gate_selectivity()
        fig_frontier()


if __name__ == "__main__":
    main()
