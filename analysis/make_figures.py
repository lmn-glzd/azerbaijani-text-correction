"""Figures for the v2 manuscript (IEEE Access).

Reads only archive_metrics_paper_views.csv (the paper's metric view) and writes
PDF/SVG/PNG to figures/. No value is typed by hand except the split sizes in the
data-flow diagram, which are taken verbatim from main.tex (Tables on the datasets).

Run:  python make_figures_v2.py
"""
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--csv", default=str(HERE.parent / "results" / "archive_metrics_paper_views.csv"))
_ap.add_argument("--out", default=str(HERE.parent / "results" / "figures"))
_ap.add_argument("--paper", action="store_true", help="no in-figure footnotes (captions carry them); only paper figures")
_ap.add_argument("--boot", default=None, help="paired_bootstrap_holm.csv; adds the bootstrap figure")
_ARGS = _ap.parse_args()
CSV = Path(_ARGS.csv)
OUT = Path(_ARGS.out)
PAPER = _ARGS.paper


def footnote(fig, *a, **k):
    """Explanatory note under a figure; omitted in --paper mode, where the caption holds it."""
    if not PAPER:
        fig.text(*a, **k)


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,      # editable text in PDF
    "ps.fonttype": 42,
    "svg.fonttype": "none",  # text stays text in SVG
    "savefig.facecolor": "white",
})

# Okabe-Ito colours; each condition also has its own marker shape and fill.
C_ZS, C_DEF, C_SRC = "#D55E00", "#0072B2", "#009E73"
GREY, INK, MUTED = "#BBBBBB", "#222222", "#555555"

# Display order: family, then size as named in the result files.
ORDER = [
    ("Llama 3.2", ["Llama3.2-1B", "Llama3.2-3B"]),
    ("Qwen3.5", ["Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B",
                 "Qwen3.5-27B", "Qwen3.5-35B"]),
    ("Gemma4", ["Gemma4-E2B", "Gemma4-E4B", "Gemma4-12B", "Gemma4-26B",
                "Gemma4-31B"]),
]
SRC_LABEL = {"facebook": "Facebook", "asr": "YouTube ASR"}


def load():
    """Return {(source, model, condition): row}; condition in zs/default/source."""
    data, input_cer, n = {}, {}, {}
    with open(CSV, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            src = r["Dataset"]
            run = r["Run"]
            if r["Prompt"] == "zero-shot":
                model = re.sub(r"^(asr|facebook)-test-", "", run)
                cond = "zs"
            else:
                m = re.match(r"eval-(.+)-(asr|facebook)-(default|asr|facebook)$", run)
                model, cond = m.group(1), ("default" if m.group(3) == "default" else "source")
            model = model.replace("Llama-3.2", "Llama3.2")  # unify spelling across file sets
            data[(src, model, cond)] = {
                "cer": float(r["CER"]), "wer": float(r["WER"]),
                "exact": float(r["ExactRate"]), "improved": float(r["ImprovedRate"]),
                "worsened": float(r["WorsenedRate"]),
                "preserved": float(r["UnchangedPreservation"]),
            }
            input_cer.setdefault(src, set()).add(float(r["InputCER"]))
            n.setdefault(src, set()).add(int(r["N"]))
    for d in (input_cer, n):
        for k, v in d.items():
            assert len(v) == 1, f"inconsistent per-source value for {k}: {v}"
            d[k] = v.pop()
    assert sum(1 for k in data if k[2] == "zs") == 26
    assert sum(1 for k in data if k[2] != "zs") in (48, 52)
    return data, input_cer, n


def rows():
    """y positions with a gap between families; returns list of (y, model) and family spans."""
    y, out, spans = 0.0, [], []
    for fam, models in ORDER:
        start = y
        for mdl in models:
            out.append((y, mdl))
            y += 1
        spans.append((fam, start, y - 1))
        y += 0.8
    return out, spans


def short(model):
    return model.split("-", 1)[1]


def model_axis(ax, ylist, spans, show_labels):
    if show_labels:  # axes share y, so set ticks once and only hide them on the right panel
        ax.set_yticks([y for y, _ in ylist])
        ax.set_yticklabels([short(m) for _, m in ylist])
        ax.set_ylim(max(y for y, _ in ylist) + 0.7, -0.7)
        for fam, a, b in spans:
            ax.annotate(fam, xy=(0, (a + b) / 2), xycoords=("axes fraction", "data"),
                        xytext=(-30, 0), textcoords="offset points", rotation=90,
                        ha="center", va="center", fontsize=7.5, fontweight="bold", color=INK)
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.tick_params(axis="y", length=0)
    for fam, a, b in spans[1:]:
        ax.axhline(a - 0.9, color="#DDDDDD", lw=0.6, zorder=0)


def log_x(ax, lo, hi):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [t for t in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10) if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.grid(axis="x", which="major", color="#E5E5E5", lw=0.5, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


MARK = {
    "zs": dict(marker="o", color=C_ZS, mfc="white", mew=1.1, ms=4.6, label="Zero-shot"),
    "default": dict(marker="s", color=C_DEF, mfc=C_DEF, mew=0.6, mec="white", ms=4.6,
                    label="Fine-tuned, default prompt"),
    "source": dict(marker="^", color=C_SRC, mfc=C_SRC, mew=0.6, mec="white", ms=5.4,
                   label="Fine-tuned, source-specific prompt"),
}
OFFSET = {"zs": -0.22, "default": 0.0, "source": 0.22}


def fig_main(data, input_cer, n):
    ylist, spans = rows()
    lo, hi = 0.01, 20
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.9), sharey=True)
    for i, (ax, src) in enumerate(zip(axes, ("facebook", "asr"))):
        for y, mdl in ylist:
            for cond in ("zs", "default", "source"):
                rec = data.get((src, mdl, cond))
                if rec is None:
                    continue
                st = {k: v for k, v in MARK[cond].items() if k != "label"}
                ax.plot(rec["cer"], y + OFFSET[cond], ls="none", zorder=3, **st)
        ax.axvline(input_cer[src], color=MUTED, ls=(0, (4, 2)), lw=0.9, zorder=2)
        ax.annotate(f"unchanged input\nCER = {input_cer[src]:.4f}", xy=(input_cer[src], 0),
                    xycoords=("data", "axes fraction"), xytext=(3, 3),
                    textcoords="offset points", fontsize=6.5, color=MUTED, va="bottom")
        log_x(ax, lo, hi)
        model_axis(ax, ylist, spans, show_labels=(i == 0))
        ax.set_title(f"({'ab'[i]}) {SRC_LABEL[src]} test set (n = {n[src]:,})", loc="left")
        ax.set_xlabel("CER (log scale; lower is better)")
    handles = [Line2D([], [], ls="none", **{k: v for k, v in MARK[c].items()})
               for c in ("zs", "default", "source")]
    handles.append(Line2D([], [], color=MUTED, ls=(0, (4, 2)), lw=0.9,
                          label="Unchanged input (no correction)"))
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.07), handletextpad=0.4, columnspacing=1.4)
    footnote(fig, 0.0, -0.035,
             "Protocol note: zero-shot runs used vLLM 0.24.0 with a 2,048-token maximum model "
             "length; fine-tuned runs used vLLM 0.28.0 with 1,024 tokens. Zero-shot and fine-tuned\n"
             "points are therefore not a runtime-controlled comparison. Gemma4-26B and Qwen3.5-35B "
             "have no fine-tuned default-prompt run. Facebook: raw text; ASR: normalized view.",
             fontsize=6.3, color=MUTED, ha="left", va="top")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_v2_cer_overview")


def fig_prompt(data, input_cer, n):
    paired = [(y, m) for y, m in rows()[0]
              if all((s, m, c) in data for s in ("facebook", "asr") for c in ("default", "source"))]
    # re-index without gaps inside families, keep family gaps
    ylist, spans, y = [], [], 0.0
    for fam, models in ORDER:
        keep = [m for _, m in paired if m in models]
        start = y
        for m in keep:
            ylist.append((y, m))
            y += 1
        spans.append((fam, start, y - 1))
        y += 0.8
    lo, hi = 0.01, 5
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.4), sharey=True)
    for i, (ax, src) in enumerate(zip(axes, ("facebook", "asr"))):
        for yy, mdl in ylist:
            a, b = data[(src, mdl, "default")]["cer"], data[(src, mdl, "source")]["cer"]
            ax.plot([a, b], [yy, yy], color="#999999", lw=0.8, zorder=2)
            for cond, v in (("default", a), ("source", b)):
                st = {k: v2 for k, v2 in MARK[cond].items() if k != "label"}
                ax.plot(v, yy, ls="none", zorder=3, **st)
        ax.axvline(input_cer[src], color=MUTED, ls=(0, (4, 2)), lw=0.9, zorder=1)
        ax.annotate(f"unchanged input\nCER = {input_cer[src]:.4f}", xy=(input_cer[src], 0),
                    xycoords=("data", "axes fraction"), xytext=(3, 3),
                    textcoords="offset points", fontsize=6.5, color=MUTED, va="bottom")
        log_x(ax, lo, hi)
        model_axis(ax, ylist, spans, show_labels=(i == 0))
        ax.set_title(f"({'ab'[i]}) {SRC_LABEL[src]} test set (n = {n[src]:,})", loc="left")
        ax.set_xlabel("CER (log scale; lower is better)")
    handles = [Line2D([], [], ls="none", **MARK[c]) for c in ("default", "source")]
    handles.append(Line2D([], [], color=MUTED, ls=(0, (4, 2)), lw=0.9,
                          label="Unchanged input (no correction)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.08), handletextpad=0.4, columnspacing=1.4)
    footnote(fig, 0.0, -0.035,
             "Fine-tuned runs only (vLLM 0.28.0, 1,024-token maximum model length). Gemma4-26B and "
             "Qwen3.5-35B are omitted because they have no default-prompt run.",
             fontsize=6.3, color=MUTED, ha="left", va="top")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_v2_prompt_comparison")


LINE = {"zs": dict(ls=(0, (3, 1.5)), lw=1.0), "default": dict(ls="-", lw=1.1),
        "source": dict(ls="-", lw=1.1)}


def fig_lines(data, input_cer, n, conds, name, note):
    """Rows = sources, columns = families; x = models in size order (ordinal),
    points joined within a family only. No fitted trend."""
    widths = [len(m) for _, m in ORDER]
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.4), sharey=True,
                             gridspec_kw=dict(width_ratios=widths, wspace=0.08, hspace=0.42))
    for r, src in enumerate(("facebook", "asr")):
        for c, (fam, models) in enumerate(ORDER):
            ax = axes[r, c]
            xs = range(len(models))
            for cond in conds:
                ys = [data[(src, m, cond)]["cer"] if (src, m, cond) in data else float("nan")
                      for m in models]
                st = {k: v for k, v in MARK[cond].items() if k != "label"}
                ax.plot(xs, ys, zorder=3, **st, **LINE[cond])
            ax.axhline(input_cer[src], color=MUTED, ls=(0, (4, 2)), lw=0.8, zorder=1)
            ax.set_yscale("log")
            ax.set_ylim(0.01, 20 if "zs" in conds else 5)
            ax.set_xlim(-0.5, len(models) - 0.5)
            ax.set_xticks(list(xs))
            ax.set_xticklabels([short(m) for m in models])
            ax.grid(axis="y", which="major", color="#E5E5E5", lw=0.5, zorder=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(axis="x", length=0)
            ax.set_title(fam, fontsize=7.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{SRC_LABEL[src]} CER\n(log; lower is better)")
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            if c == 1:  # left side of the Qwen panel is clear of data in both rows
                ax.annotate(f"unchanged input = {input_cer[src]:.4f}", xy=(0, input_cer[src]),
                            xycoords=("axes fraction", "data"), xytext=(4, 2),
                            textcoords="offset points", ha="left", va="bottom",
                            fontsize=6.2, color=MUTED)
        axes[r, 0].annotate(f"({'ab'[r]}) {SRC_LABEL[src]} test set (n = {n[src]:,})",
                            xy=(0, 1), xycoords="axes fraction", xytext=(-38, 14),
                            textcoords="offset points", fontsize=8, ha="left", va="bottom")
    ticks = [t for t in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10)
             if t <= axes[0, 0].get_ylim()[1]]
    axes[0, 0].set_yticks(ticks)
    axes[0, 0].set_yticklabels([f"{t:g}" for t in ticks])
    axes[0, 0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    handles = [Line2D([], [], **MARK[c], **LINE[c]) for c in conds]
    handles.append(Line2D([], [], color=MUTED, ls=(0, (4, 2)), lw=0.8,
                          label="Unchanged input (no correction)"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1.03), handletextpad=0.4, columnspacing=1.2,
               handlelength=2.4)
    footnote(fig, 0.02, 0.0, note, fontsize=6.2, color=MUTED, ha="left", va="top")
    save(fig, name)


# ---- per-model colours: family hue (Okabe-Ito), lightness steps by size --------------
FAMILY_HUE = {"Llama 3.2": "#D55E00", "Qwen3.5": "#0072B2", "Gemma4": "#009E73"}


def _mix(hex_a, hex_b, t):
    a = [int(hex_a[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(hex_b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b))


def model_colours():
    """Smallest model = lightest tint, largest = darkest shade of its family hue."""
    out = {}
    for fam, models in ORDER:
        k = len(models)
        for i, m in enumerate(models):
            t = -0.55 + 0.9 * i / (k - 1)  # -0.55 (55% white) ... +0.35 (35% black)
            out[m] = _mix(FAMILY_HUE[fam], "#FFFFFF", -t) if t < 0 else _mix(FAMILY_HUE[fam], "#000000", t)
    return out


METRICS = [  # key, label, lower_is_better
    ("cer", "CER", True), ("wer", "WER", True), ("worsened", "Worsened", True),
    ("exact", "Exact match", False), ("improved", "Improved", False),
    ("preserved", "Preserved\nunchanged", False),
]
PROMPT_LABEL = {"source": "source-specific prompt", "default": "default prompt"}


def fig_model_bars(data, n, src, cond):
    """Old 'all-model metrics' figure, redrawn for the 13-model grid: one row per model,
    one panel per measure, bars coloured by model (family hue, size shade)."""
    col = model_colours()
    models = [m for _, ms in ORDER for m in ms if (src, m, cond) in data]
    ys = list(range(len(models)))
    fig, axes = plt.subplots(1, 6, figsize=(7.16, 0.19 * len(models) + 1.25), sharey=True,
                             gridspec_kw=dict(wspace=0.18))
    for ax, (key, label, lower) in zip(axes, METRICS):
        vals = [data[(src, m, cond)][key] * 100 for m in models]
        if lower:  # clip extreme error rates so the remaining bars stay readable
            srt = sorted(vals)
            cap = min(100.0, max(2.5 * srt[int(0.75 * (len(srt) - 1))], 1.0))
            cap = float(f"{cap:.2g}")
        else:
            cap = 100.0
        best = min(vals) if lower else max(vals)
        for y, m, v in zip(ys, models, vals):
            ax.barh(y, min(v, cap), height=0.72, color=col[m], ec="white", lw=0.4, zorder=2)
            if v > cap:
                ax.text(cap * 0.98, y, f"{v:.1f} »", ha="right", va="center", fontsize=5.6,
                        color="white", fontweight="bold", zorder=3)
            if v == best:
                ax.text(min(v, cap) + cap * 0.02, y, f"best {v:.2f}" if lower else f"best {v:.1f}",
                        ha="left", va="center", fontsize=5.6, fontweight="bold", color=INK)
        if lower:
            ax.set_xlim(0, cap * 1.45)
        else:  # room on the right for the "best" label; ticks stop at 100
            ax.set_xlim(0, 135)
            ax.set_xticks([0, 50, 100])
        ax.set_title(f"{label} (%)\n{'lower' if lower else 'higher'} is better", fontsize=6.8)
        ax.grid(axis="x", color="#E5E5E5", lw=0.5, zorder=0)
        ax.tick_params(axis="both", length=0, labelsize=6.3)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(models)
    axes[0].set_ylim(len(models) - 0.5, -0.5)
    fig.suptitle(f"Fine-tuned models, {SRC_LABEL[src]} test set (n = {n[src]:,}), "
                 f"{PROMPT_LABEL[cond]}", x=0.01, ha="left", fontsize=8, y=1.0)
    footnote(fig, 0.01, -0.01,
             "Bars clipped at the axis end are marked with » and their value. Preserved unchanged: "
             "share of examples whose input already equals the reference that are returned unchanged."
             + (" Normalized ASR view." if src == "asr" else " Raw text."),
             fontsize=5.8, color=MUTED, ha="left", va="top")
    save(fig, f"fig_v2_{'asr' if src == 'asr' else 'facebook'}_models_{cond}")


def fig_tradeoff(data):
    """Old 'correction reliability' scatter, redrawn: worsened vs preserved-unchanged for
    all 48 fine-tuned runs; colour = model, marker = prompt."""
    col = model_colours()
    XMAX = {"asr": 40, "facebook": 20}
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.3))
    mk = {"default": ("s", "Default prompt"), "source": ("^", "Source-specific prompt")}
    for i, (ax, src) in enumerate(zip(axes, ("asr", "facebook"))):
        for _, ms in ORDER:
            for m in ms:
                for cond in ("default", "source"):
                    r = data.get((src, m, cond))
                    if not r:
                        continue
                    x, y = r["worsened"] * 100, r["preserved"] * 100
                    if x > XMAX[src]:  # outlier: pin to the axis edge and label its true value
                        ax.annotate(f"{m}, {PROMPT_LABEL[cond]}:\n{x:.1f}% worsened, "
                                    f"{y:.1f}% preserved →",
                                    xy=(XMAX[src], y), xytext=(-6, 0), textcoords="offset points",
                                    ha="right", va="center", fontsize=5.8, color=INK)
                        x = XMAX[src]
                    ax.plot(x, y, ls="none", marker=mk[cond][0], ms=5.2, mfc=col[m], mec=INK,
                            mew=0.4, zorder=3, clip_on=False)
        ax.set_title(f"({'ab'[i]}) {SRC_LABEL[src]}", loc="left")
        ax.set_xlabel("Worsened test examples (%), lower is better")
        ax.set_ylabel("Preserved unchanged (%), higher is better" if i == 0 else "")
        ax.grid(color="#E5E5E5", lw=0.5, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0, XMAX[src])
        ax.set_ylim(0, 100)
    h = [Line2D([], [], ls="none", marker="s", ms=5.5, mfc=col[m], mec=INK, mew=0.4, label=m)
         for _, ms in ORDER for m in ms]
    h += [Line2D([], [], ls="none", marker=mk[c][0], ms=5, mfc="white", mec=INK, label=mk[c][1])
          for c in ("default", "source")]
    fig.legend(handles=h, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
               fontsize=6.3, handletextpad=0.3, labelspacing=0.35)
    footnote(fig, 0.0, -0.02,
             "Fine-tuned runs only (48). Preserved unchanged is measured on examples whose input "
             "equals the reference (Facebook 299, ASR 4,973, in each source's evaluation view).",
             fontsize=6.0, color=MUTED, ha="left", va="top")
    fig.tight_layout()
    save(fig, "fig_v2_preservation_tradeoff")


def fig_ft_change(data, input_cer, n):
    """Zero-shot -> fine-tuned CER per model, same source and test set. Each fine-tuned
    prompt condition gets its own arrow; arrows pointing left = lower CER after fine-tuning."""
    ylist, spans = rows()
    lo, hi = 0.01, 20
    sub = {"default": -0.17, "source": 0.17}
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 4.1), sharey=True)
    for i, (ax, src) in enumerate(zip(axes, ("facebook", "asr"))):
        for y, mdl in ylist:
            zs = data[(src, mdl, "zs")]["cer"]
            for cond in ("default", "source"):
                rec = data.get((src, mdl, cond))
                if rec is None:
                    continue
                yy = y + sub[cond]
                c = MARK[cond]["color"]
                ax.annotate("", xy=(rec["cer"], yy), xytext=(zs, yy),
                            arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9,
                                            mutation_scale=6, shrinkA=3, shrinkB=2.5), zorder=2)
                st = {k: v for k, v in MARK[cond].items() if k != "label"}
                ax.plot(rec["cer"], yy, ls="none", zorder=3, **st)
                ax.plot(zs, yy, ls="none", zorder=3,
                        **{k: v for k, v in MARK["zs"].items() if k != "label"})
        ax.axvline(input_cer[src], color=MUTED, ls=(0, (4, 2)), lw=0.9, zorder=1)
        ax.annotate(f"unchanged input\nCER = {input_cer[src]:.4f}", xy=(input_cer[src], 0),
                    xycoords=("data", "axes fraction"), xytext=(3, 3),
                    textcoords="offset points", fontsize=6.5, color=MUTED, va="bottom")
        log_x(ax, lo, hi)
        model_axis(ax, ylist, spans, show_labels=(i == 0))
        ax.set_title(f"({'ab'[i]}) {SRC_LABEL[src]} test set (n = {n[src]:,})", loc="left")
        ax.set_xlabel("CER (log scale; lower is better)\n← lower CER after fine-tuning"
                      "      higher CER after fine-tuning →", fontsize=7)
    handles = [Line2D([], [], ls="none", **MARK["zs"])]
    for cond in ("default", "source"):
        handles.append(Line2D([], [], color=MARK[cond]["color"], lw=0.9, marker=MARK[cond]["marker"],
                              mfc=MARK[cond]["mfc"], mec=MARK[cond].get("mec"),
                              ms=MARK[cond]["ms"], label=MARK[cond]["label"] + " (arrow end)"))
    handles.append(Line2D([], [], color=MUTED, ls=(0, (4, 2)), lw=0.9,
                          label="Unchanged input (no correction)"))
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.10), handletextpad=0.4, columnspacing=1.6, fontsize=6.8)
    footnote(fig, 0.0, -0.05,
             "Each arrow joins a model's zero-shot CER to its fine-tuned CER on the same source and "
             "test set; each fine-tuned prompt has its own arrow. The zero-shot prompt and decoding\n"
             "settings differ from the fine-tuned prompts and vary across families, and the runtimes "
             "differ (zero-shot: vLLM 0.24.0, 2,048 tokens; fine-tuned: vLLM 0.28.0, 1,024 tokens).\n"
             "The change is therefore descriptive, not a controlled before/after measurement. "
             "Gemma4-26B and Qwen3.5-35B have no default-prompt run.",
             fontsize=6.2, color=MUTED, ha="left", va="top")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig_v2_ft_change")


def fig_design():
    """Experimental design in the layout of the original fig_workflow_design.png:
    (a) sources -> (b) branches -> (c) test partitions -> (d) evaluation outputs.
    Every count and setting is taken from main.tex / experimental_design_v2.tex."""
    FB, YT = "#0072B2", "#D55E00"
    FBF, YTF, GREYF = "#D9E8F4", "#F9E3D2", "#F1F1F1"
    fig, ax = plt.subplots(figsize=(7.16, 4.5))
    ax.set_xlim(0, 22.4)
    ax.set_ylim(0, 14.1)
    ax.axis("off")

    def rbox(x, y, w, h, fc="white", ec=INK, lw=0.8, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                    fc=fc, ec=ec, lw=lw, ls=ls))

    def t(x, y, s, fs=6.6, w="normal", st="normal", c=INK, ha="center", va="center", ls=1.3):
        ax.text(x, y, s, fontsize=fs, fontweight=w, style=st, color=c, ha=ha, va=va,
                linespacing=ls)

    def arr(x0, y0, x1, y1, c=INK, ls="-", lw=0.9):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, ls=ls,
                                    mutation_scale=7, shrinkA=0, shrinkB=0))

    # column headers
    for x, s in ((0.1, "(a) Source datasets"), (5.0, "(b) Experimental branches"),
                 (12.55, "(c) Test partitions"), (16.85, "(d) Evaluation outputs")):
        t(x, 13.6, s, fs=7.6, w="bold", ha="left")

    # (a) sources
    rbox(0.2, 8.35, 3.6, 1.6, fc=FBF, ec=FB, lw=1.3)
    t(2.0, 9.15, "Facebook\ncomments", fs=7.2, w="bold")
    rbox(0.2, 5.55, 3.6, 1.6, fc=YTF, ec=YT, lw=1.3)
    t(2.0, 6.35, "YouTube ASR\ntranscripts", fs=7.2, w="bold")
    t(0.2, 3.85, "Data flow from:", fs=6.6, ha="left")
    ax.plot([0.25, 1.35], [3.15, 3.15], color=FB, lw=1.1)
    t(1.6, 3.15, "Facebook", fs=6.6, ha="left")
    ax.plot([0.25, 1.35], [2.5, 2.5], color=YT, lw=1.1, ls=(0, (3, 2)))
    t(1.6, 2.5, "YouTube ASR", fs=6.6, ha="left")

    # (b) branches
    rbox(5.0, 10.45, 6.8, 2.6)
    t(8.4, 12.55, "Zero-shot evaluation", fs=7.2, w="bold")
    t(8.4, 11.42, "13 pretrained language models\nQwen3.5 (6) · Llama-3.2 (2) · Gemma4 (5)\n"
                 "no fine-tuning\n13 models × 2 sources = 26 evaluations", fs=5.9)
    rbox(5.0, 3.0, 6.8, 6.9, fc=GREYF)
    t(8.4, 9.35, "Source-specific LoRA fine-tuning", fs=7.2, w="bold")
    t(8.4, 8.25, "trained on the training split of one source;\ncheckpoint with the lowest "
                 "validation loss\n13 models × 2 sources × 2 prompts", fs=6.1)
    rbox(5.45, 5.65, 2.85, 1.35, ec="#555555", lw=0.7)
    t(6.875, 6.325, "Source-specific\nprompt: 26", fs=6.4)
    rbox(8.5, 5.65, 2.85, 1.35, ec="#555555", lw=0.7)
    t(9.925, 6.325, "Default\nprompt: 26", fs=6.4)
    t(8.4, 4.75, "52 fine-tuned conditions", fs=6.6, w="bold")
    t(8.4, 3.75, "tested on its own source only", fs=6.3, st="italic",
      c="#444444")

    # source -> fine-tuning (bus lines, as in the original figure)
    ax.plot([3.8, 4.35, 4.35], [9.15, 9.15, 7.55], color=FB, lw=1.1)
    arr(4.35, 7.55, 5.0, 7.55, c=FB)
    ax.plot([3.8, 4.6, 4.6], [6.35, 6.35, 7.15], color=YT, lw=1.1, ls=(0, (3, 2)))
    arr(4.6, 7.15, 5.0, 7.15, c=YT, ls=(0, (3, 2)))
    t(2.0, 4.75, "training and validation\nsplits feed fine-tuning", fs=5.9, st="italic",
      c="#444444")

    # (c) test partitions
    rbox(12.55, 3.0, 3.75, 10.05)
    t(14.425, 12.05, "Held-out test\npartitions", fs=7.2, w="bold")
    t(14.425, 10.55, "each set: model vs.\nunchanged input", fs=6.3, st="italic", c="#444444")
    rbox(12.85, 7.05, 3.15, 1.9, fc=FBF, ec=FB, lw=1.1)
    t(14.425, 8.0, "Facebook test\nn = 6,932\nraw text", fs=6.4)
    rbox(12.85, 3.6, 3.15, 2.3, fc=YTF, ec=YT, lw=1.1, ls=(0, (3, 2)))
    t(14.425, 4.75, "YouTube ASR test\nn = 21,114\nnormalized text", fs=6.4)
    arr(11.8, 11.75, 12.55, 11.75)
    arr(11.8, 6.45, 12.55, 6.45)

    # (d) outputs
    rbox(16.85, 0.25, 5.45, 12.8)
    arr(16.3, 8.0, 16.85, 8.0)
    x0 = 17.1
    blocks = [
        ("Correction quality", ["CER and WER (corpus level)", "Exact match"]),
        ("Correction behaviour", ["Improved examples", "Worsened examples\n(regression)",
                                  "Preservation of inputs that\nneed no correction"]),
        ("Statistical analysis", ["Paired bootstrap 95% CI of\nΔCER vs. unchanged input\n"
                                  "(10,000 resamples)", "Holm-adjusted p-values"]),
    ]
    y = 12.55
    for head, items in blocks:
        t(x0, y, head, fs=7.0, w="bold", ha="left", va="top")
        y -= 0.75
        for it in items:
            nl = it.count("\n")
            t(x0 + 0.05, y, "•", fs=6.6, ha="left", va="top")
            t(x0 + 0.4, y, it, fs=6.2, ha="left", va="top")
            y -= 0.6 + 0.48 * nl
        y -= 0.35
    rbox(17.05, 0.85, 5.05, 1.9, fc=GREYF, ec="#888888", lw=0.7, ls=(0, (3, 2)))
    t(19.575, 1.8, "Computed separately for each\ntest set; scores are not compared\n"
                   "across the two datasets.", fs=5.6)
    save(fig, "fig_workflow_design_v2")


def box(ax, x, y, w, h, text, fc="white", ec=INK, lw=0.7, fs=6.8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=INK, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, mutation_scale=7,
                                shrinkA=0, shrinkB=0))


def fig_flow(colored=False):
    # Split sizes are copied from main.tex (dataset tables); diagram adds no other quantity.
    fig, ax = plt.subplots(figsize=(7.16, 3.2))
    ax.set_xlim(0, 16.0)
    ax.set_ylim(0.1, 6.35)
    ax.axis("off")
    lanes = [
        dict(y=3.55, name="Facebook\ncomments\n79,902 pairs",
             train="Train  67,526\nValidation  5,444",
             tgt_train="Targets: GPT-4o candidates\nfiltered against\nhuman corrections",
             test="Test  6,932",
             tgt_test="Targets: human\ncorrections",
             view="CER / WER\non raw text"),
        dict(y=0.35, name="YouTube ASR\ntranscripts\n209,467 pairs",
             train="Train  171,333\nValidation  17,020",
             tgt_train="Targets: human-prepared\nreferences",
             test="Test  21,114",
             tgt_test="Targets: human-prepared\nreferences",
             view="CER / WER on NFC,\nlowercased, punctuation-\nremoved text"),
    ]
    lanes[0]["y"], lanes[1]["y"] = 3.55, 0.35
    lanes[0].update(tint="#E3EEF7", edge="#0072B2")
    lanes[1].update(tint="#FBEBDD", edge="#D55E00")
    # columns: (x, width)
    SRC, SPL, TGT, MOD, MET = (0.15, 2.5), (3.15, 2.5), (6.15, 3.1), (9.75, 2.75), (13.0, 2.85)
    BH = 1.05
    for ln in lanes:
        y = ln["y"]
        ax.add_patch(FancyBboxPatch((0.0, y - 0.2), 16.0, 2.95,
                                    boxstyle="round,pad=0,rounding_size=0.1",
                                    fc=(ln["tint"] if colored else "#F4F4F4"), ec="none", zorder=0))
        top, bot = y + 1.45, y + 0.05
        box(ax, SRC[0], y + 0.6, SRC[1], 1.35, ln["name"], bold=True, fs=6.3,
            ec=(ln["edge"] if colored else INK), lw=(1.2 if colored else 0.7))
        box(ax, SPL[0], top, SPL[1], BH, ln["train"], fs=6.3)
        box(ax, SPL[0], bot, SPL[1], BH, ln["test"], fs=6.3)
        arrow(ax, SRC[0] + SRC[1], y + 1.45, SPL[0], top + BH / 2)
        arrow(ax, SRC[0] + SRC[1], y + 1.1, SPL[0], bot + BH / 2)
        box(ax, TGT[0], top, TGT[1], BH, ln["tgt_train"], fs=6.0, ec=MUTED)
        box(ax, TGT[0], bot, TGT[1], BH, ln["tgt_test"], fs=6.0, ec=MUTED)
        for yy in (top, bot):
            arrow(ax, SPL[0] + SPL[1], yy + BH / 2, TGT[0], yy + BH / 2)
            arrow(ax, TGT[0] + TGT[1], yy + BH / 2, MOD[0], yy + BH / 2)
        box(ax, MOD[0], top, MOD[1], BH, "LoRA fine-tuning;\nlowest validation-loss\ncheckpoint", fs=6.0)
        box(ax, MOD[0], bot, MOD[1], BH, "Generate corrections\non the test set", fs=6.0)
        arrow(ax, MOD[0] + MOD[1] / 2, top, MOD[0] + MOD[1] / 2, bot + BH)
        box(ax, MET[0], bot, MET[1], BH, ln["view"], fs=6.0)
        arrow(ax, MOD[0] + MOD[1], bot + BH / 2, MET[0], bot + BH / 2)
    ax.text(MET[0] + MET[1] / 2, 3.55 + 1.45 + BH / 2,
            "13 models, 3 families\nZero-shot: 26 runs\n(no fine-tuning)\nFine-tuned: 48 runs",
            fontsize=5.8, ha="center", va="center", color=MUTED, linespacing=1.3)
    save(fig, "fig_v2_data_flow_color" if colored else "fig_v2_data_flow")


def load_boot(path):
    """Paired-bootstrap results: {(source, model, condition): (delta, lo, hi, holm_p)}."""
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            run, src = r["Run"], r["Dataset"]
            if r["Prompt"] == "zero-shot":
                model, cond = re.sub(r"^(asr|facebook)-test-", "", run), "zs"
            else:
                m = re.match(r"eval-(.+)-(asr|facebook)-(default|asr|facebook)$", run)
                model, cond = m.group(1), ("default" if m.group(3) == "default" else "source")
            model = model.replace("Llama-3.2", "Llama3.2")
            out[(src, model, cond)] = tuple(float(r[k]) for k in ("DeltaCER", "Lo", "Hi", "HolmP"))
    return out


def fig_bootstrap(boot, n):
    """Paired-bootstrap Delta CER (model - unchanged input) with 95% CIs.
    Same layout as fig_lines; symmetric-log y axis; points joined within a family only."""
    conds = ("zs", "default", "source")
    widths = [len(m) for _, m in ORDER]
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.6), sharey="row",
                             gridspec_kw=dict(width_ratios=widths, wspace=0.08, hspace=0.42))
    for r, src in enumerate(("facebook", "asr")):
        for c, (fam, models) in enumerate(ORDER):
            ax = axes[r, c]
            ax.axhspan(-100, 0, color="#F2F7F2", zorder=0, lw=0)
            ax.axhline(0, color=MUTED, lw=0.8, zorder=1)
            for cond in conds:
                pts = [(i + OFFSET[cond] * 0.6, boot[(src, m, cond)])
                       for i, m in enumerate(models) if (src, m, cond) in boot]
                if not pts:
                    continue
                xs = [x for x, _ in pts]
                ys = [v[0] for _, v in pts]
                err = [[v[0] - v[1] for _, v in pts], [v[2] - v[0] for _, v in pts]]
                st = {k: v for k, v in MARK[cond].items() if k != "label"}
                ax.errorbar(xs, ys, yerr=err, elinewidth=0.8, capsize=1.6, capthick=0.8,
                            zorder=3, **st, **LINE[cond])
                for x, v in pts:
                    if v[3] >= 0.05:
                        ax.annotate("n.s.", xy=(x, v[2]), xytext=(0, 3), textcoords="offset points",
                                    ha="center", va="bottom", fontsize=6.2, color=MUTED)
            ax.set_yscale("symlog", linthresh=0.01, linscale=0.6)
            ax.set_ylim(-0.3, 30)
            ax.set_xlim(-0.5, len(models) - 0.5)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels([short(m) for m in models])
            ax.grid(axis="y", which="major", color="#E5E5E5", lw=0.5, zorder=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(axis="x", length=0)
            ax.set_title(fam, fontsize=7.5, fontweight="bold")
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            if c == 0:
                ax.set_ylabel(f"{SRC_LABEL[src]} $\\Delta$CER\n(model $-$ unchanged input)")
        ticks = [-0.1, -0.01, 0, 0.01, 0.1, 1, 10]
        axes[r, 0].set_yticks(ticks)
        axes[r, 0].set_yticklabels([f"{t:g}" for t in ticks])
        axes[r, 0].annotate(f"({'ab'[r]}) {SRC_LABEL[src]} test set (n = {n[src]:,})",
                            xy=(0, 1), xycoords="axes fraction", xytext=(-38, 14),
                            textcoords="offset points", fontsize=8, ha="left", va="bottom")
    handles = [Line2D([], [], **MARK[c], **LINE[c]) for c in conds]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1.03), handletextpad=0.4, columnspacing=1.2, handlelength=2.4)
    save(fig, "fig_v2_bootstrap")


if __name__ == "__main__":
    data, input_cer, n = load()
    if PAPER:
        fig_lines(data, input_cer, n, ("zs", "default", "source"), "fig_v2_cer_lines", "")
        fig_ft_change(data, input_cer, n)
        fig_design()
        if _ARGS.boot:
            fig_bootstrap(load_boot(_ARGS.boot), n)
        raise SystemExit
    fig_main(data, input_cer, n)
    fig_prompt(data, input_cer, n)
    fig_flow()
    fig_ft_change(data, input_cer, n)
    fig_flow(colored=True)
    fig_tradeoff(data)
    for src in ("facebook", "asr"):
        for cond in ("source", "default"):
            fig_model_bars(data, n, src, cond)
    fig_lines(data, input_cer, n, ("zs", "default", "source"), "fig_v2_cer_lines",
              "Models are ordered by the size given in their names; lines join adjacent sizes within a "
              "family and are not fitted trends. Zero-shot: vLLM 0.24.0, 2,048-token maximum model\n"
              "length; fine-tuned: vLLM 0.28.0, 1,024 tokens (not a runtime-controlled comparison). "
              "Gemma4-26B and Qwen3.5-35B have no fine-tuned default-prompt run.")
    fig_lines(data, input_cer, n, ("default", "source"), "fig_v2_prompt_lines",
              "Fine-tuned runs only (vLLM 0.28.0, 1,024-token maximum model length). Models are "
              "ordered by the size given in their names; lines join adjacent sizes within a family\n"
              "and are not fitted trends. Gemma4-26B and Qwen3.5-35B have no default-prompt run.")
