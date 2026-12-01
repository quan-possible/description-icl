"""paper_tables.py: the paper's tables of the final language-model runs, written into docs/paper/.

    cd results/llm-test && python3 reasoning.py && python3 error_table.py && python3 extension/score.py --partial \
        && python3 extension/paper_tables.py

  tables_polished/reason_table.tex  median ESS by condition: ../reason_table.tex (reasoning.py) in the paper's
                                    layout, with the three open-weight rows without reasoning kept from the file
                                    as it stands (they come from the 2,000-task arrays, figure_data.py)
  tables/error_table.tex            ../error_table.tex, copied
  tables/llm_count_table.tex        ESS at each demonstration count, reliable descriptions (c = 4, 36; 0, 1, 2, 4), with
                                    the 95% interval under each value of the reference and the four main models
  tables/llm_mix_table.tex          the same for the description with a stated 10% chance of being wrong (c = 36, 4;
                                    0 to 16), from extension.csv (score.py)"""
import csv, pathlib, re, shutil
import numpy as np
H = pathlib.Path(__file__).resolve().parent; P = H.parent; PAPER = P.parents[1] / "docs/paper"

# --- reason_table.tex in the paper's layout
num = lambda s: "$" + s.replace("$", "").replace("\\leq", "\\le").replace(" ", "").replace("(", "\\ (") + "$"
new = {}
for line in open(P / "reason_table.tex"):
    if "&" in line and not line.startswith("Run"):
        label, *cells = [c.strip() for c in line.rstrip("\\\n ").split("&")]
        new[label] = label + " & " + " & ".join(num(c) for c in cells) + " \\\\"
old = (PAPER / "tables_polished/reason_table.tex").read_text().splitlines()
keep = {l.split(" & ")[0]: l for l in old if re.match(r"(Gemma 4 31B|Qwen3.5 9B|gpt-oss-20b), without reasoning", l)}
head, foot = old[: next(i for i, l in enumerate(old) if l.startswith("Reference"))], ["\\bottomrule", "\\end{tabular}}", "\\endgroup"]
ORDER = ["Reference", "GPT-6 Sol, without reasoning", "GPT-6 Sol, with reasoning (high)",
         "GPT-6.1 Terra, without reasoning", "GPT-6.1 Terra, with reasoning (high)", "Opus 4.6, without reasoning",
         "Opus 4.6, with reasoning (high)", "Gemma 4 31B, without reasoning", "Gemma 4 31B, with reasoning",
         "Qwen3.8 27B, without reasoning", "Qwen3.8 27B, with reasoning (medium)", "Qwen3.5 9B, without reasoning", "Qwen3.5 9B, with reasoning", "gpt-oss-20b, without reasoning",
         "gpt-oss-20b, with reasoning (medium)", "Haiku 5.5, with reasoning (high)", "Olmo 3 7B Think, with reasoning", None,
         "GPT-6 Sol, with reasoning (low)", "gpt-oss-20b, with reasoning (low)", "Haiku 5.5, with reasoning (medium)",
         "Haiku 5.5, with reasoning (low)"]
body = ["\\midrule" if r is None else (new.get(r) or keep[r]) for r in ORDER]
(PAPER / "tables_polished/reason_table.tex").write_text("\n".join(["% Values from results/llm-test/reason_table.tex (reasoning.py) and, for the open-weight rows without reasoning,"
                                                                    "% figure_data.py; laid out by results/llm-test/extension/paper_tables.py."] + head[1:] + body + foot) + "\n")
shutil.copy(P / "error_table.tex", PAPER / "tables/error_table.tex")

# --- ESS at each demonstration count, from extension.csv
cell = {(r["run"], r["description"], int(r["n"])): r for r in csv.DictReader(open(H / "extension.csv"))}
GAP = "gap"  # a little space between the four models of the paper's body and the models reported only in the appendix
ROWS = [("Reference", "Reference"), None,
        ("GPT-6 Sol, high", "GPT-6 Sol (high)"), ("GPT-6.1 Terra, high", "GPT-6.1 Terra (high)"), ("Opus 4.6, high", "Opus 4.6 (high)"),
        ("Gemma 4 31B, reasoning", "Gemma 4 31B"), GAP, ("Qwen3.8 27B, reasoning", "Qwen3.8 27B (medium)"),
        ("Qwen3.5 9B, reasoning", "Qwen3.5 9B"), ("gpt-oss-20b, medium", "gpt-oss-20b (medium)"), ("Haiku 5.5, high", "Haiku 5.5 (high)"), None,
        ("GPT-6 Sol, none", "GPT-6 Sol"), ("GPT-6.1 Terra, none", "GPT-6.1 Terra"), ("Opus 4.6, none", "Opus 4.6"),
        ("Gemma 4 31B, none", "Gemma 4 31B"), GAP, ("Qwen3.8 27B, none", "Qwen3.8 27B"),
        ("Qwen3.5 9B, none", "Qwen3.5 9B"), ("gpt-oss-20b, none", "gpt-oss-20b")]


def f(v, cens=False):
    v = float(v)
    return "--" if np.isnan(v) else "{>}64" if v > 1e8 else ("\\le" if cens else "") + f"{v + 0.0:.1f}".replace("-0.0", "0.0")


def ess(run, desc, n):
    r = cell[run, desc, n]
    return "$" + f(r["ess"], r["censored"] == "True") + "$"


def g(v):  # an interval end: one decimal below 10, whole numbers above, so a row of intervals fits the page
    v = float(v)
    return "--" if np.isnan(v) else "{>}64" if v > 1e8 else (f"{v + 0.0:.1f}" if abs(v) < 10 else f"{v:.0f}").replace("-0.0", "0.0")


def interval(run, desc, n):
    r = cell[run, desc, n]
    return "{\\scriptsize$[" + g(r["lo"]) + "," + g(r["hi"]) + "]$}"


MAIN = {"Reference", "GPT-6 Sol, high", "GPT-6.1 Terra, high", "Opus 4.6, high", "Gemma 4 31B, reasoning",
        "GPT-6 Sol, none", "GPT-6.1 Terra, none", "Opus 4.6, none", "Gemma 4 31B, none"}  # rows given intervals


def write(name, blocks, ns):
    """blocks: (heading, description in extension.csv); one column per demonstration count in each block."""
    k = len(ns)
    out = ["\\begin{tabular}{@{}l" + "r" * (k * len(blocks)) + "@{}}", "\\toprule",
           "& " + " & ".join(f"\\multicolumn{{{k}}}{{c}}{{{h}}}" for h, _ in blocks) + " \\\\",
           " ".join(f"\\cmidrule(lr){{{2 + k * i}-{1 + k * (i + 1)}}}" for i in range(len(blocks))),
           "& " + " & ".join(" & ".join((f"$n={n}$" if j == 0 else f"${n}$") for j, n in enumerate(ns)) for _ in blocks) + " \\\\", "\\midrule"]
    group = iter(["\\multicolumn{%d}{@{}l}{\\emph{With reasoning}} \\\\" % (1 + k * len(blocks)),
                  "\\multicolumn{%d}{@{}l}{\\emph{Without reasoning}} \\\\" % (1 + k * len(blocks))])
    for row in ROWS:
        if row is None:
            out += ["\\midrule", next(group)]
        elif row == GAP:
            out.append("\\addlinespace")
        else:
            out.append(row[1] + " & " + " & ".join(ess(row[0], d, n) for _, d in blocks for n in ns) + " \\\\")
            if row[0] in MAIN:  # the 95% bootstrap interval over tasks, on a line of its own
                out.append(" & " + " & ".join(interval(row[0], d, n) for _, d in blocks for n in ns) + " \\\\")
    (PAPER / "tables" / name).write_text("\n".join(out + ["\\bottomrule", "\\end{tabular}"]) + "\n")


write("llm_count_table.tex", [("$c=4$", "reliable, c = 4"), ("$c=36$", "reliable, c = 36")], (0, 1, 2, 4))
write("llm_mix_table.tex", [("$c=36$", "unreliable (10%), c = 36"), ("$c=4$", "unreliable (10%), c = 4")], (0, 1, 2, 4, 8, 16))
print(open(PAPER / "tables/llm_mix_table.tex").read())
