"""error_table.py: root-mean-square error with the description, beside the ESS of reason_table.tex.

    cd results/llm-test && python3 error_table.py     # after reasoning.py

Same runs and the same first 200 tasks as reasoning.py: every run is read from reasoning.csv (columns error1/2/4).
Until 3 Dec 2026 the rows of gpt-oss-20b and Qwen3.5 9B without reasoning came from the 2,000-task arrays; they are now
the reruns of every prompt that the paper's other tables use. Writes error_table.tex."""
import csv
import pathlib


here = pathlib.Path(__file__).parent
CONDS = {"relevant sd 30": (60, 30, True, None), "relevant sd 10": (60, 10, True, None)}  # c = 4, c = 36
ORDER = [("GPT-6 Sol, without reasoning", "GPT-6 Sol, none"), ("GPT-6 Sol, with reasoning (high)", "GPT-6 Sol, high"),
         ("GPT-6.1 Terra, without reasoning", "GPT-6.1 Terra, none"), ("GPT-6.1 Terra, with reasoning (high)", "GPT-6.1 Terra, high"),
         ("Opus 4.6, without reasoning", "Opus 4.6, no thinking"), ("Opus 4.6, with reasoning (high)", "Opus 4.6, high"),
         ("Gemma 4 31B, without reasoning", "Gemma 4 31B, none"), ("Gemma 4 31B, with reasoning", "Gemma 4 31B, reasoning"),
         ("Qwen3.8 27B, without reasoning", "Qwen3.8 27B, none"), ("Qwen3.8 27B, with reasoning (medium)", "Qwen3.8 27B, medium"),
         ("Qwen3.5 9B, without reasoning", "Qwen3.5 9B, none"), ("Qwen3.5 9B, with reasoning", "Qwen3.5 9B, reasoning"),
         ("gpt-oss-20b, without reasoning", "gpt-oss-20b, none"), ("gpt-oss-20b, with reasoning (medium)", "gpt-oss-20b, medium"),
         ("Haiku 5.5, with reasoning (high)", "Haiku 5.5, high"), ("Olmo 3 7B Think, with reasoning", "Olmo 3 7B Think"),
         None,  # below the rule: the lower efforts
         ("GPT-6 Sol, with reasoning (low)", "GPT-6 Sol, low"), ("gpt-oss-20b, with reasoning (low)", "gpt-oss-20b, low"),
         ("Haiku 5.5, with reasoning (medium)", "Haiku 5.5, medium"), ("Haiku 5.5, with reasoning (low)", "Haiku 5.5, low")]


def main():
    err = {}  # (run, condition) -> [rmse at n = 1, 2, 4]
    for r in csv.DictReader(open(here / "reasoning.csv")):
        if r["condition"] in CONDS:
            err[r["run"], r["condition"]] = [float(r[f"error{n}"]) for n in (1, 2, 4)]
            err["Reference", r["condition"]] = [float(r[f"ideal_error{n}"]) for n in (1, 2, 4)] if r["run"] == "Opus 4.6, high" else err.get(("Reference", r["condition"]))
    line = lambda label, run: label + " & " + " & ".join(f"${v:.1f}$" for name in CONDS for v in err[run, name]) + " \\\\"
    out = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule", "& \\multicolumn{3}{c}{$c=4$} & \\multicolumn{3}{c}{$c=36$} \\\\",
           "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7}", "Run & $n=1$ & $2$ & $4$ & $1$ & $2$ & $4$ \\\\", "\\midrule", line("Reference", "Reference")]
    out += ["\\midrule" if row is None else line(*row) for row in ORDER] + ["\\bottomrule", "\\end{tabular}"]
    (here / "error_table.tex").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
