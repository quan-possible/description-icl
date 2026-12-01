"""screen_table.py: the paper's table of the hosted-model screen (docs/paper/tables/llm_screen_table.tex), from
pilot-scores.txt: for each hosted model run without reasoning on the pilot's 25 tasks, its error without a description
at 16 demonstrations as a ratio to the reference's, and its fitted weight on the prior mean of a c = 36 description at
1, 2 and 4 demonstrations (reference 0.97, 0.95, 0.90). Haiku 4.5 is listed apart: with reasoning off it writes its
working into most replies (README.md). Run from results/llm-test/screen."""
import pathlib, re
NAMES = [("gpt-6.1-terra", "GPT-6.1 Terra"), ("claude-opus-4-8", "Opus 4.8"), ("gpt-6-sol (paper)", "GPT-6 Sol"),
         ("claude-opus-4-6 (paper)", "Opus 4.6"), ("claude-opus-4-7", "Opus 4.7"), ("claude-sonnet-4-6", "Sonnet 4.6"),
         ("gpt-6-luna", "GPT-6 Luna"), ("gpt-5.6-sol", "GPT-5.6 Sol"), ("gpt-5.6-terra", "GPT-5.6 Terra"), ("gpt-5.6-luna", "GPT-5.6 Luna"),
         ("gemini-3.6-flash", "Gemini 3.6 Flash"), ("gemini-3.5-flash", "Gemini 3.5 Flash"), ("gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite"),
         ("gemini-3.1-flash-lite", "Gemini 3.1 Flash-Lite"), ("gemma-4-31b-it-api", "Gemma 4 31B"), ("gemma-4-26b-a4b-it", "Gemma 4 26B A4B"),
         None, ("claude-haiku-4-5", "Haiku 4.5 (writes its working)")]
blocks = {m.group(1): m.group(0) for m in re.finditer(r"^(\S[^\n:]*):.*?(?=^\S|\Z)", pathlib.Path("pilot-scores.txt").read_text(), re.S | re.M)}
rows = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "& Baseline error & \\multicolumn{3}{c}{Weight on the prior mean, $c=36$} \\\\",
        "\\cmidrule(lr){3-5}", "& ratio, $n=16$ & $n=1$ & $2$ & $4$ \\\\", "\\midrule", "Reference & $1.00$ & $0.97$ & $0.95$ & $0.90$ \\\\", "\\midrule"]
for item in NAMES:
    if item is None:
        rows.append("\\midrule"); continue
    key, name = item; b = blocks[key]
    ratio = re.search(r"no description n = 16: .*?ratio ([\d.]+)", b).group(1)
    w = [re.search(rf"c = 36\s+n =\s+{n}: .*?weight on the prior mean (-?[\d.]+)", b).group(1) for n in (1, 2, 4)]
    rows.append(f"{name} & ${ratio}$ & " + " & ".join(f"${x}$" for x in w) + " \\\\")
    print(f"{name:32s} {ratio}  {' '.join(w)}")
out = pathlib.Path(__file__).resolve().parents[3] / "docs/paper/tables/llm_screen_table.tex"
out.write_text("% Written by results/llm-test/screen/screen_table.py from pilot-scores.txt.\n" + "\n".join(rows + ["\\bottomrule", "\\end{tabular}"]) + "\n")
