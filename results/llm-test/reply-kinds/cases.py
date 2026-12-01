import pathlib, sys
H = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(H.parent), str(H)]
import os; os.chdir(H.parent)
import numpy as np
import llm_test as T
T.S = 2000
t = T.make_tasks(T.MAIN)
ci = {c: i for i, c in enumerate(T.CONDITIONS)}
NONE = (60, None, True, None)
files = dict(gemma31="written_gemma31.npz", gemma12="written_gemma12.npz", qwen9="written_qwen9.npz", gptoss="written_gptoss20.npz",
             phi4="written_phi4.npz", olmo32="written_olmo32.npz", gptoss_dist="full_gptoss20.npz")
def load(k): return np.load(files[k], allow_pickle=True)["mean"]
if __name__ == "__main__":
    model, tol = sys.argv[1], int(sys.argv[2]); tasks = [int(x) for x in sys.argv[3].split(",")]
    d = load(model); cond = (60, tol, True, None); m = t[f"valid{tol}"]
    for i in tasks:
        print(f"task {i}: true mean {t['w'][i]:.0f}; stated mean {m[i]} (sd {tol}); numbers {list(t['y'][i,:4])}")
        for n in (0, 1, 2, 4):
            ni = T.NS.index(n)
            ref = T.ideal_mean(t, cond, n)[i]; ybar = t['y'][i,:n].mean() if n else float('nan')
            print(f"   n={n}: mean of shown {ybar:6.1f} | reference {ref:6.1f} | model, no description {d[ci[NONE], i, ni]:6.1f} | model, with description {d[ci[cond], i, ni]:6.1f}")
