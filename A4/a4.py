import numpy as np
import pandas as pd



df = pd.read_csv("A4-data.csv")
print(df.head())

age = df["AGE"].to_numpy(dtype = float)
hr = df["HEARTRATE"].to_numpy(dtype = float)
oxy = df["OXYCON"].to_numpy(dtype = float)

X = np.column_stack([np.ones(len(df)), age, hr])


MAX_ITERS = 500000
SSE_THRESHOLD = 100.0
CHECKPOINTS = [0, 1, 2, 5, 10, 100, 1000, 10000, 100000, 250000, 499999]




def sse_of(w):
    errors = oxy - X @ w
    return np.sum(errors ** 2)

def train(initial_w, alpha):
    w = np.array(initial_w, dtype=float)
    history = []

    with np.errstate(over="ignore", invalid="ignore"):
        for i in range(MAX_ITERS):
            predictions = X @ w
            errors = oxy - predictions
            sse = np.sum(errors ** 2)

            if i in CHECKPOINTS:
                history.append((i, sse, w.copy()))

            if not np.isfinite(sse):
                history.append((i, sse, w.copy()))
                return w, sse, "diverged (SSE became inf/nan)", i, history

            if sse < SSE_THRESHOLD:
                history.append((i, sse, w.copy()))
                return w, sse, f"SSE below threshold {SSE_THRESHOLD}", i, history

            w = w+alpha*(X.T @ errors)
    sse = sse_of(w)
    history.append((MAX_ITERS, sse, w.copy()))
    return w, sse, f"reached max iterations({MAX_ITERS})", MAX_ITERS, history




            
np.random.seed(479)

random_w = np.round(np.random.uniform(-10, 10, 3), 2)

initial_sets = {
    "all zeros": [0.0, 0.0, 0.0],
    "given": [-59.5, -0.15, 0.60],
    "random": list(random_w),
}
learning_rates = [0.0002, 0.000002, 0.00000002]

results = []
run_no = 0
for name, w0 in initial_sets.items():
    for alpha in learning_rates:
        run_no += 1
        print("=" * 70)
        print(f"Run {run_no}: initial weights = {name} {w0}, learning rate = {alpha}")
        print("-" * 70)

        final_w, final_sse, reason, stop_iter, history = train(w0, alpha)

        print("Intermediate results:")
        print(f"  {'iteration':>10}  {'SSE':>16}  weights")
        for it, s, w in history:
            print(f"  {it:>10}  {s:>16.6g}  {np.array2string(w, precision=6)}")

        print(f"Stop condition : {reason} (iteration {stop_iter})")
        print(f"Final weights  : {np.array2string(final_w, precision=6)}")
        print(f"Final SSE      : {final_sse:.6g}")

        results.append({
            "run": run_no, "initial": name, "alpha": alpha,
            "stop": reason, "iterations": stop_iter,
            "w0": final_w[0], "w1": final_w[1], "w2": final_w[2],
            "SSE": final_sse,
        })


summary = pd.DataFrame(results)
print("\n" + "=" * 70)
print("SUMMARY OF ALL RUNS")
print("=" * 70)
with pd.option_context("display.width", 200, "display.max_columns", None):
    print(summary.to_string(index=False))

finite = summary[np.isfinite(summary["SSE"])]
best = finite.loc[finite["SSE"].idxmin()]
best_w = np.array([best["w0"], best["w1"], best["w2"]])

print("\n" + "=" * 70)
print(f"BEST RUN: Run {int(best['run'])} "
      f"(initial = {best['initial']}, learning rate = {best['alpha']})")
print("=" * 70)
print(f"OXYCON = {best_w[0]:.6f} + {best_w[1]:.6f} * AGE + {best_w[2]:.6f} * HEARTRATE")
print(f"SSE = {best['SSE']:.6f}")

out = df.copy()
out["PREDICTION"] = np.round(X @ best_w, 2)
out["ERROR"] = np.round(out["OXYCON"] - out["PREDICTION"], 2)
print(out.to_string(index=False))







# w = np.array([2, 0.1, 0.3])
#predictions = X @ w
#print(predictions)

#errors = oxy - predictions
#print(errors)

#sse = np.sum(errors ** 2)
#print("SSE: ", sse)

#alpha = 0.000002

#w = w + alpha * (X.T @ errors)
#print("new weights: ", w)

#predictions = X @ w
#errors = oxy - predictions
#sse = np.sum(errors ** 2)
#print("new SSE: ", sse)