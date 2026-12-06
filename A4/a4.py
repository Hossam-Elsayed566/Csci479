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