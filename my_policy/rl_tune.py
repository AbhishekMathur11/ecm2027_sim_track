"""Reinforcement-style tuning on top of the trained model: try settings in the simulator, keep what scores.
Cross-entropy search; the score is only used here, offline. rl_tune.py <results.jsonl> <port> <cores> <lane script> <weights>"""
import fcntl, json, os, re, subprocess, sys
import numpy as np

KEYS = ["deep", "wall", "floor", "wipe"]
MEAN, STD = np.array([.005, 1., 1., .9]), np.array([.005, .7, .7, .12])
LOW, HIGH = np.array([-.003, 0, 0, .6]), np.array([.015, 3, 3, 1.15])


def propose(rows, rng):
    mean, std = MEAN, STD
    if len(rows) >= 8:                                   # refit to the better third, blended with the starting guess
        x = np.array([[r["knobs"][k] for k in KEYS] for r in rows]); y = np.array([r["reward"] for r in rows])
        top = x[np.argsort(-y)[:max(4, len(y) // 3)]]; n = len(top)
        mean = (top.sum(0) + 3 * MEAN) / (n + 3); std = np.maximum(np.sqrt((top.var(0) * n + 3 * STD ** 2) / (n + 3)), .2 * STD)
    return np.clip(rng.normal(mean, std), LOW, HIGH)


# Baseline runs of the same weights: style -> points.
PRIOR = {"197": [13, 13, 13], "13": [13, 7], "157": [7, 7, 7], "17": [13, 9, 9, 5], "107": [9, 9, 7]}


def trust(rows, rng, weights):
    """Extra cost per style from its average score so far, plus noise so that untried styles get a turn."""
    import torch
    hold = torch.load(weights, map_location="cpu", weights_only=False)["hold"]; got = {k: list(v) for k, v in PRIOR.items()}
    for r in rows: got.setdefault(r["style"], []).append(r["points"])
    out = {}
    for i in np.flatnonzero(hold < 25):
        v = got.get(str(i), []); out[str(i)] = round(float(5 * (10 - np.mean(v)) * len(v) / (len(v) + 1) if v else 0) + rng.normal(0, 8 / np.sqrt(1 + len(v))), 1)
    return out


if __name__ == "__main__":
    out, port, cores, lane, weights = sys.argv[1:6]
    while not os.path.exists(out + ".stop"):
        with open(out, "a+") as f:                        # both workers share one results file
            fcntl.flock(f, fcntl.LOCK_EX); f.seek(0); all_rows = [json.loads(l) for l in f]
            trial = sum("start" in r for r in all_rows); f.write(json.dumps(dict(start=trial)) + "\n")
        rows, rng = [r for r in all_rows if "reward" in r], np.random.default_rng(trial)
        knobs = dict(zip(KEYS, map(float, propose(rows, rng).round(4)))); knobs["styles"] = trust(rows, rng, weights)
        seed = 1000 + trial
        r = subprocess.run([lane, "rl", port, "5400", weights, str(seed)], capture_output=True, text=True, env={**os.environ, "CORES": cores, "KNOBS": json.dumps(knobs)})
        m = re.search(r"rl \d+ (\d+)/13 ([\d.]*)s? style (\S+) angle (\S+)(.*)", r.stdout)
        if not m or int(m[1]) == 0: print("no result", seed, r.stdout[-300:], r.stderr[-300:], flush=True); continue
        pts, t = int(m[1]), float(m[2])
        row = dict(trial=trial, seed=seed, knobs=knobs, points=pts, time=t, style=m[3], angle=m[4], detail=m[5], reward=pts + (max(0, 110 - t) / 20 if pts == 13 else 0))
        with open(out, "a") as f: fcntl.flock(f, fcntl.LOCK_EX); f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
