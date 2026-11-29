"""Vibration trend classification and onset estimation.

Reads one .in file (JSON line: {"timestamps": [...], "values": [...]})
from MAKEFUN_INPUT_DIR (default /input) and writes one .out file
(JSON line: {"label": ..., "onset_time": ...}) to MAKEFUN_OUTPUT_DIR
(default /output) with the same stem.

Pure Python 3.13 standard library, deterministic.
"""

import bisect
import json
import math
import os
import statistics

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def median(xs):
    return statistics.median(xs)


def rolling_median(xs, w=5):
    h = w // 2
    n = len(xs)
    out = []
    for i in range(n):
        lo = i - h
        if lo < 0:
            lo = 0
        hi = i + h + 1
        if hi > n:
            hi = n
        out.append(statistics.median(xs[lo:hi]))
    return out


def solve(t, v):
    n = len(t)
    if n < 4:
        return ("insufficient_data", None)
    logs = [math.log10(x) for x in v]

    # ---- 1. separate low inactive ("floor") readings from active ones ----
    # In log space the two groups are separated by a large gap (the floor
    # is a small fraction of the active level).  Find the largest gap in
    # the sorted log values whose upper edge is below the overall median.
    # Guard: the gap must be a sharp level boundary, not a gradual rise
    # across a sampling gap.  A genuine floor/active boundary is crossed
    # abruptly (a large log jump between consecutive readings, or the two
    # levels interleave in time); a large rise with a long sampling gap
    # crosses the same threshold gradually (small log change per day).
    order = sorted(range(n), key=lambda i: logs[i])
    sl = [logs[i] for i in order]
    med_log = statistics.median(logs)
    best_gap = 0.0
    best_k = -1
    for k in range(n - 1):
        if sl[k + 1] >= med_log:
            break
        g = sl[k + 1] - sl[k]
        if g > best_gap:
            best_gap = g
            best_k = k
    if best_gap > 0.15 and best_k >= 0:
        thr_log = (sl[best_k] + sl[best_k + 1]) / 2.0
        thr = 10.0 ** thr_log
        max_rate = 0.0
        n_cross = 0
        for i in range(n - 1):
            lo_i = logs[i] <= thr_log
            lo_j = logs[i + 1] <= thr_log
            if lo_i != lo_j:
                n_cross += 1
                dt = t[i + 1] - t[i]
                if dt > 0:
                    rate = abs(logs[i + 1] - logs[i]) / dt
                    if rate > max_rate:
                        max_rate = rate
        if max_rate > 0.3 or n_cross >= 3:
            act = [i for i in range(n) if v[i] > thr]
        else:
            act = list(range(n))
    else:
        act = list(range(n))
    ta = [t[i] for i in act]
    va = [v[i] for i in act]
    la = [math.log10(x) for x in va]
    m = len(ta)
    if m == 0:
        return ("insufficient_data", None)

    # ---- 2. insufficient-data rules A and B ----
    span_act = ta[-1] - ta[0] if m >= 2 else 0.0
    if m < 15 or span_act < 14.0:
        return ("insufficient_data", None)

    # ---- 3. robust noise scale from successive differences ----
    diffs = [la[i + 1] - la[i] for i in range(m - 1)]
    med_d = statistics.median(diffs)
    mad = statistics.median([abs(d - med_d) for d in diffs])
    sigma = 1.4826 * mad / math.sqrt(2.0) if mad > 0 else 0.02
    if sigma < 0.01:
        sigma = 0.01

    sm = rolling_median(la, 5)

    # ---- 4. local change-point scan (pre window vs post window) ----
    # Windows are defined in TIME (14 days each side), so a densely
    # sampled series is handled the same as a sparse one: a fixed
    # count of readings would span almost no time when sampling is
    # dense and the effect would vanish.  Candidates are subsampled
    # to at most ~400 for speed; each window's sample is capped too.
    # baseline: median of the first fifth of active readings
    k0 = m // 5
    if k0 < 6:
        k0 = 6
    if k0 > m:
        k0 = m
    base = statistics.median(la[:k0])
    thresh = max(0.06, 2.5 * sigma)
    cand_step = max(1, m // 400)
    best = None  # (effect, separation, split index)
    for s in range(4, m - 2, cand_step):
        t_s = ta[s]
        # pre window: 14 days, but it must hold at least 8 readings
        # for a stable median (a short window after a data gap can be
        # dragged down by a couple of transient readings); extend the
        # window back in time (only older baseline readings are added).
        lo = bisect.bisect_left(ta, t_s - 14.0)
        if s - lo < 8:
            lo = bisect.bisect_left(ta, t_s - 60.0)
        pre_idx = list(range(lo, s))
        if len(pre_idx) < 8:
            continue
        hi = bisect.bisect_left(ta, t_s + 14.0)
        if hi - s < 3:
            hi = bisect.bisect_left(ta, t_s + 60.0)
        post_idx = list(range(s, hi))
        if len(post_idx) < 3:
            continue

        def _sample(idxs, cap=400):
            if len(idxs) <= cap:
                return [la[i] for i in idxs]
            k = (len(idxs) + cap - 1) // cap
            return [la[i] for i in idxs[::k]]

        pre_s = _sample(pre_idx)
        post_s = _sample(post_idx)
        pm = statistics.median(pre_s)
        qm = statistics.median(post_s)
        eff = qm - pm
        if eff <= 0:
            continue
        # Guard: if the pre window sits well BELOW the local baseline
        # (the level 14-42 days before the split), this "change" is
        # just a recovery from a downward dip, not a real upward
        # departure (the post level is merely back to baseline).  The
        # reference is local so a slow baseline drift does not trip it.
        ref_lo = bisect.bisect_left(ta, t_s - 42.0)
        ref_hi = bisect.bisect_left(ta, t_s - 14.0)
        if ref_hi - ref_lo >= 4:
            ref_idx = list(range(ref_lo, ref_hi))
            if len(ref_idx) > 400:
                k = (len(ref_idx) + 399) // 400
                ref_idx = ref_idx[::k]
            ref = statistics.median([la[i] for i in ref_idx])
        else:
            ref = base
        if pm < ref - max(0.04, 2.0 * sigma):
            continue
        frac_post = sum(1 for x in post_s if x > pm) / len(post_s)
        frac_pre = sum(1 for x in pre_s if x < qm) / len(pre_s)
        sep = (frac_post + frac_pre) / 2.0
        if best is None or (eff, sep) > (best[0], best[1]):
            best = (eff, sep, s)
    if best is None or best[0] < thresh or best[1] < 0.8:
        return ("no_change", None)
    split = best[2]

    # ---- 5. provisional onsets ---------------------------------------
    # The two-line breakpoint is precise for steps/spikes; the scan
    # split is the earliest detection, so the full post-change
    # evolution is visible when classifying the shape.
    onset, bp_idx = _onset_two_line(ta, sm, split)
    if onset is None:
        onset = ta[split]
        bp_idx = split
    onset0 = ta[split]

    # ---- 6. shape classification (earliest onset) ---------------------
    label = _classify(ta, la, sm, base, onset0, sigma)

    # ---- 7. refine the onset for the shape ---------------------------
    if label == "sustained_rise":
        onset = _onset_rise(ta, sm, base, sigma, bp_idx)
    elif label == "step_stable":
        post_med = statistics.median(
            [la[i] for i in range(m) if ta[i] >= onset]) if any(
            ta[i] >= onset for i in range(m)) else base
        onset = _onset_midpoint(ta, sm, base, post_med)
    elif label == "spike_recovery":
        sp = _onset_spike(ta, sm, base, sigma)
        if sp is not None:
            onset = sp
    # (two-line breakpoint is kept for the other shapes)
    if onset is None:
        onset = ta[split]

    # ---- 8. confirmation criteria (rules) -----------------------------
    pre_idx = [i for i in range(m) if ta[i] < onset]
    post_idx = [i for i in range(m) if ta[i] >= onset]
    pre_span = (ta[pre_idx[-1]] - ta[pre_idx[0]]) if len(pre_idx) >= 2 else 0.0
    post_span = (ta[post_idx[-1]] - ta[post_idx[0]]) if len(post_idx) >= 2 else 0.0
    if (len(pre_idx) < 6 or pre_span < 10.0
            or len(post_idx) < 7 or post_span < 14.0):
        # Unconfirmed departure.  Rule C (a tail bump with only 2-5
        # elevated readings and under 7 days of follow-up) is
        # insufficient_data; anything else ambiguous is also reported
        # insufficient_data, since a confirmed change needs the counts.
        return ("insufficient_data", None)

    # ---- 9. shape classification on the refined onset -----------------
    label = _classify(ta, la, sm, base, onset, sigma)
    return (label, round(float(onset), 4))


def _onset_rise(ta, sm, base, sigma, bp_idx):
    """Onset of a sustained rise: the end of the pre-rise plateau.

    Before the rise the smoothed series sits on a plateau (the late
    baseline level, which may have drifted above the early baseline),
    then breaks above it and keeps climbing.  The plateau level is the
    median of the smoothed values in the 10 readings ending 5 readings
    before the two-line breakpoint; the onset is the first reading
    after the series last sat at that plateau level.
    """
    lo = max(0, bp_idx - 15)
    hi = max(lo + 1, bp_idx - 5)
    if hi - lo >= 4:
        plateau = statistics.median(sm[lo:hi])
    else:
        plateau = base
    thr = plateau + max(0.02, sigma)
    j = -1
    for i in range(bp_idx, -1, -1):
        if sm[i] <= thr:
            j = i
            break
    if j < 0:
        return ta[0]
    if j + 1 >= len(ta):
        return ta[bp_idx]
    return ta[j + 1]


def _onset_midpoint(ta, sm, base, post_med):
    """First sustained crossing of the midpoint between pre/post levels."""
    mid = (base + post_med) / 2.0
    m = len(ta)
    for i in range(m):
        if sm[i] > mid:
            # sustained: the next 8 smoothed values stay above mid - 0.02
            ok = True
            for k in range(i + 1, min(m, i + 9)):
                if sm[k] <= mid - 0.02:
                    ok = False
                    break
            if ok:
                return ta[i]
    return None


def _onset_two_line(ta, sm, split):
    """Best breakpoint of a two-line fit to (ta, sm).

    Returns (time, index); (None, None) if no fit is possible.
    """
    m = len(ta)
    if m < 13:
        return (None, None)
    # prefix sums for O(1) segment SSE of a line fit
    # S0=n, S1=sum t, S2=sum t^2, S3=sum y, S4=sum t*y, S5=sum y^2
    import math as _m
    P = [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]
    for i in range(m):
        t = ta[i]
        y = sm[i]
        a = P[-1]
        P.append((a[0] + 1.0, a[1] + t, a[2] + t * t, a[3] + y,
                  a[4] + t * y, a[5] + y * y))

    def sse(i, j):
        # SSE of least-squares line over indices [i, j)
        n = P[j][0] - P[i][0]
        if n < 2:
            return 0.0
        st = P[j][1] - P[i][1]
        stt = P[j][2] - P[i][2]
        sy = P[j][3] - P[i][3]
        sty = P[j][4] - P[i][4]
        syy = P[j][5] - P[i][5]
        # SSE = Syy - (n*Sty - St*Sy)^2 / (n*(n*Stt - St^2)) - Sy^2/n ... use
        # centered form: Syy - Sy^2/n - slope^2*(Stt - St^2/n)
        den = n * stt - st * st
        if den <= 1e-12:
            # constant time (should not happen); use variance around mean
            return max(0.0, syy - sy * sy / n)
        num = n * sty - st * sy
        sse_val = syy - sy * sy / n - (num * num) / (n * den)
        if sse_val < 0.0:
            sse_val = 0.0
        return sse_val

    best_b = None
    best_sse = None
    # breakpoint b: pre = [0, b), post = [b, m); need >=6 before, >=7 after
    lo = 6
    hi = m - 7
    if hi <= lo:
        return (None, None)
    for b in range(lo, hi + 1):
        tot = sse(0, b) + sse(b, m)
        if best_sse is None or tot < best_sse:
            best_sse = tot
            best_b = b
    if best_b is None:
        return (None, None)
    return (ta[best_b], best_b)


def _classify(ta, la, sm, base, onset, sigma):
    """Decide sustained_rise / step_stable / spike_recovery."""
    m = len(ta)
    post = [(ta[i], la[i]) for i in range(m) if ta[i] >= onset]
    pre = [la[i] for i in range(m) if ta[i] < onset]
    if not post or not pre:
        return "no_change"
    l0 = statistics.median(pre)
    # split the post-onset span into early / mid / late thirds by time
    t0 = post[0][0]
    t1 = post[-1][0]
    span = t1 - t0
    if span <= 0:
        return "step_stable"
    thirds = [[], [], []]
    for tt, yy in post:
        f = (tt - t0) / span
        k = 0 if f < 1.0 / 3.0 else (1 if f < 2.0 / 3.0 else 2)
        thirds[k].append(yy)
    meds = []
    for part in thirds:
        if part:
            meds.append(statistics.median(part))
        elif meds:
            meds.append(meds[-1])
        else:
            meds.append(l0)
    pmax = max(meds)
    # recovery: the late level has fallen most of the way back to
    # baseline (a step or a rise keeps most of the excursion).
    if meds[2] - l0 < 0.65 * (pmax - l0):
        return "spike_recovery"
    # still rising at the end?  Measure how long it takes the smoothed
    # series to reach (near) the late level: a step gets there almost
    # immediately after the onset, a rise only near the end of the
    # post-onset span (even if it saturates at a cap late on).
    late_level = meds[2]
    thr90 = late_level - max(0.05, 2.0 * sigma)
    t90 = None
    for i in range(m):
        if ta[i] < onset:
            continue
        if sm[i] >= thr90:
            # persistence: the next two smoothed values stay near it
            ok = True
            for k in range(i + 1, min(m, i + 3)):
                if sm[k] < thr90 - 0.02:
                    ok = False
                    break
            if ok:
                t90 = ta[i]
                break
    if t90 is None:
        return "step_stable"
    if (t90 - onset) >= 0.25 * (t1 - onset):
        return "sustained_rise"
    return "step_stable"


def _onset_spike(ta, sm, base, sigma):
    """Start of the spike burst: first sustained crossing above baseline.

    The spike is a brief excursion well above the baseline; its start
    is the first reading where the smoothed series rises above
    baseline + threshold and stays there, coming from a baseline
    stretch.  Returns None if no such burst is found.
    """
    thr = base + max(0.08, 3.0 * sigma)
    m = len(ta)
    for i in range(m - 1):
        if sm[i] > thr and sm[i + 1] > thr:
            lo = max(0, i - 10)
            if statistics.median(sm[lo:i]) <= base + 0.08:
                return ta[i]
    return None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not files:
        raise SystemExit("no .in file in input dir")
    name = files[0]
    stem = name[:-3]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
        data = json.load(fh)
    t = data["timestamps"]
    v = data["values"]
    label, onset = solve(t, v)
    out = {"label": label, "onset_time": onset}
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, stem + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass


if __name__ == "__main__":
    main()
