"""Procedure step recognition metrics of IndustReal, ported from the official IndustReal repository (PSR/psr_utils.py,
Apache-2.0, see LICENSE in this folder): state -> step conversion, step matching, F1, delay and procedure order similarity.
``dam_lev`` re-implements the unrestricted Damerau-Levenshtein distance of the ``weighted_levenshtein`` package (uniform
weights) that the official code calls."""
import numpy as np


def make_entry(frame, action_id, pinfo, conf=1):
    return {"frame": frame, "id": action_id, "description": pinfo[action_id]["description"], "conf": conf}


def convert_states_to_steps(prev, curr, frame, pinfo, conf=None):
    actions, n_err = [], 0
    for k, (p, c) in enumerate(zip(prev, curr)):
        if p == c:
            continue
        elif p == -1 and c == 0:
            continue
        elif p == -1 and c == 1:
            aid = k * 3 + 0
        elif p == 0 and c == -1:
            aid = k * 3 + 1; n_err += 1
        elif p == 0 and c == 1:
            aid = k * 3 + 0
        elif p == 1 and c == -1:
            n_err += 1; aid = k * 3 + 1
        elif p == 1 and c == 0:
            aid = k * 3 + 2
        actions.append(make_entry(frame, aid, pinfo, conf))
    return actions, n_err


def only_positive(s):
    return [0 if v == -1 else int(v) for v in s]


def track_to_steps(S: np.ndarray, pinfo, frames: np.ndarray | None = None, expected: set | None = None) -> list[dict]:
    """Per-frame (or per-bin, with `frames` giving the frame index of each row) state track -> step completions,
    with errors mapped to 0 as for the official PSR_labels.csv (convert_all_states_to_steps(include_errors=False))."""
    out = []
    frames = np.arange(len(S)) if frames is None else frames
    prev = only_positive(S[0])
    for i in range(1, len(S)):
        cur = only_positive(S[i])
        if cur != prev:
            acts, _ = convert_states_to_steps(prev, cur, int(frames[i]), pinfo, conf=1)
            out += [a for a in acts if expected is None or a["id"] in expected]
            prev = cur
    return out


def dam_lev(a: str, b: str, ins=1.0, dele=1.0, sub=2.0, trans=1.0) -> float:
    """Unrestricted Damerau-Levenshtein (Lowrance-Wagner) with uniform weights, as weighted_levenshtein.dam_lev."""
    INF = 1e18
    la, lb = len(a), len(b)
    da = {}
    d = np.full((la + 2, lb + 2), INF)
    d[0, 0] = INF
    for i in range(0, la + 1):
        d[i + 1, 0] = INF; d[i + 1, 1] = i * dele
    for j in range(0, lb + 1):
        d[0, j + 1] = INF; d[1, j + 1] = j * ins
    for i in range(1, la + 1):
        db = 0
        for j in range(1, lb + 1):
            i1 = da.get(b[j - 1], 0)
            j1 = db
            cost = 0.0 if a[i - 1] == b[j - 1] else sub
            if cost == 0:
                db = j
            d[i + 1, j + 1] = min(d[i, j] + cost, d[i + 1, j] + ins, d[i, j + 1] + dele,
                                  d[i1, j1] + (i - i1 - 1) * dele + trans + (j - j1 - 1) * ins)
        da[a[i - 1]] = i
    return float(d[la + 1, lb + 1])


def convert_ints_to_chars(ints):
    return "".join(chr(int(i) + 33) for i in ints)


def procedure_order_similarity(gt, pred):
    dist = dam_lev(convert_ints_to_chars(gt), convert_ints_to_chars(pred))
    return 1 - min(dist / len(gt), 1), dist


def get_f1_score(FN, FP, TP):
    P, PP = TP + FN, TP + FP
    precision = TP / PP if PP != 0 else 1e-6
    recall = TP / P if P != 0 else 1e-6
    return 2 * (precision * recall) / (precision + recall + 1e-6)


def get_FN_FP_single_entry(gt_frame_n, pred_frame_n, conf_pred):
    sys_FP, per_FN, per_FP = False, False, False
    delay = None
    if conf_pred == 0:
        per_FN = True
    delta = pred_frame_n - gt_frame_n
    if delta < 0:
        if conf_pred == 0:
            per_FP = True
        elif conf_pred == 1:
            sys_FP = True
    if delta >= 0:
        delay = pred_frame_n - gt_frame_n
    return sys_FP, per_FN, per_FP, delay


def match_indices(idxes_a, all_times_a, idxes_b, all_times_b):
    times_a = np.ones(len(all_times_a)) * 1e9
    for idx in idxes_a:
        times_a[idx] = all_times_a[idx]
    times_b = np.array([all_times_b[i] for i in idxes_b])
    out = []
    for tb in times_b:
        t_diff = times_a - tb
        pen = np.where(t_diff > 0, t_diff, np.inf)
        m = int(np.argmin(pen))
        out.append(m)
        times_a[m] = 1e9
    return out


def determine_performance(gt, pred, pinfo):
    gt_t = np.array([e["frame"] for e in gt], dtype=int)
    gt_o = np.array([int(e["id"]) for e in gt], dtype=int)
    pr_t = np.array([e["frame"] for e in pred], dtype=int)
    pr_o = np.array([int(e["id"]) for e in pred], dtype=int)
    pr_c = np.array([int(e["conf"]) for e in pred])
    sFN = sFP = pFN = pFP = 0
    delays = np.full(len(gt_t), np.nan)
    for step in pinfo:
        ig = list(np.where(gt_o == step["id"])[0])
        ip = list(np.where(pr_o == step["id"])[0])
        calc = True
        if len(ig) == len(ip) and len(ip) > 1:
            ip = match_indices(ip, pr_t, ig, gt_t)
        elif len(ig) == 0 and len(ip) > 0:
            sFP += len(ip); pFP += len(ip); calc = False
        elif len(ig) > 0 and len(ip) == 0:
            sFN += len(ig); pFN += len(ig); calc = False
        else:
            if len(ig) > len(ip):
                sFN += len(ig) - len(ip); pFN += len(ig) - len(ip)
                ig = match_indices(ig, gt_t, ip, pr_t)
            else:
                sFP += len(ip) - len(ig); pFP += len(ip) - len(ig)
                ip = match_indices(ip, pr_t, ig, gt_t)
        if not calc:
            continue
        for a, b in zip(ig, ip):
            s, pn, pp, dl = get_FN_FP_single_entry(gt_t[a], pr_t[b], pr_c[b])
            sFP += s; pFN += pn; pFP += pp
            if dl is not None:
                delays[a] = dl
    pos, _ = procedure_order_similarity(gt_o, pr_o)
    sTP = len(pr_o) - sFP
    f1 = get_f1_score(FN=sFN, FP=sFP, TP=sTP)
    avg_delay = np.nanmean(delays) if np.any(~np.isnan(delays)) else 100.0
    return {"system_FNs": sFN, "system_FPs": sFP, "system_TPs": sTP, "f1": f1, "pos": pos, "avg_delay": float(avg_delay)}


