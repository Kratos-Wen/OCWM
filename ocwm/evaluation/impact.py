"""IMPACT evaluation.

Assembly state (the benchmark's definitions, MS-TCN++ helpers of the benchmark): macro-F1 per component and value from
frames pooled over the test recordings, averaged over the three values and the 17 components; transition-F1 per
recording and component (each annotated change matched to the first unused predicted change with the same new value
within the tolerance), averaged over recordings and then components; final-state accuracy.

Procedure steps (corrected step evaluator): completion events of the predicted track (reach 1 = installation, reach 0 =
removal, first completion only) against the completion events of the state annotation; step-F1 and delay per recording;
procedure order similarity under the dataset-level precedence graph of the recording's direction.
"""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import numpy as np

from ..third_party.impact_psr import evaluate_psr as EP
from ..third_party.impact_psr import psr_events, psr_metrics
from ..third_party.ms_tcn2 import eval_metrics as E

FPS = 30.0
N_COMPONENTS = 17
BUDGETS = (500_000, 5_000_000, 50_000_000, 500_000_000)


def _annotation(ann_dir, rec):
    return json.loads((Path(ann_dir) / f"{rec}_asr.json").read_text())


def state_metrics(tracks: dict, ann_dir, recordings, tolerances_frames=(30,)) -> dict:
    """tracks: {recording: (frames, 17) values}; recordings: scoring order. Returns macro_f1, final_acc and per tolerance
    trans_f1 plus the pooled matching counts (fractions in [0, 1])."""
    cm = {c: {"tp": [0, 0, 0], "fp": [0, 0, 0], "fn": [0, 0, 0]} for c in range(N_COMPONENTS)}
    final = {c: [] for c in range(N_COMPONENTS)}
    dense = {}
    for v in recordings:
        pred = np.asarray(tracks[v]).astype(int).T
        T = pred.shape[1]
        content = _annotation(ann_dir, v)
        if int(content.get("frame_count") or content["meta_data"]["num_frames"]) != T:
            raise ValueError(f"frame count mismatch {v}")
        gt = E.build_dense_gt_states(content, T, 1, N_COMPONENTS)
        dense[v] = (pred + 1, gt + 1)
        for c in range(N_COMPONENTS):
            p, g = dense[v][0][c], dense[v][1][c]
            for cls in (0, 1, 2):
                pm, gm = p == cls, g == cls
                cm[c]["tp"][cls] += int(np.sum(pm & gm)); cm[c]["fp"][cls] += int(np.sum(pm & ~gm)); cm[c]["fn"][cls] += int(np.sum(~pm & gm))
            final[c].append(int(p[-1] == g[-1]))
    macro = []
    for c in range(N_COMPONENTS):
        f1s = []
        for cls in (0, 1, 2):
            tp, fp, fn = cm[c]["tp"][cls], cm[c]["fp"][cls], cm[c]["fn"][cls]
            pr = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / (tp + fn) if tp + fn else 0.0
            f1s.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
        macro.append(np.mean(f1s))
    out = {"macro_f1": float(np.mean(macro)), "final_acc": float(np.mean([np.mean(final[c]) for c in range(N_COMPONENTS)])),
           "recordings": len(recordings), "transition": {}}
    for tol in tolerances_frames:
        per = {c: [] for c in range(N_COMPONENTS)}
        hits = npred = ngt = 0
        for v in recordings:
            P_, G_ = dense[v]
            for c in range(N_COMPONENTS):
                p, g = P_[c], G_[c]
                _, rc, f1 = E.compute_transition_scores(p, g, tolerance=tol)
                per[c].append(f1)
                gt_t, pd_t = E.get_transitions(g), E.get_transitions(p)
                ngt += len(gt_t); npred += len(pd_t)
                hits += int(round(rc * len(gt_t))) if gt_t else 0
        out["transition"][int(tol)] = {"trans_f1": float(np.mean([np.mean(per[c]) for c in range(N_COMPONENTS)])),
                                       "pooled_precision": hits / npred if npred else 0.0,
                                       "pooled_recall": hits / ngt if ngt else 0.0}
    out["trans_f1"] = out["transition"][30]["trans_f1"] if 30 in out["transition"] else None
    return out


class StepEvaluator:
    """Corrected IMPACT step evaluator on per-frame state tracks (GT = completion events of the state annotation)."""

    def __init__(self, ann_dir):
        root = resources.files("ocwm.third_party.impact_psr")
        self.ann_dir = Path(ann_dir)
        self.alias = EP.load_alias_map(str(root / "component_alias.json"))
        self.components = json.loads((root / "component_names.json").read_text())
        proc_info = EP.build_proc_info(self.components, self.alias)
        self.proc_info = proc_info
        self.label_to_id = {e["description"]: e["id"] for e in proc_info}
        graph = str(root / "precedence_graph.json")
        self.prereq = {d: psr_events.load_precedence_graph(graph, "asr_completion", d, self.alias) for d in psr_events.DIRECTIONS}

    def predicted_events(self, S: np.ndarray, fps: float = FPS):
        """Step events (first completion of every step label) read from a (frames, 17) value track."""
        seq = [{"frame": 0, "state": S[0].tolist()}] + [{"frame": t, "state": S[t].tolist()} for t in range(1, len(S))
                                                         if (S[t] != S[t - 1]).any()]
        seen, out = set(), []
        for fr, lab in psr_events.events_from_state_sequence(seq, self.components, legacy=False):
            comp, kind = lab.split("__", 1)
            label = f"{self.alias.get(comp, comp)}__{kind}"
            if label in seen:
                continue
            seen.add(label)
            out.append({"frame": int(round((fr / fps) * fps)), "label": label, "conf": 1})
        return out

    def evaluate(self, tracks: dict) -> dict:
        """tracks: {recording: (frames, 17) values}; recordings are evaluated in sorted order."""
        rows = []
        for v in sorted(tracks):
            S = np.asarray(tracks[v]).astype(int)
            pred = self.predicted_events(S)
            gt = EP.load_asr_completion_events(self.ann_dir / f"{v}_asr.json", self.components, self.alias)
            gt, _ = EP.dedupe_first_occurrence(gt)
            pred, _ = EP.dedupe_first_occurrence(pred)
            sm = EP.determine_step_metrics(EP.make_metric_entries(gt, self.label_to_id),
                                           EP.make_metric_entries(pred, self.label_to_id), self.proc_info)
            direction = psr_events.direction_of(v, "disassemble" if "Disassembly" in v else "reassemble")
            gl, pl = [e["label"] for e in gt], [e["label"] for e in pred]
            for budget in BUDGETS:
                res = psr_metrics.closest_valid_order_distance(gl, pl, self.prereq[direction], variant="unrestricted",
                                                               max_expansions=budget, max_states=max(4_000_000, budget * 8))
                if res.status != "budget":
                    break
            rows.append({"recording": v, "n": res.n, "pos": res.pos, "exact": res.status != "budget", "f1": sm["f1"],
                         "delay_s": sm["avg_delay"] / FPS})
        pos = [r["pos"] for r in rows if r["n"] >= 1]
        return {"pos": float(np.mean(pos)), "f1": float(np.mean([r["f1"] for r in rows])),
                "delay_s": float(np.mean([r["delay_s"] for r in rows])), "recordings": len(rows),
                "exact": all(r["exact"] for r in rows), "per_recording": rows}
