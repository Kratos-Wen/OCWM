"""Step matching and step metrics of the IMPACT procedure-step evaluator.

Excerpt of the benchmark's evaluation script: the functions that turn completion events into metric entries and
score a predicted event sequence against the ground truth (step F1 and completion delay, following the IndustReal
evaluator). Procedure order similarity is computed by ``psr_metrics``; completion events come from ``psr_events``.
Imports are package-relative; the evaluation logic is unchanged.
"""
import json
from pathlib import Path

import numpy as np

from . import psr_events

HERE = Path(__file__).resolve().parent
DEFAULT_PRECEDENCE_GRAPH = HERE / "precedence_graph.json"
DEFAULT_COMPONENT_ALIAS = HERE / "component_alias.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_alias_map(path):
    if not path:
        return {}
    alias_map = load_json(path)
    if not isinstance(alias_map, dict):
        raise ValueError(f"Alias map must be a JSON object: {path}")
    return alias_map


def normalize_component_name(raw_name, alias_map):
    return alias_map.get(raw_name, raw_name)


def build_proc_info(component_names, alias_map):
    labels = []
    for raw_name in component_names:
        component = normalize_component_name(raw_name, alias_map)
        labels.append(f"{component}__install")
        labels.append(f"{component}__remove")
    return [{"id": idx, "description": label} for idx, label in enumerate(labels)]


def get_f1_score(fn_count, fp_count, tp_count):
    positives = tp_count + fn_count
    predicted_positives = tp_count + fp_count
    precision = tp_count / predicted_positives if predicted_positives else 1e-6
    recall = tp_count / positives if positives else 1e-6
    return 2 * (precision * recall) / (precision + recall + 1e-6)


def get_fn_fp_single_entry(gt_frame_n, pred_frame_n, conf_pred):
    sys_fp = False
    per_fn = False
    per_fp = False
    delay = None
    if conf_pred == 0:
        per_fn = True

    delta_frames = pred_frame_n - gt_frame_n
    if delta_frames < 0:
        if conf_pred == 0:
            per_fp = True
        else:
            sys_fp = True
    else:
        delay = delta_frames
    return sys_fp, per_fn, per_fp, delay


def match_indices(idxes_a, all_times_a, idxes_b, all_times_b):
    assert len(idxes_a) >= len(idxes_b)
    times_a = np.ones(len(all_times_a)) * 1e9
    for idx in idxes_a:
        times_a[idx] = all_times_a[idx]
    times_b = np.array([all_times_b[i] for i in idxes_b])
    matching_idxes = []
    for time_b in times_b:
        time_diff = np.abs(times_a - time_b)
        time_diff_pen = np.where(time_diff > 0, time_diff, np.inf)
        min_idx = np.argmin(time_diff_pen)
        matching_idxes.append(min_idx)
        times_a[min_idx] = 1e9
    return matching_idxes


def determine_step_metrics(gt, pred, proc_info):
    gt_obs_times = np.array([entry["frame"] for entry in gt], dtype=int)
    gt_order = np.array([int(entry["id"]) for entry in gt], dtype=int)
    pred_obs_times = np.array([entry["frame"] for entry in pred], dtype=int)
    pred_order = np.array([int(entry["id"]) for entry in pred], dtype=int)
    pred_confs = np.array([int(entry.get("conf", 1)) for entry in pred], dtype=int)

    sys_fns = 0
    sys_fps = 0
    per_fns = 0
    per_fps = 0
    delays = np.empty(len(gt_obs_times), dtype=float)
    delays[:] = np.nan

    for step_info in proc_info:
        idxes_gt = list(np.where(gt_order == step_info["id"])[0])
        idxes_pred = list(np.where(pred_order == step_info["id"])[0])
        calculate = True

        if len(idxes_gt) == len(idxes_pred) and len(idxes_pred) > 1:
            idxes_pred = match_indices(idxes_pred, pred_obs_times, idxes_gt, gt_obs_times)
        elif len(idxes_gt) == 0 and len(idxes_pred) > 0:
            sys_fps += len(idxes_pred)
            per_fps += len(idxes_pred)
            calculate = False
        elif len(idxes_gt) > 0 and len(idxes_pred) == 0:
            sys_fns += len(idxes_gt)
            per_fns += len(idxes_gt)
            calculate = False
        else:
            if len(idxes_gt) > len(idxes_pred):
                sys_fns += len(idxes_gt) - len(idxes_pred)
                per_fns += len(idxes_gt) - len(idxes_pred)
                idxes_gt = match_indices(idxes_gt, gt_obs_times, idxes_pred, pred_obs_times)
            elif len(idxes_pred) > len(idxes_gt):
                sys_fps += len(idxes_pred) - len(idxes_gt)
                per_fps += len(idxes_pred) - len(idxes_gt)
                idxes_pred = match_indices(idxes_pred, pred_obs_times, idxes_gt, gt_obs_times)

        if not calculate:
            continue

        for idx_gt, idx_pred in zip(idxes_gt, idxes_pred):
            gt_frame_n = gt_obs_times[idx_gt]
            pred_frame_n = pred_obs_times[idx_pred]
            conf_pred = pred_confs[idx_pred]
            sys_fp, per_fn, per_fp, delay = get_fn_fp_single_entry(gt_frame_n, pred_frame_n, conf_pred)
            if sys_fp:
                sys_fps += 1
            if per_fn:
                per_fns += 1
            if per_fp:
                per_fps += 1
            if delay is not None:
                delays[idx_gt] = delay

    sys_tps = len(pred_order) - sys_fps
    f1 = get_f1_score(sys_fns, sys_fps, sys_tps)
    valid_delays = delays[~np.isnan(delays)]
    avg_delay = float(np.mean(valid_delays)) if valid_delays.size else 0.0
    return {
        "perception_FPs": per_fps,
        "perception_FNs": per_fns,
        "system_FNs": sys_fns,
        "system_FPs": sys_fps,
        "system_TPs": sys_tps,
        "f1": f1,
        "avg_delay": avg_delay,
    }


def make_metric_entries(events, label_to_id):
    entries = []
    for event in events:
        event_id = label_to_id.get(event["label"])
        if event_id is None:
            continue
        entries.append(
            {
                "frame": event["frame"],
                "id": event_id,
                "description": event["label"],
                "conf": event.get("conf", 1),
            }
        )
    return entries


def dedupe_first_occurrence(events):
    seen = set()
    deduped = []
    dropped = 0
    for event in events:
        label = event["label"]
        if label in seen:
            dropped += 1
            continue
        seen.add(label)
        deduped.append(event)
    return deduped, dropped


def load_asr_completion_events(asr_path, component_names, alias_map):
    """Completion events (reach 1 -> install, reach 0 -> remove) from the ASR states.
    Component names are taken by index from component_names.json."""
    content = load_json(asr_path)
    names = [normalize_component_name(c, alias_map) for c in component_names]
    return [
        {"frame": frame, "label": label, "conf": 1}
        for frame, label in psr_events.events_from_state_sequence(content["state_sequence"], names, legacy=False)
    ]
