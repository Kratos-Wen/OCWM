# Excerpt of eval.py of the MS-TCN++ code distributed with the IMPACT benchmark (third_party/ms_tcn2/eval.py),
# MIT License, see LICENSE in this folder. The functions below are copied verbatim; the rest of the file (which imports
# torch and the MS-TCN++ model) is not needed for scoring and is omitted.
import numpy as np


def get_transitions(states):
    transitions = []
    for i in range(1, len(states)):
        if states[i] != states[i - 1]:
            transitions.append((i, states[i]))
    return transitions


def compute_transition_scores(pred_states, gt_states, tolerance=30):
    """
    Compute Precision, Recall, F1 for transitions.
    tolerance: frames.
    """
    gt_trans = get_transitions(gt_states)
    pred_trans = get_transitions(pred_states)

    hits_gt = 0
    used_pred = set()

    for gt_t, gt_l in gt_trans:
        for i, (pred_t, pred_l) in enumerate(pred_trans):
            if i in used_pred:
                continue
            if pred_l == gt_l and abs(pred_t - gt_t) <= tolerance:
                hits_gt += 1
                used_pred.add(i)
                break

    recall = hits_gt / len(gt_trans) if gt_trans else 0.0
    precision = hits_gt / len(pred_trans) if pred_trans else 0.0

    if recall + precision == 0:
        return 0.0, 0.0, 0.0
    f1 = 2 * recall * precision / (recall + precision)
    return precision, recall, f1



def build_dense_gt_states(content, T, sample_rate, num_components):
    gt_states = np.zeros((num_components, T), dtype=int)
    seq = content["state_sequence"]

    for i in range(len(seq) - 1):
        frame_start = int(seq[i]["frame"] / sample_rate)
        frame_end = int(seq[i + 1]["frame"] / sample_rate)
        frame_start = max(0, min(frame_start, T))
        frame_end = max(0, min(frame_end, T))
        if frame_end <= frame_start:
            continue
        state_vec = np.array(seq[i]["state"], dtype=int)
        gt_states[:, frame_start:frame_end] = state_vec[:, None]

    if seq:
        last_start = int(seq[-1]["frame"] / sample_rate)
        last_start = max(0, min(last_start, T))
        last_vec = np.array(seq[-1]["state"], dtype=int)
        gt_states[:, last_start:T] = last_vec[:, None]

    return gt_states

