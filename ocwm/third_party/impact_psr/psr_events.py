"""Shared PSR step-event definitions and precedence-graph helpers for IMPACT.

Step events (``legacy=True`` selects the v1.0/v1.1 behaviour)
-------------------------------------------------------------
Component states are ``1`` installed, ``0`` not installed and ``-1`` in an
intermediate / incorrect state.  Disassembly components typically go
``1 -> -1 -> 0`` and reassembly components ``0 -> -1 -> 1``.

Corrected (completion-based) definition, default:

* reaching ``1`` (from ``0`` or ``-1``)  -> ``<component>__install`` completion
* reaching ``0`` (from ``1`` or ``-1``)  -> ``<component>__remove`` completion
* entering ``-1``                        -> no event

Legacy definition (``transition_to_event`` in the v1.1 evaluators):
``0->1 install_ok``, ``0->-1 install_bad``, ``1->0 remove_ok``,
``-1->1 recover_ok``; ``1->-1`` and ``-1->0`` produce no event.  Because
disassembly components go ``1->-1->0``, the legacy definition yields almost no
ground-truth events on disassembly videos.

Precedence graphs
-----------------
``precedence_graph.json`` stores dataset-level graphs, one per event
source (``asr_completion`` for the indirect ASR->PSR pipelines and
``psr_labels`` for ``PSR_labels.csv``) and per direction (``assemble``,
``disassemble``).  An edge ``a -> b`` is kept iff ``a`` and ``b`` co-occur in at
least ``min_support`` (5) trials of that direction and in all but at most one of
them all occurrences of ``a`` complete strictly before every occurrence of
``b``.  The trials whose recorded order violates the graph (POS(GT, GT) < 1) are
listed in the graph file (``meta.gt_invalid_trials``).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

DIRECTIONS = ("assemble", "disassemble")
EVENT_SOURCES = ("asr_completion", "psr_labels")


# ---------------------------------------------------------------------------
# event definitions
# ---------------------------------------------------------------------------


def transition_to_event(prev_s: int, curr_s: int, comp_name: str, legacy: bool = False) -> Optional[str]:
    if prev_s == curr_s:
        return None
    if legacy:
        if prev_s == -1 and curr_s == 0:
            return None
        if prev_s == 0 and curr_s == 1:
            return f"{comp_name}__install_ok"
        if prev_s == 0 and curr_s == -1:
            return f"{comp_name}__install_bad"
        if prev_s == 1 and curr_s == 0:
            return f"{comp_name}__remove_ok"
        if prev_s == -1 and curr_s == 1:
            return f"{comp_name}__recover_ok"
        return None
    if curr_s == 1:
        return f"{comp_name}__install"
    if curr_s == 0:
        return f"{comp_name}__remove"
    return None


def events_from_state_sequence(
    state_sequence: Sequence[dict],
    component_names: Sequence[str],
    legacy: bool = False,
    include_event_types: Optional[Iterable[str]] = None,
    max_frame: Optional[int] = None,
) -> List[Tuple[int, str]]:
    """Events from an ASR ``state_sequence`` (sparse; same order as the dense
    extraction: by frame, then by component index)."""
    include = set(include_event_types) if include_event_types else None
    events: List[Tuple[int, str]] = []
    for prev, curr in zip(state_sequence, state_sequence[1:]):
        frame = int(curr["frame"])
        if max_frame is not None and frame >= max_frame:
            break
        for k, (a, b) in enumerate(zip(prev["state"], curr["state"])):
            label = transition_to_event(int(a), int(b), component_names[k], legacy=legacy)
            if label is None:
                continue
            if include is not None and label.split("__", 1)[1] not in include:
                continue
            events.append((frame, label))
    return events


def psr_label_events(csv_path, proc_info_by_id: Dict[int, dict], component_names: Sequence[str],
                     alias_map: Optional[Dict[str, str]] = None) -> List[Tuple[int, str]]:
    """``Install``/``Remove`` rows of ``PSR_labels.csv`` as ``(frame, comp__install|remove)``."""
    alias_map = alias_map or {}
    events = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            frame = int(Path(row[0]).stem)
            info = proc_info_by_id[int(row[1])]
            raw = component_names[info["state_idx"]]
            comp = alias_map.get(raw, raw)
            desc = info["description"]
            if desc.startswith("Install "):
                events.append((frame, f"{comp}__install"))
            elif desc.startswith("Remove "):
                events.append((frame, f"{comp}__remove"))
    return events


def direction_of(video_name: str = "", workflow: str = "") -> str:
    text = f"{workflow} {video_name}".lower()
    if "disassembl" in text:
        return "disassemble"
    if "reassembl" in text or "assembl" in text:
        return "assemble"
    raise ValueError(f"Cannot infer direction from video={video_name!r} workflow={workflow!r}")


# ---------------------------------------------------------------------------
# dataset-level precedence graph
# ---------------------------------------------------------------------------


def mine_precedence(
    trials: Sequence[Sequence[Tuple[int, str]]], min_support: int = 5, max_violations: int = 1
) -> Dict[str, object]:
    """Precedence edges with a one-trial tolerance.

    ``a -> b`` is an edge iff ``a`` and ``b`` co-occur in at least ``min_support``
    trials and, in all but at most ``max_violations`` of them, every occurrence of
    ``a`` completes strictly before every occurrence of ``b``.  Raises if the
    resulting graph is cyclic.
    """
    first: List[Dict[str, int]] = []
    last: List[Dict[str, int]] = []
    nodes = set()
    for events in trials:
        f, l = {}, {}
        for frame, label in events:
            nodes.add(label)
            f[label] = min(frame, f.get(label, frame))
            l[label] = max(frame, l.get(label, frame))
        first.append(f)
        last.append(l)
    edges = []
    for a in sorted(nodes):
        for b in sorted(nodes):
            if a == b:
                continue
            support = 0
            violations = 0
            for f, l in zip(first, last):
                if a in f and b in f:
                    support += 1
                    if not l[a] < f[b]:
                        violations += 1
            if support >= min_support and violations <= max_violations:
                edges.append((a, b, support, violations))
    prereq: Dict[str, List[str]] = {node: [] for node in sorted(nodes)}
    for a, b, _, _ in edges:
        prereq[b].append(a)
    _assert_acyclic(prereq)
    return {
        "nodes": sorted(nodes),
        "edges": [[a, b, s, v] for a, b, s, v in edges],
        "prereq": {k: sorted(v) for k, v in prereq.items()},
        "num_trials": len(trials),
    }


def _assert_acyclic(prereq: Dict[str, List[str]]) -> None:
    state: Dict[str, int] = {}

    def visit(node, stack):
        if state.get(node) == 2:
            return
        if state.get(node) == 1:
            raise ValueError(f"precedence graph is cyclic: {stack + [node]}")
        state[node] = 1
        for pre in prereq.get(node, []):
            visit(pre, stack + [node])
        state[node] = 2

    for node in prereq:
        visit(node, [])


def transitive_reduction(edges: Sequence[Sequence]) -> List[List]:
    succ: Dict[str, set] = {}
    for a, b, *_ in edges:
        succ.setdefault(a, set()).add(b)
    keep = []
    for edge in edges:
        a, b = edge[0], edge[1]
        redundant = any(b in succ.get(c, ()) for c in succ.get(a, ()) if c != b)
        if not redundant:
            keep.append(list(edge))
    return keep


def load_precedence_graph(path, source: str, direction: str, alias_map: Optional[Dict[str, str]] = None) -> Dict[str, List[str]]:
    """Prerequisite map ``label -> [labels that must complete first]``.

    Labels are ``<component>__install|remove`` with component names passed
    through ``alias_map`` (so they match the evaluator's own normalisation).
    """
    with open(path, "r", encoding="utf-8") as f:
        graph = json.load(f)
    if source not in graph["graphs"]:
        raise KeyError(f"Event source {source!r} not in {path}")
    sub = graph["graphs"][source][direction]
    alias_map = alias_map or {}

    def norm(label):
        comp, kind = label.split("__", 1)
        return f"{alias_map.get(comp, comp)}__{kind}"

    prereq: Dict[str, List[str]] = {}
    for dst, srcs in sub["prereq"].items():
        prereq.setdefault(norm(dst), [])
        prereq[norm(dst)].extend(norm(s) for s in srcs)
    return {k: sorted(set(v)) for k, v in prereq.items()}
