"""Shared Procedure Order Similarity (POS) computation for IMPACT PSR.

POS compares a predicted step sequence ``p`` (length ``m``) with the closest
valid ordering of the ground-truth steps ``R`` (length ``n``) under a
prerequisite graph:

    d* = min over linear extensions pi of the GT occurrence poset of DL(pi, p)
    POS = 1 - min(d* / n, 1)

Costs follow IndustReal: insertion = deletion = 1, substitution = 2 and
transposition = 1.  Two Damerau-Levenshtein (DL) variants are supported:

``unrestricted`` (default)
    Lowrance-Wagner DL, as ``weighted_levenshtein.dam_lev`` used by the
    IndustReal and STORM-PSR evaluators.  A transposed pair may have deleted /
    inserted symbols between its two halves.
``osa``
    Restricted (optimal string alignment) DL, i.e. only adjacent transpositions.
    This is what the IMPACT v1.0/v1.1 evaluators used.

The exact value is computed by a decision procedure that never changes the
definition, only the computation:

1. trivial cases (``n <= 1``), the length bound and the label-count bound;
2. the precedence-inversion lower bound LB2 (Dilworth antichain of the
   prediction under the GT poset);
3. a constructive greedy upper bound UB (a valid linear extension) and the
   recorded GT order when it is valid; ``LB2 == UB`` is an exact answer;
4. otherwise a branch-and-bound A* over states
   ``(placed-GT mask, consumed-prediction prefix, open transposition)`` with the
   admissible and consistent label-count heuristic, deep-first tie-breaking
   ``(f, -g)``, pruning at ``f >= min(n, UB)``, no unbounded caches, no parent
   pointers and an expansion budget.  If the budget is ever exhausted the result
   is reported as an interval and flagged (``status == "budget"``); videos are
   never dropped.

``min(d*, n)`` is identical to the released ``closest_valid_topological_order_exact``
(with ``variant="osa"``) wherever that function terminates.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Hashable, Iterable, List, Optional, Sequence

INS_COST = 1
DEL_COST = 1
SUB_COST = 2
TRANS_COST = 1

DEFAULT_MAX_EXPANSIONS = 500_000
DEFAULT_MAX_STATES = 4_000_000
VARIANTS = ("unrestricted", "osa")


# ---------------------------------------------------------------------------
# Damerau-Levenshtein distances
# ---------------------------------------------------------------------------


def dl_osa(seq_a: Sequence[Hashable], seq_b: Sequence[Hashable]) -> int:
    """Restricted (OSA) Damerau-Levenshtein distance with IndustReal weights."""
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b * INS_COST
    if len_b == 0:
        return len_a * DEL_COST
    dist = [[0] * (len_b + 1) for _ in range(len_a + 1)]
    for i in range(len_a + 1):
        dist[i][0] = i * DEL_COST
    for j in range(len_b + 1):
        dist[0][j] = j * INS_COST
    for i in range(1, len_a + 1):
        for j in range(1, len_b + 1):
            sub = 0 if seq_a[i - 1] == seq_b[j - 1] else SUB_COST
            best = min(dist[i - 1][j] + DEL_COST, dist[i][j - 1] + INS_COST, dist[i - 1][j - 1] + sub)
            if i > 1 and j > 1 and seq_a[i - 1] == seq_b[j - 2] and seq_a[i - 2] == seq_b[j - 1]:
                best = min(best, dist[i - 2][j - 2] + TRANS_COST)
            dist[i][j] = best
    return dist[len_a][len_b]


def dl_unrestricted(seq_a: Sequence[Hashable], seq_b: Sequence[Hashable]) -> int:
    """Unrestricted (Lowrance-Wagner) Damerau-Levenshtein distance.

    Same recurrence and weights as ``weighted_levenshtein.dam_lev`` with
    insert = delete = 1, substitute = 2, transpose = 1.
    """
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b * INS_COST
    if len_b == 0:
        return len_a * DEL_COST
    inf = (len_a + len_b + 1) * (SUB_COST + INS_COST + DEL_COST)
    # d[i + 1][j + 1] holds the distance between seq_a[:i] and seq_b[:j]
    d = [[inf] * (len_b + 2) for _ in range(len_a + 2)]
    for i in range(len_a + 1):
        d[i + 1][1] = i * DEL_COST
    for j in range(len_b + 1):
        d[1][j + 1] = j * INS_COST
    last_row: Dict[Hashable, int] = {}
    for i in range(1, len_a + 1):
        last_col = 0
        for j in range(1, len_b + 1):
            i1 = last_row.get(seq_b[j - 1], 0)
            j1 = last_col
            if seq_a[i - 1] == seq_b[j - 1]:
                cost = 0
                last_col = j
            else:
                cost = SUB_COST
            d[i + 1][j + 1] = min(
                d[i][j] + cost,
                d[i + 1][j] + INS_COST,
                d[i][j + 1] + DEL_COST,
                d[i1][j1] + (i - i1 - 1) * DEL_COST + TRANS_COST + (j - j1 - 1) * INS_COST,
            )
        last_row[seq_a[i - 1]] = i
    return d[len_a + 1][len_b + 1]


def dl_distance(seq_a: Sequence[Hashable], seq_b: Sequence[Hashable], variant: str = "unrestricted") -> int:
    if variant == "unrestricted":
        return dl_unrestricted(seq_a, seq_b)
    if variant == "osa":
        return dl_osa(seq_a, seq_b)
    raise ValueError(f"Unknown DL variant: {variant!r} (expected one of {VARIANTS})")


# ---------------------------------------------------------------------------
# GT occurrence poset
# ---------------------------------------------------------------------------


def build_occurrence_prereq_masks(gt_labels: Sequence[str], prereq: Dict[str, Iterable[str]]) -> List[int]:
    """Occurrence-level predecessor bitmasks (identical to the released evaluators).

    Every occurrence of a prerequisite label precedes every occurrence of the
    dependent label, and repeated labels are chained in GT order.
    """
    n = len(gt_labels)
    predecessor_masks = [0] * n
    occurrences_by_label: Dict[str, List[int]] = defaultdict(list)
    for idx, label in enumerate(gt_labels):
        occurrences_by_label[label].append(idx)
        if len(occurrences_by_label[label]) > 1:
            predecessor_masks[idx] |= 1 << occurrences_by_label[label][-2]
    for dst_idx, label_b in enumerate(gt_labels):
        for label_a in prereq.get(label_b, []) or []:
            for src_idx in occurrences_by_label.get(label_a, []):
                if src_idx != dst_idx:
                    predecessor_masks[dst_idx] |= 1 << src_idx
    return predecessor_masks


def _available(mask: int, n: int, predecessor_masks: Sequence[int]) -> List[int]:
    out = []
    for idx in range(n):
        if (mask >> idx) & 1:
            continue
        if predecessor_masks[idx] & ~mask:
            continue
        out.append(idx)
    return out


def is_valid_order(order_indices: Sequence[int], predecessor_masks: Sequence[int]) -> bool:
    mask = 0
    for idx in order_indices:
        if predecessor_masks[idx] & ~mask:
            return False
        mask |= 1 << idx
    return True


def gt_order_is_valid(gt_labels: Sequence[str], prereq: Dict[str, Iterable[str]]) -> bool:
    """True iff the recorded GT order is itself a valid ordering (POS(GT, GT) = 1)."""
    masks = build_occurrence_prereq_masks(gt_labels, prereq)
    return is_valid_order(range(len(gt_labels)), masks)


def gt_order_violations(gt_labels: Sequence[str], prereq: Dict[str, Iterable[str]]) -> List[tuple]:
    """(step, prerequisite) pairs where some occurrence of the prerequisite is
    recorded after an occurrence of the step."""
    last_pos: Dict[str, int] = {}
    for idx, label in enumerate(gt_labels):
        last_pos[label] = idx
    violations = []
    for idx, label in enumerate(gt_labels):
        for pre in prereq.get(label, []) or []:
            if pre != label and last_pos.get(pre, -1) > idx and (label, pre) not in violations:
                violations.append((label, pre))
    return violations


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------


def label_count_lower_bound(seq_a: Sequence[Hashable], seq_b: Sequence[Hashable]) -> int:
    counts: Dict[Hashable, int] = defaultdict(int)
    for label in seq_a:
        counts[label] += 1
    for label in seq_b:
        counts[label] -= 1
    return int(sum(abs(delta) for delta in counts.values()))


def _label_closure(gt_labels: Sequence[str], prereq: Dict[str, Iterable[str]]) -> Dict[str, set]:
    """Transitive closure of the label-level precedence restricted to GT labels.

    Returns ``before[b] = {a : a must precede b}``.  Only labels present in the GT
    participate, exactly as in the occurrence poset.
    """
    present = set(gt_labels)
    direct = {b: {a for a in (prereq.get(b, []) or []) if a in present and a != b} for b in present}
    before: Dict[str, set] = {}

    def visit(label, stack):
        if label in before:
            return before[label]
        if label in stack:  # cycle: treated as infeasible elsewhere
            return set()
        stack.add(label)
        acc = set()
        for a in direct[label]:
            acc.add(a)
            acc |= visit(a, stack)
        stack.discard(label)
        before[label] = acc
        return acc

    for label in present:
        visit(label, set())
    return before


def _max_antichain(pred_items: Sequence[str], before: Dict[str, set]) -> int:
    """Largest set of prediction positions with no precedence inversion.

    Positions i < k are comparable iff label(k) must precede label(i).  The
    relation is a strict partial order, so the maximum antichain equals the
    number of items minus a maximum bipartite matching (Dilworth / Koenig).
    """
    size = len(pred_items)
    if size <= 1:
        return size
    adjacency = [[] for _ in range(size)]
    for i in range(size):
        li = pred_items[i]
        bi = before.get(li, set())
        for k in range(i + 1, size):
            if pred_items[k] in bi:
                adjacency[i].append(k)
    match_right = [-1] * size

    def augment(u, seen):
        for v in adjacency[u]:
            if seen[v]:
                continue
            seen[v] = True
            if match_right[v] < 0 or augment(match_right[v], seen):
                match_right[v] = u
                return True
        return False

    matching = 0
    for u in range(size):
        if adjacency[u] and augment(u, [False] * size):
            matching += 1
    return size - matching


def precedence_lower_bound(gt_labels: Sequence[str], pred_labels: Sequence[str], prereq) -> int:
    """LB2 = n + m - M - min(A, M) (admissible for both DL variants)."""
    n, m = len(gt_labels), len(pred_labels)
    gt_counts: Dict[str, int] = defaultdict(int)
    for label in gt_labels:
        gt_counts[label] += 1
    pred_counts: Dict[str, int] = defaultdict(int)
    for label in pred_labels:
        pred_counts[label] += 1
    matches = sum(min(c, pred_counts.get(label, 0)) for label, c in gt_counts.items())
    before = _label_closure(gt_labels, prereq)
    filtered = [label for label in pred_labels if label in gt_counts]
    antichain = _max_antichain(filtered, before)
    return n + m - matches - min(antichain, matches)


def greedy_valid_order(gt_labels: Sequence[str], pred_labels: Sequence[str], predecessor_masks) -> Optional[List[int]]:
    """Valid linear extension that follows the prediction greedily (None if infeasible)."""
    n = len(gt_labels)
    mask = 0
    order: List[int] = []
    for label in pred_labels:
        for idx in _available(mask, n, predecessor_masks):
            if gt_labels[idx] == label:
                mask |= 1 << idx
                order.append(idx)
                break
    while len(order) < n:
        avail = _available(mask, n, predecessor_masks)
        if not avail:
            return None
        mask |= 1 << avail[0]
        order.append(avail[0])
    return order


# ---------------------------------------------------------------------------
# Exact search
# ---------------------------------------------------------------------------


@dataclass
class PosResult:
    """Result of the closest-valid-order computation.

    ``distance`` is ``min(d*, n)`` (exact) for ``n >= 1``; for ``n == 0`` it is
    ``m``.  When ``status == "budget"`` the exact value is only known to lie in
    ``[lower, upper]`` and ``distance`` holds ``upper``.
    """

    distance: int
    n: int
    m: int
    status: str
    lower: int
    upper: int
    expansions: int = 0
    exact: bool = True
    extra: dict = field(default_factory=dict)

    @property
    def pos(self) -> float:
        return pos_from_distance(self.distance, self.n, self.m)

    @property
    def pos_interval(self) -> tuple:
        if self.n == 0:
            return (self.pos, self.pos)
        return (pos_from_distance(self.upper, self.n, self.m), pos_from_distance(self.lower, self.n, self.m))


def pos_from_distance(distance: float, n: int, m: int) -> float:
    if n == 0:
        return 1.0 if m == 0 else 0.0
    return 1.0 - min(distance / n, 1.0)


def closest_valid_order_distance(
    gt_labels: Sequence[str],
    pred_labels: Sequence[str],
    prereq: Dict[str, Iterable[str]],
    variant: str = "unrestricted",
    max_expansions: int = DEFAULT_MAX_EXPANSIONS,
    max_states: int = DEFAULT_MAX_STATES,
) -> PosResult:
    """Exact ``min(d*, n)`` between the prediction and the closest valid GT ordering."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown DL variant: {variant!r}")
    gt_labels = list(gt_labels)
    pred_labels = list(pred_labels)
    n, m = len(gt_labels), len(pred_labels)

    if n == 0:
        return PosResult(m, n, m, "n0", m, m)
    if n == 1:
        d = min(dl_distance(gt_labels, pred_labels, variant), n)
        return PosResult(d, n, m, "n1", d, d)

    predecessor_masks = build_occurrence_prereq_masks(gt_labels, prereq)
    greedy = greedy_valid_order(gt_labels, pred_labels, predecessor_masks)
    if greedy is None:
        # cyclic constraints: no valid ordering exists, POS clips to 0
        return PosResult(n, n, m, "infeasible", n, n)

    if abs(n - m) >= n:
        return PosResult(n, n, m, "len", n, n)
    count_lb = label_count_lower_bound(gt_labels, pred_labels)
    if count_lb >= n:
        return PosResult(n, n, m, "count>=n", n, n)
    lb = max(count_lb, precedence_lower_bound(gt_labels, pred_labels, prereq))
    if lb >= n:
        return PosResult(n, n, m, "lb>=n", n, n)

    ub = dl_distance([gt_labels[i] for i in greedy], pred_labels, variant)
    if is_valid_order(range(n), predecessor_masks):
        ub = min(ub, dl_distance(gt_labels, pred_labels, variant))
    if lb >= ub:
        d = min(ub, n)
        return PosResult(d, n, m, "lb=ub", d, d)

    cap = min(n, ub)
    before = _label_closure(gt_labels, prereq)
    return _astar(gt_labels, pred_labels, predecessor_masks, variant, lb, cap, max_expansions, max_states, before)


def _bits(mask: int):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def _ancestor_masks(predecessor_masks: Sequence[int]) -> Optional[List[int]]:
    """Transitive predecessor masks; None if the occurrence relation is cyclic."""
    n = len(predecessor_masks)
    anc = [0] * n
    done = 0
    order = []
    while len(order) < n:
        progressed = False
        for idx in range(n):
            if (done >> idx) & 1:
                continue
            if predecessor_masks[idx] & ~done:
                continue
            acc = predecessor_masks[idx]
            tmp = predecessor_masks[idx]
            while tmp:
                low = tmp & -tmp
                acc |= anc[low.bit_length() - 1]
                tmp ^= low
            anc[idx] = acc
            done |= 1 << idx
            order.append(idx)
            progressed = True
        if not progressed:
            return None
    return anc


def _astar(gt_labels, pred_labels, predecessor_masks, variant, lb, cap, max_expansions, max_states, before=None) -> PosResult:
    """Branch-and-bound A* over canonical alignments.

    State: ``(placed-GT mask, consumed prediction prefix j, open transposition)``.
    Unmatched GT occurrences cost one insertion wherever they are placed, so
    without loss of generality each one is placed immediately before the first
    matched (or transposed) occurrence that depends on it, or at the end.  A
    match / transposition move therefore inserts the missing ancestors of the
    matched occurrence(s) as one block; this removes the order-ideal explosion
    of the released search while computing the same minimum (verified against
    brute force).

    Heuristic: max(label-count bound, per-state LB2); both admissible.  Improved
    states are re-opened.  Ties in ``f`` are broken towards larger ``g``.
    """
    n, m = len(gt_labels), len(pred_labels)
    unrestricted = variant == "unrestricted"
    anc = _ancestor_masks(predecessor_masks)
    if anc is None:
        return PosResult(n, n, m, "infeasible", n, n)

    label_ids: Dict[str, int] = {}
    for label in list(gt_labels) + list(pred_labels):
        if label not in label_ids:
            label_ids[label] = len(label_ids)
    num_labels = len(label_ids)
    gt_ids = [label_ids[x] for x in gt_labels]
    pred_ids = [label_ids[x] for x in pred_labels]
    total_gt = [0] * num_labels
    for lid in gt_ids:
        total_gt[lid] += 1
    suffix = [[0] * num_labels for _ in range(m + 1)]
    for j in range(m - 1, -1, -1):
        row = list(suffix[j + 1])
        row[pred_ids[j]] += 1
        suffix[j] = row
    occ_by_label: Dict[int, List[int]] = defaultdict(list)
    for idx, lid in enumerate(gt_ids):
        occ_by_label[lid].append(idx)

    # antichain bound of every prediction suffix (labels present in the GT only)
    if before is None:
        before = _label_closure(gt_labels, {})
    gt_set = set(gt_labels)
    antichain = [_max_antichain([x for x in pred_labels[j:] if x in gt_set], before) for j in range(m + 1)]

    all_mask = (1 << n) - 1
    open_slots = 1 + num_labels * num_labels  # 0 = no open transposition
    stride_j = m + 1

    def pack(mask, j, open_code):
        return (mask * stride_j + j) * open_slots + open_code

    def heuristic(mask, j, open_code):
        """max(count bound, LB2) on the cost-to-go; a pending transposition is
        treated as already closed.  None if it can never be closed."""
        rem_gt = list(total_gt)
        tmp = mask
        while tmp:
            low = tmp & -tmp
            rem_gt[gt_ids[low.bit_length() - 1]] -= 1
            tmp ^= low
        rem_pred = suffix[j]
        if open_code:
            lx, ly = divmod(open_code - 1, num_labels)
            if rem_gt[ly] <= 0 or rem_pred[lx] <= 0:
                return None
            rem_gt[ly] -= 1
            rem_pred = list(rem_pred)
            rem_pred[lx] -= 1
        size_gt = sum(rem_gt)
        size_pred = sum(rem_pred)
        matches = 0
        count_bound = 0
        for a, b in zip(rem_gt, rem_pred):
            matches += a if a < b else b
            count_bound += a - b if a > b else b - a
        lb2 = size_gt + size_pred - matches - min(antichain[j], matches)
        return count_bound if count_bound > lb2 else lb2

    best_g: Dict[int, int] = {}
    heap: List[tuple] = []

    def push(mask, j, open_code, g):
        if g >= cap:
            return
        key = pack(mask, j, open_code)
        old = best_g.get(key)
        if old is not None and old <= g:
            return
        h = heuristic(mask, j, open_code)
        if h is None or g + h >= cap:
            return
        best_g[key] = g
        heapq.heappush(heap, (g + h, -g, key))

    push(0, 0, 0, 0)
    expansions = 0

    while heap:
        f, neg_g, key = heapq.heappop(heap)
        g = -neg_g
        if best_g.get(key) != g:
            continue
        rest, open_code = divmod(key, open_slots)
        mask, j = divmod(rest, stride_j)
        if mask == all_mask and j == m and open_code == 0:
            return PosResult(g, n, m, "search", g, g, expansions)
        expansions += 1
        if expansions > max_expansions or len(best_g) > max_states:
            lower = max(lb, min(f, cap))
            return PosResult(cap, n, m, "budget", lower, cap, expansions, exact=False)

        if open_code == 0:
            if j == m:
                push(all_mask, m, 0, g + bin(all_mask & ~mask).count("1") * INS_COST)
                continue
            pj = pred_ids[j]
            push(mask, j + 1, 0, g + DEL_COST)
            for u in occ_by_label.get(pj, ()):
                if (mask >> u) & 1:
                    continue
                need = anc[u] & ~mask
                push(mask | need | (1 << u), j + 1, 0, g + bin(need).count("1") * INS_COST)
            if unrestricted:
                for x in range(n):
                    if (mask >> x) & 1:
                        continue
                    lx = gt_ids[x]
                    if lx == pj or suffix[j + 1][lx] <= 0:
                        continue
                    need = anc[x] & ~mask
                    push(mask | need | (1 << x), j + 1, 1 + lx * num_labels + pj,
                         g + TRANS_COST + bin(need).count("1") * INS_COST)
            elif j + 1 < m:
                lx = pred_ids[j + 1]
                if lx != pj:
                    for x in occ_by_label.get(lx, ()):
                        if (mask >> x) & 1:
                            continue
                        for y in occ_by_label.get(pj, ()):
                            if (mask >> y) & 1 or (anc[x] >> y) & 1:
                                continue
                            need = (anc[x] | anc[y]) & ~mask & ~(1 << x)
                            # x and y must be adjacent: nothing still missing may depend on x
                            if any((anc[e] >> x) & 1 for e in _bits(need)):
                                continue
                            push(mask | need | (1 << x) | (1 << y), j + 2, 0,
                                 g + TRANS_COST + bin(need).count("1") * INS_COST)
        else:
            lx, ly = divmod(open_code - 1, num_labels)
            if j < m:
                push(mask, j + 1, open_code, g + DEL_COST)
                if pred_ids[j] == lx:
                    for y in occ_by_label.get(ly, ()):
                        if (mask >> y) & 1:
                            continue
                        need = anc[y] & ~mask
                        push(mask | need | (1 << y), j + 1, 0, g + bin(need).count("1") * INS_COST)

    # nothing cheaper than the cap exists: exact
    return PosResult(cap, n, m, "search-exhausted", cap, cap, expansions)


def procedure_order_similarity(
    gt_labels: Sequence[str],
    pred_labels: Sequence[str],
    prereq: Optional[Dict[str, Iterable[str]]] = None,
    variant: str = "unrestricted",
    max_expansions: int = DEFAULT_MAX_EXPANSIONS,
) -> PosResult:
    """POS against the closest valid ordering (``prereq=None`` -> recorded order only)."""
    if prereq is None:
        n, m = len(gt_labels), len(pred_labels)
        if n == 0:
            return PosResult(m, 0, m, "n0", m, m)
        d = min(dl_distance(list(gt_labels), list(pred_labels), variant), n)
        return PosResult(d, n, m, "recorded", d, d)
    return closest_valid_order_distance(gt_labels, pred_labels, prereq, variant, max_expansions)
