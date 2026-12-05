"""Configuration dynamics induced from training state tracks.

A procedure ``d`` has ``J`` components. Each component value is stored as a *code*; ``spec.rank[d][j, code]`` is the rank
of the code in the order in which the component changes in training (-1 = code unused) and ``spec.value[d][j, code]``
its observable value in {-1 (in progress), 0, 1}. A configuration is a vector of codes.

Induction (all from the training tracks of ``d``):

* change types: every distinct multi-component change observed in a training track (one bin may change several
  components); a change is *forward* if every member advances in rank;
* precedence graph ``G_d`` over milestones ``(j, r)`` = "component ``j`` reached rank ``r``": ``(k, r')`` precedes
  ``(j, r)`` if ``(k, r')`` is reached strictly earlier in every one of at least ``min_support`` tracks that reach both;
* admissible configurations: breadth-first enumeration from the training start configurations, following observed
  forward change types and single-component forward changes that respect ``G_d`` (bounded by ``bound`` nodes);
* rates: per change type, the frequency of the change in the training bins where it was admissible, shrunk toward the
  pooled rate with ``SHRINK`` pseudo-bins; single-component changes share one rate per procedure, estimated
  leave-one-participant-out;
* initial distribution: frequency of the training start configurations.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field

import numpy as np

SHRINK = 50.0                 # pseudo-bins at the pooled rate
SINGLE_NUM, SINGLE_DEN = 0.5, 1.0
CONFIGURATION_BOUND = 60000

# change-event classes of the change detector (index = detector output)
NO_CHANGE, LEAVE_IN_PROGRESS, ENTER_IN_PROGRESS, DIRECT = 0, 1, 2, 3
EVENT_CLASSES = ("no_change", "leave_in_progress", "enter_in_progress", "direct")


def event_class(members) -> int:
    """Event class of a change given its members ``[(component, old value, new value), ...]``."""
    if all(to == -1 for _, _, to in members):
        return ENTER_IN_PROGRESS
    if all(fr == -1 for _, fr, _ in members):
        return LEAVE_IN_PROGRESS
    return DIRECT


class ProcedureSpec:
    """Codes, ranks and observable values per procedure.

    procedures   procedure keys (one enumeration per procedure)
    rank[d]      (J, n_codes) rank of every code of every component (-1 = unused)
    value[d]     (J, n_codes) observable value of every code
    bin_frames   frames per bin; ``offset`` = frame of a bin that represents it
    order        None (precedence induced from the tracks) or ``order(spec, tracks, track_ids, d) -> graph``
    constraint   None or ``constraint(d, codes) -> bool`` on the next configuration
    """

    def __init__(self, procedures, rank, value, bin_frames=10, offset=0, threshold=1.0, min_support=5,
                 order=None, constraint=None):
        self.procedures = list(procedures)
        self.rank = {d: np.asarray(rank[d], np.int64) for d in self.procedures}
        self.value = {d: np.asarray(value[d], np.int64) for d in self.procedures}
        self.n_components = self.rank[self.procedures[0]].shape[0]
        self.bin_frames, self.offset = int(bin_frames), int(offset)
        self.threshold, self.min_support = threshold, min_support
        self.order_fn, self.constraint = order, constraint
        self.single_changes = []          # (procedure, component, code from, code to), global order
        for d in self.procedures:
            R = self.rank[d]
            for j in range(self.n_components):
                cs = [c for c in range(R.shape[1]) if R[j, c] >= 0]
                pairs = sorted([(fr, to) for fr in cs for to in cs if R[j, to] > R[j, fr]],
                               key=lambda p: (R[j, p[0]], R[j, p[1]], p[0], p[1]))
                self.single_changes += [(d, j, fr, to) for fr, to in pairs]

    def values(self, d, codes):
        """(K, J) codes -> (K, J) observable values."""
        codes = np.asarray(codes, np.int64)
        return self.value[d][np.arange(self.n_components)[None, :], codes]


def make_track(track_id, participant, procedure, codes, frames):
    """A coded training track: recording id, participant, procedure, (frames, J) codes and frame count."""
    return dict(id=track_id, part=participant, proc=procedure, S=np.asarray(codes, np.int64), n=int(frames))


# ---------------------------------------------------------------------------------------------- change types / order
def extract_change_types(spec, tracks):
    """Adds high-water ranks, change frames, change types and milestone times to every track; returns the change
    types (first-appearance order) and the type ids per procedure."""
    types, key2tid = [], {}
    nC = spec.n_components
    ar = np.arange(nC)[None, :]
    for ti, t in enumerate(tracks):
        d = t["proc"]
        R, V = spec.rank[d], spec.value[d]
        S = t["S"].astype(np.int64)
        t["hwm"] = np.maximum.accumulate(R[ar, S], axis=0)
        cf = np.flatnonzero((S[1:] != S[:-1]).any(1)) + 1
        evs = []
        for f in cf:
            js = np.flatnonzero(S[f] != S[f - 1])
            mem = tuple((int(j), int(S[f - 1, j]), int(S[f, j])) for j in js)
            key = (d, mem)
            if key not in key2tid:
                fwd = all(R[j, to] > R[j, fr] for j, fr, to in mem)
                cls = event_class([(j, int(V[j, fr]), int(V[j, to])) for j, fr, to in mem])
                key2tid[key] = len(types)
                types.append(dict(dir=d, mem=mem, comps=tuple(int(j) for j in js), fwd=fwd, cls=cls, n=0,
                                  parts=set(), tis=set()))
            tid = key2tid[key]
            types[tid]["n"] += 1
            types[tid]["parts"].add(t["part"])
            types[tid]["tis"].add(ti)
            evs.append(tid)
        t["cf"] = cf.astype(np.int64)
        t["evt"] = np.array(evs, np.int64)
        maxr = int(R.max())
        tau = np.full((nC, maxr + 1), np.inf)
        for j in range(nC):
            for r in range(1, maxr + 1):
                w = np.flatnonzero(t["hwm"][:, j] >= r)
                if w.size:
                    tau[j, r] = w[0]
        t["tau"] = tau
    by_proc = {d: [tid for tid, ty in enumerate(types) if ty["dir"] == d] for d in spec.procedures}
    return types, by_proc


def induce_precedence(spec, tracks, track_ids, d):
    """Precedence graph G_d: milestone (j, r) -> set of milestones (k, r') that precede it."""
    TT = [tracks[ti]["tau"] for ti in track_ids if tracks[ti]["proc"] == d]
    P = collections.defaultdict(set)
    if not TT:
        return P
    TT = np.stack(TT)
    nC, maxr = TT.shape[1], TT.shape[2] - 1
    nodes = [(j, r) for j in range(nC) for r in range(1, maxr + 1)]
    for (j, r) in nodes:
        b = TT[:, j, r]
        for (k, rr) in nodes:
            if k == j:
                continue
            a = TT[:, k, rr]
            both = np.isfinite(a) & np.isfinite(b)
            nb_ = int(both.sum())
            if nb_ >= spec.min_support and float(np.mean(a[both] < b[both])) >= spec.threshold:
                P[(j, r)].add((k, rr))
    return P


class Admissibility:
    """Which changes are admissible at (configuration, high-water ranks): observed in the given training tracks,
    forward, and respecting the precedence graph (and the spec's constraint, if any)."""

    def __init__(self, spec, tracks, types, by_proc, track_ids):
        self.spec, self.types, self.by_proc = spec, types, by_proc
        tr = set(track_ids)
        self.vocab = {tid for tid, ty in enumerate(types) if ty["tis"] & tr}
        order = spec.order_fn or induce_precedence
        self.graph = {d: order(spec, tracks, list(track_ids), d) for d in spec.procedures}
        self._cache, self._scache = {}, {}

    def _order_ok(self, d, mem, hw):
        R = self.spec.rank[d]
        newr = {j: R[j, to] for j, fr, to in mem}
        P = self.graph[d]
        for j, fr, to in mem:
            for r in range(R[j, fr] + 1, R[j, to] + 1):
                for (k, rr) in P.get((j, r), ()):
                    if hw[k] >= rr or newr.get(k, -1) >= rr:
                        continue
                    return False
        return True

    def _order_ok_single(self, d, j, fr, to, hw):
        R = self.spec.rank[d]
        P = self.graph[d]
        for r in range(R[j, fr] + 1, R[j, to] + 1):
            for (k, rr) in P.get((j, r), ()):
                if hw[k] >= rr:
                    continue
                return False
        return True

    def _constraint_ok(self, d, x, mem):
        if self.spec.constraint is None:
            return True
        y = np.array(x, np.int64).copy()
        for j, fr, to in mem:
            y[j] = to
        return bool(self.spec.constraint(d, y))

    def _type_ok(self, tid, x, hw):
        ty = self.types[tid]
        if tid not in self.vocab:
            return False
        for j, fr, to in ty["mem"]:
            if x[j] != fr:
                return False
        if not ty["fwd"]:
            return False
        return self._order_ok(ty["dir"], ty["mem"], hw) and self._constraint_ok(ty["dir"], x, ty["mem"])

    def change_types(self, d, x, hw):
        """Observed change types admissible at (x, hw)."""
        key = (d, bytes(np.asarray(x, np.int8)), bytes(np.asarray(hw, np.int8)))
        c = self._cache.get(key)
        if c is None:
            c = [tid for tid in self.by_proc[d] if self._type_ok(tid, x, hw)]
            self._cache[key] = c
        return c

    def single_changes(self, d, x, hw):
        """Indices into spec.single_changes admissible at (x, hw)."""
        key = (d, bytes(np.asarray(x, np.int8)), bytes(np.asarray(hw, np.int8)))
        r = self._scache.get(key)
        if r is None:
            r = []
            xi, hi = np.asarray(x, np.int64), np.asarray(hw, np.int64)
            R = self.spec.rank[d]
            for ai, (dd, j, fr, to) in enumerate(self.spec.single_changes):
                if dd != d or xi[j] != fr or not R[j, to] > R[j, fr]:
                    continue
                if self._order_ok_single(d, j, fr, to, hi) and self._constraint_ok(d, xi, ((j, fr, to),)):
                    r.append(ai)
            self._scache[key] = r
        return r


# ---------------------------------------------------------------------------------------------- enumeration / rates
def enumerate_configurations(spec, tracks, types, adm, track_ids, bound=CONFIGURATION_BOUND):
    """Admissible configurations and their edges per procedure, breadth-first from the training start configurations.
    Nodes are (codes, high-water ranks); edge types index ``types`` (observed changes) or, offset by ``len(types)``,
    ``spec.single_changes``."""
    nT = len(types)
    nC = spec.n_components
    out = {}
    for d in spec.procedures:
        R = spec.rank[d]
        starts = collections.Counter()
        for ti in track_ids:
            t = tracks[ti]
            if t["proc"] != d:
                continue
            starts[(t["S"][0].astype(np.int8).tobytes(), t["hwm"][0].astype(np.int8).tobytes())] += 1
        if not starts:
            continue
        idx, X, HW, src, dst, tid, queue = {}, [], [], [], [], [], []
        for (xb, hb) in starts:
            idx[(xb, hb)] = len(X)
            X.append(np.frombuffer(xb, np.int8).copy())
            HW.append(np.frombuffer(hb, np.int8).copy())
            queue.append(len(X) - 1)
        capped = False
        qi = 0
        while qi < len(queue):
            k = queue[qi]
            qi += 1
            x, hw = X[k], HW[k]
            moves = []
            for e in adm.change_types(d, x.astype(np.int64), hw.astype(np.int64)):
                x2 = x.copy()
                for j, fr_, to in types[e]["mem"]:
                    x2[j] = to
                moves.append((e, x2))
            for ai in adm.single_changes(d, x, hw):
                _, j, fr_, to = spec.single_changes[ai]
                x2 = x.copy()
                x2[j] = to
                moves.append((nT + ai, x2))
            for e, x2 in moves:
                hw2 = np.maximum(hw, R[np.arange(nC), x2.astype(np.int64)].astype(np.int8))
                key = (x2.tobytes(), hw2.tobytes())
                k2 = idx.get(key)
                if k2 is None:
                    if len(X) >= bound:
                        capped = True
                        continue
                    k2 = len(X)
                    idx[key] = k2
                    X.append(x2)
                    HW.append(hw2)
                    queue.append(k2)
                src.append(k)
                dst.append(k2)
                tid.append(e)
        init = np.zeros(len(X))
        tot = sum(starts.values())
        for (xb, hb), c in starts.items():
            init[idx[(xb, hb)]] = c / tot
        out[d] = dict(X=np.array(X), HW=np.array(HW), src=np.array(src, np.int64), dst=np.array(dst, np.int64),
                      tid=np.array(tid, np.int64), init=init, capped=capped)
    return out


def _n_bins(spec, n):
    return max((n - 1 - spec.offset) // spec.bin_frames, 0)


def estimate_rates(spec, tracks, types, adm, track_ids, adm_for):
    """Per-type rates (observed types, then single-component changes); ``adm_for(ids)`` builds an Admissibility on a
    subset of the tracks (leave-one-participant-out estimate of the single-change rate)."""
    nT = len(types)
    risk, ev = np.zeros(nT), np.zeros(nT)
    B = spec.bin_frames
    for ti in track_ids:
        t = tracks[ti]
        d = t["proc"]
        S, HWm = t["S"].astype(np.int64), t["hwm"].astype(np.int64)
        cf, evt = t["cf"], t["evt"]
        for b in range(_n_bins(spec, t["n"])):
            g = b * B + spec.offset
            cands = adm.change_types(d, S[g], HWm[g])
            if not cands:
                continue
            si = np.searchsorted(cf, g, side="right")
            fire = int(evt[si]) if si < len(cf) and cf[si] <= g + B else -1
            for e in cands:
                risk[e] += 1
                ev[e] += e == fire
    pooled = ev.sum() / max(risk.sum(), 1)
    rate = (ev + SHRINK * pooled) / (risk + SHRINK)
    s_risk = {d: 0.0 for d in spec.procedures}
    s_ev = {d: 0.0 for d in spec.procedures}
    parts = sorted(set(tracks[ti]["part"] for ti in track_ids))
    for p in parts:
        adm_p = adm_for([ti for ti in track_ids if tracks[ti]["part"] != p])
        for ti in track_ids:
            t = tracks[ti]
            if t["part"] != p:
                continue
            d = t["proc"]
            S, HWm = t["S"].astype(np.int64), t["hwm"].astype(np.int64)
            cf, evt = t["cf"], t["evt"]
            for b in range(_n_bins(spec, t["n"])):
                g = b * B + spec.offset
                am = adm_p.single_changes(d, S[g].astype(np.int8), HWm[g].astype(np.int8))
                s_risk[d] += len(am)
                si = np.searchsorted(cf, g, side="right")
                if si < len(cf) and cf[si] <= g + B:
                    e = int(evt[si])
                    if e not in adm_p.change_types(d, S[g], HWm[g]):
                        mem = set((j, fr, to) for j, fr, to in types[e]["mem"])
                        s_ev[d] += sum(1 for ai in am if spec.single_changes[ai][1:] in mem)
    single = {d: (s_ev[d] + SINGLE_NUM) / (s_risk[d] + SINGLE_DEN) for d in spec.procedures}
    rates = np.r_[rate, np.array([single[d] for (d, _, _, _) in spec.single_changes])]
    return dict(rates=rates, pooled=float(pooled), n_events=int(ev.sum()), n_risk=int(risk.sum()), single=single)


def type_event_classes(spec, types):
    """Change-detector class of every edge type (observed types, then single-component changes)."""
    cls = [ty["cls"] for ty in types]
    cls += [event_class([(0, int(spec.value[d][j, fr]), int(spec.value[d][j, to]))])
            for (d, j, fr, to) in spec.single_changes]
    return np.array(cls)


@dataclass
class Dynamics:
    """Everything the decoder needs from the training state tracks."""
    spec: ProcedureSpec
    tracks: list
    bound: int = CONFIGURATION_BOUND
    types: list = field(init=False)
    configurations: dict = field(init=False)
    rates: dict = field(init=False)
    edge_classes: np.ndarray = field(init=False)

    def __post_init__(self):
        spec, tracks = self.spec, self.tracks
        self.types, self.by_proc = extract_change_types(spec, tracks)
        ids = list(range(len(tracks)))
        self.admissibility = Admissibility(spec, tracks, self.types, self.by_proc, ids)
        self.configurations = enumerate_configurations(spec, tracks, self.types, self.admissibility, ids, self.bound)
        self.rates = estimate_rates(spec, tracks, self.types, self.admissibility, ids,
                                    lambda sub: Admissibility(spec, tracks, self.types, self.by_proc, sub))
        self.edge_classes = type_event_classes(spec, self.types)

    @property
    def procedures(self):
        """The candidate procedures (keys of ``configurations``)."""
        return list(self.configurations)

    def summary(self):
        """Sizes of the induced dynamics: change types, configurations and edges per procedure, procedures at the
        enumeration bound, pooled rate and number of precedence relations."""
        return {"change_types": len(self.types), "single_changes": len(self.spec.single_changes),
                "configurations": {str(d): int(len(L["X"])) for d, L in self.configurations.items()},
                "edges": {str(d): int(len(L["src"])) for d, L in self.configurations.items()},
                "at_bound": [str(d) for d, L in self.configurations.items() if L["capped"]],
                "pooled_rate": self.rates["pooled"], "precedence_relations":
                    {str(d): int(sum(len(v) for v in P.values())) for d, P in self.admissibility.graph.items()}}
