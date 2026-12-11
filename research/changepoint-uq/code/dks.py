"""Solvers for  max_{z in {0,1}^p, sum z = k} z' A z  (A symmetric, zero diagonal).
We report values as AVERAGE pairwise entry: z'Az / (k(k-1)), i.e. D(S).
  exact_enum   : exhaustive (small p, k)
  exact_milp   : HiGHS MILP, standard linearisation + degree equalities (exact, certified)
  lp_bound     : LP relaxation of the same model (valid UPPER bound)
  row_bound    : sum over top-k rows of the (k-1) largest entries per row (valid UPPER bound, O(p^2 log p))
  greedy       : add the vertex with the largest gain (fast, weak)
  local_search : greedy + several restarts + best-improvement 1-swaps (fast, strong)
"""
import itertools, time
import numpy as np
import highspy


def subsets(p, k):
    return np.array(list(itertools.combinations(range(p), k)), dtype=np.int16)


def exact_enum(A, k, combos=None, chunk=400000):
    p = A.shape[0]
    if combos is None:
        combos = subsets(p, k)
    pr = list(itertools.combinations(range(k), 2))
    best, arg = -np.inf, None
    for s in range(0, len(combos), chunk):
        C = combos[s:s + chunk]
        v = np.zeros(len(C))
        for i, j in pr:
            v += A[C[:, i], C[:, j]]
        b = np.argmax(v)
        if v[b] > best:
            best, arg = v[b], C[b]
    return 2 * best / (k * (k - 1)), np.sort(arg)


def _model(A, k, relax=False, time_limit=60.0):
    p = A.shape[0]
    h = highspy.Highs(); h.setOptionValue('output_flag', False)
    h.setOptionValue('time_limit', time_limit); h.setOptionValue('threads', 1)
    inf = highspy.kHighsInf
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    nz, ny = p, len(pairs)
    # variables: z_0..z_{p-1}, y_pairs ; maximise sum 2 A_ij y_ij  -> minimise negative
    cost = np.concatenate([np.zeros(nz), -2 * np.array([A[i, j] for i, j in pairs])])
    lp = highspy.HighsLp()
    lp.num_col_ = nz + ny; lp.col_cost_ = cost
    lp.col_lower_ = np.zeros(nz + ny); lp.col_upper_ = np.ones(nz + ny)
    rows_lo, rows_hi, starts, idx, val = [], [], [], [], []
    def add(cols, coefs, lo, hi):
        starts.append(len(idx)); idx.extend(cols); val.extend(coefs); rows_lo.append(lo); rows_hi.append(hi)
    add(list(range(nz)), [1.0] * nz, k, k)
    for t, (i, j) in enumerate(pairs):
        c = nz + t
        add([c, i], [1, -1], -inf, 0); add([c, j], [1, -1], -inf, 0); add([c, i, j], [1, -1, -1], -1, inf)
    # degree equalities: sum_j y_ij - (k-1) z_i = 0   (tightens the relaxation a lot)
    inc = {i: [] for i in range(p)}
    for t, (i, j) in enumerate(pairs):
        inc[i].append(nz + t); inc[j].append(nz + t)
    for i in range(p):
        add(inc[i] + [i], [1.0] * len(inc[i]) + [-(k - 1)], 0, 0)
    lp.num_row_ = len(rows_lo); lp.row_lower_ = np.array(rows_lo, float); lp.row_upper_ = np.array(rows_hi, float)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.array(starts + [len(idx)], dtype=np.int32)
    lp.a_matrix_.index_ = np.array(idx, dtype=np.int32); lp.a_matrix_.value_ = np.array(val, float)
    if not relax:
        lp.integrality_ = [highspy.HighsVarType.kInteger] * nz + [highspy.HighsVarType.kContinuous] * ny
    h.passModel(lp)
    return h, nz


def exact_milp(A, k, time_limit=60.0):
    h, nz = _model(A, k, False, time_limit)
    h.run()
    sol = np.array(h.getSolution().col_value[:nz])
    info = h.getInfo()
    S = np.sort(np.argsort(-sol)[:k])
    val = 2 * A[np.ix_(S, S)].sum() / 2 / (k * (k - 1))
    bound = -info.mip_dual_bound / (k * (k - 1))
    proven = h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    return val, S, bound, proven


def lp_bound(A, k):
    h, _ = _model(A, k, True)
    h.run()
    return -h.getInfo().objective_function_value / (k * (k - 1))


def row_bound(A, k):
    B = A.copy(); np.fill_diagonal(B, -np.inf)
    top = -np.sort(-B, axis=1)[:, :k - 1].sum(1)
    return np.sort(top)[-k:].sum() / (k * (k - 1))


def value(A, S):
    k = len(S)
    return A[np.ix_(S, S)].sum() / (k * (k - 1))


def greedy(A, k, start=None):
    p = A.shape[0]
    if start is None:
        i, j = np.unravel_index(np.argmax(A + np.diag(np.full(p, -np.inf))), A.shape)
        S = [i, j]
    else:
        S = list(start)
    while len(S) < k:
        g = A[:, S].sum(1); g[S] = -np.inf
        S.append(int(np.argmax(g)))
    return np.sort(S)


def swap_improve(A, S):
    S = list(S); p = A.shape[0]
    while True:
        inS = np.zeros(p, bool); inS[S] = True
        g = A[:, S].sum(1)                        # gain of each vertex w.r.t. S
        best, mv = 1e-12, None
        for u in S:
            # replace u by v: delta = g[v] - A[v,u] - g[u]
            d = g - A[:, u] - g[u]; d[inS] = -np.inf
            v = int(np.argmax(d))
            if d[v] > best:
                best, mv = d[v], (u, v)
        if mv is None:
            return np.sort(S)
        S[S.index(mv[0])] = mv[1]


def local_search(A, k, restarts=10, rng=None):
    rng = rng or np.random.default_rng(0)
    p = A.shape[0]
    cands = [greedy(A, k)]
    # spectral start: top-k coordinates of the leading eigenvector
    w, V = np.linalg.eigh(A); v = V[:, -1]; v = v if v.sum() > 0 else -v
    cands.append(np.sort(np.argsort(-v)[:k]))
    for _ in range(restarts):
        cands.append(greedy(A, k, start=list(rng.choice(p, 2, replace=False))))
    best = max((swap_improve(A, c) for c in cands), key=lambda S: value(A, S))
    return value(A, best), best


def timed(f, *a, **kw):
    t = time.perf_counter(); r = f(*a, **kw); return r, time.perf_counter() - t
