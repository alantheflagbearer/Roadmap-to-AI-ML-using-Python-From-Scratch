"""
Day 221: Message Passing -- What Graph Networks Can See, and How Deep to Go

Day 220's network is one member of a family. In MESSAGE PASSING every node
collects messages from its neighbours, combines them with a rule that does
not care about their order (sum, mean or max), and updates its own numbers.
This lesson asks what that recipe can and cannot do.

  1. the recipe in one function: Day 220's average is a special case, and
     renumbering the nodes changes nothing
  2. what sum, mean and max remember about a node's neighbours, counted
  3. every connected graph on 7 nodes: which ones can such a network tell
     apart? Exactly those the Weisfeiler-Leman test (1968) can
  4. averaging again and again: over-smoothing, measured against theory
  5. deep networks: is it smoothing that hurts, or training?

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import itertools                                       # itertools: all small multisets
import os                                              # os: paths
import sys                                             # sys: the import path
import time                                            # time: timings
from concurrent.futures import ProcessPoolExecutor     # several trainings side by side

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one BLAS thread per process (set before NumPy loads)
import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.patches import FancyBboxPatch          # rounded boxes for the diagram

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # this week's parts
import day217_exercise as d217                          # Day 217: Graph, film_graph
import day218_exercise as d218                          # Day 218: label_split, components
import day219_exercise as d219                          # Day 219: fit_softmax, score
import day220_exercise as d220                          # Day 220: norm_graph, film_features, spread

STEPS = (0, 1, 2, 4, 8, 16, 32, 64, 128)                # how many averages in section 4
DEPTHS, DRAWS = (2, 4, 8, 16, 32), 6                    # layers in section 5; draws of the labels there


# =============================================================================
# THE PARTS (copied unchanged into day221_exercise.py)
# =============================================================================
def message_pass(g, H, how):                            # every node combines its neighbours' rows of H; "sum", "mean" or "max"
    if how == "max":                                                                  # the largest value of each column
        out = np.zeros(H.shape); some = g.degree() > 0                                # nodes with no neighbours keep 0
        out[some] = np.maximum.reduceat(H[g.idx], g.ptr[:-1][some], axis=0); return out  # one maximum per neighbour list
    M = g.matmul(H); return M if how == "sum" else M / np.maximum(g.degree(), 1)[:, None]  # links weighted by g.w; divided by the number of neighbours


def union(graphs):                                      # many graphs side by side in one: (big graph, which graph each node came from)
    sizes = [g.n for g in graphs]; start = np.r_[0, np.cumsum(sizes)]                 # where each graph's nodes begin
    src, dst = (np.concatenate([a + s for a, s in zip(b, start)]) for b in ([g.rows() for g in graphs], [g.idx for g in graphs]))  # shifted arcs
    return d217.Graph(int(start[-1]), src, dst), np.repeat(np.arange(len(graphs)), sizes)  # no links between them


def wl_colors(g, rounds, start=None):                   # Weisfeiler-Leman: repaint every node by its colour and its neighbours' colours
    c = np.zeros(g.n, int) if start is None else np.unique(start, return_inverse=True)[1]  # one colour for all, or given ones
    for _ in range(rounds):                                                           # every round
        key = [(int(c[u]), tuple(sorted(c[g.neighbors(u)].tolist()))) for u in range(g.n)]  # own colour + the neighbours' colours, sorted
        name = {k: i for i, k in enumerate(sorted(set(key)))}; c = np.array([name[k] for k in key])  # equal descriptions, equal new colour
    return c                                                                          # a colour per node


def signatures(c, owner):                               # per graph: its nodes' colours, sorted. Different -> the graphs surely differ
    o = np.lexsort((c, owner)); cut = np.flatnonzero(np.diff(owner[o])) + 1           # by graph, then by colour
    return [tuple(x.tolist()) for x in np.split(c[o], cut)]                           # one tuple per graph


def random_net(g, owner, how, layers, rng, H=None, width=32):  # an untrained message-passing network; one row of numbers per graph
    H = np.ones((g.n, 1)) if H is None else H                                         # every node starts the same, or as given
    for _ in range(layers):                                                           # every layer
        A, B = rng.randn(2, H.shape[1], width) / np.sqrt(H.shape[1])                  # random weights for itself and for the messages
        H = np.tanh(H @ A + message_pass(g, H, how) @ B + rng.randn(width))           # update
    R = np.zeros((owner[-1] + 1, H.shape[1])); np.add.at(R, owner, H); return R       # add up each graph's nodes


def deep_grads(W, B, S, X, Y, train, wd, skip):         # L averaging layers between two ordinary ones: loss, gradients, scores, last hidden values
    H, Z, m = [X @ W[0] + B[0]], [], int(train.sum())                                 # into the hidden size
    for w, b in zip(W[1:-1], B[1:-1]):                                                # every layer
        Z.append(d220.spread(S, H[-1]) @ w + b); H.append(np.maximum(Z[-1], 0) + (H[-1] if skip else 0))  # average, weights, ReLU; + the old values
    O = H[-1] @ W[-1] + B[-1]; P = O - O.max(1, keepdims=True); P = P - np.log(np.exp(P).sum(1, keepdims=True))  # scores; log-probabilities
    loss = -(Y * P)[train].sum() / m + wd / 2 * sum((w ** 2).sum() for w in W); d = (np.exp(P) - Y) * train[:, None] / m  # loss; its slope
    GW, GB = [None] * len(W), [None] * len(B); GW[-1], GB[-1] = H[-1].T @ d + wd * W[-1], d.sum(0); D = d @ W[-1].T  # output layer
    for j in range(len(Z) - 1, -1, -1):                                               # backwards through the layers
        dz = D * (Z[j] > 0); GW[j + 1], GB[j + 1] = d220.spread(S, H[j]).T @ dz + wd * W[j + 1], dz.sum(0)  # through the ReLU
        D = d220.spread(S, dz @ W[j + 1].T) + (D if skip else 0)                      # to the layer below; the skip passes it on unchanged
    GW[0], GB[0] = X.T @ D + wd * W[0], D.sum(0); return loss, GW, GB, O, H[-1]       # input layer


def train_deep(S, X, y, train, layers, skip, h=16, wd=5e-4, epochs=200, lr=0.01, seed=0):  # Adam; S None: no graph
    rng, F, k = np.random.RandomState(seed), np.float32, y.max() + 1; Y = np.eye(k, dtype=F)[y]; X = X.astype(F)  # single precision
    S = None if S is None else S.dense().astype(F); size = [X.shape[1]] + [h] * (layers + 1) + [k]  # Day 220's choice; layer widths
    P = [(rng.uniform(-1, 1, (a, b)) * np.sqrt(6 / (a + b))).astype(F) for a, b in zip(size, size[1:])] + [np.zeros(b, F) for b in size[1:]]  # weights, then biases
    n, m, v = len(size) - 1, [0 * p for p in P], [0 * p for p in P]                   # how many weight arrays; Adam's averages
    for t in range(1, epochs + 1):                                                    # full-batch steps
        _, GW, GB, _, _ = deep_grads(P[:n], P[n:], S, X, Y, train, wd, skip)          # gradients
        for j, g in enumerate(GW + GB):                                               # every array
            m[j] = 0.9 * m[j] + 0.1 * g; v[j] = 0.999 * v[j] + 0.001 * g * g          # averages
            P[j] = P[j] - lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)  # step
    _, _, _, O, H = deep_grads(P[:n], P[n:], S, X, Y, train, wd, skip); return O.argmax(1), H  # guesses; last hidden values


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section heading
    print("\n" + "=" * 78); print(title); print("=" * 78)


def demo_recipe():                                      # the recipe, and what order-free means
    head("1. One recipe: message, combine, update")                                   # the heading
    g, _, _, _ = d217.film_graph(); rng = np.random.RandomState(0); H = rng.randn(g.n, 5); S = d220.norm_graph(g)  # films; made-up numbers
    print(f"Day 220's average is message passing with weighted links and a sum: same numbers {bool(np.allclose(message_pass(S, H, 'sum'), d220.spread(S, H)))}")
    p = rng.permutation(g.n); new = np.argsort(p); h = d217.Graph.from_edges(g.n, new[g.edges()])  # renumber: old node p[i] becomes i
    for how in ("sum", "mean", "max"):                                                # renumber first or last
        print(f"   {how:4s}: renumbering the films, then combining = combining, then renumbering: {bool(np.allclose(message_pass(h, H[p], how), message_pass(g, H, how)[p]))}")
    first = lambda q, X: X[q.idx[q.ptr[:-1]]]                                         # a rule that depends on the numbering
    print(f"   'take the first neighbour in the list': {bool(np.allclose(first(h, H[p]), first(g, H)[p]))}")


def demo_combine():                                     # what survives the combination
    head("2. What sum, mean and max remember")                                        # the heading
    bags = [b for k in range(1, 5) for b in itertools.combinations_with_replacement("RGB", k)]  # up to four neighbours, three colours
    V = {b: np.array([b.count(c) for c in "RGB"], float) for b in bags}               # adding one-hot colours = counting
    f = {"sum": lambda v: v, "mean": lambda v: v / v.sum(), "max": lambda v: (v > 0) * 1.0}  # the three rules on one-hot colours
    print(f"all {len(bags)} possible neighbourhoods of 1 to 4 nodes in three colours; different results:")
    n = {how: len({tuple(np.round(r(v), 9)) for v in V.values()}) for how, r in f.items()}; print("   " + ", ".join(f"{h} {k}" for h, k in n.items()))  # how many can be told apart
    for a, b in ((("R", "G"), ("R", "R", "G", "G")), (("R", "G"), ("R", "R", "G"))):  # two examples
        print(f"   {'+'.join(a)} against {'+'.join(b)}: " + ", ".join(f"{how} {'differs' if (r(V[a]) != r(V[b])).any() else 'the same'}" for how, r in f.items()))
    return n                                                                          # for the figure


def atlas(k):                                           # every connected graph on k nodes, each shape once
    import networkx as nx                                                             # holds a list of all graphs with up to 7 nodes
    G = [q for q in nx.graph_atlas_g() if q.number_of_nodes() == k and nx.is_connected(q)]  # the connected ones
    return [d217.Graph.from_edges(k, sorted(tuple(sorted(e)) for e in q.edges())) for q in G]  # as ours


def triangles(g):                                       # triangles through every node
    A = g.dense(); return np.einsum("ij,jk,ki->i", A, A, A) / 2                       # closed walks of length 3, two per triangle


def demo_wl():                                          # counting what can be told apart
    head("3. Which graphs can message passing tell apart?")                           # the heading
    G = atlas(7); g, own = union(G); deg = g.degree()[:, None] / 3.0; out = {}        # all in one big graph; degrees as an input
    print(f"all {len(G)} connected graphs on 7 nodes, none two alike; how many different answers after 1, 2, 3, 4 rounds")
    wl = [signatures(wl_colors(g, r), own) for r in range(1, 5)]; out["WL"] = [len(set(s)) for s in wl]  # the test
    print(f"   Weisfeiler-Leman test                    {out['WL']}")                 # the yardstick
    for name, H in (("same start", None), ("start: degree", deg)):                    # two kinds of input
        for how in ("sum", "mean", "max"):                                            # each rule
            n = [len({tuple(x) for x in np.round(random_net(g, own, how, r, np.random.RandomState(r), H), 7)}) for r in range(1, 5)]; out[name, how] = n  # random networks
            print(f"   random network, {how:4s}, {name:14s}    {n}")                  # rounds 1 to 4
    R = random_net(g, own, "sum", 4, np.random.RandomState(4)); D = np.abs(R[:, None] - R[None]).max(2); ids = {s: i for i, s in enumerate(set(wl[3]))}  # every pair
    c = np.array([ids[s] for s in wl[3]]); same = c[:, None] == c; np.fill_diagonal(same, False); i, j = np.nonzero(~same & ~np.eye(len(G), dtype=bool))  # what the test says
    print(f"sum network, 4 rounds: pairs the test cannot separate differ by at most {D[same].max():.0e}; all others by at least {D[i, j].min():.0e}")
    tri = np.concatenate([triangles(q) for q in G])[:, None]; n = len({tuple(x) for x in np.round(random_net(g, own, "sum", 4, np.random.RandomState(4), tri), 7)})  # an extra input
    print(f"telling every node how many triangles it is in: {n} of {len(G)} separated")  # beyond the test
    six = atlas(6); u, o = union(six); s = signatures(wl_colors(u, 6), o)             # a smaller example to look at
    a, b = min(((a, b) for a in range(len(six)) for b in range(a) if s[a] == s[b]), key=lambda t: len(six[t[0]].idx))  # the pair with the fewest links
    print(f"6 nodes: {len(set(s))} of {len(six)} separated. A pair that is not, {len(six[a].edges())} links each: triangles {int(triangles(six[a]).sum() / 3)} and {int(triangles(six[b]).sum() / 3)}")
    return out, len(G), (six[a], six[b])                                              # for the figure


def films():                                            # the film graph and its features
    g, y, _, ids = d217.film_graph(); X = d220.film_features(ids); return d220.norm_graph(g), (X - X.mean(0)) / X.std(0), y  # standardised


def averaged(kind):                                     # a linear classifier after k averages (runs in its own process)
    S, X, y = films(); M, H, R, done = S.dense(), X if kind == "features" else np.eye(S.n), [], 0  # matrix; starting numbers
    for k in STEPS:                                                                   # more and more averages
        while done < k:                                                               # the next ones
            H = M @ H; done += 1                                                      # one average, no weights
        R.append([d219.score(d219.fit_softmax(H, y, tr, 0.1).argmax(1), y, te)[1] for tr, _, te in (d218.label_split(y, 10, s) for s in range(20))])  # per genre
    return np.array(R)                                                                # steps x draws


def demo_smoothing(ex):                                 # repeated averaging
    head("4. Averaging again and again")                                              # the heading
    S, X, y = films(); d = np.sqrt(np.diff(S.ptr)); u = d / np.linalg.norm(d); w = np.linalg.eigvalsh(S.dense())  # sqrt(degree + 1); eigenvalues
    print(f"largest eigenvalues of S: {w[-1]:.4f}, {w[-2]:.4f}. Repeated averaging must end at one fixed pattern, sqrt(degree + 1),")
    print(f"and what is left of anything else shrinks by at least {w[-2]:.4f} per step in the long run")
    A = [r for r in ex.map(averaged, ("features", "identities"))]; H, left, done = X, [], 0  # accuracies; now the shrinking
    full = np.linalg.norm(X - u[:, None] * (u @ X))                                   # everything but the pattern, at the start
    print("steps   left over   bound     features: test films per genre   identities")  # columns
    for i, k in enumerate(STEPS):                                                     # every number of steps
        while done < k:                                                               # more averages
            H = S.matmul(H); done += 1                                                # one step
        left.append(np.linalg.norm(H - u[:, None] * (u @ H)) / full)                  # what has not been averaged away
        print(f"{k:5d}   {left[-1]:9.4f}   {w[-2] ** k:.4f}   {A[0][i].mean():10.1%}{'':21s}{A[1][i].mean():.1%}")  # a row
    return np.array(left), w[-2], A                                                   # for the figure


def deep(job):                                          # one kind of network at one depth (runs in its own process)
    graph, skip, layers, seeds = job; S, X, y = films(); R = []                       # what to train
    for s in seeds:                                                                   # every draw
        tr, _, te = d218.label_split(y, 10, s); p, H = train_deep(S if graph else None, X, y, tr, layers, skip, seed=s)  # train
        R.append(((p[tr] == y[tr]).mean(), d219.score(p, y, te)[1]))                  # its own 40 films; test films per genre
    return R                                                                          # draws x 2


def demo_depth(ex):                                     # smoothing or training?
    head("5. Deep networks: smoothing, or training?")                                 # the heading
    g, y = d217.karate(); S = d220.norm_graph(g); rng = np.random.RandomState(0); X = rng.randn(34, 3); tr = np.arange(34) % 7 == 0; Y = np.eye(2)[y]; worst = 0.0  # a gradient check first
    for skip in (False, True):                                                        # both kinds
        W = [rng.randn(*s) for s in ((3, 4), (4, 4), (4, 4), (4, 4), (4, 2))]; B = [rng.randn(k) for k in (4, 4, 4, 4, 2)]; f = lambda: deep_grads(W, B, S, X, Y, tr, 0.01, skip); r = f()  # 3 averaging layers
        for P, G in ((W, r[1]), (B, r[2])):                                           # weights and biases
            for w, gw in zip(P, G):                                                   # every array
                for i in np.ndindex(w.shape):                                         # every number
                    old = w[i]; w[i] = old + 1e-6; up = f()[0]; w[i] = old - 1e-6; dn = f()[0]; w[i] = old  # nudge it
                    worst = max(worst, abs((up - dn) / 2e-6 - gw[i]) / max(abs(gw[i]), 1e-3))  # relative error
    print(f"gradient check, 3 averaging layers, with and without skips: largest relative error {worst:.1e}")
    kinds = {"plain": (True, False), "with skips": (True, True), "plain, no graph": (False, False), "with skips, no graph": (False, True)}  # four networks
    jobs = [(*kinds[k], L, range(a, a + 2)) for L in DEPTHS[::-1] for k in kinds for a in range(0, DRAWS, 2)]; t0 = time.time(); R = {}  # deepest first: they take longest
    for j, r in zip(jobs, ex.map(deep, jobs)):                                        # collect
        R.setdefault((j[0], j[1], j[2]), []).extend(r)                                # by network and depth
    print(f"16 hidden units, features, 10 labels per genre, 200 passes, {DRAWS} draws, no tuning per depth ({time.time() - t0:.0f} s)")
    print("share of its own 40 training films right / test films per genre")          # what is shown
    print("averaging layers:         " + "".join(f"{L:>16d}" for L in DEPTHS))        # columns
    for name, k in kinds.items():                                                     # a row per network
        print(f"{name:26s}" + "".join(f"{np.mean(R[k + (L,)], 0)[0]:>9.0%} / {np.mean(R[k + (L,)], 0)[1]:.0%}" for L in DEPTHS))  # both scores
    print(f"standard error of a test score at most {max(np.std(v, 0, ddof=1)[1] for v in R.values()) / np.sqrt(DRAWS):.1%}")
    return kinds, R                                                                   # for the figure


def plot_results(bags, wl, smooth, depth):              # the figure
    import networkx as nx                                                             # only to place the dots
    out, total, pair = wl; fig, axs = plt.subplots(2, 3, figsize=(15.5, 9)); ax = axs[0, 0]  # 1: neighbourhoods
    b = ax.bar(list(bags), list(bags.values()), color=["C0", "C1", "C2"]); ax.bar_label(b); ax.axhline(bags["sum"], color="0.6", ls=":")  # how many each rule separates
    ax.set_ylabel("different results"); ax.set_ylim(0, 40); ax.set_title(f"1. All {bags['sum']} neighbourhoods of 1 to 4 nodes, 3 colours", fontsize=10)  # labels
    ax = axs[0, 1]; x = np.arange(1, 5)                                               # 2: counts of graphs
    for k, st, lab in (("WL", "k-", "Weisfeiler-Leman test"), (("same start", "sum"), "oC0", "sum"), (("same start", "mean"), "xC1", "mean, and max"), (("start: degree", "mean"), "s--C1", "mean, given degrees"), (("start: degree", "max"), "^--C2", "max, given degrees")):  # lines
        ax.plot(x, out[k], st, label=lab, ms=9 if st == "oC0" else 6, mfc="none" if st == "oC0" else None)  # rounds against graphs
    ax.axhline(total, color="0.6", ls=":"); ax.set_xticks(x); ax.set_ylim(-20, 910); ax.set_xlabel("rounds (layers)"); ax.set_ylabel("graphs told apart")  # the ceiling; axes
    ax.legend(fontsize=8, loc="center right", bbox_to_anchor=(1, 0.4)); ax.set_title(f"2. All {total} connected graphs on 7 nodes (dotted)", fontsize=10)  # title
    ax = axs[0, 2]                                                                    # 3: the pair
    for q, dx in zip(pair, (0, 3)):                                                   # side by side
        pos = nx.kamada_kawai_layout(nx.Graph(q.edges().tolist())); P = np.array([pos[k] for k in range(6)]) + [dx, 0]; c = wl_colors(union(pair)[0], 6)[6 * (dx > 0):][:6]  # places; final colours
        for u, v in q.edges():                                                        # links
            ax.plot(P[[u, v], 0], P[[u, v], 1], "k-", lw=1.2, zorder=1)               # a line
        ax.scatter(P[:, 0], P[:, 1], s=330, c=[f"C{k}" for k in c], zorder=2)         # colour: what the test gives each node
        ax.text(dx, -1.4, f"{int(triangles(q).sum() / 3)} triangles", ha="center", fontsize=10)  # the difference
    ax.set_xlim(-1.3, 4.3); ax.set_ylim(-1.6, 1.3); ax.axis("off"); ax.set_title("3. From links alone, no such network separates these two", fontsize=10)  # title
    left, lam, A = smooth; ax = axs[1, 0]; k = np.arange(len(STEPS))                  # 4: smoothing
    for r, lab in zip(A, ("starting from features", "starting from identities")):     # both inputs
        ax.errorbar(k, 100 * r.mean(1), 200 * r.std(1, ddof=1) / np.sqrt(r.shape[1]), marker="o", ms=4, capsize=3, label=lab)  # accuracy
    ax.plot(k, 100 * left, "--", color="0.5", label="share not yet averaged away"); ax.axhline(25, color="k", ls=":", lw=1); ax.set_xticks(k); ax.set_xticklabels(STEPS)  # what is left; one genre for all
    ax.set_xlabel("averages before a linear classifier"); ax.set_ylabel("per cent"); ax.legend(fontsize=8); ax.set_title("4. Averaging without training: test films per genre", fontsize=10)  # labels
    kinds, R = depth                                                                  # 5 and 6: depth
    for ax, w, t in ((axs[1, 1], 0, "5. Trained: its own 40 films right"), (axs[1, 2], 1, "6. Trained: test films, mean of the four genres")):  # two scores
        for j, (name, q) in enumerate(kinds.items()):                                 # each network
            ax.plot(range(len(DEPTHS)), [100 * np.mean(R[q + (L,)], 0)[w] for L in DEPTHS], "oC0" if j % 2 == 0 else "sC1", ls="-" if j < 2 else "--", mfc=None if j < 2 else "w", label=name)  # colour: skips; dashed: no graph
        ax.set_xticks(range(len(DEPTHS))); ax.set_xticklabels(DEPTHS); ax.set_xlabel("averaging layers"); ax.set_ylabel("per cent"); ax.set_ylim(20, 103); ax.set_title(t, fontsize=10); ax.legend(fontsize=8, loc="lower left" if w == 0 else "upper right")  # labels
    fig.suptitle("Day 221: what message passing can see, and how deep to go", fontsize=12); fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(HERE, "message_passing_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # the three steps for one node
    fig, ax = plt.subplots(figsize=(12, 3.9)); ax.set_xlim(0, 12); ax.set_ylim(0, 3.9); ax.axis("off")  # canvas
    for y, t in ((3.1, "u1"), (2.0, "u2"), (0.9, "u3")):                              # three neighbours
        ax.scatter([0.7], [y], s=520, color="#1F6F99"); ax.text(0.7, y, t, color="w", ha="center", va="center", fontsize=10)  # a dot
        ax.annotate("", (3.0, 2.0 + 0.3 * (y - 2.0)), (1.0, y), arrowprops=dict(arrowstyle="->", lw=1.5)); ax.text(1.85, 2.0 + 0.72 * (y - 2.0) + (0.14 if y >= 2 else 0.32), "message", ha="center", fontsize=8.5)  # its message
    for x, w, t, b, c in ((3.1, 2.3, "combine", "sum, mean or max:\nthe order of the\nneighbours is lost", "#FFF3D6"), (6.3, 2.3, "update", "new value of v =\nReLU(own value · A\n+ combined · B + c)", "#E6F1FB"), (9.5, 2.2, "repeat", "after k layers\nv has heard from\neverything within\nk steps", "#E1F5EE")):  # stages
        ax.add_patch(FancyBboxPatch((x, 1.15), w, 1.7, boxstyle="round,pad=0.05", fc=c, ec="k")); ax.text(x + w / 2, 3.15, t, ha="center", fontsize=11, weight="bold"); ax.text(x + w / 2, 2.0, b, ha="center", va="center", fontsize=9.5)  # a box
    for x in (5.55, 8.75):                                                            # the flow
        ax.annotate("", (x + 0.6, 2.0), (x, 2.0), arrowprops=dict(arrowstyle="->", lw=1.5))  # an arrow
    ax.text(6.4, 0.35, "every node does this at the same time, with the same weights A, B and c", ha="center", fontsize=9.5)  # the point
    fig.savefig(os.path.join(HERE, "message_passing_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time(); demo_recipe(); bags = demo_combine(); wl = demo_wl()                   # timing; sections 1 to 3
    with ProcessPoolExecutor(8) as ex:                                                # eight processes
        smooth = demo_smoothing(ex); depth = demo_depth(ex)                           # sections 4 and 5
    plot_results(bags, wl, smooth, depth); draw_diagram()                             # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
