"""
Day 220: Graph Convolutional Networks from Scratch

Day 219 made vectors first and trained a classifier afterwards. A GRAPH
CONVOLUTIONAL NETWORK (GCN; Kipf and Welling, 2017) does both at once: each
layer replaces a node's numbers by a weighted average over the node and its
neighbours, then applies ordinary weights and a ReLU. Two layers let every
node read everything within two steps, and one loss on a few labelled nodes
trains all of it.

  1. one layer, by hand: the averaging, and why the links are weighted
  2. the backward pass: gradients checked by central differences and
     against PyTorch
  3. the Karate Club with two labelled members
  4. film genres: settings chosen on validation films, watched during
     training; then the test films, next to Days 218 and 219
  5. two controls: the same links shuffled, and films the network never
     saw during training

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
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
import day217_exercise as d217                          # Day 217: Graph, karate, film_graph, GENRES
import day218_exercise as d218                          # Day 218: bfs, label_split
import day219_exercise as d219                          # Day 219: walks, skip-gram, fit_softmax, score

GRID = [(h, wd, drop) for h in (16, 32) for wd in (5e-5, 5e-4, 5e-3, 5e-2, 5e-1) for drop in (0.0, 0.5)]  # hidden units, weight decay, dropout
EPOCHS, EVERY = 300, 10                                 # passes per training; how often it is looked at
PERS, DRAWS = (5, 10, 20), 20                           # labels per genre; random draws of the labelled films


# =============================================================================
# THE PARTS (copied unchanged into day220_exercise.py)
# =============================================================================
def norm_graph(g):                                      # GCN's weights: add a link to itself, then divide by the square roots of both degrees
    me = np.arange(g.n); src, dst = np.r_[g.rows(), me], np.r_[g.idx, me]; d = np.sqrt(g.degree() + 1.0)  # all arcs; root of degree + 1
    return d217.Graph(g.n, src, dst, 1 / (d[src] * d[dst]))                           # S, stored like any other graph


def film_features(ids):                                 # 28 numbers per film from its ratings and raters; the genre is not among them
    d154 = d217.d154; u, i, r, _ = d154.load_movielens(); folder = os.path.join(d154.DATA, "ml-100k")  # ratings; where the tables are
    table = lambda f: [a.split("|") for a in open(os.path.join(folder, f), encoding="latin-1").read().strip().split("\n")]  # one list per line
    who = table("u.user"); age = np.array([int(a[1]) for a in who]); male = np.array([a[2] == "M" for a in who]); job = np.array([a[3] for a in who])  # raters
    year = np.array([float(a[2][-4:]) if a[2] else np.nan for a in table("u.item")]); year[np.isnan(year)] = np.nanmedian(year)  # release years
    X, jobs = [], sorted(set(job))                                                    # one row per film; 21 occupations
    for f in ids:                                                                     # every film
        k = i == f; a = u[k]                                                          # its ratings; who gave them
        X.append([np.log(k.sum()), r[k].mean(), r[k].std(), male[a].mean(), age[a].mean(), age[a].std(), year[f]] + [(job[a] == j).mean() for j in jobs])  # numbers
    return np.array(X)                                                                # films x 28


def spread(S, H):                                       # average over neighbours; with no graph, leave everything as it is
    return H if S is None else S.matmul(H) if isinstance(S, d217.Graph) else S @ H    # S None: an ordinary network; a graph; or its matrix


def forward(W, S, X, drop=0.0, rng=None):               # two layers; X None: every node's input is its own identity (one-hot)
    n = len(W[0]) if X is None else len(X); keep = lambda shape: 1.0 if not drop else (rng.rand(*shape) >= drop).astype(np.float32) / (1 - drop)  # dropout masks
    M0 = keep((n, 1) if X is None else X.shape); X0 = M0 if X is None else X * M0     # input after dropout
    Z = spread(S, X0 * W[0] if X is None else X0 @ W[0]) + W[1]; H = np.maximum(Z, 0)  # layer 1: weights, average, bias, ReLU
    M1 = keep(H.shape); H1 = H * M1                                                   # dropout again
    return spread(S, H1 @ W[2]) + W[3], (X0, Z, M1, H1)                               # layer 2: scores; what the way back needs


def loss_grads(W, S, X, Y, train, wd, drop=0.0, rng=None):  # cross-entropy on the labelled nodes + weight decay, and every gradient
    O, (X0, Z, M1, H1) = forward(W, S, X, drop, rng); m = int(train.sum())            # scores for ALL nodes; how many are labelled
    L = O - O.max(1, keepdims=True); L -= np.log(np.exp(L).sum(1, keepdims=True))     # log-probabilities
    loss = -(Y * L)[train].sum() / m + wd / 2 * sum((w ** 2).sum() for w in (W[0], W[2]))  # only labelled nodes count
    dO = (np.exp(L) - Y) * train[:, None] / m; B = spread(S, dO)                      # error at the scores; sent back to the neighbours (S is symmetric)
    dZ = B @ W[2].T * M1 * (Z > 0); A = spread(S, dZ)                                 # through weights, dropout and ReLU; to the neighbours again
    return loss, [(X0 * A if X is None else X0.T @ A) + wd * W[0], dZ.sum(0), H1.T @ B + wd * W[2], dO.sum(0)]  # W1, b1, W2, b2


def train_gcn(S, X, y, train, h=16, wd=5e-4, drop=0.5, epochs=200, lr=0.01, seed=0, every=0):  # Adam on all nodes at once
    k, rng, F = y.max() + 1, np.random.RandomState(seed), np.float32; f = S.n if X is None else X.shape[1]; Y = np.eye(k, dtype=F)[y]  # classes; dice; inputs
    S, X = S if S is None else S.dense().astype(F), X if X is None else X.astype(F)   # below about 1,000 nodes the full matrix in single precision is faster
    glorot = lambda a, b: rng.uniform(-1, 1, (a, b)) * np.sqrt(6 / (a + b)); W = [w.astype(F) for w in (glorot(f, h), np.zeros(h), glorot(h, k), np.zeros(k))]  # start
    m, v, seen = [0 * w for w in W], [0 * w for w in W], []                           # Adam's averages; guesses along the way
    for t in range(1, epochs + 1):                                                    # full-batch steps
        for j, g in enumerate(loss_grads(W, S, X, Y, train, wd, drop, rng)[1]):       # every weight array
            m[j] = 0.9 * m[j] + 0.1 * g; v[j] = 0.999 * v[j] + 0.001 * g * g          # averages of gradient and square
            W[j] = W[j] - lr * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)  # Adam's step
        if every and t % every == 0:                                                  # look, without dropout
            seen.append(forward(W, S, X)[0].argmax(1))                                # a guess for every node
    return W, np.array(seen)                                                          # weights; looks x nodes


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section heading
    print("\n" + "=" * 78); print(title); print("=" * 78)


def demo_layer():                                       # the averaging on four nodes
    head("1. One layer: a weighted average over the node and its neighbours")         # the heading
    g = d217.Graph.from_edges(4, [(0, 1), (0, 2), (0, 3)]); S = norm_graph(g)         # a star: 0 in the middle
    A = g.dense() + np.eye(4); d = np.diag(A.sum(1) ** -0.5)                     # A + I; the divisions
    print(f"a star, node 0 linked to 1, 2 and 3; S = D^-1/2 (A + I) D^-1/2:\n{np.round(S.dense(), 4)}")
    print(f"the same as the matrix formula: {bool(np.allclose(S.dense(), d @ A @ d))}; symmetric: {bool(np.allclose(S.dense(), S.dense().T))}")
    x = np.array([1.0, 0, 0, 0])                                                      # a number to spread
    print(f"node 0 holds 1, the others 0; after one average: {np.round(S.matmul(x), 4).tolist()}, after two: {np.round(S.matmul(S.matmul(x)), 4).tolist()}")
    f, _, _, _ = d217.film_graph(); big = np.linalg.eigvalsh(norm_graph(f).dense()); deg = f.degree()  # the film graph's matrix
    raw = np.linalg.eigvalsh(f.dense() + np.eye(f.n))                                 # without dividing
    print(f"film graph: eigenvalues of S from {big[0]:.3f} to {big[-1]:.3f}; without dividing, up to {raw[-1]:.1f} "
          f"(degrees {deg.min()} to {deg.max()}), so repeated layers would blow the numbers up")


def demo_gradients():                                   # two independent checks of the backward pass
    head("2. The backward pass, checked twice")                                       # the heading
    import torch                                                                      # only as a check
    g, y = d217.karate(); S = norm_graph(g); rng = np.random.RandomState(0); X = rng.randn(34, 5); train = np.zeros(34, bool); train[[0, 5, 20, 33]] = True  # small input
    Y = np.eye(2)[y]; W = [rng.randn(5, 4), rng.randn(4), rng.randn(4, 2), rng.randn(2)]; worst = 0.0  # weights
    for drop in (0.0, 0.5):                                                           # without and with dropout (same dice every time)
        f = lambda: loss_grads(W, S, X, Y, train, 0.01, drop, np.random.RandomState(1)); G = f()[1]  # loss and gradients
        for w, gw in zip(W, G):                                                       # every array
            for i in np.ndindex(w.shape):                                             # every number
                old = w[i]; w[i] = old + 1e-6; up = f()[0]; w[i] = old - 1e-6; dn = f()[0]; w[i] = old  # nudge it
                worst = max(worst, abs((up - dn) / 2e-6 - gw[i]) / max(abs(gw[i]), 1e-3))  # relative error
    print(f"central differences, all {sum(w.size for w in W)} weights, with and without dropout: largest relative error {worst:.1e}")
    T = [torch.tensor(w, requires_grad=True) for w in W]; Sd = torch.tensor(S.dense()); loss, G = loss_grads(W, S, X, Y, train, 0.01)  # the same in PyTorch
    O = Sd @ (torch.relu(Sd @ (torch.tensor(X) @ T[0]) + T[1]) @ T[2]) + T[3]         # two layers in one line
    tl = torch.nn.functional.cross_entropy(O[train], torch.tensor(y[train])) + 0.005 * ((T[0] ** 2).sum() + (T[2] ** 2).sum()); tl.backward()  # its loss
    print(f"PyTorch: loss {tl.item():.10f}, ours {loss:.10f}; largest gradient difference {max(np.abs(a.grad.numpy() - b).max() for a, b in zip(T, G)):.1e}")


def demo_karate(runs=50):                               # two labels only
    head("3. The Karate Club with two labelled members")                              # the heading
    g, y = d217.karate(); S = norm_graph(g); train = np.zeros(34, bool); train[[0, 33]] = True  # the two leaders
    P = [train_gcn(S, None, y, train, seed=s, every=200)[1][0] for s in range(runs)]; P = np.array(P)  # trained from many starts
    right = (P == y)[:, ~train].sum(1)                                                # how many of the 32 others
    print(f"no features, only the links; labelled: 0 and 33. {runs} trainings: {right.min()} to {right.max()} of the other 32 right, mean {right.mean():.1f}")
    miss = (P != y).mean(0); k = [i for i in np.argsort(-miss) if miss[i] > 0]        # who is ever misplaced, most often first
    print("ever misplaced: " + ", ".join(f"member {i} (in {miss[i]:.0%} of trainings)" for i in k))
    dist = d218.bfs(g, [0])[0], d218.bfs(g, [33])[0]; tie = [i for i in range(34) if dist[0][i] == dist[1][i]]  # as far from both leaders
    print(f"members equally far from both leaders: {tie}")
    return g, y, P.mean(0)                                                            # for the figure


def setup(kind):                                        # (graph for averaging, inputs, films, genres) for one kind of network
    g, y, _, ids = d217.film_graph(); X = film_features(ids); X = (X - X.mean(0)) / X.std(0)  # standardised features
    if kind.startswith("shuffled"):                                                   # Day 217's shuffle: same degrees, random partners
        import day217_graph_representations as l217                                   # its lesson holds rewire
        g = l217.rewire(g, np.random.RandomState(220))                                # one shuffled graph
    return None if kind == "MLP" else norm_graph(g), None if "ids" in kind else X, y  # MLP: no graph; ids: no features


def many(job):                                          # one network and setting on several draws of the labels (runs in its own process)
    kind, (h, wd, drop), per, seeds = job; S, X, y = setup(kind); V, T = [], []       # what to train; validation and test scores
    for s in seeds:                                                                   # every draw
        tr, va, te = d218.label_split(y, per, s); seen = train_gcn(S, X, y, tr, h, wd, drop, EPOCHS, seed=s, every=EVERY)[1]  # train, looking along the way
        V.append([d219.score(p, y, va) for p in seen]); T.append([d219.score(p, y, te) for p in seen])  # after 10, 20, ... passes
    return np.array(V), np.array(T)                                                   # draws x looks x (accuracy, per genre)


KINDS = {"GCN, ids": "GCN on identities (links only)", "GCN, features": "GCN on features", "MLP": "same network, no graph (features)"}  # networks


def demo_choose(ex):                                    # settings by validation, watched during training
    head("4a. Film genres: choosing the settings on validation films")                # the heading
    t0 = time.time(); jobs = [(k, c, 10, range(100 + a, 105 + a)) for k in KINDS for c in GRID for a in (0, 5)]; R = list(ex.map(many, jobs))  # draws 100-109: not used later
    print(f"{len(jobs) * 5} trainings of {EPOCHS} passes, 10 labels per genre: {time.time() - t0:.0f} s; judged by the mean of the four genres on validation films")
    best, curves = {}, {}                                                             # chosen settings; learning curves
    for kind in KINDS:                                                                # each network
        C = {c: np.mean([v[:, :, 1] for j, (v, _) in zip(jobs, R) if j[0] == kind and j[1] == c], (0, 1)) for c in GRID}  # mean curve per setting
        c = max(GRID, key=lambda a: C[a].max()); t = int(C[c].argmax()); best[kind] = (c, t); curves[kind] = C  # best setting, best moment
        print(f"{KINDS[kind]:36s} {c[0]} hidden, weight decay {c[1]:g}, dropout {c[2]:g}, stop after {(t + 1) * EVERY}: {C[c][t]:.1%}; "
              f"all 20 settings at their best moment: {min(a.max() for a in C.values()):.1%} to {C[c][t]:.1%}")
    return best, curves                                                               # for the test


def deepwalk(seed):                                     # Day 219's vectors (its film seeds and settings)
    g = d217.film_graph()[0]; rng = np.random.RandomState([2, seed]); W = d219.walks(g, 10, 40, rng)  # the same walks as yesterday
    return d219.sgns(d219.skipgram_pairs(W, 5), np.bincount(W.ravel(), minlength=g.n).astype(float), 32, rng)[0]  # 821 x 32


def demo_test(ex, best):                                # the test films
    head("4b. The test films")                                                        # the heading
    g, y, _, _ = d217.film_graph(); jobs = [(k, best[k][0], per, range(a, a + 5)) for k in KINDS for per in PERS for a in range(0, DRAWS, 5)]  # trainings
    vec = ex.map(deepwalk, range(3)); out = list(ex.map(many, jobs)); R = {(k, per): [] for k in KINDS for per in PERS}  # side by side
    for (k, _, per, _), (_, T) in zip(jobs, out):                                     # collect
        R[k, per] += list(T[:, best[k][1]])                                           # at the chosen moment
    E = list(vec)                                                                     # DeepWalk's vectors
    for per in PERS:                                                                  # the earlier days' methods on the same draws
        a, b = [], []                                                                 # nearest labels; DeepWalk
        for s in range(DRAWS):                                                        # every draw
            tr, _, te = d218.label_split(y, per, s); a.append(d219.score(d218.bfs(g, np.flatnonzero(tr), np.eye(4)[y] * tr[:, None])[1].argmax(1), y, te))  # Day 218
            b.append(np.mean([d219.score(d219.fit_softmax(e, y, tr, 0.3).argmax(1), y, te) for e in E], 0))  # Day 219, three trainings
        R["near", per], R["walk", per] = a, b                                         # keep
    R = {k: np.array(v) for k, v in R.items()}; names = {"near": "nearest labels (Day 218)", "walk": "DeepWalk + classifier (Day 219)", **KINDS}  # tables
    print(f"mean of the four genres on the 410 test films (accuracy in brackets), {DRAWS} draws; standard errors at most "
          f"{max(v.std(0, ddof=1).max() for v in R.values()) / np.sqrt(DRAWS):.1%}")
    print("labels per genre:                          5               10               20")
    for k, name in names.items():                                                     # every method
        print(f"{name:36s} " + "   ".join(f"{R[k, p][:, 1].mean():.1%} ({R[k, p][:, 0].mean():.1%})" for p in PERS))
    for a, b in (("GCN, ids", "near"), ("GCN, ids", "walk"), ("GCN, ids", "GCN, features"), ("GCN, features", "MLP")):  # draw by draw
        d = [100 * (R[a, p] - R[b, p])[:, 1] for p in PERS]                           # difference on every draw
        t = ", ".join(f"{x.mean():+.1f} ({x.std(ddof=1) / np.sqrt(DRAWS):.1f})" for x in d)  # mean (standard error)
        print(f"   {names[a]} minus {names[b]}: {t} points per genre")
    return R, names                                                                   # for the figure


def unseen(job):                                        # train without the test films, then add them (runs in its own process)
    c, t, seeds = job; g, y, _, ids = d217.film_graph(); X = film_features(ids); R = []  # settings; films
    for s in seeds:                                                                   # every draw
        tr, va, te = d218.label_split(y, 10, s); old = np.flatnonzero(~te); num = np.full(g.n, -1); num[old] = np.arange(len(old))  # films known in training, renumbered
        e = g.edges(); e = num[e]; e = e[(e >= 0).all(1)]; S0 = norm_graph(d217.Graph.from_edges(len(old), e))  # links among them only
        Z = (X - X[old].mean(0)) / X[old].std(0); W, _ = train_gcn(S0, Z[old], y[old], tr[old], *c, epochs=(t + 1) * EVERY, seed=s)  # trained on what was known
        R.append(d219.score(forward(W, norm_graph(g), Z)[0].argmax(1), y, te))        # the new films arrive with their links: no more training
    return R                                                                          # one row per draw


def demo_controls(ex, best, R):                         # is it the graph? does it work on new films?
    head("5. Two controls")                                                           # the heading
    jobs = [("shuffled " + k, best[k][0], 10, range(a, a + 5)) for k in ("GCN, ids", "GCN, features") for a in range(0, DRAWS, 5)]  # shuffled links
    new = ex.map(unseen, [(*best["GCN, features"], range(a, a + 5)) for a in range(0, DRAWS, 5)]); out = list(ex.map(many, jobs)); C = {}  # side by side
    for k in ("GCN, ids", "GCN, features"):                                           # both inputs
        C[k] = np.concatenate([T[:, best[k][1]] for j, (_, T) in zip(jobs, out) if j[0].endswith(k)])  # at the chosen moment
        print(f"links shuffled, degrees kept, {KINDS[k]}: {C[k][:, 1].mean():.1%} per genre (real links {R[k, 10][:, 1].mean():.1%}; guessing one genre 25%)")
    print(f"   the features without any graph gave {R['MLP', 10][:, 1].mean():.1%}")  # to compare with
    N = np.array([r for part in new for r in part]); d = 100 * (N - R["GCN, features", 10])[:, 1]  # unseen films
    print(f"test films absent during training, then added with their links: {N[:, 1].mean():.1%} per genre; present all along: {R['GCN, features', 10][:, 1].mean():.1%}; "
          f"difference {d.mean():+.1f} points ({d.std(ddof=1) / np.sqrt(DRAWS):.1f})")
    return C, N                                                                       # for the figure


def plot_results(club, best, curves, R, names, C, N):   # the figure
    import networkx as nx                                                             # only to place the dots
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.6)); g, y, p = club; pos = nx.spring_layout(nx.Graph(g.edges().tolist()), seed=15); P = np.array([pos[k] for k in range(34)])  # layout
    ax = axs[0, 0]                                                                    # 1: the club
    for u, v in g.edges():                                                            # links
        ax.plot(P[[u, v], 0], P[[u, v], 1], color="0.8", lw=0.8, zorder=1)            # a line
    s = ax.scatter(P[:, 0], P[:, 1], c=p, cmap="coolwarm", s=190, zorder=2, edgecolors=np.where(y == 0, "b", "r"), linewidths=1.6); fig.colorbar(s, ax=ax, label="share of trainings that say side 1")  # colour: guess; rim: truth
    for i in range(34):                                                               # numbers
        ax.text(*P[i], str(i), ha="center", va="center", fontsize=7, color="w" if abs(p[i] - 0.5) > 0.3 else "k", weight="bold" if i in (0, 33) else "normal", zorder=3)  # leaders in bold
    ax.axis("off"); ax.set_title("1. Two labels (0 and 33): fill = guess, rim = side really joined", fontsize=10)  # title
    ax = axs[0, 1]; x = np.arange(EVERY, EPOCHS + 1, EVERY)                           # 2: during training
    for j, k in enumerate(KINDS):                                                     # each network
        c, t = best[k]; ax.plot(x, 100 * curves[k][c], color=f"C{j}", label=KINDS[k]); ax.plot(x[t], 100 * curves[k][c][t], "o", color=f"C{j}")  # curve; chosen moment
    ax.set_xlabel("passes"); ax.set_ylabel("validation, mean of the four genres (%)"); ax.legend(fontsize=8); ax.set_title("2. Chosen settings during training (dot: where to stop)", fontsize=10)  # labels
    ax = axs[1, 0]                                                                    # 3: labels against accuracy
    for j, (k, name) in enumerate(names.items()):                                     # every method
        m = [100 * R[k, q][:, 1].mean() for q in PERS]; e = [200 * R[k, q][:, 1].std(ddof=1) / np.sqrt(DRAWS) for q in PERS]  # mean; 2 standard errors
        ax.errorbar(np.array(PERS) * (1 + 0.012 * (j - 2)), m, e, marker="osD^v"[j], capsize=3, color=("0.5", "C4", "C0", "C1", "C2")[j], label=name)  # nudged apart
    ax.set_xscale("log"); ax.set_xticks(PERS); ax.set_xticklabels(PERS); ax.minorticks_off(); ax.set_xlabel("labelled films per genre"); ax.set_ylabel("test films, mean of the four genres (%)")  # axes
    ax.legend(fontsize=7.5); ax.set_title("3. Test films (bars: 2 standard errors)", fontsize=10)  # title
    ax = axs[1, 1]; ax.axhline(25, color="k", ls=":", lw=1); ax.tick_params(axis="x", labelsize=8)  # 4: controls; guessing one genre
    for a, v, c in (("ids,\nreal links", R["GCN, ids", 10], "C0"), ("ids,\nshuffled", C["GCN, ids"], "0.7"), ("features,\nreal links", R["GCN, features", 10], "C1"),  # what, scores, colour
                    ("features,\nshuffled", C["GCN, features"], "0.7"), ("features,\nno graph", R["MLP", 10], "C2"), ("features,\nfilms unseen", N, "C1")):  # the rest
        ax.bar(a, 100 * v[:, 1].mean(), yerr=200 * v[:, 1].std(ddof=1) / np.sqrt(DRAWS), capsize=4, color=c)  # a bar with 2 standard errors
    ax.set_ylabel("test films, mean of the four genres (%)"); ax.set_title("4. Controls, 10 labels per genre (dotted: one genre for all)", fontsize=10)  # labels
    fig.suptitle("Day 220: graph convolutional networks", fontsize=12); fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(HERE, "gcn_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # one layer, and the whole network
    fig, ax = plt.subplots(figsize=(12, 4.4)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.4); ax.axis("off")  # canvas
    c = (1.9, 2.2)                                                                    # the node being updated
    for (x, y), w, at in (((0.5, 3.2), "1/√(4·2)", (1.65, 2.95)), ((0.5, 1.2), "1/√(4·2)", (0.62, 1.85)), ((3.3, 2.2), "1/√(4·3)", (2.75, 2.42))):  # its neighbours and their weights
        ax.annotate("", c, (x, y), arrowprops=dict(arrowstyle="->", lw=1.6, shrinkA=13, shrinkB=15)); ax.scatter([x], [y], s=420, color="#1F6F99", zorder=2)  # arrow and dot
        ax.text(*at, w, fontsize=9, ha="center")                                      # weight
    ax.scatter(*c, s=620, color="#C97A16", zorder=3); ax.text(*c, "v", color="w", ha="center", va="center", fontsize=12, zorder=4); ax.text(1.9, 1.45, "itself: 1/4", ha="center", fontsize=9)  # the node
    ax.text(1.9, 4.05, "one average", ha="center", fontsize=11, weight="bold"); ax.text(1.9, 0.45, "weights: 1/√((degree of v + 1)(degree of u + 1))", ha="center", fontsize=9)  # captions
    for x, t, b, col in ((4.6, "input", "features,\nor one-hot\nidentity", "#F1EFE8"), (6.45, "layer 1", "weights W1\naverage\n+ bias, ReLU", "#E6F1FB"), (8.3, "layer 2", "weights W2\naverage\n+ bias", "#E6F1FB"), (10.15, "scores", "softmax:\none chance\nper genre", "#E1F5EE")):  # stages
        ax.add_patch(FancyBboxPatch((x, 1.35), 1.4, 1.7, boxstyle="round,pad=0.05", fc=col, ec="k")); ax.text(x + 0.7, 3.4, t, ha="center", fontsize=11, weight="bold"); ax.text(x + 0.7, 2.2, b, ha="center", va="center", fontsize=9.5)  # a box
    for x in (6.07, 7.92, 9.77):                                                      # the flow
        ax.annotate("", (x + 0.3, 2.2), (x, 2.2), arrowprops=dict(arrowstyle="->", lw=1.5))  # an arrow
    ax.text(8.1, 0.45, "the loss looks only at labelled nodes; its gradient reaches everything they read", ha="center", fontsize=9.5)  # training
    fig.savefig(os.path.join(HERE, "gcn_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time(); demo_layer(); demo_gradients(); club = demo_karate()            # timing; sections 1 to 3
    with ProcessPoolExecutor(8) as ex:                                                # eight trainings at a time
        best, curves = demo_choose(ex); R, names = demo_test(ex, best); C, N = demo_controls(ex, best, R)  # sections 4 and 5
    plot_results(club, best, curves, R, names, C, N); draw_diagram()                  # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
