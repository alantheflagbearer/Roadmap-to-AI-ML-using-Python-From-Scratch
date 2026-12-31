"""
Day 219: Node Embeddings -- Reading Random Walks as Sentences

Most models want each example as a list of numbers. A node in a graph has
no such list; it only has links. DEEPWALK (Perozzi et al., 2014) makes one:
walk the graph at random, write down the nodes visited as if they were the
words of a sentence, and train Day 86's word2vec on those sentences. Nodes
that keep turning up near each other get similar vectors. NODE2VEC (Grover
and Leskovec, 2016) adds two dials to the walk: p makes going straight
back less likely, q makes moving further away less likely.

  1. random walks: where they spend their time, and node2vec's step
     probabilities, both checked against exact formulas
  2. skip-gram with negative sampling on the Karate Club: gradient
     checked, and the vectors compared with what theory says they must be
  3. films: vectors learned without any genre, then a small classifier on
     10 labels per genre; settings chosen on validation films
  4. what the test films say, next to nearest labels (Day 218) and an
     embedding made from eigenvectors
  5. what the numbers in a vector mean, and what they do not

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

PQ = ((1, 1), (0.25, 1), (4, 1), (1, 0.25), (1, 4), (4, 4))  # node2vec's dials to try; (1, 1) is DeepWalk
L2S = (0.03, 0.1, 0.3, 1, 3)                            # penalties to try for the small classifier
PER, DRAWS = 10, 20                                     # labels per genre; random draws of the labelled films


# =============================================================================
# THE PARTS (copied unchanged into day219_exercise.py)
# =============================================================================
def linked(g, u, v):                                    # for arrays u, v: is each pair linked?
    key = g.rows() * g.n + g.idx; k = np.searchsorted(key, u * g.n + v)               # every arc as one number, already sorted
    return (k < len(key)) & (key[np.minimum(k, len(key) - 1)] == u * g.n + v)         # found, or not


def walks(g, per_node, length, rng, p=1.0, q=1.0):      # node2vec walks (p = q = 1: DeepWalk), all walks moving at once
    W = np.zeros((per_node * g.n, length), int); W[:, 0] = np.tile(np.arange(g.n), per_node); deg = g.degree()  # one row per walk
    pick = lambda c: g.idx[g.ptr[c] + (rng.rand(len(c)) * deg[c]).astype(int)]        # a random neighbour of each node in c
    top = max(1.0, 1 / p, 1 / q)                                                      # the largest weight a step can have
    for t in range(1, length):                                                        # one step of every walk
        cur = W[:, t - 1]; new = pick(cur)                                            # propose a neighbour
        if t > 1 and (p != 1 or q != 1):                                              # node2vec looks one step back
            prev = W[:, t - 2]; todo = np.arange(len(W))                              # walks still without an accepted step
            while len(todo):                                                          # rejection sampling
                a, b = prev[todo], new[todo]                                          # where it came from; where it might go
                w = np.where(b == a, 1 / p, np.where(linked(g, a, b), 1.0, 1 / q))    # back: 1/p; still near a: 1; further away: 1/q
                todo = todo[rng.rand(len(todo)) * top >= w]                           # accept with chance w / top
                new[todo] = pick(cur[todo])                                           # the rest propose again
        W[:, t] = new                                                                 # take the step
    return W                                                                          # walks x length


def skipgram_pairs(W, window):                          # (centre, context) for every two nodes at most `window` steps apart in a walk
    a = [W[:, :-k].ravel() for k in range(1, window + 1)]; b = [W[:, k:].ravel() for k in range(1, window + 1)]  # earlier; later
    return np.concatenate(a + b), np.concatenate(b + a)                               # each pair in both directions


def sgns_grads(U, V, c, j):                             # negative sampling: loss, and gradients for the rows used (j: true context, then k random)
    u, v = U[c], V[j]; x = np.einsum("bd,bkd->bk", u, v); x[:, 1:] *= -1              # scores: high for the true one, low for the others
    s = 1 / (1 + np.exp(x)); s[:, 0] *= -1                                            # d loss / d score (sign put back)
    return np.logaddexp(0, -x).sum(), np.einsum("bk,bkd->bd", s, v), s[..., None] * u[:, None]  # sum of -log sigmoid; for U[c]; for V[j]


def sgns(pairs, freq, d, rng, k=5, epochs=1, lr=0.025, batch=256):  # word2vec's skip-gram with k negative samples
    c, x = pairs; n = len(freq); f = freq ** 0.75; cdf = np.cumsum(f / f.sum()); cdf[-1] = 1  # negatives: drawn by frequency ^ 0.75
    U, V = (rng.rand(n, d) - 0.5) / d, np.zeros((n, d)); steps = epochs * (len(c) // batch); t = 0  # word2vec's starting values
    for _ in range(epochs):                                                           # passes over the pairs
        o = rng.permutation(len(c))                                                   # in a new order
        for b in range(len(c) // batch):                                              # one batch
            i = o[b * batch:(b + 1) * batch]; a = lr * max(1 - t / steps, 1e-3); t += 1  # its pairs; the step size shrinks to almost 0
            j = np.c_[x[i], np.searchsorted(cdf, rng.rand(batch, k))]                 # the true context, and k random nodes
            _, gu, gv = sgns_grads(U, V, c[i], j)                                     # gradients
            np.subtract.at(U, c[i], a * gu); np.subtract.at(V, j, a * gv)             # downhill; repeated nodes add up
    return U, V                                                                       # one vector per node, and its context vector


def fit_softmax(E, y, train, l2, k=4, iters=300):       # multinomial logistic regression on the labelled nodes; scores for every node
    X = (E - E.mean(0)) / (E.std(0) + 1e-12); X = np.c_[X, np.ones(len(X))]; T, Y = X[train], np.eye(k)[y[train]]  # standardised; a bias column
    W, Z, a = np.zeros((X.shape[1], k)), np.zeros((X.shape[1], k)), 1.0               # weights; look-ahead point; momentum counter
    L = np.linalg.norm(T, 2) ** 2 / (2 * len(T)) + l2                                 # the loss never curves more than this: a safe step is 1 / L
    for _ in range(iters):                                                            # Nesterov's accelerated gradient descent
        S = T @ Z; P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)  # probabilities
        N = Z - (T.T @ (P - Y) / len(T) + l2 * Z) / L; b = (1 + np.sqrt(1 + 4 * a * a)) / 2  # a step; the next counter
        Z = N + (a - 1) / b * (N - W); W, a = N, b                                    # look a little further ahead
    return X @ W                                                                      # n x k scores


def score(pred, y, mask):                               # (accuracy, mean of the classes' accuracies) on the masked nodes
    p, t = pred[mask], y[mask]                                                        # guesses and truth there
    return (p == t).mean(), np.mean([(p[t == c] == c).mean() for c in np.unique(t)])  # films; genres


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section heading
    print("\n" + "=" * 78); print(title); print("=" * 78)


def demo_walks():                                       # walks against exact formulas
    head("1. Random walks on the Karate Club")                                        # the heading
    g, _ = d217.karate(); rng = np.random.RandomState(0); deg = g.degree()            # the club; dice
    W = walks(g, 3000, 41, rng); share = np.bincount(W[:, 1:].ravel(), minlength=34) / W[:, 1:].size  # 102,000 walks of 40 steps
    print(f"{len(W):,} walks of 40 steps: share of time spent at a node against degree / (2 x 78): largest difference "
          f"{np.abs(share - deg / deg.sum()).max():.4f}; node 33: {share[33]:.4f} and {deg[33] / deg.sum():.4f}")
    p, q = 4.0, 0.25; t, v = 0, 2; W = walks(g, 20_000, 12, np.random.RandomState(1), p, q)  # node2vec, now at 2 after coming from 0
    at = [(W[:, k - 1] == t) & (W[:, k] == v) for k in range(1, 11)]                  # every time a walk went 0 -> 2...
    nxt = np.concatenate([W[a, k + 1] for k, a in zip(range(1, 11), at)]); nb = g.neighbors(v)  # ...where did it go next?
    w = np.where(nb == t, 1 / p, np.where([g.has_edge(t, x) for x in nb], 1.0, 1 / q)); w /= w.sum()  # node2vec's definition
    freq = np.array([(nxt == x).mean() for x in nb])                                  # what the walks did
    print(f"node2vec with p = 4, q = 0.25, just moved 0 -> 2; {len(nxt):,} such steps. Next node: chance by formula, share seen")
    print("   " + "; ".join(f"{x}: {a:.3f}, {b:.3f}" for x, a, b in zip(nb, w, freq)))
    print(f"   back to 0 (1/p), friends of both 0 and 2 (1), others (1/q); largest difference {np.abs(w - freq).max():.4f}")
    return dict(nb=nb, w=w, freq=freq)                                                # for the figure


def train_club(job):                                    # one training on the club's walks (runs in its own process)
    d, epochs, seed = job; W = walks(d217.karate()[0], 100, 40, np.random.RandomState(0))  # numbers per node, passes, dice; always the same walks
    return sgns(skipgram_pairs(W, 5), np.bincount(W.ravel(), minlength=34).astype(float), d, np.random.RandomState(seed), epochs=epochs, lr=0.05, batch=64)  # vectors


def demo_skipgram(ex):                                  # gradients, and what theory says the scores must be
    head("2. Skip-gram on the walks: gradient, and the scores theory predicts")       # the heading
    rng = np.random.RandomState(0); U, V = rng.randn(6, 3), rng.randn(6, 3); c = np.array([0, 1, 0]); j = rng.randint(0, 6, (3, 4))  # a small case
    _, gu, gv = sgns_grads(U, V, c, j); GU, GV = np.zeros_like(U), np.zeros_like(V); np.add.at(GU, c, gu); np.add.at(GV, j, gv)  # onto the tables
    worst = 0.0                                                                       # the largest relative error
    for A, G in ((U, GU), (V, GV)):                                                   # both tables
        for i in np.ndindex(A.shape):                                                 # every number in them
            old = A[i]; A[i] = old + 1e-6; up = sgns_grads(U, V, c, j)[0]; A[i] = old - 1e-6; dn = sgns_grads(U, V, c, j)[0]; A[i] = old  # nudge it
            worst = max(worst, abs((up - dn) / 2e-6 - G[i]) / max(abs(G[i]), 1e-3))   # against the formula
    print(f"gradient checked by central differences, 36 numbers: largest relative error {worst:.1e}")
    g, y = d217.karate(); W = walks(g, 100, 40, np.random.RandomState(0)); pairs = skipgram_pairs(W, 5)  # the club's walks
    freq = np.bincount(W.ravel(), minlength=34).astype(float); N = np.zeros((34, 34)); np.add.at(N, pairs, 1)  # visits; how often each pair occurs
    f = freq ** 0.75 / (freq ** 0.75).sum(); best = np.log(N / (N.sum(1, keepdims=True) * 5 * f)); w = N / N.sum()  # the best possible scores
    print(f"{len(pairs[0]):,} (centre, context) pairs; all {34 * 34:,} combinations occur: {bool((N > 0).all())}")
    print("theory (Levy and Goldberg, 2014): with enough dimensions, score u.v = log(count(u, v) / (count(u) x 5 x noise(v)))")
    out, two = {}, None                                                               # results; the 2-number vectors
    jobs = [(d, 2, 1) for d in (2, 8, 34)] + [(8, 1, 100 + s) for s in range(10)]; T = list(ex.map(train_club, jobs))  # 13 trainings, several at a time
    for (d, _, _), (U, V) in zip(jobs[:3], T):                                        # numbers per vector
        M = U @ V.T                                                                   # every score
        r, e = np.corrcoef(M.ravel(), best.ravel())[0, 1], (w * np.abs(M - best)).sum(); out[d] = (r, e, M)  # agreement
        print(f"   {d:2d} numbers per node: correlation with theory {r:.3f}; mean distance from it {e:.3f} (scores range {best.min():.1f} to {best.max():.1f})")
        two = U if d == 2 else two                                                    # keep the plane for the figure
    side = []                                                                         # does each member's vector point like its leader's?
    for U, _ in T[3:]:                                                                # ten trainings
        U = U / np.linalg.norm(U, axis=1, keepdims=True)                              # directions only
        side.append(int(((U @ U[33] > U @ U[0]) == y).sum()))                         # nearer to 33 than to 0?
    print(f"naming each member after the leader with the more similar vector, 10 trainings: {min(side)} to {max(side)} of 34 right, mean {np.mean(side):.1f}")
    return y, two, best, out[34][2]                                                   # for the figure


def train_films(job):                                   # one training of film vectors (runs in its own process)
    p, q, seed = job; g, y, _, _ = d217.film_graph(); rng = np.random.RandomState([2, seed])  # what to run; the graph; dice
    W = walks(g, 10, 40, rng, p, q); E = sgns(skipgram_pairs(W, 5), np.bincount(W.ravel(), minlength=g.n).astype(float), 32, rng)[0]  # vectors
    return E, {l2: draws(E, y, l2, "val").mean(0) for l2 in L2S}                      # and their validation scores for every penalty


def spectral(g, k):                                     # vectors from eigenvectors: no walks, no training
    d = g.degree(); N = g.dense() / np.sqrt(d) / np.sqrt(d)[:, None]; w, V = np.linalg.eigh(N)  # the normalised matrix
    return V[:, ::-1][:, 1:k + 1] / np.sqrt(d)[:, None]                               # the k largest after the first (which is constant)


def draws(E, y, l2, part):                              # scores on one part of the films for every draw of the labels
    R = []                                                                            # one row per draw
    for s in range(DRAWS):                                                            # every draw
        tr, va, te = d218.label_split(y, PER, s)                                      # labelled; validation; test
        R.append(score(fit_softmax(E, y, tr, l2).argmax(1), y, va if part == "val" else te))  # train on 40 labels, score elsewhere
    return np.array(R)                                                                # draws x (accuracy, per genre)


def demo_choose(ex):                                    # vectors for films; every choice made on validation films
    head("3. Film vectors, and settings chosen on validation films")                  # the heading
    g, y, titles, _ = d217.film_graph(); t0 = time.time()                             # the film graph
    jobs = [(p, q, s) for p, q in PQ for s in range(3)]                               # three trainings per setting
    T = dict(zip(jobs, ex.map(train_films, jobs))); E = {j: a for j, (a, _) in T.items()}  # each: 821 films x 32 numbers
    print(f"{len(jobs)} trainings (10 walks of 40 per film, window 5, 32 numbers, 1 pass), genres never used: {time.time() - t0:.0f} s")
    print(f"validation: the {d218.label_split(y, PER, 0)[1].sum()} films that are neither labelled nor for testing; mean over {DRAWS} draws and 3 trainings")
    print("        p, q     per genre (best penalty)   accuracy     spread over trainings (per genre)")
    val = {}                                                                          # (per genre, penalty) per setting
    for p, q in PQ:                                                                   # every setting
        R = {l2: np.array([T[p, q, s][1][l2] for s in range(3)]) for l2 in L2S}  # trainings x scores, per penalty
        l2 = max(L2S, key=lambda a: R[a][:, 1].mean()); val[p, q] = (R[l2][:, 1].mean(), l2)  # the best penalty by validation
        print(f"{p:9g}, {q:<5g}  {val[p, q][0]:9.1%} ({l2:g}){'':14s}{R[l2][:, 0].mean():.1%}        {R[l2][:, 1].min():.1%} to {R[l2][:, 1].max():.1%}"
              + ("   <- DeepWalk" if (p, q) == (1, 1) else ""))
    best = max(PQ, key=lambda a: val[a][0]); print(f"chosen: p = {best[0]:g}, q = {best[1]:g}")  # the best setting
    X = spectral(g, 128); sp = {(k, l2): draws(X[:, :k], y, l2, "val")[:, 1].mean() for k in (8, 16, 32, 64, 128) for l2 in L2S}; ks = max(sp, key=sp.get)  # eigenvectors
    print(f"eigenvectors instead: 8, 16, 32, 64 or 128 of them; chosen {ks[0]} (penalty {ks[1]:g}), validation per genre {sp[ks]:.1%}")
    return g, y, titles, E, val, best, ks                                             # for the next sections


def demo_test(g, y, E, val, best, ks):                  # the test films, looked at once
    head("4. On the test films")                                                      # the heading
    near = []                                                                         # Day 218's method, on the same draws
    for s in range(DRAWS):                                                            # every draw
        tr, _, te = d218.label_split(y, PER, s); F = np.eye(4)[y] * tr[:, None]       # labels as votes
        near.append(score(d218.bfs(g, np.flatnonzero(tr), F)[1].argmax(1), y, te))    # the nearest labelled films decide
    R = {"nearest labels (Day 218)": np.array(near), f"{ks[0]} eigenvectors": draws(spectral(g, ks[0]), y, ks[1], "test")}  # no training of vectors
    for name, pq in (("DeepWalk (p = q = 1)", (1, 1)), (f"node2vec (p = {best[0]:g}, q = {best[1]:g})", best)):  # both kinds of walk
        R[name] = np.mean([draws(E[pq + (s,)], y, val[pq][1], "test") for s in range(3)], 0)  # averaged over trainings, draw by draw
    print(f"{PER} labels per genre, {DRAWS} draws, the same 410 test films throughout")
    print("method                         accuracy (standard error)   per genre (standard error)")
    for name, r in R.items():                                                         # every method
        se = r.std(0, ddof=1) / np.sqrt(DRAWS)                                        # over the draws of the labels
        print(f"{name:30s} {r[:, 0].mean():.1%} ({se[0]:.1%})               {r[:, 1].mean():.1%} ({se[1]:.1%})")
    names = list(R); a = R[names[2]]                                                  # DeepWalk
    for other in (names[0], names[1], names[3]):                                      # against each of the others
        d = 100 * (a - R[other]); se = d.std(0, ddof=1) / np.sqrt(DRAWS)              # draw by draw: the same labels for both
        print(f"DeepWalk minus {other}: accuracy {d[:, 0].mean():+.1f} points ({se[0]:.1f}), per genre {d[:, 1].mean():+.1f} ({se[1]:.1f})")
    return R                                                                          # for the figure


def demo_meaning(g, y, titles, E):                      # what a vector can and cannot be used for
    head("5. What the numbers mean, and what they do not")                            # the heading
    A, B = (E[1, 1, s] / np.linalg.norm(E[1, 1, s], axis=1, keepdims=True) for s in (0, 1))  # two DeepWalk trainings, as directions
    cos = (A * B).sum(1); Sa, Sb = A @ A.T, B @ B.T; np.fill_diagonal(Sa, -9); np.fill_diagonal(Sb, -9)  # same film, both trainings; film against film
    ta, tb = np.argsort(-Sa, 1)[:, :10], np.argsort(-Sb, 1)[:, :10]                   # each film's 10 most similar, in each training
    keep = np.mean([len(set(a) & set(b)) for a, b in zip(ta, tb)]) / 10               # how many survive
    print(f"two DeepWalk trainings that differ only in their dice: cosine between a film's two vectors {cos.mean():+.2f} on average")
    print(f"   but {keep:.0%} of a film's 10 most similar films are the same in both (by chance: {10 / (g.n - 1):.0%})")
    for name in ("Scream (1996)", "Aladdin (1992)"):                                  # two films to look at
        k = titles.index(name)                                                        # its number
        print(f"   most similar to {name} [{d217.GENRES[y[k]]}]: " + "; ".join(f"{titles[j]} [{d217.GENRES[y[j]]}]" for j in ta[k][:5]))
    hood = np.zeros(g.n); hood[g.rows()] = 1                                          # films that have links
    far = np.array([(d218.bfs(g, [k])[0][ta[k]] > 1).mean() for k in range(g.n)]).mean()  # similar films that are not neighbours
    print(f"   {far:.0%} of those similar films are not linked to the film itself: the walks found them")
    return cos                                                                        # for the figure


def plot_results(wk, club, films, val, R, cos):         # the figures' data panels
    fig = plt.figure(figsize=(15, 9)); ax = fig.add_subplot(2, 3, 1); k = np.arange(len(wk["nb"]))  # 1: node2vec's step
    ax.bar(k - 0.2, wk["w"], 0.4, label="formula"); ax.bar(k + 0.2, wk["freq"], 0.4, label="walks"); ax.set_xticks(k); ax.set_xticklabels(wk["nb"])  # side by side
    ax.set_xlabel("next node after 0 -> 2"); ax.set_ylabel("chance"); ax.legend(fontsize=8); ax.set_title("1. node2vec's step, p = 4, q = 0.25", fontsize=10)  # labels
    y, two, best, M = club; ax = fig.add_subplot(2, 3, 2)                             # 2: the club in a plane
    ax.scatter(two[:, 0], two[:, 1], c=np.where(y == 0, "#1F6F99", "#C97A16"), s=120)  # colour: side joined
    for i in range(34):                                                               # every member
        ax.text(two[i, 0], two[i, 1], str(i), color="w", ha="center", va="center", fontsize=6.5)  # their number
    ax.axhline(0, color="0.8", lw=0.8, zorder=0); ax.axvline(0, color="0.8", lw=0.8, zorder=0)  # the axes
    ax.set_title("2. The Karate Club, 2 numbers per member (colour: side)", fontsize=10)  # title
    ax = fig.add_subplot(2, 3, 3); lo, hi = best.min(), best.max(); ax.plot([lo, hi], [lo, hi], "k:", lw=1)  # 3: theory against training
    ax.plot(best.ravel(), M.ravel(), ".", ms=4, alpha=0.6); ax.set_xlabel("score predicted by theory"); ax.set_ylabel("trained score u.v")  # every pair
    ax.set_title("3. Skip-gram ends where theory says (34 numbers)", fontsize=10)     # title
    g, yf, _, E = films; ax = fig.add_subplot(2, 3, 4); X = E[1, 1, 0] - E[1, 1, 0].mean(0); X = X @ np.linalg.svd(X, full_matrices=False)[2][:2].T  # 4: two main directions
    for c in range(4):                                                                # every genre
        ax.plot(X[yf == c, 0], X[yf == c, 1], ".", ms=5, alpha=0.7, label=d217.GENRES[c])  # its films
    ax.legend(fontsize=8); ax.set_xticks([]); ax.set_yticks([]); ax.set_title("4. Film vectors, two main directions (genre never used)", fontsize=10)  # title
    ax = fig.add_subplot(2, 3, 5); ax.barh([f"p {p:g}, q {q:g}" for p, q in PQ], [100 * val[a][0] for a in PQ], color="0.6")  # 5: settings
    ax.invert_yaxis(); ax.set_xlim(50, 75); ax.set_xlabel("validation, mean of the four genres (%); axis starts at 50"); ax.set_title("5. The two dials barely matter here", fontsize=10)  # title
    ax = fig.add_subplot(2, 3, 6); names = list(R); x = np.arange(len(names))         # 6: test
    for j, (what, c) in enumerate((("accuracy", "C0"), ("mean of the four genres", "C1"))):  # both scores
        m = [100 * R[n][:, j].mean() for n in names]; s = [200 * R[n][:, j].std(ddof=1) / np.sqrt(DRAWS) for n in names]  # mean; 2 standard errors
        ax.errorbar(x + 0.12 * (2 * j - 1), m, s, fmt="os"[j], capsize=4, color=c, label=what)  # a dot with bars
    ax.set_xticks(x); ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=7.5); ax.set_ylabel("test films right (%)"); ax.legend(fontsize=8)  # labels
    ax.set_title("6. Test films, 10 labels per genre (bars: 2 standard errors)", fontsize=10)  # title
    fig.suptitle("Day 219: vectors for nodes, learned from random walks", fontsize=12)  # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "node_embeddings_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # from graph to vectors
    fig, ax = plt.subplots(figsize=(12, 4.2)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.2); ax.axis("off")  # canvas
    P = {"A": (0.5, 2.9), "B": (0.5, 1.5), "C": (1.5, 2.2), "D": (2.5, 2.9), "E": (2.5, 1.5)}  # a five-node graph
    for a, b in ("AB", "AC", "BC", "CD", "CE", "DE"):                                 # its links
        ax.plot([P[a][0], P[b][0]], [P[a][1], P[b][1]], "k-", lw=1.3, zorder=1)       # a line
    for a, (x, y) in P.items():                                                       # its nodes
        ax.scatter([x], [y], s=480, color="#1F6F99", zorder=2); ax.text(x, y, a, color="w", ha="center", va="center", fontsize=11, zorder=3)  # dot and name

    def box(x, w, title, body, c):                      # one stage
        ax.add_patch(FancyBboxPatch((x, 1.0), w, 2.35, boxstyle="round,pad=0.05", fc=c, ec="k"))  # the box
        ax.text(x + w / 2, 3.75, title, ha="center", fontsize=11, weight="bold"); ax.text(x + w / 2, 2.2, body, ha="center", va="center", fontsize=9.5, family="monospace", linespacing=1.6)  # name; content

    ax.text(1.5, 3.75, "graph", ha="center", fontsize=11, weight="bold")              # the first stage's name
    box(3.7, 1.9, "random walks", "A C D E C\nB A C E D\nE C B A B\n...", "#FFF3D6")  # sentences
    box(6.3, 2.2, "skip-gram", "centre C\nnear: A, B, D, E\nnoise: random\nnodes", "#E6F1FB")  # word2vec
    box(9.2, 2.6, "vectors", "A  0.3 -1.1 ...\nB  0.2 -1.0 ...\nC  0.0 -0.1 ...\nD -0.4  0.9 ...", "#E1F5EE")  # one row per node
    for a, b in ((2.85, 3.6), (5.7, 6.2), (8.6, 9.1)):                                # the flow
        ax.annotate("", (b, 2.2), (a, 2.2), arrowprops=dict(arrowstyle="->", lw=1.5))  # an arrow
    ax.text(6, 0.35, "nodes that keep appearing near each other in the walks end up with similar vectors (vectors shown are made up)", ha="center", fontsize=9.5)  # the idea
    fig.savefig(os.path.join(HERE, "node_embeddings_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time(); wk = demo_walks()                                               # timing; section 1
    with ProcessPoolExecutor(6) as ex:                                                # six trainings at a time
        club = demo_skipgram(ex); g, y, titles, E, val, best, ks = demo_choose(ex)    # sections 2 and 3
    R = demo_test(g, y, E, val, best, ks); cos = demo_meaning(g, y, titles, E)        # sections 4 and 5
    plot_results(wk, club, (g, y, titles, E), val, R, cos); draw_diagram()            # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
