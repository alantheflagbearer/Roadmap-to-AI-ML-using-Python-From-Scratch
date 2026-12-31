"""
Day 222: Recommending on the User-Film Graph

Week 23 saw ratings as a table. They are also a graph: 943 users on one
side, 1,682 films on the other, a link for every film watched. Scoring a
film for a user is then LINK PREDICTION: which missing link comes next?
LIGHTGCN (He et al., 2020) keeps only the averaging of a graph network (no
weights, no ReLU), learns one vector per user and film, and is trained so
that watched films score higher than unwatched ones.

  1. message passing without any training: three steps away
  2. LightGCN and its ranking loss, gradients checked
  3. how many layers? a fair search, on validation ratings
  4. the test ratings, next to Week 23's models
  5. users the model has never seen

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import contextlib                                      # contextlib: redirect_stdout, to keep imported scripts quiet
import io                                              # io: StringIO, where that output goes
import os                                              # os: paths
import sys                                             # sys: the import path
import time                                            # time: timings
from concurrent.futures import ProcessPoolExecutor     # several trainings side by side

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one BLAS thread per process (set before NumPy loads)
import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE); sys.path.insert(1, os.path.join(HERE, "..", "week-23-recommender-systems"))  # this week's parts, and Week 23's
import day217_exercise as d217                          # Day 217: Graph
import day221_exercise as d221                          # Day 221: message_pass
with contextlib.redirect_stdout(io.StringIO()):         # these print their checks when imported
    import day158_exercise as d158                      # Day 158: implicit_als, fold_in
    import day159_exercise as d159                      # Day 159: per_user_metrics, beyond_accuracy, paired_bootstrap
    import day160_neural_collaborative_filtering as l160  # Day 160: the same split, and Week 23's models

LAYERS, LAMS = (0, 1, 2, 3), (0.1, 0.3, 1.0, 3.0, 10.0)  # what section 3 tries
STEPS, EVERY, D = 300, 20, 64                           # training steps; how often to look; numbers per vector


# =============================================================================
# THE PARTS (copied unchanged into day222_exercise.py)
# =============================================================================
def half_graph(M):                                      # the user-film graph as a users x films table of link weights: 1 / sqrt(both degrees)
    B = np.asarray(M, float); return B / np.sqrt(np.maximum(B.sum(1, keepdims=True), 1) * np.maximum(B.sum(0, keepdims=True), 1))  # 0 where no link


def propagate(R, U, I, layers):                         # LightGCN: the mean of the vectors after 0, 1, ..., layers averages
    A, C, a, b = U, I, U, I                                                           # sums so far; this layer's vectors
    for _ in range(layers):                                                           # one step along the links
        a, b = R @ b, R.T @ a; A = A + a; C = C + b                                   # users hear from films, films from users
    return A / (layers + 1), C / (layers + 1)                                         # final vectors


def unwatched(M, uu, rng):                              # for every entry of uu, one random film that user has not watched
    j = rng.randint(0, M.shape[1], len(uu)); bad = M[uu, j]                           # any film; which ones were watched
    while bad.any():                                                                  # draw those again
        j[bad] = rng.randint(0, M.shape[1], bad.sum()); bad = M[uu, j]                # until none is left
    return j                                                                          # film numbers


def bpr_grads(U, I, R, layers, uu, ii, jj, lam):        # Bayesian personalised ranking: film ii (watched) should beat film jj for user uu
    A, C = propagate(R, U, I, layers); S = A @ C.T; x = S[uu, ii] - S[uu, jj]; P = len(uu)  # every score; the margins
    loss = np.logaddexp(0, -x).mean() + lam / (2 * P) * ((U ** 2).sum() + (I ** 2).sum())  # mean of -log sigmoid(margin), and a penalty
    s = 1 / (1 + np.exp(x)) / P; at = lambda f: np.bincount(uu * S.shape[1] + f, s, S.size).reshape(S.shape)  # how far each pair is from fine; as a table
    W = (at(jj) - at(ii)).astype(U.dtype); gU, gI = propagate(R, W @ C, W.T @ A, layers)  # d loss / d score; back along the same links
    return loss, gU + lam / P * U, gI + lam / P * I                                   # gradients for the starting vectors


def train_lgn(M, layers, lam, steps, d=64, lr=0.05, seed=0, look=None, every=0):  # Adam; every step uses every watched film once
    rng, F = np.random.RandomState(seed), np.float32; R = half_graph(M).astype(F); uu, ii = np.nonzero(M)  # dice; links
    E = [(0.1 * rng.randn(n, d)).astype(F) for n in M.shape]; m, v, seen = [0 * e for e in E], [0 * e for e in E], []  # starting vectors; Adam's averages
    for t in range(1, steps + 1):                                                     # full-batch steps
        _, *G = bpr_grads(*E, R, layers, uu, ii, unwatched(M, uu, rng), lam)          # new opponents every time
        for k, g in enumerate(G):                                                     # users, films
            m[k] = 0.9 * m[k] + 0.1 * g; v[k] = 0.999 * v[k] + 0.001 * g * g          # averages
            E[k] = E[k] - lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)  # step
        if every and t % every == 0:                                                  # a look at the scores
            A, C = propagate(R, *E, layers); seen.append(look(A @ C.T))               # whatever `look` measures
    return E, seen                                                                    # starting vectors of users and films


def new_users(rows, M, E, layers):                      # scores for users who were not in the training table M, from the films they watched
    R = half_graph(M).astype(np.float32); a, b = E; deg = np.maximum(M.sum(0), 1); C = propagate(R, a, b, layers)[1]  # the trained films
    r = rows / np.sqrt(np.maximum(rows.sum(1, keepdims=True), 1) * deg); A = 0        # their links; nothing of their own yet
    for _ in range(layers):                                                           # what each layer would tell them
        A = A + r @ b; a, b = R @ b, R.T @ a                                          # from the films' vectors at that layer
    return A / (layers + 1) @ C.T                                                     # no training at all


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section heading
    print("\n" + "=" * 78); print(title); print("=" * 78)


def data(part):                                         # (watched, films to find, stars): "val" to choose settings, "test" for the final comparison
    u, i, r, _, nu, ni, tr, te, fi, va, _ = l160.setup(); a, b = (fi, va) if part == "val" else (tr, te)  # Day 154's split, as in Day 160
    return l160.watched(u, i, a, nu, ni), l160.gains(u, i, r, b, nu, ni), l160.gains(u, i, r, b, nu, ni, True)  # users x films, three times


def quality(S, M, G):                                   # (precision, recall, NDCG) at 10, averaged over users
    q = d159.per_user_metrics(S, M, G)[0]; return tuple(q[k].mean() for k in ("precision", "recall", "ndcg"))  # Day 159's measures


def demo_hops():                                        # paths, counted
    head("1. The user-film graph, and three steps along it")                          # the heading
    M, G, _ = data("test"); nu, ni = M.shape; R = half_graph(M)                       # training links; films to find
    print(f"{nu} users + {ni:,} films = {nu + ni:,} nodes, {M.sum():,} links to learn from, {int(G.sum()):,} held out for testing")
    uu, ii = np.nonzero(M); g = d217.Graph(nu + ni, np.r_[uu, ii + nu], np.r_[ii + nu, uu], np.r_[R[uu, ii], R[uu, ii]])  # one graph with both kinds of node
    X = np.random.RandomState(0).randn(nu + ni, 3); a, b = R @ X[nu:], R.T @ X[:nu]   # one average, computed on the table
    print(f"one average on the table equals Day 221's message passing on the graph: {bool(np.allclose(np.r_[a, b], d221.message_pass(g, X, 'sum')))}")
    out, S = {"popularity": quality(np.broadcast_to(M.sum(0), M.shape).astype(float), M, G)}, R  # everyone gets the same list
    for hops in (3, 5, 7):                                                            # user -> film -> user -> film ...
        S = S @ R.T @ R; out[f"{hops} steps"] = quality(S, M, G)                      # two more steps
    print("no training; a film's score = weight of all paths of this length from the user to it")
    for k, q in out.items():                                                          # each
        print(f"   {k:11s} precision@10 {q[0]:.4f}, recall@10 {q[1]:.4f}, NDCG@10 {q[2]:.4f}")  # three measures
    return out                                                                        # for the figure


def demo_gradients():                                   # the whole pipeline, by central differences
    head("2. LightGCN's gradients")                                                   # the heading
    rng = np.random.RandomState(0); M = rng.rand(6, 8) < 0.4; uu, ii = np.nonzero(M); jj = unwatched(M, uu, rng); R = half_graph(M); worst = 0.0  # a tiny table
    for layers in (0, 1, 3):                                                          # none, one, three
        E = [rng.randn(6, 3), rng.randn(8, 3)]; f = lambda: bpr_grads(*E, R, layers, uu, ii, jj, 0.5); G = f()[1:]  # vectors; gradients
        for e, g in zip(E, G):                                                        # users, films
            for k in np.ndindex(e.shape):                                             # every number
                old = e[k]; e[k] = old + 1e-6; up = f()[0]; e[k] = old - 1e-6; dn = f()[0]; e[k] = old  # nudge it
                worst = max(worst, abs((up - dn) / 2e-6 - g[k]) / max(abs(g[k]), 1e-3))  # relative error
    print(f"central differences, 0, 1 and 3 layers, all {3 * (6 + 8)} numbers each: largest relative error {worst:.1e}")


def search(job):                                        # one setting on the validation split (runs in its own process)
    layers, lam = job; M, G, _ = data("val")                                          # what to train
    return np.array(train_lgn(M, layers, lam, STEPS, D, look=lambda S: quality(S, M, G), every=EVERY)[1])  # looks x 3 measures


def demo_choose(ex):                                    # how many layers?
    head("3. How many layers? A fair search on validation ratings")                   # the heading
    jobs = [(k, a) for k in LAYERS[::-1] for a in LAMS]; t0 = time.time(); C = dict(zip(jobs, ex.map(search, jobs)))  # the slow ones first
    print(f"{len(jobs)} trainings of {STEPS} steps, {D} numbers per vector ({time.time() - t0:.0f} s); best precision@10 along the way")
    print("penalty:     " + "".join(f"{a:>9g}" for a in LAMS)); best = {}             # columns
    for k in LAYERS:                                                                  # a row per depth
        print(f"{k} layer{'s' if k != 1 else ' '}     " + "".join(f"{C[k, a][:, 0].max():9.4f}" for a in LAMS))  # each penalty at its best moment
        a = max(LAMS, key=lambda a: C[k, a][:, 0].max()); best[k] = (a, int(C[k, a][:, 0].argmax() + 1) * EVERY)  # this depth's choice
    pick = max(LAYERS[1:], key=lambda k: C[k, best[k][0]][:, 0].max())                # the best with a graph
    print(f"chosen: {pick} layers, penalty {best[pick][0]:g}, stop after {best[pick][1]}; without the graph (0 layers): penalty {best[0][0]:g}, stop after {best[0][1]}")
    return C, best, pick                                                              # for the test


def final(job):                                         # one training on all training ratings (runs in its own process)
    layers, lam, steps, seed = job; M, _, _ = data("test"); E, _ = train_lgn(M, layers, lam, steps, D, seed=seed)  # train
    A, C = propagate(half_graph(M).astype(np.float32), *E, layers); return A @ C.T    # every score


def week23(_):                                          # Week 23's models on the same ratings (runs in its own process)
    u, i, r, _, nu, ni, tr, _, _, _, _ = l160.setup(); return {k: np.array(v) for k, v in l160.week_models(u, i, r, tr, nu, ni)[1].items()}  # every score


def fold(job):                                          # train without a fifth of the users, then serve them (runs in its own process)
    layers, lam, steps, part = job; M, _, _ = data("test"); out = np.random.RandomState(0).permutation(len(M)) % 5 == part  # who is left out
    E, _ = train_lgn(M[~out], layers, lam, steps, D, seed=part); S = new_users(M[out].astype(float), M[~out], E, layers)  # they appear with their films
    c = l160.IALS; X, Y, _ = d158.implicit_als(np.where(M[~out], 1.0 + c["alpha"], 0.0), c["k"], c["lam"])  # Day 158's model without them
    T = np.array([d158.fold_in(Y, np.flatnonzero(m), np.full(m.sum(), 1.0 + c["alpha"]), c["lam"]) for m in M[out]]) @ Y.T  # and its way to add a user
    return np.flatnonzero(out), S, T                                                  # who; scores from both


def demo_test(ex, best, pick):                          # the test ratings
    head("4. The test ratings, next to Week 23's models")                             # the heading
    w23 = ex.submit(week23, 0); jobs = [(k, *best[k], s) for k in (pick, 0) for s in range(5)]; folds = ex.map(fold, [(pick, *best[pick], p) for p in range(5)])  # started together
    T = list(ex.map(final, jobs)); M, G, Gs = data("test"); pop = M.sum(0)            # five seeds of both; the answers
    name = {pick: f"LightGCN, {pick} layers", 0: "same, no graph (0 layers)"}; models = dict(w23.result()); runs = {name[k]: [S for j, S in zip(jobs, T) if j[0] == k] for k in (0, pick)}  # by name
    print("test, 942 users, @10            precision   recall     NDCG    coverage   median watchers"); per = {}  # columns
    rows = {**{k: [v] for k, v in models.items()}, **runs}                            # one or five score tables each
    for k, L in rows.items():                                                         # every model
        q = [d159.per_user_metrics(S, M, G) for S in L]; b = [d159.beyond_accuracy(t, pop, len(M)) for _, t in q]  # measures; what is recommended
        per[k] = np.mean([a["ndcg"] for a, _ in q], 0); p = [a["precision"].mean() for a, _ in q]  # per user, averaged over seeds
        print(f"{k:30s} {np.mean(p):9.4f} {np.mean([a['recall'].mean() for a, _ in q]):8.4f} {per[k].mean():8.4f} {np.mean([x['coverage'] for x in b]):10.3f} {np.mean([x['median_pop'] for x in b]):12.0f}"
              + (f"   (5 seeds: precision {min(p):.4f} to {max(p):.4f})" if len(L) > 1 else ""))  # a row
    for a, b in ((name[pick], name[0]), (name[pick], "PureSVD"), ("implicit ALS", name[pick])):  # differences, user by user
        d, ci, no, _ = d159.paired_bootstrap(per[a], per[b]); print(f"   NDCG@10, {a} minus {b}: {d:+.4f}, 95% interval [{ci[0]:+.4f}, {ci[1]:+.4f}]")  # over users
    who = np.flatnonzero(G.sum(1) > 0); n = M.sum(1)[who]; cut = np.quantile(n, [0.25, 0.5, 0.75]); grp = np.digitize(n, cut); by = {}  # users by how much they watched
    print("NDCG@10 by films watched in training: " + ", ".join(f"{n[grp == g].min()}-{n[grp == g].max()}" for g in range(4)))  # four equal groups
    for k in (name[0], name[pick], "implicit ALS"):                                   # three models
        by[k] = [per[k][grp == g].mean() for g in range(4)]; print(f"   {k:28s} " + "  ".join(f"{x:.4f}" for x in by[k]))  # a row
    return rows, per, by, [f"{n[grp == g].min()}-{n[grp == g].max()}" for g in range(4)], list(folds), name[pick], M, G  # for section 5 and the figure


def demo_new(folds, rows, main_name, M, G):             # users who arrive after training
    head("5. Users the model has never seen")                                         # the heading
    S, T = np.zeros(M.shape), np.zeros(M.shape)                                       # everyone's scores from the model that did not know them
    for who, a, b in folds:                                                           # five groups
        S[who], T[who] = a, b                                                         # LightGCN; ALS
    nd = lambda x: d159.per_user_metrics(x, M, G)[0]["ndcg"]                           # NDCG@10 of every user
    q = {f"{main_name}, trained with them": np.mean([nd(x) for x in rows[main_name]], 0), f"{main_name}, users added later": nd(S),  # LightGCN both ways
         "implicit ALS, trained with them": nd(rows["implicit ALS"][0]), "implicit ALS, users added later": nd(T), "popularity": nd(rows["popularity"][0])}  # ALS both ways; the floor
    print("every user left out of training once (5 groups), then described only by the films they watched; NDCG@10")
    for k, v in q.items():                                                            # each
        print(f"   {k:42s} {v.mean():.4f}")                                           # mean over users
    k = list(q); d, ci, _, _ = d159.paired_bootstrap(q[k[1]], q[k[0]]); print(f"   LightGCN, later minus trained: {d:+.4f}, 95% interval [{ci[0]:+.4f}, {ci[1]:+.4f}]")  # the cost
    return {a: v.mean() for a, v in q.items()}                                        # for the figure


def plot_results(hops, C, best, pick, rows, per, by, groups, new):  # the figure
    fig, axs = plt.subplots(2, 3, figsize=(15.5, 9)); ax = axs[0, 0]                  # six panels
    ax.bar(list(hops), [q[0] for q in hops.values()], color=["0.7"] + ["C0"] * 3); ax.set_ylabel("test precision@10"); ax.set_title("1. No training: paths of 3, 5, 7 steps", fontsize=10)  # 1: hops
    ax = axs[0, 1]                                                                    # 2: depth and penalty
    for k in LAYERS:                                                                  # each depth
        ax.plot(range(len(LAMS)), [C[k, a][:, 0].max() for a in LAMS], "o-", label=f"{k} layer{'s' * (k != 1)}" + (" (no graph)" if k == 0 else ""))  # its best over training
    ax.set_xticks(range(len(LAMS))); ax.set_xticklabels([f"{a:g}" for a in LAMS]); ax.set_xlabel("penalty"); ax.set_ylabel("validation precision@10, best moment"); ax.legend(fontsize=8); ax.set_title("2. The gain depends on how well each is tuned", fontsize=10)  # labels
    ax = axs[0, 2]; x = np.arange(EVERY, STEPS + 1, EVERY)                            # 3: during training
    for k in LAYERS:                                                                  # each depth at its chosen penalty
        ax.plot(x, C[k, best[k][0]][:, 0], label=f"{k} layer{'s' * (k != 1)}, penalty {best[k][0]:g}"); ax.plot(best[k][1], C[k, best[k][0]][best[k][1] // EVERY - 1, 0], "ko", ms=5)  # curve; chosen moment
    ax.set_xlabel("training steps"); ax.set_ylabel("validation precision@10"); ax.legend(fontsize=8); ax.set_title("3. During training (dot: where to stop)", fontsize=10)  # labels
    ax = axs[1, 0]; k = sorted(per, key=lambda a: per[a].mean()); c = ["C0" if "LightGCN" in a else "C1" if "no graph" in a else "0.7" for a in k]  # 4: test
    b = ax.barh(k, [per[a].mean() for a in k], xerr=[2 * per[a].std(ddof=1) / np.sqrt(len(per[a])) for a in k], color=c); ax.bar_label(b, [f" {per[a].mean():.3f}" for a in k], fontsize=8, label_type="center")  # bars
    ax.tick_params(axis="y", labelsize=8); ax.set_xlabel("test NDCG@10 (bars: 2 standard errors over users)"); ax.set_title("4. Test ratings, all models", fontsize=10)  # labels
    ax = axs[1, 1]                                                                    # 5: by history
    for a, st in zip(by, ("s-C1", "o-C0", "^-k")):                                    # three models
        ax.plot(range(4), by[a], st, label=a)                                         # four groups
    ax.set_xticks(range(4)); ax.set_xticklabels(groups); ax.set_xlabel("films watched in training"); ax.set_ylabel("test NDCG@10"); ax.legend(fontsize=8); ax.set_title("5. By how much a user watched", fontsize=10)  # labels
    ax = axs[1, 2]; k = list(new); b = ax.barh([a.replace(", ", ",\n") for a in k][::-1], [new[a] for a in k][::-1], color=["C0", "C0", "0.4", "0.4", "0.75"][::-1])  # 6: new users
    for i in (0, 2):                                                                  # the "added later" bars...
        b[4 - 1 - i].set_alpha(0.55)                                                  # ...are lighter
    ax.bar_label(b, [f" {new[a]:.3f}" for a in k][::-1], fontsize=8, label_type="center"); ax.tick_params(axis="y", labelsize=7.5); ax.set_xlabel("test NDCG@10"); ax.set_title("6. Users added after training", fontsize=10)  # labels
    fig.suptitle("Day 222: recommending on the user-film graph", fontsize=12); fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(os.path.join(HERE, "graph_recommender_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # a path of three steps
    fig, ax = plt.subplots(figsize=(12, 4.3)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.3); ax.axis("off")  # canvas
    U = {"you": (1.0, 3.0), "Ana": (1.0, 2.0), "Ben": (1.0, 1.0)}; V = {"film A": (4.0, 3.4), "film B": (4.0, 2.4), "film C": (4.0, 1.4), "film D": (4.0, 0.4)}  # two sides
    for a, b in (("you", "film A"), ("you", "film B"), ("Ana", "film A"), ("Ana", "film B"), ("Ana", "film C"), ("Ben", "film C"), ("Ben", "film D")):  # who watched what
        hot = (a, b) in (("you", "film A"), ("Ana", "film A"), ("Ana", "film C")); ax.plot([U[a][0], V[b][0]], [U[a][1], V[b][1]], color="#C97A16" if hot else "0.6", lw=3 if hot else 1.2, zorder=1)  # one path of three steps
    for s, c in ((U, "#1F6F99"), (V, "#3B7A57")):                                     # both kinds
        for a, (x, y) in s.items():                                                   # every node
            ax.scatter([x], [y], s=900, color=c, zorder=2); ax.text(x, y, a, color="w", ha="center", va="center", fontsize=8.5, zorder=3)  # dot and name
    ax.text(5.1, 3.7, "you - film A - Ana - film C: a path of three steps.", fontsize=10.5, color="#C97A16", weight="bold")  # reading
    for y, t in ((3.05, "Film C has two such paths (through A and B), film D has none:"), (2.65, "recommend C before D."), (1.95, "LightGCN: every user and film starts with its own vector."), (1.55, "Each layer averages over the links; the final vector is the"), (1.15, "mean of all layers. Score = dot product of user and film."), (0.75, "Trained so that a watched film beats a random unwatched one.")):  # the text
        ax.text(5.1, y, t, fontsize=10.5)                                             # a line
    fig.savefig(os.path.join(HERE, "graph_recommender_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time(); hops = demo_hops(); demo_gradients()                            # timing; sections 1 and 2
    with ProcessPoolExecutor(10) as ex:                                               # ten processes
        C, best, pick = demo_choose(ex); rows, per, by, groups, folds, name, M, G = demo_test(ex, best, pick)  # sections 3 and 4
    new = demo_new(folds, rows, name, M, G)                                           # section 5
    plot_results(hops, C, best, pick, rows, per, by, groups, new); draw_diagram()     # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
