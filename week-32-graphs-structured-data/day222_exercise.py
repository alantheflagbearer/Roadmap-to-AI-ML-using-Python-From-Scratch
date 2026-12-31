"""
Day 222 Exercise -- Recommending on the User-Film Graph

Week 32's sixth part: LightGCN, a graph network that only averages, trained to
rank watched films above unwatched ones.

    half_graph(M)                 the user-film links with their weights, users x films
    propagate(R, U, I, layers)    the mean of the vectors after 0, 1, ..., layers averages
    unwatched(M, uu, rng)         random films these users have not watched
    bpr_grads(...)                the ranking loss and its gradients
    train_lgn(M, layers, lam, steps)   Adam from random vectors
    new_users(rows, M, E, layers) scores for users who were not in the training data

NumPy only. Checked on tables small enough to follow by hand.
"""
import numpy as np                                     # numpy: every array operation below is built on this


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


def hand_check():                                       # small cases worked out by hand
    M = np.array([[1, 1, 0], [1, 0, 1]], bool); R = half_graph(M)                     # user 0 watched films 0 and 1; user 1 films 0 and 2
    print(f"half_graph: {np.round(R, 4).tolist()} (film 0: 1 / sqrt(2 x 2) = 0.5; the others 1 / sqrt(2 x 1) = 0.7071)")
    A, C = propagate(R, np.array([[1.0], [0.0]]), np.zeros((3, 1)), 1)                # only user 0 holds a number
    print(f"one layer, user 0 holds 1: users {A[:, 0].tolist()}, films {np.round(C[:, 0], 4).tolist()} (halves of 1, 0 and of 0.5, 0.7071, 0)")
    print(f"user 0's scores by paths of three steps: {np.round((R @ R.T @ R)[0], 4).tolist()}")
    print("   by hand for film 2: user 0 - film 0 - user 1 - film 2 = 0.5 x 0.5 x 0.7071 = 0.1768")
    uu = np.zeros(1000, int)                                                           # a thousand draws for user 0
    print(f"unwatched films drawn for user 0: {sorted(set(unwatched(M, uu, np.random.RandomState(0)).tolist()))} (only film 2)")
    loss = bpr_grads(np.zeros((2, 1)), np.zeros((3, 1)), R, 1, np.array([0]), np.array([0]), np.array([2]), 0.0)[0]  # all vectors zero: no preference
    print(f"ranking loss when all scores are equal: {loss:.4f} (log 2 = 0.6931)")
    B = np.kron(np.eye(2, dtype=bool), np.ones((4, 4), bool)); B[0, 0] = B[4, 4] = False  # two groups with their own films; one gap in each
    E, _ = train_lgn(B, 1, 0.1, 100, d=8); A, C = propagate(half_graph(B).astype(np.float32), *E, 1); S = A @ C.T  # train
    print(f"two groups, one unwatched film each: user 0 prefers film 0 to the other group's films: {bool(S[0, 0] > S[0, 4:].max())}; user 4 prefers film 4: {bool(S[4, 4] > S[4, :4].max())}")
    N = new_users(np.array([[0, 1, 1, 0, 0, 0, 0, 0.0]]), B, E, 1)[0]; print(f"a new user who watched films 1 and 2: average score {N[:4].mean():.2f} for their group's films, {N[4:].mean():.2f} for the others")  # never trained on


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
