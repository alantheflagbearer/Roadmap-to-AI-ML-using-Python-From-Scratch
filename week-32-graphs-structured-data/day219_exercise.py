"""
Day 219 Exercise -- Node Embeddings

Week 32's third part: turning the nodes of a graph into lists of numbers by
reading random walks as if they were sentences.

    walks(g, per_node, length, rng, p, q)   random walks; p and q are node2vec's dials
    skipgram_pairs(W, window)               which nodes appear near which in the walks
    sgns(pairs, freq, d, rng)               word2vec's skip-gram with negative sampling
    fit_softmax(E, y, train, l2)            a small classifier on a few labelled nodes
    score(pred, y, mask)                    accuracy, and the mean over the classes

NumPy only. Checked on cases small enough to follow by hand.
"""
import os                                              # os: paths
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # this week's parts
import day217_exercise as d217                          # Day 217: Graph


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


def hand_check():                                       # small cases worked out by hand
    g = d217.Graph.from_edges(5, [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4)])            # a triangle 0-1-2 with a tail 2-3-4
    print(f"linked: 0-1 {bool(linked(g, np.array([0]), np.array([1]))[0])}, 0-3 {bool(linked(g, np.array([0]), np.array([3]))[0])} (yes; no)")
    W = walks(g, 20_000, 3, np.random.RandomState(0), p=2.0, q=0.5); a = W[(W[:, 0] == 0) & (W[:, 1] == 2), 2]  # walks that went 0 -> 2
    print(f"node2vec, p = 2, q = 0.5, after 0 -> 2: to 0, 1, 3 with shares {[round(float((a == x).mean()), 3) for x in (0, 1, 3)]}")
    print("   by hand: weights 1/p = 0.5, 1 (1 is a neighbour of 0), 1/q = 2, so 0.143, 0.286, 0.571")
    c, x = skipgram_pairs(np.array([[0, 2, 3]]), 1)                                   # one short walk, window 1
    print(f"pairs from the walk 0 2 3, window 1: {sorted(zip(c.tolist(), x.tolist()))} (0-2 and 2-3, both ways)")
    loss, gu, _ = sgns_grads(np.zeros((2, 3)), np.zeros((2, 3)), np.array([0]), np.array([[1, 0]]))  # all zeros: every guess is 50:50
    print(f"loss with all-zero vectors, one true pair and one random: {loss:.4f} (2 log 2 = 1.3863); gradient {gu[0].tolist()} (0)")
    E = np.array([[-1.0], [-0.8], [0.9], [1.1]]); y = np.array([0, 0, 1, 1]); tr = np.array([True, False, False, True])  # one number per node
    print(f"classifier trained on nodes 0 and 3: names all four {fit_softmax(E, y, tr, 0.1, k=2).argmax(1).tolist()} (0, 0, 1, 1)")
    s = score(np.array([0, 0, 0, 1]), np.array([0, 0, 0, 1]), np.ones(4, bool)), score(np.zeros(4, int), np.array([0, 0, 0, 1]), np.ones(4, bool))  # perfect; always 0
    print(f"score: perfect ({s[0][0]:g}, {s[0][1]:g}); always class 0 when 3 of 4 are: ({s[1][0]:g}, {s[1][1]:g}) (0.75 right, but 0.5 per class)")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
