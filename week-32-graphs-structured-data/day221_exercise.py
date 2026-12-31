"""
Day 221 Exercise -- Message Passing

Week 32's fifth part: the general recipe behind graph networks, the test that
says what they can tell apart, and networks of any depth.

    message_pass(g, H, how)       combine the neighbours' numbers: "sum", "mean" or "max"
    union(graphs)                 many graphs side by side in one
    wl_colors(g, rounds)          the Weisfeiler-Leman test: repaint nodes by their neighbours' colours
    signatures(c, owner)          each graph's colours, sorted: different means different graphs
    random_net(...)               an untrained network, one row of numbers per graph
    deep_grads, train_deep        networks with any number of layers, with or without skips

NumPy only. Checked on cases small enough to follow by hand.
"""
import os                                              # os: paths
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # this week's parts
import day217_exercise as d217                          # Day 217: Graph
import day220_exercise as d220                          # Day 220: norm_graph, spread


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


def hand_check():                                       # small cases worked out by hand
    g = d217.Graph.from_edges(4, [(0, 1), (0, 2), (0, 3)]); H = np.array([[1.0], [2.0], [2.0], [5.0]])  # a star; one number per node
    for how in ("sum", "mean", "max"):                                                # node 0 hears 2, 2 and 5; the others hear 1
        print(f"{how:4s}: {message_pass(g, H, how)[:, 0].tolist()}")                  # one value per node
    print("   by hand for node 0: 2 + 2 + 5 = 9, 9 / 3 = 3, 5; the others 1")
    path = d217.Graph.from_edges(4, [(0, 1), (1, 2), (2, 3)])                         # a path: two ends, two middles
    print(f"colours on a path 0-1-2-3 after 1 round: {wl_colors(path, 1).tolist()} (ends one colour, middles another); star: {wl_colors(g, 1).tolist()}")
    six = d217.Graph.from_edges(6, [(i, (i + 1) % 6) for i in range(6)]); two = d217.Graph.from_edges(6, [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)])  # a ring; two triangles
    big, own = union([path, g, six, two]); s = signatures(wl_colors(big, 5), own)     # all in one graph
    print(f"union: {big.n} nodes, owners {np.bincount(own).tolist()}; path and star told apart: {s[0] != s[1]}; ring of 6 and two triangles: {s[2] != s[3]}")
    R = random_net(big, own, "sum", 5, np.random.RandomState(0)); print(f"   a random sum network agrees: path - star {np.abs(R[0] - R[1]).max():.2f}, ring - triangles {np.abs(R[2] - R[3]).max():.0e}")  # differences
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1]); tr = np.zeros(8, bool); tr[[0, 7]] = True  # two triangles joined by a path, one label at each end
    q = d217.Graph.from_edges(8, [(0, 1), (0, 2), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (5, 7), (6, 7)]); p, _ = train_deep(d220.norm_graph(q), np.eye(8), y, tr, 4, True)  # 4 layers with skips
    print(f"4 layers with skips on two triangles joined by a path, labels at 0 and 7: {p.tolist()} (0, 0, 0, 0, 1, 1, 1, 1)")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
