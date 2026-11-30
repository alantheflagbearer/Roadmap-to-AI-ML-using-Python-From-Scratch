"""
Day 187 Exercise -- Pruning

The sixth of Week 27's parts for Day 188's build: setting weights to zero by
size, keeping them at zero while training, pruning gradually, removing whole
hidden units, and storing what is left.

    drop_smallest(scores, frac)          masks (True = keep) dropping the frac smallest scores across arrays
    prune_masks(net, sparsity, how, seed)   "global", "layer" or "random"
    random_like(masks, seed)             random masks with the same count per layer
    apply_masks(net, masks), sparsity_of(net)
    train_masked(D, net, masks, lr, epochs, seed)   SGD with pruned weights held at 0
    prune_gradual(D, net, final, steps, lr, epochs_per, seed, how)   cubic schedule
    prune_units(net, keep)               structured: a smaller dense network
    to_csr(W), storage_bytes(net, fmt, value_bytes)   compressed sparse rows; bytes as dense, CSR or bitmask

Built on Day 126's network and Day 170's log loss, imported through Day 186's
exercise. Checked by hand: dropping the smallest scores, global against
per-layer masks, pruned weights staying at zero through training, choosing a
hidden unit to remove, and a small matrix's CSR arrays and byte counts.
"""
import os                                              # os: this file's folder
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where that output goes
import sys                                             # sys: path, to import Day 186

import numpy as np                                     # numpy: every array operation below is built on this

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this week's folder: Day 186's exercise
with contextlib.redirect_stdout(io.StringIO()):         # Day 186's exercise imports Day 185's and 184's, which print checks
    import day186_exercise as d186                      # Day 186: the network sizes; it imports Days 185, 170 and 126
d170, d126 = d186.d170, d186.d126                       # Day 170: log loss; Day 126: the network

SIZES, ACTS, BATCH = d186.SIZES, d186.ACTS, d186.BATCH  # Day 185's network and batch size


def drop_smallest(scores, frac):                        # masks (True = keep) dropping the frac smallest scores across all arrays
    flat = np.concatenate([s.ravel() for s in scores]); k = int(round(frac * flat.size))  # every score in one row; how many go
    keep = np.ones(flat.size, bool); keep[np.argsort(flat, kind="stable")[:k]] = False  # exactly k dropped, ties in order
    out, i = [], 0                                                                    # split back into the arrays' shapes
    for s in scores:                                                                  # each array
        out.append(keep[i:i + s.size].reshape(s.shape)); i += s.size                  # its part of the mask
    return out                                                                        # one mask per array


def prune_masks(net, sparsity, how="global", seed=0):   # which weights to keep: by size across layers, within each layer, or at random
    if how == "random":                                                               # random scores: no information
        rng = np.random.RandomState(seed)                                             # reproducible
        return [drop_smallest([rng.rand(*W.shape)], sparsity)[0] for W, _ in net]     # the same share in every layer
    if how == "layer":                                                                # by size, the same share in every layer
        return [drop_smallest([np.abs(W)], sparsity)[0] for W, _ in net]              # each layer ranked alone
    return drop_smallest([np.abs(W) for W, _ in net], sparsity)                       # global: one ranking of every weight


def random_like(masks, seed):                           # random masks keeping the same number of weights in each layer
    rng = np.random.RandomState(seed)                                                 # reproducible
    return [drop_smallest([rng.rand(*m.shape)], 1 - m.mean())[0] for m in masks]      # each layer's share matched


def apply_masks(net, masks):                            # a pruned copy: masked weights set to 0; biases kept
    return [(W * m, b.copy()) for (W, b), m in zip(net, masks)]                       # elementwise


def sparsity_of(net):                                   # share of weights (not biases) that are exactly 0
    return float(sum((W == 0).sum() for W, _ in net) / sum(W.size for W, _ in net))   # zeros over all weights


def train_masked(D, net, masks, lr, epochs, seed, batch=BATCH):  # SGD that keeps pruned weights at 0
    net = apply_masks(net, masks); rng = np.random.RandomState(seed + 11)             # a pruned copy; the batch order
    for _ in range(epochs):                                                           # passes over the rows
        o = rng.permutation(len(D["yf"]))                                             # a new order each pass
        for s in range(0, len(o), batch):                                             # each batch
            i = o[s:s + batch]; A = d126.forward(net, D["Xf"][i], ACTS)               # its rows; forward
            d = d170.bce_logits(A[-1], D["yf"][i])[1]                                 # the loss's gradient
            for (W, b), (gW, gb), m in zip(net, d126.backward(net, A, ACTS, d)[0], masks):  # each layer
                W -= lr * gW * m; b -= lr * gb                                        # pruned weights get no update
    return net                                                                        # still pruned


def prune_gradual(D, net, final, steps, lr, epochs_per, seed, how="global"):  # prune a little, fine-tune, repeat
    masks = [np.ones(W.shape, bool) for W, _ in net]                                  # nothing pruned yet
    for t in range(1, steps + 1):                                                     # each step
        s = final * (1 - (1 - t / steps) ** 3)                                        # cubic schedule (Zhu and Gupta, 2017): fast, then slow
        masks = prune_masks(net, s, how)                                              # pruned weights are 0, so they stay pruned
        net = train_masked(D, net, masks, lr, epochs_per, seed + t)                   # recover
    return net, masks                                                                 # the final network and mask


def prune_units(net, keep):                             # structured: keep the strongest share of each hidden layer's units
    net = [(W.copy(), b.copy()) for W, b in net]                                      # a copy
    for i in range(len(net) - 1):                                                     # each hidden layer
        (W, b), (W2, b2) = net[i], net[i + 1]                                         # its weights in and out
        score = np.linalg.norm(W, axis=0) * np.linalg.norm(W2, axis=1)                # a unit's size: incoming x outgoing weights
        k = max(1, int(round(keep * W.shape[1])))                                     # units kept
        idx = np.sort(np.argsort(-score, kind="stable")[:k])                          # the strongest k, in their original order
        net[i], net[i + 1] = (W[:, idx], b[idx]), (W2[idx, :], b2)                    # columns out of one layer, rows out of the next
    return net                                                                        # a smaller dense network


def to_csr(W):                                          # compressed sparse rows: values, their columns, where each row starts
    nz = W != 0                                                                       # the nonzero positions
    return (W[nz].astype(np.float32), np.nonzero(nz)[1].astype(np.int32),             # values row by row; column numbers
            np.concatenate([[0], np.cumsum(nz.sum(1))]).astype(np.int32))             # row starts (rows + 1 numbers)


def storage_bytes(net, fmt, value_bytes=4):             # bytes for the weights as "dense", "csr" or "bitmask"; biases in float32
    total = 0                                                                         # running count
    for W, b in net:                                                                  # each layer
        nnz = int((W != 0).sum())                                                     # nonzero weights
        if fmt == "dense":                                                            # every weight
            total += value_bytes * W.size                                             # zeros included
        elif fmt == "csr":                                                            # values, a 4-byte column each, row starts
            total += (value_bytes + 4) * nnz + 4 * (W.shape[0] + 1)                   # CSR
        else:                                                                         # one bit per position, then the values
            total += (W.size + 7) // 8 + value_bytes * nnz                           # bitmask
        total += 4 * b.size + (4 * W.shape[1] if value_bytes == 1 else 0)             # biases; int8 values need a scale per column
    return total                                                                      # bytes


def hand_check():                                       # small cases worked out on paper
    m = drop_smallest([np.array([3.0, 1.0, 2.0]), np.array([0.5, 4.0])], 0.4)         # 5 scores, drop 2
    print(f"drop 40% of scores [3, 1, 2] and [0.5, 4]: keep {[x.tolist() for x in m]} "
          f"(by hand 2 of 5 go: the two smallest, 0.5 and 1)")
    net = [(np.array([[0.1, 0.9], [0.2, 0.8]], np.float32), np.zeros(2, np.float32)),  # layer 1,
           (np.array([[0.85], [0.95]], np.float32), np.zeros(1, np.float32))]         # 6 weights in two layers
    g, la = prune_masks(net, 0.5, "global"), prune_masks(net, 0.5, "layer")           # half of them, two ways
    print(f"50% global: {[x.astype(int).tolist() for x in g]} (by hand the 3 smallest of all six, 0.1, 0.2 and 0.8, go; "
          f"layer 2 keeps both); 50% per layer: {[x.astype(int).tolist() for x in la]} "
          f"(by hand 0.1 and 0.2 go in layer 1, 0.85 in layer 2)")
    rng = np.random.RandomState(0); big = d126.init_net([4, 3, 1], 0)                 # a tiny network
    D = dict(Xf=rng.randn(32, 4).astype(np.float32), yf=(rng.rand(32) > 0.5).astype(np.float32))  # 32 random rows
    mk = prune_masks(big, 0.6); tr = train_masked(D, big, mk, 0.5, 3, 0, batch=8)     # 60% pruned; 3 epochs at a large rate
    off = sum(int((W[~m] != 0).sum()) for (W, _), m in zip(tr, mk))                   # pruned weights that moved
    print(f"after 3 epochs of masked training: pruned weights not 0: {off} (by hand 0: their gradient is multiplied by 0); "
          f"sparsity {sparsity_of(tr):.3f} (by hand round(0.6 x 15) = 9 of 15 = 0.600)")
    net2 = [(np.array([[1.0, 0.1], [0.0, 0.1], [0.0, 0.0]], np.float32), np.zeros(2, np.float32)),  # layer 1,
            (np.array([[0.5], [2.0]], np.float32), np.zeros(1, np.float32))]          # 3 -> 2 -> 1
    kept = prune_units(net2, 0.5)                                                     # keep 1 of the 2 hidden units
    print(f"prune_units keeps 1 of 2 hidden units: layer 1 {kept[0][0].ravel().tolist()}, layer 2 {kept[1][0].ravel().tolist()} "
          f"(by hand scores: unit 1 = 1.0 x 0.5 = 0.5, unit 2 = 0.141 x 2.0 = 0.283, so unit 1 stays)")
    W = np.array([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [3.0, 0.0, 4.0]], np.float32); one = [(W, np.zeros(3, np.float32))]  # 3 nonzeros
    data, idx, ptr = to_csr(W)                                                        # its CSR arrays
    print(f"CSR of [[0, 2, 0], [0, 0, 0], [3, 0, 4]]: values {data.tolist()}, columns {idx.tolist()}, row starts {ptr.tolist()} "
          f"(by hand [2, 3, 4], [1, 0, 2], [0, 1, 1, 3])")
    print(f"bytes: dense {storage_bytes(one, 'dense')}, CSR {storage_bytes(one, 'csr')}, bitmask {storage_bytes(one, 'bitmask')} "
          f"(by hand with 12 bytes of bias: 9 x 4 + 12 = 48; 3 x 8 + 4 x 4 + 12 = 52; 2 + 3 x 4 + 12 = 26)")


if __name__ == "__main__":  # the hand checks
    hand_check()            # run them
