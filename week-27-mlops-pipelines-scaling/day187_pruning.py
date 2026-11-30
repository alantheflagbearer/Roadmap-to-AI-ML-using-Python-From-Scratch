"""
Day 187: Pruning -- Setting Weights to Zero: How Many, Which Ones, and What It Buys

A trained network has many weights that hardly matter. Pruning sets them to
exactly zero: the network becomes sparse. Unstructured pruning removes single
weights wherever they are; structured pruning removes whole hidden units, so
the matrices themselves get smaller. A sparse network can be stored in less
space, and run faster -- but only with code that skips the zeros.

Today's network is Day 184's (87 -> 64 -> 32 -> 1), trained on Adult with
Day 185's train_lp, three times with three seeds, as on Day 186.

  1. one-shot pruning by weight size, with no retraining
  2. fine-tuning after pruning, and pruning gradually
  3. the mask or the weights: retraining a pruned network from its start
  4. structured pruning: removing hidden units
  5. storage and speed: sparse formats, int8 values, and sparse kernels

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 27 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path
import time                                            # time: timings
import warnings                                        # warnings: PyTorch's "beta" notice for sparse tensors

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Days 182 and 186 live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day182_exercise as d182                      # Day 182: the pipeline; it imports Day 161
    import day186_exercise as d186                      # Day 186: quantization; it imports Days 185, 170 and 126
d161, d185, d170, d126 = d182.d161, d186.d185, d186.d170, d186.d126  # Adult; train_lp; log loss; the network

SIZES, ACTS, BATCH = d186.SIZES, d186.ACTS, d186.BATCH  # Day 185's network and batch size
SEEDS = (0, 1, 2)                                       # three trained networks
SPARSITIES = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98)           # shares of weights set to zero
FT_LRS, FT_EPOCHS, STEPS = (0.01, 0.05), 4, 4           # fine-tuning learning rates; passes; gradual pruning steps
KEEP_UNITS = (0.5, 0.25, 0.125)                         # structured pruning: share of hidden units kept
SCRATCH_LR, SCRATCH_EPOCHS = 0.1, 10                    # training from a fresh start, as Day 185's train_lp
SPEED_SPARSITY = (0.5, 0.9, 0.99)                       # sparsities timed in section 5


# =============================================================================
# THE PARTS (copied unchanged into day187_exercise.py)
# =============================================================================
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


# =============================================================================
# THE EXPERIMENTS
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 70 + "\n" + title + "\n" + "=" * 70)                          # printed


def setup():                                            # Adult, Week 24's split, Day 161's 87 columns, three trained networks
    tr, _ = d161.load_adult()                                                         # the training file only
    fit, val = d161.split_rows(len(tr["y"])); ref = {c: tr[c][fit] for c in tr}       # Week 24's split; fitting-row statistics
    X = d161.onehot_matrix(tr, ref).astype(np.float32); y = tr["y"].astype(np.float32)  # 87 columns; the label
    D = dict(Xf=X[fit], yf=y[fit], Xv=X[val], yv=y[val])                              # fitting and validation rows
    nets = [d185.train_lp(D, "fp32", True, 0.1, s)[0] for s in SEEDS]                 # Day 185's float32 run, three seeds
    return D, nets                                                                    # data and networks


def ev(net, D):                                         # validation log loss
    return d170.bce_logits(d126.forward(net, D["Xv"], ACTS)[-1], D["yv"])[0]          # one number


def mean_ev(nets, D):                                   # its mean over networks
    return float(np.mean([ev(n, D) for n in nets]))                                   # one number


def dense(net):                                         # masks that keep everything
    return [np.ones(W.shape, bool) for W, _ in net]                                   # all True


def demo_oneshot(D, nets):                              # section 1
    head("1. ONE-SHOT PRUNING, NO RETRAINING")                                        # banner
    p = D["yf"].mean(); yv = D["yv"]                                                  # the fitting rows' positive rate
    base = float(-np.mean(yv * np.log(p) + (1 - yv) * np.log(1 - p)))                 # log loss of always predicting it
    nw = sum(W.size for W, _ in nets[0])                                              # weights (biases are never pruned)
    print(f"trained networks: validation log loss {mean_ev(nets, D):.4f} (mean of 3); {nw:,} weights; "
          f"predicting the base rate {p:.3f} for everyone scores {base:.4f}")
    print("validation log loss after pruning (mean of 3 networks); global = one ranking of all weights by size, "
          "layer = each layer ranked alone, random = random weights")
    out = {}                                                                          # results by (sparsity, how)
    for sp in SPARSITIES:                                                             # each sparsity
        for how in ("global", "layer", "random"):                                     # each way of choosing
            out[(sp, how)] = mean_ev([apply_masks(n, prune_masks(n, sp, how, i)) for i, n in enumerate(nets)], D)  # pruned
        print(f"  {sp:.0%} of weights set to 0: global {out[(sp, 'global')]:.4f}, layer {out[(sp, 'layer')]:.4f}, "
              f"random {out[(sp, 'random')]:.4f}")
    m = prune_masks(nets[0], 0.9)                                                     # global, 90%
    print("global pruning at 90%, share kept in each layer of network 1: "
          + ", ".join(f"layer {i + 1} ({k.size:,} weights) {k.mean():.3f}" for i, k in enumerate(m)))
    return out, base                                                                  # for the figure


def demo_finetune(D, nets):                             # section 2
    head("2. FINE-TUNING AFTER PRUNING, AND PRUNING GRADUALLY")                       # banner
    print(f"each pruned network gets {FT_EPOCHS} epochs: one-shot pruning then {FT_EPOCHS} epochs of fine-tuning, or "
          f"{STEPS} steps of (prune more, 1 epoch); both learning rates tried are shown")
    out = {}                                                                          # results by (lr, sparsity, kind)
    for lr in FT_LRS:                                                                 # each learning rate
        ctl = mean_ev([train_masked(D, n, dense(n), lr, FT_EPOCHS, i) for i, n in enumerate(nets)], D)  # no pruning, same epochs
        out[(lr, 0, "dense")] = ctl                                                   # the fair reference
        print(f"learning rate {lr}: unpruned, {FT_EPOCHS} more epochs: {ctl:.4f}")    # printed
        for sp in (0.9, 0.95, 0.98):                                                  # high sparsities
            one = [train_masked(D, n, prune_masks(n, sp), lr, FT_EPOCHS, i) for i, n in enumerate(nets)]  # one-shot, then fine-tune
            gr = [prune_gradual(D, n, sp, STEPS, lr, 1, i)[0] for i, n in enumerate(nets)]  # gradual
            out[(lr, sp, "one")], out[(lr, sp, "gradual")] = mean_ev(one, D), mean_ev(gr, D)  # scores
            print(f"  {sp:.0%}: one-shot + fine-tune {out[(lr, sp, 'one')]:.4f}; gradual {out[(lr, sp, 'gradual')]:.4f} "
                  f"(sparsity reached {sparsity_of(gr[0]):.3f})")
    return out                                                                        # for the figure


def demo_mask(D, nets):                                 # section 3
    head("3. THE MASK OR THE WEIGHTS: RETRAINING FROM THE START")                     # banner
    print(f"each mask is trained from a fresh start ({SCRATCH_EPOCHS} epochs, learning rate {SCRATCH_LR}), "
          "pruned weights held at 0; mean of 3")
    out = {}                                                                          # results
    for sp in (0.9, 0.98):                                                            # two sparsities
        R = []                                                                        # per network
        for i, n in enumerate(nets):                                                  # each trained network
            init = d126.init_net(SIZES, SEEDS[i]); mk = prune_masks(n, sp)            # its own starting weights; its global mask
            go = lambda start, m: ev(train_masked(D, start, m, SCRATCH_LR, SCRATCH_EPOCHS, i), D)  # train and score
            R.append((go(init, mk), go(d126.init_net(SIZES, SEEDS[i] + 50), mk),      # its start; another start
                      go(init, random_like(mk, i)), go(init, prune_masks(n, sp, "random", i))))  # matched random; plain random
        out[sp] = np.mean(R, 0)                                                       # the means
        print(f"  {sp:.0%}: magnitude mask, the network's own start {out[sp][0]:.4f}; same mask, another start "
              f"{out[sp][1]:.4f}; random mask with the same count per layer {out[sp][2]:.4f}; random mask, same share "
              f"in every layer {out[sp][3]:.4f}")
    return out                                                                        # for the figure


def demo_units(D, nets):                                # section 4
    head("4. STRUCTURED PRUNING: REMOVING HIDDEN UNITS")                              # banner
    nw = sum(W.size for W, _ in nets[0]); out = {}                                    # weights before; results
    print(f"fine-tuning: {FT_EPOCHS} epochs at learning rate {FT_LRS[1]}; small networks from scratch: "
          f"{SCRATCH_EPOCHS} epochs at {SCRATCH_LR}; mean of 3")
    for keep in KEEP_UNITS:                                                           # each share of units kept
        sn = [prune_units(n, keep) for n in nets]                                     # smaller dense networks
        sizes = [W.shape[0] for W, _ in sn[0]] + [1]                                  # their layer sizes
        k = sum(W.size for W, _ in sn[0])                                             # their weights
        no = mean_ev(sn, D)                                                           # no fine-tuning
        ft = mean_ev([train_masked(D, s, dense(s), FT_LRS[1], FT_EPOCHS, i) for i, s in enumerate(sn)], D)  # fine-tuned
        un = mean_ev([train_masked(D, n, prune_masks(n, 1 - k / nw), FT_LRS[1], FT_EPOCHS, i)  # unstructured pruning,
                      for i, n in enumerate(nets)], D)                                # unstructured, same number of weights
        sc = mean_ev([train_masked(D, d126.init_net(sizes, i), dense(d126.init_net(sizes, i)), SCRATCH_LR,  # a fresh small network,
                                   SCRATCH_EPOCHS, i) for i in SEEDS], D)             # the small network trained from scratch
        out[keep] = (k, no, ft, un, sc)                                               # for the figure
        print(f"  keep {keep:.3f} of units -> {sizes}, {k:,} weights ({k / nw:.1%}): pruned {no:.4f}; fine-tuned {ft:.4f}; "
              f"unstructured with the same weight count, fine-tuned {un:.4f}; this size from scratch {sc:.4f}")
    return out, nw                                                                    # for the figure


def bench(fns, reps):                                   # median ms of each function, timed in interleaved rounds
    for f in fns.values():                                                            # one warm-up each
        f()                                                                           # run
    ts = {k: [] for k in fns}                                                         # times per function
    for _ in range(reps):                                                             # rounds: this CPU's speed drifts
        for k, f in fns.items():                                                      # each function once per round
            t0 = time.perf_counter(); f(); ts[k].append(time.perf_counter() - t0)     # timed
    return {k: float(np.median(v)) * 1e3 for k, v in ts.items()}                      # medians in ms


def demo_storage(D, nets):                              # section 5
    head("5. STORAGE AND SPEED")                                                       # banner
    n90, mk = prune_gradual(D, nets[0], 0.9, STEPS, FT_LRS[1], 1, 0)                  # network 1, pruned gradually to 90%
    print(f"network 1 pruned gradually to {sparsity_of(n90):.0%} (validation log loss {ev(n90, D):.4f}):")  # what is stored
    import scipy.sparse as sps                                                        # scipy's sparse matrices, for a cross-check
    data, idx, ptr = to_csr(n90[0][0]); S = sps.csr_matrix(n90[0][0])                 # layer 1, ours and scipy's
    print(f"  our CSR of layer 1 equals scipy's: values {np.array_equal(data, S.data)}, columns "
          f"{np.array_equal(idx, S.indices)}, row starts {np.array_equal(ptr, S.indptr)}")
    q = d186.dq_net(d186.quantize_net(n90, 8, True))                                  # Day 186: int8 per column (0 stays 0)
    print(f"  int8 values: still {sparsity_of(q):.0%} zeros; validation log loss {ev(q, D):.4f}")  # quantizing pruned weights
    out = {}                                                                          # bytes by name
    for name, net, fmt, vb in (("dense float32, unpruned", nets[0], "dense", 4), ("dense float32", n90, "dense", 4),  # name, network, format,
                               ("CSR float32", n90, "csr", 4), ("bitmask float32", n90, "bitmask", 4),  # bytes per value,
                               ("bitmask int8", n90, "bitmask", 1),  # for each way of storing
                               ("units kept 0.25, dense float32", prune_units(nets[0], 0.25), "dense", 4)):  # each format
        out[name] = storage_bytes(net, fmt, vb)                                       # bytes
        print(f"  {name:<32} {out[name]:>7,} bytes ({out[name] / out['dense float32, unpruned']:.0%} of the unpruned network)")
    rng = np.random.RandomState(0); X = rng.randn(256, 1024).astype(np.float32)       # 256 rows into a 1,024-wide layer
    print("one 1,024 x 1,024 layer, 256 rows; median ms (speedup over numpy dense):")  # the timing table
    try:                                                                              # PyTorch, if installed
        import torch                                                                  # its CSR kernels
        torch.set_num_threads(4); Xt = torch.from_numpy(X)                            # 4 threads, as numpy
    except ImportError:                                                               # not installed
        torch = None; print("  PyTorch not installed: its columns are skipped")      # numpy and scipy only
    sp_out = {}                                                                       # times by sparsity
    for sp in SPEED_SPARSITY:                                                         # each sparsity
        W = rng.randn(1024, 1024).astype(np.float32); W[rng.rand(*W.shape) < sp] = 0  # a random sparse layer
        k = int(round(1024 * (1 - sp)))                                               # units kept by the structured version
        Ws, WcT = W[:, :k].copy(), sps.csr_matrix(W.T)                                # a narrower dense layer; scipy CSR of W^T
        fns = {"numpy dense": lambda: X @ W, "scipy CSR": lambda: (WcT @ X.T).T,      # dense numpy; scipy sparse
               "numpy, units removed": lambda: X @ Ws}                                # structured: a smaller dense product
        if torch is not None:                                                         # PyTorch's two kernels
            with warnings.catch_warnings():                                           # CSR support prints a "beta" notice
                warnings.simplefilter("ignore")                                       # silenced
                Wt, WtT = torch.from_numpy(W), torch.from_numpy(W.T.copy()).to_sparse_csr()  # dense; CSR of W^T
            fns["torch dense"] = lambda: Xt @ Wt; fns["torch CSR"] = lambda: WtT @ Xt.T   # dense; sparse
        t = bench(fns, 9); sp_out[sp] = t                                             # timed
        print(f"  {sp:.0%} zeros: " + "; ".join(f"{k2} {v:.2f} ({t['numpy dense'] / v:.2f}x)" for k2, v in t.items()))
    return out, sp_out                                                                # for the figure


def plot_results(one, base, ft, mask, units, nw, sp):   # four panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.6))                                   # 2 x 2 panels
    a = ax[0, 0]; x = [100 * s for s in SPARSITIES]                                   # panel 1: one-shot
    for how, c, mk in (("global", "#4a7bb7", "o"), ("layer", "#dd8452", "s"), ("random", "#c44e52", "^")):  # each way
        a.plot(x, [one[(s, how)] for s in SPARSITIES], mk + "-", color=c, label=how)  # its curve
    a.axhline(base, color="#555555", ls=":", lw=1.2, label=f"base rate only ({base:.4f})")  # no skill
    a.set_xlabel("weights set to 0 (%)"); a.set_ylabel("validation log loss (mean of 3)"); a.legend(fontsize=8.5)  # axes
    a.set_title("1. One-shot pruning, no retraining", fontsize=10)                    # title
    a = ax[0, 1]; s3 = (0.9, 0.95, 0.98); x3 = [100 * s for s in s3]; lr = FT_LRS[1]  # panel 2: fine-tuning
    a.plot(x3, [one[(s, "global")] for s in s3], "o:", color="#999999", label="global, no retraining")  # section 1
    a.plot(x3, [ft[(lr, s, "one")] for s in s3], "s-", color="#dd8452", label=f"one-shot + fine-tune (lr {lr})")  # one-shot
    a.plot(x3, [ft[(lr, s, "gradual")] for s in s3], "D-", color="#55a868", label=f"gradual (lr {lr})")  # gradual
    a.axhline(ft[(lr, 0, "dense")], color="#4a7bb7", ls=":", lw=1.2, label=f"unpruned, same epochs ({ft[(lr, 0, 'dense')]:.4f})")  # the unpruned reference
    a.set_xlabel("weights set to 0 (%)"); a.set_ylabel("validation log loss (mean of 3)"); a.legend(fontsize=8.5)  # axes
    a.set_title("2. Recovering with 4 epochs of training", fontsize=10)               # title
    a = ax[1, 0]; ks = sorted(units, key=lambda k: units[k][0])                       # panel 3: structured
    w = [units[k][0] for k in ks]                                                     # weight counts
    for j, (lab, c, mk) in enumerate((("units removed, fine-tuned", "#4a7bb7", "o"),  # the three retrained versions
                                      ("single weights removed, fine-tuned", "#dd8452", "s"), ("small network from scratch", "#55a868", "D"))):  # labels, colours, markers
        a.plot(w, [units[k][2 + j] for k in ks], mk + "-", color=c, label=lab)        # each method (no-retraining scores are printed)
    a.set_xticks(w); a.set_xticklabels([f"{v:,}" for v in w])                         # weight counts on the axis
    a.set_xlabel(f"weights left (of {nw:,})"); a.set_ylabel("validation log loss (mean of 3)"); a.legend(fontsize=8.5)  # axes
    a.set_title("4. Structured against unstructured at the same size", fontsize=10)   # title
    a = ax[1, 1]; keys = list(sp[SPEED_SPARSITY[0]]); xs = np.arange(len(SPEED_SPARSITY))  # panel 4: speed
    cols = {"numpy dense": "#555555", "scipy CSR": "#c44e52", "numpy, units removed": "#55a868", "torch dense": "#8172b2",  # one colour
            "torch CSR": "#4a7bb7"}                                                   # one colour per method
    wd = 0.8 / len(keys)                                                              # bar width
    for j, k in enumerate(keys):                                                      # each method
        a.bar(xs + (j - (len(keys) - 1) / 2) * wd, [sp[s][k] for s in SPEED_SPARSITY], wd, color=cols[k], label=k)  # its bars
    a.set_yscale("log"); a.set_xticks(xs); a.set_xticklabels([f"{s:.0%} zeros" for s in SPEED_SPARSITY])  # axes
    a.set_ylabel("milliseconds (log scale)"); a.legend(fontsize=8, ncol=2, loc="upper right")  # labels
    a.set_ylim(top=max(max(v.values()) for v in sp.values()) * 8)                     # room for the legend
    a.set_title("5. One 1,024 x 1,024 layer, 256 rows", fontsize=10)                  # title
    fig.suptitle("Day 187: pruning the Adult network", fontsize=12); fig.tight_layout()  # title
    fig.savefig(os.path.join(HERE, "pruning_results.png"), dpi=130); plt.close(fig)   # saved


def draw_diagram():                                     # gradual magnitude pruning
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 4.6)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.6); ax.axis("off")  # a blank canvas
    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label
    def arrow(x0, y0, x1, y1):                          # an arrow
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3))  # drawn
    box(0.2, 2.6, 2.2, 1.3, "trained network\n(dense)", "#dbe8f5")                    # the start
    box(3.0, 2.6, 2.6, 1.3, "rank every weight\nby |w|", "#fff1cc")                   # scoring
    box(6.2, 2.6, 2.6, 1.3, "mask: drop the\nsmallest s_t share\n(s_t grows each step)", "#f5dbdb")  # masking
    box(9.4, 2.6, 2.6, 1.3, "fine-tune 1 epoch\npruned weights\nheld at 0", "#e3f1dc")  # recovery
    box(9.4, 0.4, 2.6, 1.3, "store: CSR or\nbitmask + values\n(int8: Day 186)", "#dbe8f5")  # storage
    box(5.6, 0.4, 3.2, 1.3, "run: faster only with\nsparse kernels, or with\nwhole units removed", "#fff1cc")  # speed
    arrow(2.4, 3.25, 3.0, 3.25); arrow(5.6, 3.25, 6.2, 3.25); arrow(8.8, 3.25, 9.4, 3.25)  # top row
    ax.annotate("", (4.3, 3.9), (10.7, 3.9), arrowprops=dict(arrowstyle="->", lw=1.3, connectionstyle="arc3,rad=0.25"))  # repeat
    ax.text(7.5, 4.45, "repeat until the target sparsity", ha="center", fontsize=9)   # its label
    arrow(10.7, 2.6, 10.7, 1.7); arrow(9.4, 1.05, 8.8, 1.05)                          # down and left
    ax.set_title("Day 187: gradual magnitude pruning -- prune a little, recover, repeat", fontsize=11, pad=18)  # title
    fig.savefig(os.path.join(HERE, "pruning_diagram.png"), dpi=130, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    D, nets = setup()                                                                 # data and three trained networks
    one, base = demo_oneshot(D, nets)                                                 # section 1
    ft = demo_finetune(D, nets)                                                       # section 2
    mask = demo_mask(D, nets)                                                         # section 3
    units, nw = demo_units(D, nets)                                                   # section 4
    st, sp = demo_storage(D, nets)                                                    # section 5
    plot_results(one, base, ft, mask, units, nw, sp); draw_diagram()                  # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
