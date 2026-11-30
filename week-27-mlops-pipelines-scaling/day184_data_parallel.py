"""
Day 184: Distributed Training Basics -- Data Parallelism, Simulated and Real

Data parallelism is the simplest way to train on several processors at once:
every worker holds a full copy of the network (a replica), takes its own
share (a shard) of each batch, computes gradients on it, and the workers then
add their gradients together (an all-reduce) so that every replica takes the
same step and stays identical.

Today's workers are simulated in one Python process first, so every message
can be counted and every number compared, and then run for real as separate
processes on this machine's 16 cores. The data is UCI Adult (Weeks 24-26),
the network Day 126's, the optimiser Day 170's plain SGD.

  1. one step, K workers: the all-reduced gradient against one worker's
     gradient on the whole batch, uneven shards, and replicas that stay equal
  2. all-reduce: a ring against a parameter server, the bytes each one sends
  3. real processes: how much faster a step gets with 1 to 12 workers, and
     where the time goes
  4. large batches: more workers make the batch larger; three rules for the
     learning rate, and where each one breaks
  5. syncing less often (local SGD): averaging the weights every H steps
     instead of the gradients every step

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 and 26 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import multiprocessing as mp                           # multiprocessing: real worker processes in section 3
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
ROOT = os.path.dirname(HERE)                            # the repository
sys.path.insert(0, HERE)                                # Day 182 lives here
sys.path.insert(0, os.path.join(ROOT, "week-25-hyperparameter-tuning-experimentation"))  # Day 170: SGD and the log loss
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day170_exercise as d170                      # Day 170: SGD, bce_logits; it imports Day 126
    import day182_exercise as d182                      # Day 182: the pipeline; it imports Day 161
d126 = d170.d126                                        # Day 126: init_net, forward, backward, Adam
d161 = d182.d161                                        # Day 161: Adult's columns and Week 24's split

SIZES = [87, 64, 32, 1]                                 # the network: 87 inputs, two hidden layers, one logit
ACTS = ["relu", "relu", "linear"]                       # each layer's activation
WIDE = [87, 256, 128, 1]                                # a wider network for section 3, so each step has real work
PER = 32                                                # rows each worker takes per step
LR0 = 0.03                                              # one worker's learning rate (see section 4 for why this one)
EPOCHS = 10                                             # passes over the fitting rows per training run
WARM = 0.05                                             # warm-up: the first 5% of steps
SEEDS = (0, 1, 2)                                       # three runs per setting in sections 4 and 5


# =============================================================================
# THE PARTS (copied unchanged into day184_exercise.py)
# =============================================================================
def shard_sizes(n, k):                                  # n rows over k workers, as evenly as possible
    q, r = divmod(n, k)                                                               # q each, r left over
    return [q + (i < r) for i in range(k)]                                            # the first r workers take one more


def flatten(layers):                                    # a network's (or its gradients') weights and biases as one vector
    return np.concatenate([a.ravel() for layer in layers for a in layer]).astype(np.float32)  # W, b, W, b, ... in order


def unflatten(v, like):                                 # the vector back in the shapes of `like`, a list of (W, b)
    out, i = [], 0                                                                    # layers so far; position in v
    for W, b in like:                                                                 # each layer
        out.append((v[i:i + W.size].reshape(W.shape), v[i + W.size:i + W.size + b.size]))  # views into v, not copies
        i += W.size + b.size                                                          # on to the next layer
    return out                                                                        # [(W, b), ...]


def worker_grads(net, acts, X, y):                      # one worker's mean log loss and gradients on its own rows
    A = d126.forward(net, X, acts)                                                    # every layer's output
    loss, d = d170.bce_logits(A[-1], y)                                               # log loss; its gradient is a mean over these rows
    return loss, d126.backward(net, A, acts, d)[0]                                    # gradients of every weight and bias


def ring_allreduce(vecs):                               # every worker ends with the sum of all vectors; also bytes each one sent
    k = len(vecs)                                                                     # workers in the ring
    bufs = [np.array(v, np.float32) for v in vecs]                                    # each worker's own copy, changed in place
    if k == 1:                                                                        # a ring of one
        return bufs, [0]                                                              # nothing to send
    cut = np.linspace(0, len(bufs[0]), k + 1).astype(int)                             # the vector in k chunks
    part = lambda c: slice(cut[c], cut[c + 1])                                        # chunk c's positions
    sent = [0] * k                                                                    # bytes each worker has sent
    for s in range(k - 1):                                                            # reduce-scatter: k - 1 rounds
        msgs = [(i, (i - s) % k, bufs[i][part((i - s) % k)].copy()) for i in range(k)]  # every worker sends one chunk at once
        for i, c, m in msgs:                                                          # each message
            bufs[(i + 1) % k][part(c)] += m; sent[i] += m.nbytes                      # the next worker adds it to its own
    for s in range(k - 1):                                                            # all-gather: k - 1 more rounds
        msgs = [(i, (i + 1 - s) % k, bufs[i][part((i + 1 - s) % k)].copy()) for i in range(k)]  # each passes on a finished chunk
        for i, c, m in msgs:                                                          # each message
            bufs[(i + 1) % k][part(c)] = m; sent[i] += m.nbytes                       # the next worker overwrites with it
    return bufs, sent                                                                 # identical sums on every worker


class DataParallel:                                     # k replicas of one network, trained on shards of each batch
    def __init__(self, sizes, acts, k, opt_cls, lr, seed, sync_every=1, same_start=True):  # sync_every None: only at the end
        self.acts, self.k, self.sync_every = acts, k, sync_every                      # settings
        self.nets = [d126.init_net(sizes, seed if same_start else seed + i) for i in range(k)]  # the replicas
        self.opts = [opt_cls(n, lr) for n in self.nets]                               # one optimiser each (its own memory)
        self.steps, self.rounds, self.sent = 0, 0, 0                                  # steps, all-reduces, bytes worker 0 sent

    def set_lr(self, lr):                               # every replica's learning rate
        for o in self.opts:                                                           # each optimiser
            o.lr = lr                                                                 # changed

    def step(self, X, y):                               # one step on a global batch: each worker takes its shard
        n = shard_sizes(len(y), self.k); edge = np.cumsum([0] + n)                    # shard sizes and where each starts
        loss, vecs = 0.0, []                                                          # the batch's loss; each worker's vector
        for i, net in enumerate(self.nets):                                           # each worker
            if n[i] == 0:                                                             # a batch smaller than k: nothing for this one
                vecs.append(np.zeros_like(flatten(net))); continue                    # it adds zero
            li, g = worker_grads(net, self.acts, X[edge[i]:edge[i + 1]], y[edge[i]:edge[i + 1]])  # its own rows only
            loss += li * n[i] / len(y)                                                # the batch's mean loss, weighted by rows
            if self.sync_every == 1:                                                  # synchronous: gradients are added up
                vecs.append(flatten(g) * (n[i] / len(y)))                             # weighted by its share of the rows
            else:                                                                     # local SGD: each replica steps on its own
                self.opts[i].step(net, g)                                             # its own gradient, its own step
        if self.sync_every == 1:                                                      # all-reduce the gradients
            red, sent = ring_allreduce(vecs); self.rounds += 1; self.sent += sent[0]  # every worker gets the same sum
            for net, opt, v in zip(self.nets, self.opts, red):                        # each replica
                opt.step(net, unflatten(v, net))                                      # the same step everywhere
        self.steps += 1                                                               # one more step
        if self.sync_every not in (None, 1) and self.steps % self.sync_every == 0:    # local SGD: time to sync
            self.average()                                                            # weights averaged
        return loss                                                                   # the batch's loss before the step

    def average(self):                                  # replace every replica's weights with their mean (one all-reduce)
        red, sent = ring_allreduce([flatten(n) for n in self.nets]); self.rounds += 1; self.sent += sent[0]  # the sum of weights
        for net, v in zip(self.nets, red):                                            # each replica
            for (W, b), (sW, sb) in zip(net, unflatten(v / self.k, net)):             # each layer, the mean
                W[...] = sW; b[...] = sb                                              # written in place

    def finish(self):                                   # after training: make sure every replica holds the same weights
        if self.sync_every != 1 and self.spread() > 0:                                # local SGD left them apart
            self.average()                                                            # one last average
        return self.nets[0]                                                           # any replica is the model

    def spread(self):                                   # the largest difference between any replica and replica 0
        f0 = flatten(self.nets[0])                                                    # replica 0's weights
        return max(float(np.abs(flatten(n) - f0).max()) for n in self.nets)           # 0.0 when all are identical


def scaled_lr(base, k, t, warmup, rule):                # step t's learning rate for k workers (Goyal et al., 2017)
    f = {"same": 1.0, "sqrt": np.sqrt(k), "linear": float(k)}[rule]                   # how the rate grows with k
    return base * f * (min(1.0, (t + 1) / warmup) if warmup else 1.0)                 # rising from near 0 over the warm-up steps


def train_dp(dp, X, y, epochs, per, seed, lr_fn=None, finish=True):  # epochs of shuffled global batches of k * per rows
    rng = np.random.RandomState(seed + 1); B = dp.k * per                             # the batch order's generator; global batch
    with np.errstate(all="ignore"):                                                   # a diverging run overflows; its loss shows that
        for _ in range(epochs):                                                       # passes over the rows
            o = rng.permutation(len(X))                                               # a new order each pass
            for s in range(0, len(X), B):                                             # each global batch
                if lr_fn is not None:                                                 # a schedule
                    dp.set_lr(lr_fn(dp.steps))                                        # this step's rate
                dp.step(X[o[s:s + B]], y[o[s:s + B]])                                 # one step on every worker
    return dp.finish() if finish else dp.nets                                         # the trained network (or every replica, apart)


# =============================================================================
# THE EXPERIMENTS
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 70 + "\n" + title + "\n" + "=" * 70)                          # printed


def val_loss(net, D):                                   # log loss on the validation rows (nan if training diverged)
    with np.errstate(all="ignore"):                                                   # overflow is possible after divergence
        v = d170.bce_logits(d126.forward(net, D["Xv"], ACTS)[-1], D["yv"])[0]         # mean log loss
    return v if np.isfinite(v) else float("nan")                                      # nan marks a diverged run


def setup():                                            # Adult through Day 182's contract, Week 24's split, Day 161's columns
    tr, _ = d161.load_adult()                                                         # the training file (the test file stays untouched)
    fit, val = d161.split_rows(len(tr["y"]))                                          # Week 24's split
    ref = {c: tr[c][fit] for c in tr}                                                 # scaling statistics from the fitting rows only
    X = d161.onehot_matrix(tr, ref).astype(np.float32); y = tr["y"].astype(np.float32)  # 87 columns; the label
    D = dict(Xf=X[fit], yf=y[fit], Xv=X[val], yv=y[val])                              # fitting and validation rows
    base = float(D["yf"].mean())                                                      # the share above $50K among fitting rows
    D["base"] = float(-(D["yv"] * np.log(base) + (1 - D["yv"]) * np.log(1 - base)).mean())  # log loss of always saying that share
    print(f"Adult: {len(fit):,} fitting rows, {len(val):,} validation rows, {X.shape[1]} columns; "
          f"network {SIZES}: {len(flatten(d126.init_net(SIZES, 0))):,} weights; "
          f"predicting the base rate: log loss {D['base']:.4f}")
    return D                                                                          # everything the sections need


def demo_one_step(D):                                   # section 1
    head("1. ONE STEP, K WORKERS")                                                    # banner
    net = d126.init_net(SIZES, 0); X, y = D["Xf"][:256], D["yf"][:256]                # one network; one batch of 256 rows
    whole = flatten(worker_grads(net, ACTS, X, y)[1])                                 # one worker, all 256 rows
    for k in (2, 4, 8, 16):                                                           # several worker counts
        n = shard_sizes(256, k); e = np.cumsum([0] + n)                               # equal shards
        vecs = [flatten(worker_grads(net, ACTS, X[e[i]:e[i + 1]], y[e[i]:e[i + 1]])[1]) * n[i] / 256 for i in range(k)]  # weighted
        red, _ = ring_allreduce(vecs)                                                 # the all-reduce
        print(f"K={k:2d}: all-reduced gradient vs one worker on all 256 rows: largest difference "
              f"{np.abs(red[0] - whole).max():.1e} (largest gradient {np.abs(whole).max():.3f}); "
              f"all {k} workers hold the same vector: {all(np.array_equal(r, red[0]) for r in red)}")
    X, y = D["Xf"][:250], D["yf"][:250]; whole = flatten(worker_grads(net, ACTS, X, y)[1])  # 250 rows: shards cannot be equal
    n = shard_sizes(250, 8); e = np.cumsum([0] + n)                                   # 32, 32, 31, ...
    g = [flatten(worker_grads(net, ACTS, X[e[i]:e[i + 1]], y[e[i]:e[i + 1]])[1]) for i in range(8)]  # each worker's mean gradient
    weighted = sum(gi * n[i] / 250 for i, gi in enumerate(g)); plain = sum(g) / 8     # weighted by rows; or a plain mean
    rel = lambda v: np.linalg.norm(v - whole) / np.linalg.norm(whole)                 # error relative to the true gradient's size
    print(f"250 rows over 8 workers (shards {n}): weighted by rows, error {rel(weighted):.1e}; "
          f"a plain mean of the 8 means, error {rel(plain):.1e}")
    out = {}                                                                          # trained networks
    for k in (1, 4):                                                                  # one worker, then four
        dp = DataParallel(SIZES, ACTS, k, d170.SGD, 0.12, seed=0)                     # global batch 128, the same rate
        net = train_dp(dp, D["Xf"], D["yf"], epochs=3, per=128 // k, seed=0)          # 3 passes, the same batches in the same order
        out[k] = (flatten(net), val_loss(net, D), dp.spread(), dp.steps, dp.sent)     # what to compare
    print(f"3 epochs, global batch 128: 1 worker log loss {out[1][1]:.6f}, 4 workers {out[4][1]:.6f}; "
          f"largest weight difference {np.abs(out[1][0] - out[4][0]).max():.1e}; "
          f"replicas differ by {out[4][2]:.1f} after {out[4][3]:,} steps; worker 0 sent {out[4][4] / 1e6:.1f} MB")
    return out                                                                        # for the summary


def param_server(vecs):                                 # the other design: everyone sends to one server, which sends the sum back
    total = vecs[0].astype(np.float32).copy()                                         # the server starts with the first
    for v in vecs[1:]:                                                                # and adds the rest as they arrive
        total += v                                                                    # in order
    n = vecs[0].astype(np.float32).nbytes                                             # one vector's bytes
    return [total.copy() for _ in vecs], dict(worker=n, server=2 * len(vecs) * n)     # each worker sends n; the server moves 2 k n


def demo_allreduce(D):                                  # section 2
    head("2. ALL-REDUCE: A RING AGAINST A PARAMETER SERVER")                          # banner
    N = len(flatten(d126.init_net(SIZES, 0))); rng = np.random.RandomState(0); rows = []  # vector length; random gradients
    print(f"one gradient vector: {N:,} float32 values = {4 * N:,} bytes")
    for k in (2, 3, 4, 8, 16, 64):                                                    # ring sizes
        vecs = [rng.randn(N).astype(np.float32) for _ in range(k)]                    # one vector per worker
        exact = np.sum(np.array(vecs, np.float64), 0)                                 # the sum in float64
        red, sent = ring_allreduce(vecs); ps, pb = param_server(vecs)                 # both designs
        same = all(np.array_equal(r, red[0]) for r in red)                            # every worker got identical bits?
        rows.append((k, max(sent), pb["server"], 2 * (k - 1)))                        # for the figure
        print(f"K={k:2d}: ring error {np.abs(red[0] - exact).max():.1e} (server {np.abs(ps[0] - exact).max():.1e}); "
              f"identical on every worker {same}; bytes per worker: ring {max(sent):,} "
              f"(2(K-1)/K x {4 * N:,} = {2 * (k - 1) / k * 4 * N:,.0f}), server's link {pb['server']:,}; "
              f"rounds: ring {2 * (k - 1)}, server 2")
    W = len(flatten(d126.init_net(WIDE, 0)))                                          # section 3's network
    print(f"section 3's wider network {WIDE}: {W:,} weights = {4 * W / 1e6:.2f} MB per vector")
    return rows, N                                                                    # for the figure


def proc_worker(conn, X, y, sizes, acts):               # one worker process: weights and row numbers in, summed gradient out
    like = d126.init_net(sizes, 0)                                                    # the shapes, to unflatten into
    while True:                                                                       # until told to stop
        msg = conn.recv()                                                             # wait for the next step
        if msg is None:                                                               # the stop signal
            break                                                                     # leave
        w, idx = msg; net = unflatten(w, like); t0 = time.perf_counter()              # this step's weights and rows
        loss, g = worker_grads(net, acts, X[idx], y[idx])                             # its gradient
        conn.send((flatten(g) * len(idx), loss * len(idx), time.perf_counter() - t0))  # summed (not mean), and its compute time


class Workers:                                          # k real processes, with this process as the parameter server
    def __init__(self, k, X, y, sizes):                 # start them
        old = os.environ.get("OPENBLAS_NUM_THREADS")                                  # this process's setting
        os.environ["OPENBLAS_NUM_THREADS"] = "1"                                      # one BLAS thread per worker: k workers, k cores
        self.pipes = [mp.Pipe() for _ in range(k)]                                    # one two-way channel each
        self.procs = [mp.Process(target=proc_worker, args=(c, X, y, sizes, ACTS)) for _, c in self.pipes]  # the processes
        for p in self.procs:                                                          # each one
            p.start()                                                                 # started (a new Python, which imports this file)
        os.environ["OPENBLAS_NUM_THREADS"] = old                                      # restored for this process

    def grad(self, w, idx):                             # one step's gradient over all workers; also each worker's compute time
        e = np.cumsum([0] + shard_sizes(len(idx), len(self.pipes)))                   # where each shard starts
        for i, (a, _) in enumerate(self.pipes):                                       # each worker
            a.send((w, idx[e[i]:e[i + 1]]))                                           # the weights and its row numbers
        res = [a.recv() for a, _ in self.pipes]                                       # wait for every one: the step is synchronous
        return sum(r[0] for r in res) / len(idx), [r[2] for r in res]                 # the mean gradient; compute times

    def close(self):                                    # stop them
        for a, _ in self.pipes:                                                       # each worker
            a.send(None)                                                              # the stop signal
        for p in self.procs:                                                          # each process
            p.join()                                                                  # waited for


def demo_processes(D):                                  # section 3
    head("3. REAL PROCESSES: 1 TO 12 WORKERS ON THIS MACHINE")                        # banner
    Xf, yf = D["Xf"], D["yf"]; rng = np.random.RandomState(0)                         # the fitting rows
    batches = [rng.choice(len(yf), 128, replace=False) for _ in range(20)]            # 20 batches of 128 rows
    sim = DataParallel(SIZES, ACTS, 4, d170.SGD, 0.12, seed=0)                        # the simulation, 4 workers
    for b in batches:                                                                 # each batch
        sim.step(Xf[b], yf[b])                                                        # a simulated step
    pool = Workers(4, Xf, yf, SIZES); w = flatten(d126.init_net(SIZES, 0))            # 4 real processes; the same start
    for b in batches:                                                                 # the same batches
        w = w - 0.12 * pool.grad(w, b)[0]                                             # a real step, SGD in this process
    pool.close()                                                                      # done
    print(f"20 steps with 4 worker processes against the simulation: largest weight difference "
          f"{np.abs(w - flatten(sim.nets[0])).max():.1e}")
    B, STEPS, KS = 8192, 30, (1, 2, 4, 8, 12)                                         # global batch, steps per run, worker counts
    print(f"network {WIDE}, global batch {B:,} rows, {STEPS} steps per run (first 5 not timed), "
          f"each worker count run 3 times, interleaved; median of the 3 runs' medians")
    w0 = flatten(d126.init_net(WIDE, 0)); T = {k: [] for k in KS}                     # the start; timings per worker count
    for _ in range(3):                                                                # three rounds
        for k in KS:                                                                  # each worker count, in turn
            pool = Workers(k, Xf, yf, WIDE); w = w0.copy(); st, slow, fast = [], [], []  # fresh processes; the same start
            for s in range(STEPS):                                                    # the steps
                idx = rng.choice(len(yf), B, replace=False); t0 = time.perf_counter()  # this step's rows; the clock
                g, ct = pool.grad(w, idx); w = w - 0.01 * g                           # gradient from every worker, then the step
                if s >= 5:                                                            # after warm-up
                    st.append(time.perf_counter() - t0); slow.append(max(ct)); fast.append(min(ct))  # step, slowest, fastest
            pool.close()                                                              # stopped
            T[k].append((np.median(st), np.median(slow), np.median(fast)))            # this run's medians
    out = {}                                                                          # per worker count: medians over the rounds
    for k in KS:                                                                      # each worker count
        st, slow, fast = (float(np.median([r[j] for r in T[k]])) for j in range(3))   # median of the three runs
        out[k] = (st, slow, fast)                                                     # kept
        print(f"K={k:2d}: step {st * 1e3:6.2f} ms = slowest worker {slow * 1e3:6.2f} ms + the rest {(st - slow) * 1e3:5.2f} ms; "
              f"fastest worker {fast * 1e3:6.2f} ms; speedup {out[1][0] / st:.2f}x (ideal {k}x)")
    return out                                                                        # for the figure


def demo_large_batch(D):                                # section 4
    head("4. LARGE BATCHES: THE LEARNING RATE AS WORKERS ARE ADDED")                  # banner
    print(f"one worker, batch {PER}, {EPOCHS} epochs, seed 0, five learning rates:")
    for lr in (0.01, 0.03, 0.1, 0.3, 1.0):                                            # a sweep on one worker
        dp = DataParallel(SIZES, ACTS, 1, d170.SGD, lr, seed=0)                       # one worker
        print(f"  lr {lr:<5}: validation log loss {val_loss(train_dp(dp, D['Xf'], D['yf'], EPOCHS, PER, 0), D):.4f}")
    rules = (("same rate", "same", False), ("sqrt(K) x rate, warm-up", "sqrt", True),  # name, rule, warm-up?
             ("K x rate, warm-up", "linear", True), ("K x rate, no warm-up", "linear", False))  # the linear rule twice
    out = {name: {} for name, _, _ in rules}                                          # results per rule and K
    print(f"\nbase rate {LR0} at batch {PER}; K workers each take {PER} rows: global batch {PER}K; {EPOCHS} epochs; "
          f"validation log loss, mean (spread) over seeds {SEEDS}")
    for k in (1, 2, 4, 8, 16, 32, 64, 128, 256):                                      # worker counts
        steps = EPOCHS * int(np.ceil(len(D["yf"]) / (PER * k))); wu = max(1, int(WARM * steps))  # steps; warm-up steps
        line = f"K={k:3d} (batch {PER * k:5,}, {steps:5,} steps):"                    # the row's label
        for name, rule, warm in rules:                                                # each rule
            v = []                                                                    # one loss per seed
            for s in SEEDS:                                                           # each seed
                dp = DataParallel(SIZES, ACTS, 1, d170.SGD, LR0, seed=s)              # one worker standing in for K (section 1)
                f = lambda t: scaled_lr(LR0, k, t, wu if warm else 0, rule)           # this rule's schedule
                v.append(val_loss(train_dp(dp, D["Xf"], D["yf"], EPOCHS, PER * k, s, f), D))  # trained and scored
            out[name][k] = (float(np.mean(v)), float(np.std(v)), int(np.isnan(v).sum()))  # mean, spread, diverged runs
            tag = {"same rate": "same", "sqrt(K) x rate, warm-up": "sqrt+w", "K x rate, warm-up": "K+w"}.get(name, "K")  # short name
            line += (f"  {tag} {np.mean(v):.4f} ({np.std(v):.4f})" if not np.isnan(v).any()  # mean (spread)
                     else f"  {tag} diverged {int(np.isnan(v).sum())}/3")  # nan: the run blew up
        print(line + f"   peak rates {LR0 * np.sqrt(k):.2f} / {LR0 * k:.2f}")
    return out                                                                        # for the figure


def demo_local_sgd(D):                                  # section 5
    head("5. SYNCING LESS OFTEN: LOCAL SGD")                                          # banner
    K, LR = 8, 0.3                                                                    # 8 workers; each steps at 0.3 on its own 32 rows
    print(f"K={K} workers, each stepping on its own {PER} rows at lr {LR}; {EPOCHS} epochs; mean over seeds {SEEDS}")
    out = {}                                                                          # results per sync interval
    for H in (1, 4, 16, 64, 256, None):                                               # 1: gradients every step; None: only at the end
        v, r, sent = [], 0, 0                                                         # losses; all-reduce rounds; bytes
        for s in SEEDS:                                                               # each seed
            dp = DataParallel(SIZES, ACTS, K, d170.SGD, LR, seed=s, sync_every=H)  # the replicas
            v.append(val_loss(train_dp(dp, D["Xf"], D["yf"], EPOCHS, PER, s), D)); r, sent = dp.rounds, dp.sent  # trained
        out[H] = (float(np.mean(v)), r, sent)                                         # mean loss, rounds, bytes
        name = "gradients every step" if H == 1 else ("weights once, at the end" if H is None else f"weights every {H} steps")  # label
        print(f"{name:<26}: validation log loss {np.mean(v):.4f} ({np.std(v):.4f}); all-reduces {r:,}; "
              f"worker 0 sent {sent / 1e6:.2f} MB")
    for same in (True, False):                                                        # the same start, or each its own
        dp = DataParallel(SIZES, ACTS, K, d170.SGD, LR, seed=0, sync_every=None, same_start=same)  # no syncing at all
        train_dp(dp, D["Xf"], D["yf"], EPOCHS, PER, 0, finish=False)                  # 8 replicas trained apart, not averaged
        alone = np.mean([val_loss(n, D) for n in dp.nets]); gap = dp.spread()         # each one alone; how far apart
        print(f"{'same start' if same else 'different starts'}: each replica alone {alone:.4f}, "
              f"their average {val_loss(dp.finish(), D):.4f}; replicas' largest weight difference before averaging {gap:.2f}")
        out["same" if same else "diff"] = (alone, val_loss(dp.nets[0], D))            # for the figure
    return out                                                                        # for the figure


def plot_results(ar, proc, big, loc, base):             # four panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.6))                                   # 2 x 2 panels
    a = ax[0, 0]; ks = [r[0] for r in ar]                                             # panel 1: bytes
    a.plot(ks, [r[1] / 1e3 for r in ar], "o-", color="#4a7bb7", label="ring: each worker sends")  # ring
    a.plot(ks, [r[2] / 1e3 for r in ar], "s-", color="#c44e52", label="parameter server: the server's link")  # server
    a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xlabel("workers K")       # axes
    a.set_ylabel("kilobytes per all-reduce"); a.legend(fontsize=8.5)                  # labels
    a.set_title("2. Bytes per all-reduce of one gradient (7,745 values)", fontsize=10)  # title
    a = ax[0, 1]; ks = list(proc); x = np.arange(len(ks))                             # panel 2: real processes
    slow = [proc[k][1] * 1e3 for k in ks]; rest = [(proc[k][0] - proc[k][1]) * 1e3 for k in ks]  # compute, and the rest
    a.bar(x, slow, color="#4a7bb7", label="slowest worker's compute")                # the compute
    a.bar(x, rest, bottom=slow, color="#dd8452", label="the rest")                    # everything else, stacked on top
    a.plot(x, [proc[1][0] * 1e3 / k for k in ks], "k--", lw=1, label="ideal: 1 worker's step / K")  # perfect scaling
    for j, k in enumerate(ks):                                                        # each bar
        a.text(j, proc[k][0] * 1e3 + 0.8, f"{proc[1][0] / proc[k][0]:.2f}x", ha="center", fontsize=8.5)  # speedup
    a.set_xticks(x); a.set_xticklabels([f"K={k}" for k in ks]); a.set_ylabel("milliseconds per step")  # labels
    a.legend(fontsize=8.5); a.set_title("3. Real processes: one step of 8,192 rows (wide network)", fontsize=10)  # title
    a = ax[1, 0]; cols = ["#555555", "#55a868", "#4a7bb7", "#c44e52"]                 # panel 3: large batches
    for j, ((name, r), c) in enumerate(zip(big.items(), cols)):                       # each rule
        ks = [k for k in r if r[k][2] == 0]                                           # K where no run diverged
        a.plot(ks, [r[k][0] for k in ks], "o-", color=c, label=name)                  # mean loss
        bad = [k for k in r if r[k][2] > 0]                                           # K where a run diverged
        a.plot([k * (0.9 + 0.05 * j) for k in bad], [0.56] * len(bad), "x", color=c, ms=9, mew=2)  # marked at the top, side by side
    a.text(150, 0.548, "x: 1 of 3 runs\ndiverged", fontsize=8.5, ha="right", va="top")  # what the crosses mean
    a.axhline(base, color="#999999", lw=1, ls=":", label="predicting the base rate")  # the no-skill line
    a.set_xscale("log", base=2); a.set_ylim(0.32, 0.57); a.set_xlabel("workers K (global batch 32K)")  # axes
    a.set_ylabel("validation log loss"); a.legend(fontsize=8, loc="upper left")       # labels
    a.set_title("4. Large batches: three learning-rate rules (K x rate with and without warm-up)", fontsize=10)  # title
    a = ax[1, 1]; hs = [h for h in loc if h not in ("same", "diff")]                  # panel 4: local SGD
    a.plot([max(loc[h][1], 1) for h in hs], [loc[h][0] for h in hs], "o-", color="#4a7bb7")  # loss by rounds
    for h in hs:                                                                      # each point
        a.text(max(loc[h][1], 1) * 1.15, loc[h][0] + 0.0001, "H=" + ("end" if h is None else str(h)), fontsize=8.5)  # its label
    a.set_xscale("log"); a.set_xlim(0.6, 4000); a.set_xlabel("all-reduces over the run"); a.set_ylabel("validation log loss")  # axes
    a.set_title(f"5. Local SGD, 8 workers (different starts, averaged at the end: {loc['diff'][1]:.3f})", fontsize=10)  # title
    fig.suptitle("Day 184: data-parallel training on Adult", fontsize=12); fig.tight_layout()  # title
    fig.savefig(os.path.join(HERE, "data_parallel_results.png"), dpi=130); plt.close(fig)  # saved


def draw_diagram():                                     # one data-parallel step
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 5.6)); ax.set_xlim(0, 14); ax.set_ylim(0, 5.6); ax.axis("off")  # a blank canvas

    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label

    def arrow(x0, y0, x1, y1):                          # an arrow
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3))  # drawn
    box(0.2, 2.1, 2.0, 1.4, "global batch\nK x 32 rows", "#dbe8f5")                   # the batch
    for i, y in enumerate((4.1, 2.45, 0.8)):                                          # three of the K workers
        box(2.9, y, 2.0, 0.9, f"shard {i + 1 if i < 2 else 'K'}\n32 rows", "#fff1cc")  # its shard
        box(5.5, y, 2.6, 0.9, f"worker {i + 1 if i < 2 else 'K'}: replica\ngradient on its shard", "#e3f1dc")  # its replica
        arrow(2.2, 2.8, 2.9, y + 0.45); arrow(4.9, y + 0.45, 5.5, y + 0.45); arrow(8.1, y + 0.45, 8.8, 2.8)  # in and out
    ax.text(6.8, 1.95, "...", ha="center", fontsize=14)                               # the workers between
    box(8.8, 2.1, 2.4, 1.4, "ring all-reduce\nweighted sum, the\nsame on every worker", "#f5dbdb")  # all-reduce
    box(11.8, 2.1, 2.0, 1.4, "every replica\ntakes the same\nstep", "#dbe8f5")       # the step
    arrow(11.2, 2.8, 11.8, 2.8)                                                       # into the step
    ax.annotate("", (6.8, 5.15), (12.8, 3.5), arrowprops=dict(arrowstyle="->", lw=1.1, ls="--", connectionstyle="arc3,rad=0.25"))  # next step
    ax.text(10.6, 5.2, "replicas stay identical: next batch", fontsize=8.5)           # its label
    ax.set_title("Day 184: one data-parallel step -- split the batch, add the gradients, take one step everywhere", fontsize=11)  # title
    fig.savefig(os.path.join(HERE, "data_parallel_diagram.png"), dpi=130, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # the whole run's clock
    D = setup()                                                                       # the data
    demo_one_step(D)                                                                  # section 1
    ar, _ = demo_allreduce(D)                                                         # section 2
    proc = demo_processes(D)                                                          # section 3
    big = demo_large_batch(D)                                                         # section 4
    loc = demo_local_sgd(D)                                                           # section 5
    plot_results(ar, proc, big, loc, D["base"]); draw_diagram()                       # the figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # the whole run


if __name__ == "__main__":  # run every section (worker processes import this file without running it)
    main()                  # in order
