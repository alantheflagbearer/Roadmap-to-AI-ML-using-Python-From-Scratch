"""
Day 184 Exercise -- Data-Parallel Training

The third of Week 27's parts for Day 188's build: K workers, each with a
full copy of the network, each taking a shard of every batch, kept identical
by adding their gradients with a ring all-reduce.

    shard_sizes(n, k)                  n rows over k workers as evenly as possible
    flatten(layers), unflatten(v, like)   a network's weights as one vector, and back
    worker_grads(net, acts, X, y)      one worker's mean log loss and gradients on its rows
    ring_allreduce(vecs)               every worker ends with the sum; also the bytes each one sent
    DataParallel(sizes, acts, k,       k replicas; .step(X, y) one synchronous step;
                 opt_cls, lr, seed,    sync_every=H > 1: local SGD, weights averaged every H steps;
                 sync_every, same_start)   .finish() one last average; .spread() how far apart they are
    scaled_lr(base, k, t, warmup, rule)   the learning rate for k workers: same, sqrt or linear
    train_dp(dp, X, y, epochs, per, seed, lr_fn, finish)   epochs of shuffled global batches

Built on Day 126's network and Day 170's SGD and log loss, imported unchanged.
Checked by hand: shards of 10 rows over 3 workers, a ring all-reduce of three
short vectors, a weighted gradient on uneven shards against the gradient on
the whole batch, one data-parallel step against one step on the whole batch,
local SGD's averaging, and the three learning-rate rules.
"""
import os                                              # os: the path to Day 170's folder
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where that output goes
import sys                                             # sys: path, to import it

import numpy as np                                     # numpy: every array operation below is built on this

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),  # the repository,
                                "week-25-hyperparameter-tuning-experimentation"))  # Day 170's folder
with contextlib.redirect_stdout(io.StringIO()):         # Day 170's exercise prints its checks when imported
    import day170_exercise as d170                      # Day 170: SGD, bce_logits; it imports Day 126
d126 = d170.d126                                        # Day 126: init_net, forward, backward, Adam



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


def hand_check():                                       # small cases worked out on paper
    print(f"shard_sizes(10, 3) = {shard_sizes(10, 3)} (by hand 4, 3, 3); shard_sizes(2, 4) = {shard_sizes(2, 4)} (1, 1, 0, 0)")
    v = [np.array([1, 2, 3, 4], np.float32), np.array([10, 20, 30, 40], np.float32),  # three workers'
         np.array([100, 200, 300, 400], np.float32)]                                  # vectors
    red, sent = ring_allreduce(v)                                                     # three workers, four numbers each
    print(f"ring of 3: every worker holds {red[0].tolist()} (by hand 111, 222, 333, 444): "
          f"{all(np.array_equal(r, red[0]) for r in red)}; bytes sent {sent} "
          f"(by hand 20, 20, 24: four chunks each, the chunks holding 1, 1 and 2 numbers)")
    rng = np.random.RandomState(0); X = rng.randn(10, 4).astype(np.float32); y = (rng.rand(10) < 0.5).astype(np.float32)  # 10 rows
    acts = ["relu", "linear"]; net = d126.init_net([4, 3, 1], 0)                     # a tiny network
    whole = flatten(worker_grads(net, acts, X, y)[1])                                 # one worker, all 10 rows
    g1 = flatten(worker_grads(net, acts, X[:4], y[:4])[1]); g2 = flatten(worker_grads(net, acts, X[4:], y[4:])[1])  # 4 and 6 rows
    print(f"shards of 4 and 6 rows: 0.4 g1 + 0.6 g2 vs the whole batch, largest difference "
          f"{np.abs(0.4 * g1 + 0.6 * g2 - whole).max():.1e}; the plain mean (g1 + g2) / 2: {np.abs((g1 + g2) / 2 - whole).max():.1e}")
    dp = DataParallel([4, 3, 1], acts, 2, d170.SGD, 0.5, seed=0); dp.step(X, y)       # two workers, one step (shards 5 and 5)
    one = d126.init_net([4, 3, 1], 0); d170.SGD(one, 0.5).step(one, worker_grads(one, acts, X, y)[1])  # one worker, the same step
    print(f"one step, 2 workers vs 1: largest weight difference {np.abs(flatten(dp.nets[0]) - flatten(one)).max():.1e}; "
          f"replicas differ by {dp.spread()}")
    loc = DataParallel([4, 3, 1], acts, 2, d170.SGD, 0.5, seed=0, sync_every=2)       # local SGD: average every 2 steps
    loc.step(X, y); gap = loc.spread(); loc.step(X, y)                                # apart after 1 step; averaged after 2
    print(f"local SGD every 2 steps: apart after step 1 ({gap > 0}), identical after step 2 ({loc.spread() == 0.0}); "
          f"all-reduces {loc.rounds}")
    print("rates for k = 4, base 0.1, step 0 of a 4-step warm-up and after it: "
          + ", ".join(f"{r} {scaled_lr(0.1, 4, 0, 4, r):.3f}/{scaled_lr(0.1, 4, 9, 4, r):.3f}" for r in ("same", "sqrt", "linear"))
          + " (by hand same 0.025/0.100, sqrt 0.050/0.200, linear 0.100/0.400)")      # worked out on paper


if __name__ == "__main__":  # the hand checks
    hand_check()            # run them
