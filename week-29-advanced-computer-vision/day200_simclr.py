"""
Day 200: Self-Supervised Pretraining -- SimCLR on Digits Nobody Labelled

Labels are expensive; pictures are cheap. SimCLR (Chen et al., 2020)
learns from pictures alone: make two random views of every image in a
batch (crop, change the ink, add noise), and train the network so that the
two views of the same image come out close together and far from every
other view. No label is used. Afterwards the network's features are
judged by how easily a few labels turn them into a classifier.

  1. the two views, and what the untrained network makes of them
  2. pretraining on 50,000 training digits without labels, at three
     temperatures, chosen on validation digits by a nearest-neighbour vote
  3. few labels: 100, 1,000 or 10,000 labelled digits, used four ways: a
     linear layer on random features, a linear layer on SimCLR features,
     the whole SimCLR network fine-tuned, and Day 196's CNN from scratch
  4. what it depends on: the features before or after the projection head,
     and pretraining without crops

Settings are chosen on validation digits 0-4,999 (A) and reported on
validation digits 5,000-9,999 (R). MNIST's test digits are not used today.

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 28 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import copy                                            # copy: deepcopy, to start fine-tuning from a copy
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Day 196 lives here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day196_exercise as d196                      # Day 196: digit_cnn, evaluate; Day 189 inside
d189 = d196.d189                                        # Day 189's crop, predict, train, split_digits
Dense, Act, Net = d189.Dense, d189.Act, d189.Net        # Day 136's layers, unchanged
Adam = d189.d126.Adam                                   # Day 126's Adam

PRE_EPOCHS, PRE_BATCH, PRE_LR = 10, 256, 1e-3           # pretraining: passes over the 50,000 digits, images per batch, step size
TAUS = (0.1, 0.3, 1.0)                                  # temperatures tried, chosen on A
LABELS = (100, 1000, 10000)                             # labelled digits in section 3
SEEN, FT_LR = 100000, 3e-4                              # labelled examples seen when training on labels (at most 200 passes); fine-tuning step size
KNN_MEMORY = 1000                                       # labelled training digits the nearest-neighbour vote looks up


# =============================================================================
# THE PARTS (copied unchanged into day200_exercise.py)
# =============================================================================
def views(X, rng, area=(0.35, 1.0), ink=(0.6, 1.0), noise=0.1):  # one random view of each image in X
    out = np.empty_like(X); m = len(X)                                                # the views
    side = 28 * np.sqrt(rng.uniform(area[0], area[1], m))                             # a square covering 35-100% of the picture
    x0 = rng.uniform(0, 28 - side); y0 = rng.uniform(0, 28 - side)                    # where it starts (inside the picture)
    for i in range(m):                                                                # each image
        out[i, 0] = d189.crop(X[i, 0], x0[i], y0[i], side[i])                         # cut out and resized back to 28 x 28
    out *= rng.uniform(ink[0], ink[1], (m, 1, 1, 1)).astype(X.dtype)                  # fainter or stronger ink
    out += (noise * rng.randn(*out.shape)).astype(X.dtype)                            # a little noise
    return np.clip(out, 0, 1)                                                         # kept in [0, 1]


def nt_xent(Z, tau):                                    # contrastive loss of 2B rows: row i's twin is row i +- B
    n = len(Z); B = n // 2                                                            # all views; pairs
    nrm = np.linalg.norm(Z, axis=1, keepdims=True); U = Z / nrm                       # unit vectors
    S = U @ U.T / tau; np.fill_diagonal(S, -np.inf)                                   # cosine similarities over tau; never compare a view with itself
    twin = np.r_[np.arange(B, n), np.arange(B)]                                       # each row's twin
    P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)            # softmax over the other 2B - 1 views
    loss = -np.log(P[np.arange(n), twin] + 1e-12).mean()                              # cross-entropy: 'which one is my twin?'
    G = P.copy(); G[np.arange(n), twin] -= 1; G /= n * tau                            # d loss / d (u_i . u_j), row by row
    dU = G @ U + G.T @ U                                                              # each u_i appears in row i and in column i
    dZ = (dU - U * (U * dU).sum(1, keepdims=True)) / nrm                              # through the normalisation
    top1 = float((S.argmax(1) == twin).mean())                                        # how often the twin is the nearest view
    return float(loss), dZ, top1                                                      # loss, gradient, twin-is-nearest share


def encoder(seed):                                      # Day 196's CNN without its last layer: 28 x 28 -> 64 features
    return Net(d196.digit_cnn(seed).layers[:7])                                       # the same weights as digit_cnn(seed) for those layers


def proj_head(seed, d=64, k=32):                        # SimCLR's projection head: 64 -> 64 -> ReLU -> 32
    r = np.random.RandomState(seed + 100)                                             # its own weights
    return Net([Dense(d, d, r), Act("relu"), Dense(d, k, r)])                        # two dense layers


def train_simclr(enc, head, X, epochs, lr, batch, tau, seed, watch=None, make=None):  # pretrain without labels
    opt = Adam(enc.net + head.net, lr); rng = np.random.RandomState(seed)             # one Adam for both networks
    ra = np.random.RandomState(seed + 1000); hist = []                                # view draws; per-pass results
    make = make or views                                                              # how a view is made (views unless told otherwise)
    for _ in range(epochs):                                                           # passes over the images
        o = rng.permutation(len(X)); losses, tops = [], []                            # a new order; this pass's numbers
        for s in range(0, len(X) - batch + 1, batch):                                 # full batches only
            xb = X[o[s:s + batch]]; V = np.concatenate([make(xb, ra), make(xb, ra)])    # two views of each image
            Z = head.forward(enc.forward(V)); loss, dZ, top = nt_xent(Z, tau)         # forward and the loss
            gh, dF = head.backward(dZ); ge, _ = enc.backward(dF)                      # backward through both
            opt.step(enc.net + head.net, ge + gh); losses.append(loss); tops.append(top)  # one step; kept
        hist.append(dict(loss=float(np.mean(losses)), top1=float(np.mean(tops)), watch=watch(enc) if watch else None))  # the pass
    return hist                                                                       # one entry per pass


def features(enc, X):                                   # the encoder's 64 numbers per image
    return d189.predict(enc, X)                                                       # in batches


def linear_probe(Ftr, ytr, epochs=100, lr=1e-2, seed=0):  # one Dense layer on frozen features (standardised)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6                                           # standardise with the training features
    net = Net([Dense(Ftr.shape[1], 10, np.random.RandomState(seed))])                 # 64 -> 10
    d189.train(net, (Ftr - mu) / sd, lambda out, idx: d189.ce(out, ytr[idx]), epochs, lr, 256, seed)  # Day 189's loop
    return lambda F: d189.predict(net, (F - mu) / sd).argmax(1)                       # a classifier for new features


def knn_acc(Ftr, ytr, Fte, yte, k=20):                  # cosine k-nearest neighbours, majority vote
    A = Ftr / (np.linalg.norm(Ftr, axis=1, keepdims=True) + 1e-12)                    # unit vectors
    Bm = Fte / (np.linalg.norm(Fte, axis=1, keepdims=True) + 1e-12)                   # unit vectors
    pred = []                                                                         # one answer per test image
    for s in range(0, len(Bm), 1000):                                                 # in chunks, to keep memory small
        nn = np.argsort(-(Bm[s:s + 1000] @ A.T), 1)[:, :k]                            # the k most similar training images
        pred.extend(np.bincount(row, minlength=10).argmax() for row in ytr[nn])       # the most common digit among them
    return float((np.array(pred) == yte).mean())                                      # share right


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def setup():                                            # the digits used today
    tr, va, _ = d189.split_digits()                                                   # MNIST's test digits stay untouched
    X = tr[0].reshape(-1, 1, 28, 28); y = tr[1]                                       # 50,000 training digits (labels used only where said)
    V = va[0].reshape(-1, 1, 28, 28); w = va[1]                                       # validation digits
    return X, y, V[:5000], w[:5000], V[5000:], w[5000:]                               # training; A (choose); R (report)


def demo_views(X):                                      # section 1
    head("1. Two views of each digit")                                                # banner
    rng = np.random.RandomState(0); xb = X[:256]                                      # one batch
    V1, V2 = views(xb, rng), views(xb, rng)                                           # two views of each
    print(f"256 digits, two views each: average pixel change between the two views of a digit {np.abs(V1 - V2).mean():.3f}; "
          f"between a digit and a different digit {np.abs(V1 - V2[np.r_[1:256, 0]]).mean():.3f}")
    enc, hd = encoder(0), proj_head(0)                                                # untrained networks
    loss, _, top = nt_xent(hd.forward(enc.forward(np.concatenate([V1, V2]))), 0.3)    # the contrastive loss before training
    print(f"untrained network, tau 0.3: loss {loss:.3f} (log 511 = {np.log(511):.3f} if every view looked alike), twin is the nearest view for {top:.3f}")
    return xb[:6], V1[:6], V2[:6]                                                     # for the figure


def demo_pretrain(X, y, XA, yA):                        # section 2
    head(f"2. Pretraining on {len(X):,} digits, no labels: {PRE_EPOCHS} passes, batch {PRE_BATCH} (so {2 * PRE_BATCH - 2} negatives per view)")  # banner
    mem, ym = X[:KNN_MEMORY], y[:KNN_MEMORY]                                          # labelled digits the vote looks up
    watch = lambda e: knn_acc(features(e, mem), ym, features(e, XA), yA)              # nearest-neighbour accuracy on A
    print(f"before pretraining (random encoder): {KNN_MEMORY:,}-digit nearest-neighbour vote on A {watch(encoder(0)):.4f}")
    runs = {}                                                                         # tau -> (encoder, head, history, time)
    for tau in TAUS:                                                                  # each temperature
        enc, hd = encoder(0), proj_head(0); t0 = time.time()                          # fresh networks, same seeds
        hist = train_simclr(enc, hd, X, PRE_EPOCHS, PRE_LR, PRE_BATCH, tau, 0, watch)  # pretrained
        runs[tau] = (enc, hd, hist, time.time() - t0)                                 # kept
        print(f"tau {tau:<4g}: loss " + " ".join(f"{h['loss']:.3f}" for h in hist) + f"  ({time.time() - t0:.0f} s)")
        print(f"{'':10s}twin nearest " + " ".join(f"{h['top1']:.3f}" for h in hist))
        print(f"{'':10s}vote on A    " + " ".join(f"{h['watch']:.3f}" for h in hist))
    tau = max(TAUS, key=lambda t: runs[t][2][-1]["watch"])                            # chosen on A, after the last pass
    print(f"chosen on A (vote after the last pass): tau {tau:g}")
    return tau, runs                                                                  # for sections 3-4


def labelled(X, y, n):                                  # the same n labelled digits for every method
    i = np.random.RandomState(1).permutation(len(X))[:n]                              # a fixed random choice
    return X[i], y[i]                                                                 # images and digits


def supervised(net, Xl, yl, lr, XA, yA):                # train a whole network on labels; keep its best pass on A
    passes = int(min(200, max(1, SEEN // len(Xl)))); best = dict(a=-1.0)              # passes for the examples seen; the best so far
    def watch(n):                                       # after every pass
        a = float((d189.predict(n, XA).argmax(1) == yA).mean())                       # accuracy on A
        if a > best["a"]:                                                             # the best so far
            best.update(a=a, net=copy.deepcopy(n))                                    # a frozen copy
        return a                                                                      # trajectory
    d189.train(net, Xl, lambda out, idx: d189.ce(out, yl[idx]), passes, lr, 64, 0, watch)  # Day 189's loop
    return best["net"], passes                                                        # the best pass


def demo_labels(X, y, XA, yA, XR, yR, enc):             # section 3
    head("3. Few labels: four ways to use them (reported on R)")                      # banner
    rnd = encoder(0); out = {}                                                        # a random encoder (same seed, untrained); results
    FR_s, FR_r = features(enc, XR), features(rnd, XR)                                 # R features from both
    for n in LABELS:                                                                  # each label budget
        Xl, yl = labelled(X, y, n)                                                    # the labelled digits
        p_r = (linear_probe(features(rnd, Xl), yl)(FR_r) == yR).mean()                # linear layer on random features
        p_s = (linear_probe(features(enc, Xl), yl)(FR_s) == yR).mean()                # linear layer on SimCLR features
        ft = Net(copy.deepcopy(enc.layers) + [Dense(64, 10, np.random.RandomState(7))])  # SimCLR encoder + a new last layer
        ft, passes = supervised(ft, Xl, yl, FT_LR, XA, yA); f_a = d196.evaluate(ft, XR, yR)["acc"]  # fine-tuned on the labels
        sc, _ = supervised(d196.digit_cnn(0), Xl, yl, 1e-3, XA, yA); s_a = d196.evaluate(sc, XR, yR)["acc"]  # Day 196's CNN from scratch
        out[n] = dict(random=float(p_r), probe=float(p_s), finetune=f_a, scratch=s_a)  # kept
        print(f"{n:6,d} labels: linear on random features {p_r:.4f}; linear on SimCLR features {p_s:.4f}; "
              f"SimCLR fine-tuned {f_a:.4f}; CNN from scratch {s_a:.4f} ({passes} passes)")
    return out                                                                        # for the figure


def demo_depends(X, y, XA, yA, XR, yR, tau, runs):      # section 4
    head("4. What it depends on (1,000 labels, linear layer, reported on R)")         # banner
    enc, hd = runs[tau][0], runs[tau][1]; Xl, yl = labelled(X, y, 1000)               # the chosen networks; 1,000 labels
    before = (linear_probe(features(enc, Xl), yl)(features(enc, XR)) == yR).mean()    # the 64 features (before the head)
    hz = lambda Z: d189.predict(hd, features(enc, Z))                                 # the 32 projections (after the head)
    after = (linear_probe(hz(Xl), yl)(hz(XR)) == yR).mean()                           # probed the same way
    print(f"features before the projection head (64): {before:.4f}; after it (32): {after:.4f}")
    e2, h2 = encoder(0), proj_head(0); t0 = time.time()                               # pretrain again, views without crops
    nocrop = lambda Xb, r: views(Xb, r, area=(1.0, 1.0))                              # whole picture: only ink and noise change
    h = train_simclr(e2, h2, X, PRE_EPOCHS, PRE_LR, PRE_BATCH, tau, 0, make=nocrop)  # the same recipe otherwise
    nc = (linear_probe(features(e2, Xl), yl)(features(e2, XR)) == yR).mean()          # probed
    print(f"pretrained without crops (ink and noise only): final loss {h[-1]['loss']:.3f}, twin nearest {h[-1]['top1']:.3f}; "
          f"linear layer on its features {nc:.4f} ({time.time() - t0:.0f} s)")
    return dict(before=float(before), after=float(after), nocrop=float(nc))           # for the figure


def plot_results(ex, runs, tau, lab, dep, enc, XR, yR):  # six panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))                                   # 2 x 3 panels
    xb, V1, V2 = ex; tiles = np.ones((3 * 30, 6 * 30))                                # originals and two views
    for i in range(6):                                                                # six digits
        for r, Z in enumerate((xb, V1, V2)):                                          # three rows
            tiles[r * 30 + 1:r * 30 + 29, i * 30 + 1:i * 30 + 29] = 1 - Z[i, 0]      # dark ink on white
    a = ax[0, 0]; a.imshow(tiles, cmap="gray", vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([15, 45, 75]); a.set_yticklabels(["digit", "view 1", "view 2"])  # the pictures, dark ink on white
    a.set_title("1. Two random views of each digit", fontsize=10)                     # title
    a = ax[0, 1]                                                                      # panel 2: vote on A during pretraining
    for t, col in zip(TAUS, ("#c44e52", "#4a7bb7", "#55a868")):                       # each temperature
        a.plot(range(1, PRE_EPOCHS + 1), [h["watch"] for h in runs[t][2]], "o-", color=col, label=f"tau {t:g}")  # trajectory
    a.set_xlabel("pass over 50,000 unlabelled digits"); a.set_ylabel(f"nearest-neighbour vote on A ({KNN_MEMORY:,} labelled)"); a.legend(fontsize=8)  # axes and title
    a.set_title("2. Pretraining: features get better without labels", fontsize=10)   # title
    a = ax[0, 2]                                                                      # panel 3: the loss
    for t, col in zip(TAUS, ("#c44e52", "#4a7bb7", "#55a868")):                       # each temperature
        a.plot(range(1, PRE_EPOCHS + 1), [h["top1"] for h in runs[t][2]], "o-", color=col, label=f"tau {t:g}")  # twin nearest
    a.set_xlabel("pass"); a.set_ylabel("twin is the nearest of 511 views"); a.legend(fontsize=8); a.set_title("3. The pretext task", fontsize=10)  # axes and title
    a = ax[1, 0]                                                                      # panel 4: few labels
    for k, col, lbl in (("random", "#999999", "linear on random features"), ("probe", "#4a7bb7", "linear on SimCLR features"),  # four methods, one colour each
                        ("finetune", "#2a4f87", "SimCLR fine-tuned"), ("scratch", "#c44e52", "CNN from scratch")):  # four methods
        a.plot(LABELS, [lab[n][k] for n in LABELS], "o-", color=col, label=lbl)        # accuracy against labels
    a.set_xscale("log"); a.set_xlabel("labelled digits"); a.set_ylabel("accuracy on R"); a.legend(fontsize=8); a.set_title("4. Few labels", fontsize=10)  # axes and title
    a = ax[1, 1]                                                                      # panel 5: what it depends on
    names = ["before head\n(64)", "after head\n(32)", "no crops"]; vals = [dep["before"], dep["after"], dep["nocrop"]]  # three probes
    a.bar(range(3), vals, color=["#4a7bb7", "#9aa9c8", "#c44e52"]); a.set_xticks(range(3)); a.set_xticklabels(names, fontsize=9)  # the bars
    for i, v in enumerate(vals):                                                      # values on the bars
        a.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)                         # the value on its bar
    a.set_ylim(min(vals) - 0.05, 1.0); a.set_ylabel("accuracy on R (1,000 labels, linear)"); a.set_title("5. What it depends on", fontsize=10)  # axes and title
    a = ax[1, 2]                                                                      # panel 6: features in 2-D
    F = features(enc, XR[:2000]); F = F - F.mean(0); _, _, Vt = np.linalg.svd(F, full_matrices=False)  # principal directions
    P2 = F @ Vt[:2].T                                                                 # the first two
    sc = a.scatter(P2[:, 0], P2[:, 1], c=yR[:2000], cmap="tab10", s=4); fig.colorbar(sc, ax=a, fraction=0.046)  # coloured by the (unused) digit
    a.set_xticks([]); a.set_yticks([]); a.set_title("6. SimCLR features of R digits (2 principal directions)", fontsize=10)  # axes and title
    fig.suptitle(f"Day 200: SimCLR on MNIST without labels (tau {tau:g}), then a few labels", fontsize=12)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "simclr_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # one SimCLR step
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 4.8)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.8); ax.axis("off")  # a blank canvas
    def box(x, y, t, c, w=2.2, h=1.1):                 # a labelled box, centred at (x, y)
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=c, ec="black"))   # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9)                        # its label
    def arrow(p, q):                                    # an arrow from p to q
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="->", lw=1.3))               # drawn
    box(1.3, 2.4, "a batch of B\nunlabelled digits", "#e3f1dc", w=2.1)               # input
    box(4.0, 3.6, "view 1: crop,\nink, noise", "#dbe8f5"); box(4.0, 1.2, "view 2: another\nrandom crop, ...", "#dbe8f5")  # two views
    box(6.9, 2.4, "encoder\n(Day 196's CNN,\n64 features)", "#fff1cc", h=1.4)       # shared encoder
    box(9.5, 2.4, "projection head\n64 -> 64 -> 32", "#f5dbdb")                       # head
    box(12.4, 2.4, "NT-Xent: each view's\ntwin must be the most\nsimilar of 2B - 1", "#e8dff5", w=2.8, h=1.4)  # loss
    arrow((2.35, 2.7), (2.9, 3.4)); arrow((2.35, 2.1), (2.9, 1.4)); arrow((5.1, 3.4), (5.8, 2.8)); arrow((5.1, 1.4), (5.8, 2.0))  # into the encoder
    arrow((8.0, 2.4), (8.4, 2.4)); arrow((10.6, 2.4), (11.0, 2.4))                    # on to the loss
    ax.text(6.9, 4.35, "the same encoder for both views (shared weights)", ha="center", fontsize=9)  # sharing
    ax.text(8.2, 0.35, "after pretraining the head is thrown away: the 64 encoder features are what is kept and judged", ha="center", fontsize=9)  # what is kept
    ax.set_title("Day 200: one SimCLR step, no labels anywhere", fontsize=11)          # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "simclr_diagram.png"), dpi=110); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    X, y, XA, yA, XR, yR = setup()                                                    # the digits
    ex = demo_views(X)                                                                # section 1
    tau, runs = demo_pretrain(X, y, XA, yA)                                           # section 2
    lab = demo_labels(X, y, XA, yA, XR, yR, runs[tau][0])                             # section 3
    dep = demo_depends(X, y, XA, yA, XR, yR, tau, runs)                               # section 4
    plot_results(ex, runs, tau, lab, dep, runs[tau][0], XR, yR); draw_diagram()       # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
