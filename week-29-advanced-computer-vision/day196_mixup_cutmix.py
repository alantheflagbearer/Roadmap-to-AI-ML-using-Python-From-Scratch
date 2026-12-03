"""
Day 196: Mixup and CutMix -- Training on Pictures That Never Existed

A classic augmentation (Days 50-55) changes a picture but keeps its answer:
a digit moved two pixels is still a 3. Mixup and CutMix make pictures that
belong to TWO classes at once. Mixup blends two images pixel by pixel and
gives the answer in the same proportion (70% '3', 30% '7'); CutMix pastes a
box of one image onto another and splits the answer by area. The network
can no longer simply memorise each training picture, and it is taught to
be unsure when a picture is ambiguous.

  1. what a mixed example is: the mixing weight, and what the pictures and
     their answers look like
  2. 1,000 training digits: no augmentation, a 2-pixel shift, mixup and
     CutMix at several strengths (alpha), chosen on validation digits
  3. three seeds: accuracy, how surprised the network is by the right
     answer (negative log-likelihood), and calibration
  4. calibration in detail: is a network that says 90% right 90% of the
     time?
  5. occlusion: digits with a square erased
  6. ten times more data: does mixing still help?

Settings are chosen on validation digits 0-4,999 (A) and reported on
validation digits 5,000-9,999 (R); MNIST's test digits are not used today.

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 28 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, os.path.join(HERE, "..", "week-28-computer-vision-beyond-classification"))  # Week 28's parts
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day189_exercise as d189                      # Day 189: FastConv, softmax, predict, split_digits, and Days 126 and 136
Dense, Act, Net = d189.Dense, d189.Act, d189.Net        # Day 136's layers, unchanged
Adam = d189.d126.Adam                                   # Day 126's Adam

N_SMALL, EP_SMALL = 1000, 100                           # the small training set, and passes over it
N_BIG, EP_BIG = 10000, 20                               # ten times more digits; fewer passes (twice the examples seen)
LR, BATCH = 1e-3, 64                                    # Adam's step size; images per step
SHIFT_K = 2                                             # the classic augmentation: move up to 2 pixels each way
MIX_ALPHAS = (0.1, 0.2, 0.4, 1.0)                       # mixup strengths tried on A
CUT_ALPHAS = (0.1, 0.3, 1.0)                            # CutMix strengths tried on A
SEEDS = (0, 1, 2)                                       # three runs of each chosen method
EVERY = 10                                              # measure on A every 10 passes
OCC_SIDES = (8, 12)                                     # side of the square erased in section 5 (pixels of 28)


# =============================================================================
# THE PARTS (copied unchanged into day196_exercise.py)
# =============================================================================
def onehot(y, k=10):                                    # digits -> rows with a single 1
    T = np.zeros((len(y), k), np.float32); T[np.arange(len(y)), y] = 1                # zeros, then the 1 in each row's own column
    return T                                                                          # (n, k)


def soft_ce(L, T):                                      # cross-entropy of logits L against target rows T, and d loss / d L
    P = d189.softmax(L); n = len(T)                                                   # probabilities; batch size
    loss = -(T * np.log(P + 1e-12)).sum(1).mean()                                     # each row: -sum of target times log probability
    return float(loss), (P - T) / n                                                   # the gradient is p - t, averaged over the batch


def mixup(X, T, alpha, rng, lam=None):                  # blend each image with another of the batch, and the answers alike
    lam = rng.beta(alpha, alpha) if lam is None else lam                              # one mixing weight per batch, from Beta(alpha, alpha)
    j = rng.permutation(len(X))                                                       # each image's partner
    return lam * X + (1 - lam) * X[j], lam * T + (1 - lam) * T[j]                     # pixels and answers in the same proportion


def rand_box(H, W, lam, rng):                           # a box covering about 1 - lam of an H x W picture (CutMix's rule)
    r = np.sqrt(1 - lam); h, w = int(H * r), int(W * r)                               # its height and width
    cy, cx = rng.randint(H), rng.randint(W)                                           # its centre, anywhere
    y1, y2 = np.clip([cy - h // 2, cy + h // 2], 0, H)                                # rows, cut at the edges
    x1, x2 = np.clip([cx - w // 2, cx + w // 2], 0, W)                                # columns, cut at the edges
    return int(y1), int(y2), int(x1), int(x2)                                         # rows y1:y2, columns x1:x2


def cutmix(X, T, alpha, rng, lam=None, box=None):       # paste a box of each partner onto each image; answers by visible area
    lam = rng.beta(alpha, alpha) if lam is None else lam                              # the share the image should keep
    j = rng.permutation(len(X)); H, W = X.shape[-2:]                                  # partners; picture size
    y1, y2, x1, x2 = rand_box(H, W, lam, rng) if box is None else box                 # where the partner shows through
    Xm = X.copy(); Xm[..., y1:y2, x1:x2] = X[j][..., y1:y2, x1:x2]                    # the pasted box
    keep = 1 - (y2 - y1) * (x2 - x1) / (H * W)                                        # the share actually kept (the box may be cut at an edge)
    return Xm, keep * T + (1 - keep) * T[j]                                           # answers by area


def shift(X, T, k, rng):                                # move each image by up to k pixels each way; the answer is unchanged
    m, H, W = len(X), X.shape[-2], X.shape[-1]                                        # batch size and picture size
    P = np.pad(X, ((0, 0), (0, 0), (k, k), (k, k)))                                   # a border of zeros to move into
    dy, dx = rng.randint(-k, k + 1, (2, m))                                           # each image's own move
    out = np.stack([P[i, :, k + dy[i]:k + dy[i] + H, k + dx[i]:k + dx[i] + W] for i in range(m)])  # a window of the padded picture
    return out, T                                                                     # moved images, same answers


def digit_cnn(seed):                                    # Day 189's crop classifier, with 10 outputs: 28 -> 14 -> 7 -> 64 -> 10
    r = np.random.RandomState(seed)                                                   # its own random weights
    return Net([d189.FastConv(1, 16, 4, 2, 1, r, True), Act("relu"), d189.FastConv(16, 32, 4, 2, 1, r), Act("relu"),  # two convolutions
                Act((-1, 32 * 49)), Dense(32 * 49, 64, r), Act("relu"), Dense(64, 10, r)])  # flatten, 64 features, 10 scores


def train_aug(net, X, y, aug, epochs, lr, batch, seed, watch=None, every=1):  # Adam; aug(Xb, Tb, rng) -> (Xb, Tb) on every batch, or None
    opt = Adam(net.net, lr); rng = np.random.RandomState(seed); ra = np.random.RandomState(seed + 1000)  # batch order; augmentation draws
    hist = []                                                                         # watch's results
    for e in range(epochs):                                                           # passes over the data
        o = rng.permutation(len(X))                                                   # the same orders whatever the augmentation
        for s in range(0, len(X), batch):                                             # each batch
            idx = o[s:s + batch]; Xb, Tb = X[idx], onehot(y[idx])                     # images and one-hot answers
            if aug is not None:                                                       # an augmentation
                Xb, Tb = aug(Xb, Tb, ra)                                              # new pictures and answers
            _, d = soft_ce(net.forward(Xb), Tb)                                       # forward, and the loss's gradient
            g, _ = net.backward(d); opt.step(net.net, g)                              # backward, and one Adam step
        if watch is not None and (e + 1) % every == 0:                                # measured during training, every few passes
            hist.append(watch(net))                                                   # whatever watch returns
    return hist                                                                       # one entry per measurement


def ece(conf, ok, bins=15):                             # expected calibration error over equal-width confidence bins
    b = np.minimum((conf * bins).astype(int), bins - 1)                               # each prediction's bin (confidence 1.0 in the last)
    return float(sum(abs(conf[b == k].mean() - ok[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any()))  # weighted gaps


def evaluate(net, X, y, bins=15):                       # accuracy, mean negative log-likelihood, calibration error, mean confidence
    P = d189.softmax(d189.predict(net, X)); conf = P.max(1); ok = P.argmax(1) == y    # probabilities; confidence; right or wrong
    nll = float(-np.log(P[np.arange(len(y)), y] + 1e-12).mean())                      # how surprised the network is by the true digit
    return dict(acc=float(ok.mean()), nll=nll, ece=ece(conf, ok, bins), conf=float(conf.mean()))  # the four numbers


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def make_aug(kind, alpha=None):                         # an augmentation by name: "none", "shift", "mixup", "cutmix", "shift + mixup", "shift + cutmix"
    mix = {"mixup": mixup, "cutmix": cutmix}                                          # the two mixing parts
    if kind == "none":                                                                # nothing
        return None                                                                   # train_aug skips it
    if kind == "shift":                                                               # the classic one
        return lambda X, T, r: shift(X, T, SHIFT_K, r)                                # move, keep the answer
    if kind in mix:                                                                   # mixing alone
        return lambda X, T, r: mix[kind](X, T, alpha, r)                              # mix at this alpha
    m = mix[kind.split(" + ")[1]]                                                     # shift, then mix
    return lambda X, T, r: m(*shift(X, T, SHIFT_K, r), alpha, r)                      # the star passes (images, answers) on


def name_of(kind, alpha):                               # a printable name
    return kind if alpha is None else f"{kind} {alpha:g}"                             # e.g. 'mixup 0.2'


def run(kind, alpha, X, y, epochs, seed, XA, yA):       # train one network; its trajectory on A every EVERY passes
    net = digit_cnn(seed); t0 = time.time()                                           # fresh weights from the seed
    hist = train_aug(net, X, y, make_aug(kind, alpha), epochs, LR, BATCH, seed, lambda n: evaluate(n, XA, yA), EVERY)  # trained
    return net, hist, time.time() - t0                                                # the network, its trajectory, the time


def line(name, r):                                      # one printed result
    return f"{name:22s}: accuracy {r['acc']:.4f}, NLL {r['nll']:.3f}, calibration error {r['ece']:.3f}, mean confidence {r['conf']:.3f}"  # one line of results


def setup():                                            # the digits used today
    tr, va, _ = d189.split_digits()                                                   # MNIST's test digits stay untouched
    X = tr[0].reshape(-1, 1, 28, 28); y = tr[1]                                       # training digits as (n, 1, 28, 28)
    V = va[0].reshape(-1, 1, 28, 28); w = va[1]                                       # validation digits
    return X, y, V[:5000], w[:5000], V[5000:], w[5000:]                               # training; A (choose); R (report)


def demo_mixing(X, y):                                  # section 1
    head("1. What a mixed example is")                                                # banner
    rng = np.random.RandomState(0)                                                    # draws for the statistics
    for a in sorted(set(MIX_ALPHAS + CUT_ALPHAS)):                                    # every alpha used today
        lam = rng.beta(a, a, 100000)                                                  # many mixing weights
        mid = ((lam > 0.1) & (lam < 0.9)).mean(); far = np.minimum(lam, 1 - lam).mean()  # how often both pictures really show; the smaller share on average
        print(f"alpha {a:<4g}: lam between 0.1 and 0.9 in {mid:.3f} of batches; the smaller picture's share averages {far:.3f}")
    keeps = []                                                                        # CutMix: how much of the area a box really takes
    for _ in range(20000):                                                            # many boxes at alpha 1
        lam = rng.beta(1.0, 1.0); y1, y2, x1, x2 = rand_box(28, 28, lam, rng)          # asked for 1 - lam of the area
        keeps.append((lam, 1 - (y2 - y1) * (x2 - x1) / 784))                          # asked against kept
    k = np.array(keeps)                                                               # (20000, 2)
    print(f"CutMix at alpha 1: the kept share differs from the drawn lam by {np.abs(k[:, 0] - k[:, 1]).mean():.3f} on average "
          f"(boxes are cut at the edges and rounded to whole pixels), which is why the answer uses the area actually pasted")
    xs, ts = X[:8], onehot(y[:8])                                                     # eight digits to show
    ex = dict(mixup=mixup(xs, ts, 1.0, np.random.RandomState(3), lam=0.6), cutmix=cutmix(xs, ts, 1.0, np.random.RandomState(3), lam=0.6))  # the figure's examples
    for kind, (Xm, Tm) in ex.items():                                                 # print the answers of the first two
        top = [", ".join(f"'{d}' {Tm[i, d]:.2f}" for d in np.argsort(-Tm[i])[:2] if Tm[i, d] > 0) for i in range(2)]  # the classes with weight
        print(f"{kind}, lam 0.6, first two pictures: answers [{top[0]}] and [{top[1]}]")
    return ex, (xs, y[:8])                                                            # for the figure


def demo_choose(X, y, XA, yA):                          # section 2
    head(f"2. {N_SMALL:,} training digits, {EP_SMALL} passes: choosing on A (seed 0)")  # banner
    Xs, ys = X[:N_SMALL], y[:N_SMALL]                                                 # the small training set
    print(f"training digits per class: {np.bincount(ys, minlength=10).tolist()}")      # roughly balanced?
    cands = [("none", None), ("shift", None)] + [("mixup", a) for a in MIX_ALPHAS] + [("cutmix", a) for a in CUT_ALPHAS]  # every candidate
    res = {}                                                                          # name -> (net, trajectory, time)
    for kind, a in cands:                                                             # each one
        net, hist, t = run(kind, a, Xs, ys, EP_SMALL, 0, XA, yA); res[(kind, a)] = (net, hist, t)  # trained on seed 0
        print(line(name_of(kind, a), hist[-1]) + f"  ({t:.0f} s)")                   # its result on A after the last pass
        print(f"{'':22s}  accuracy on A every {EVERY} passes: " + " ".join(f"{h['acc']:.3f}" for h in hist))  # trajectory
        print(f"{'':22s}  NLL on A every {EVERY} passes:      " + " ".join(f"{h['nll']:.3f}" for h in hist))
    best = {k: max((a for kk, a in cands if kk == k), key=lambda a: res[(k, a)][1][-1]["acc"]) for k in ("mixup", "cutmix")}  # best alpha by accuracy on A
    print(f"chosen on A (accuracy after the last pass): mixup alpha {best['mixup']:g}, CutMix alpha {best['cutmix']:g}")
    return res, best                                                                  # trained networks, chosen alphas


def demo_seeds(X, y, XR, yR, XA, yA, res, best):        # section 3
    head(f"3. Three seeds, reported on R (validation digits 5,000-9,999)")            # banner
    Xs, ys = X[:N_SMALL], y[:N_SMALL]                                                 # the small training set
    methods = [("none", None), ("shift", None), ("mixup", best["mixup"]), ("cutmix", best["cutmix"]),  # alone
               ("shift + mixup", best["mixup"]), ("shift + cutmix", best["cutmix"])]   # combined with the shift
    nets, table = {}, {}                                                              # trained networks; R results
    for kind, a in methods:                                                           # each method
        nm = name_of(kind, a); nets[nm] = []; rows = []                               # its name; its runs
        for s in SEEDS:                                                               # each seed
            if s == 0 and (kind, a) in res:                                           # seed 0 was trained in section 2
                net = res[(kind, a)][0]                                               # reused, not retrained
            else:                                                                     # otherwise
                net = run(kind, a, Xs, ys, EP_SMALL, s, XA, yA)[0]                    # trained now
            nets[nm].append(net); rows.append(evaluate(net, XR, yR))                  # kept; scored on R
        table[nm] = {k: (np.mean([r[k] for r in rows]), np.std([r[k] for r in rows])) for k in rows[0]}  # mean and spread over seeds
        t = table[nm]                                                                 # shorthand
        print(f"{nm:22s}: accuracy {t['acc'][0]:.4f} +- {t['acc'][1]:.4f}, NLL {t['nll'][0]:.3f} +- {t['nll'][1]:.3f}, "
              f"calibration error {t['ece'][0]:.3f}, mean confidence {t['conf'][0]:.3f}")
    print("(mean over seeds 0, 1, 2, +- their standard deviation)")                   # how to read it
    return nets, table, methods                                                       # for sections 4 and 5


def reliability(net, X, y, bins=10):                    # confidence against accuracy in equal-width bins
    P = d189.softmax(d189.predict(net, X)); conf = P.max(1); ok = P.argmax(1) == y    # each prediction's confidence and correctness
    b = np.minimum((conf * bins).astype(int), bins - 1)                               # its bin
    return [(k, int((b == k).sum()), float(conf[b == k].mean()), float(ok[b == k].mean())) for k in range(bins) if (b == k).sum() >= 20]  # bins with 20+ digits


def demo_calibration(nets, XR, yR, best):               # section 4
    head("4. Calibration: does 90% sure mean 90% right? (R, seed 0)")                 # banner
    rel = {}                                                                          # name -> bins
    for nm in ("none", "shift", f"mixup {best['mixup']:g}", f"cutmix {best['cutmix']:g}"):  # four networks
        rel[nm] = reliability(nets[nm][0], XR, yR)                                    # seed 0's bins
        print(f"{nm:14s}: " + "; ".join(f"{c:.2f} sure -> {a:.2f} right ({n})" for _, n, c, a in rel[nm]))  # each bin
    return rel                                                                        # for the figure


def occlude(X, side, rng):                              # erase a random side x side square from each image
    out = X.copy(); m = len(X)                                                        # a copy to change
    y0, x0 = rng.randint(0, 28 - side + 1, (2, m))                                    # each square's corner
    for i in range(m):                                                                # each image
        out[i, :, y0[i]:y0[i] + side, x0[i]:x0[i] + side] = 0                         # set to background
    return out                                                                        # the erased digits


def demo_occlusion(nets, XR, yR):                       # section 5
    head("5. Occlusion: a square erased from each R digit (mean over 3 seeds)")       # banner
    out = {}                                                                          # name -> accuracies
    for side in OCC_SIDES:                                                            # each square size
        Xo = occlude(XR, side, np.random.RandomState(side))                           # the same erased digits for every network
        for nm, ns in nets.items():                                                   # each method
            out.setdefault(nm, {})[side] = float(np.mean([evaluate(n, Xo, yR)["acc"] for n in ns]))  # mean accuracy over seeds
    for nm, ns in nets.items():                                                       # print one line per method
        clean = float(np.mean([evaluate(n, XR, yR)["acc"] for n in ns])); out[nm][0] = clean  # without erasing
        print(f"{nm:22s}: clean {clean:.4f}, " + ", ".join(f"{s} x {s} erased {out[nm][s]:.4f} (drop {clean - out[nm][s]:.4f})" for s in OCC_SIDES))
    return out                                                                        # for the figure


def demo_more_data(X, y, XR, yR, XA, yA, best):         # section 6
    head(f"6. Ten times more data: {N_BIG:,} digits, {EP_BIG} passes (seeds 0 and 1, reported on R)")  # banner
    out = {}                                                                          # name -> mean results
    for kind, a in (("none", None), ("shift", None), ("mixup", best["mixup"]), ("cutmix", best["cutmix"])):  # four methods
        rs = [evaluate(run(kind, a, X[:N_BIG], y[:N_BIG], EP_BIG, s, XA, yA)[0], XR, yR) for s in SEEDS[:2]]  # two seeds
        out[name_of(kind, a)] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}  # their mean
        print(line(name_of(kind, a), out[name_of(kind, a)]) + f"  (seeds: accuracy {rs[0]['acc']:.4f} and {rs[1]['acc']:.4f})")
    return out                                                                        # for the figure


def plot_results(ex, raw, res, best, table, methods, rel, occ, big):  # eight panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 4, figsize=(19, 9.5))                                   # 2 x 4 panels
    xs, ys = raw                                                                      # the eight original digits
    for a, kind in zip(ax[0, :2], ("mixup", "cutmix")):                               # panels 1-2: mixed pictures
        Xm, Tm = ex[kind]; tiles = np.ones((2 * 30, 4 * 30))                          # two rows of four
        for i in range(4):                                                            # first four
            tiles[0:28, i * 30:i * 30 + 28] = 1 - xs[i, 0]; tiles[30:58, i * 30:i * 30 + 28] = 1 - Xm[i, 0]  # original above, mixed below
        a.imshow(tiles, cmap="gray", vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([])  # dark ink on white
        a.set_xlabel("   ".join("/".join(f"{d}:{Tm[i, d]:.2f}" for d in np.argsort(-Tm[i])[:2] if Tm[i, d] > 0) for i in range(4)), fontsize=8)  # answers
        a.set_title(f"{2 if kind == 'cutmix' else 1}. {'Mixup' if kind == 'mixup' else 'CutMix'}, lam 0.6: originals above, mixed below", fontsize=10)  # the panel's title
    a = ax[0, 2]                                                                      # panel 3: accuracy on A, by alpha
    for kind, al, col in (("mixup", MIX_ALPHAS, "#4a7bb7"), ("cutmix", CUT_ALPHAS, "#c44e52")):  # both
        a.plot(al, [res[(kind, x)][1][-1]["acc"] for x in al], "o-", color=col, label=kind)  # accuracy against alpha
    for kind, col in (("none", "#555555"), ("shift", "#55a868")):                     # the two references
        a.axhline(res[(kind, None)][1][-1]["acc"], color=col, ls="--", label=kind)    # flat lines
    a.set_xscale("log"); a.set_xlabel("alpha"); a.set_ylabel("accuracy on A (seed 0)"); a.legend(fontsize=8)  # axes
    a.set_title("3. Choosing alpha on A", fontsize=10)                                # title
    a = ax[0, 3]                                                                      # panel 4: NLL on A during training
    ep = np.arange(1, EP_SMALL // EVERY + 1) * EVERY                                  # passes measured
    for (kind, al), col in ((("none", None), "#555555"), (("shift", None), "#55a868"), (("mixup", best["mixup"]), "#4a7bb7"), (("cutmix", best["cutmix"]), "#c44e52")):  # four networks, one colour each
        a.plot(ep, [h["nll"] for h in res[(kind, al)][1]], "o-", color=col, label=name_of(kind, al))  # its trajectory
    a.set_xlabel("passes over the 1,000 digits"); a.set_ylabel("NLL on A (seed 0)"); a.legend(fontsize=8)  # axes
    a.set_title("4. Surprise at the right answer, during training", fontsize=10)      # title
    a = ax[1, 0]                                                                      # panel 5: accuracy and NLL over seeds
    names = [name_of(k, al) for k, al in methods]; x = np.arange(len(names))          # the methods
    a.bar(x, [table[n]["acc"][0] for n in names], yerr=[table[n]["acc"][1] for n in names], color="#9aa9c8", capsize=3)  # accuracy
    lo = min(table[n]["acc"][0] for n in names); a.set_ylim(lo - 0.03, min(1, max(table[n]["acc"][0] for n in names) + 0.02))  # zoomed
    a.set_xticks(x); a.set_xticklabels([n.replace(" + ", " +\n") for n in names], fontsize=7.5); a.set_ylabel("accuracy on R (3 seeds)")  # labels
    a.set_title("5. Accuracy, 1,000 training digits", fontsize=10)                    # title
    a = ax[1, 1]                                                                      # panel 6: reliability
    a.plot([0, 1], [0, 1], color="#bbbbbb", ls="--")                                  # perfect calibration
    for nm, col in zip(rel, ("#555555", "#55a868", "#4a7bb7", "#c44e52")):            # each network
        a.plot([c for _, _, c, _ in rel[nm]], [acc for _, _, _, acc in rel[nm]], "o-", color=col, label=nm)  # confidence against accuracy
    a.set_xlabel("confidence"); a.set_ylabel("accuracy"); a.legend(fontsize=8); a.set_title("6. Reliability on R (seed 0)", fontsize=10)  # axes
    a = ax[1, 2]                                                                      # panel 7: occlusion
    for k, (s, col) in enumerate(zip((0,) + OCC_SIDES, ("#9aa9c8", "#4a7bb7", "#c44e52"))):  # clean and each square
        a.bar(x + (k - 1) * 0.27, [occ[n][s] for n in names], 0.27, color=col, label="clean" if s == 0 else f"{s} x {s} erased")  # accuracy
    lo = min(occ[n][s] for n in names for s in OCC_SIDES)                             # the lowest bar
    a.set_xticks(x); a.set_xticklabels([n.replace(" + ", " +\n") for n in names], fontsize=7.5); a.set_ylim(max(0, lo - 0.1), 1.1)  # labels; room for the legend
    a.set_ylabel("accuracy on R (3 seeds)"); a.legend(fontsize=8, loc="upper center", ncol=3); a.set_title("7. A square erased", fontsize=10)  # axes, legend above the bars
    a = ax[1, 3]                                                                      # panel 8: more data
    bn = list(big); xb = np.arange(len(bn))                                           # the four methods
    a.bar(xb - 0.2, [table[n]["acc"][0] for n in bn], 0.4, color="#9aa9c8", label=f"{N_SMALL:,} digits")  # small data
    a.bar(xb + 0.2, [big[n]["acc"] for n in bn], 0.4, color="#4a7bb7", label=f"{N_BIG:,} digits")  # more data
    lo = min([table[n]["acc"][0] for n in bn] + [big[n]["acc"] for n in bn])          # the lowest bar
    a.set_xticks(xb); a.set_xticklabels(bn, fontsize=8); a.set_ylim(lo - 0.02, 1.0); a.set_ylabel("accuracy on R"); a.legend(fontsize=8)  # axes
    a.set_title("8. Ten times more data", fontsize=10)                                # title
    fig.suptitle("Day 196: mixup and CutMix against no augmentation and a 2-pixel shift, on MNIST digits", fontsize=12)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "mixup_cutmix_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # what one training step does
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 4.6)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.6); ax.axis("off")  # a blank canvas
    def box(x, y, t, c, w=2.5, h=1.1):                 # a labelled box, centred at (x, y)
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=c, ec="black"))   # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9)                        # its label
    def arrow(p, q):                                    # an arrow from p to q
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="->", lw=1.3))               # drawn
    box(1.5, 3.3, "a batch of digits\nand one-hot answers", "#e3f1dc", w=2.4); box(1.5, 1.2, "the same batch,\nshuffled (partners)", "#e3f1dc", w=2.4)  # inputs
    box(5.0, 3.3, "mixup: lam x A + (1 - lam) x B\nfor pixels AND answers", "#dbe8f5", w=3.2)  # mixup
    box(5.0, 1.2, "CutMix: a box of B pasted on A;\nanswers by the area each shows", "#f5dbdb", w=3.2)  # CutMix
    box(8.7, 2.25, "the CNN\n(Day 189's layers)", "#fff1cc", w=2.2)                   # the network
    box(12.0, 2.25, "cross-entropy against\nthe MIXED answer\n(soft_ce: p - t)", "#e8dff5", w=2.8, h=1.3)  # the loss
    arrow((2.7, 3.3), (3.4, 3.3)); arrow((2.7, 1.2), (3.4, 1.2)); arrow((2.7, 2.9), (3.4, 1.6)); arrow((2.7, 1.6), (3.4, 2.9))  # into both
    arrow((6.6, 3.1), (7.6, 2.5)); arrow((6.6, 1.4), (7.6, 2.0)); arrow((9.8, 2.25), (10.6, 2.25))  # one of them, then the loss
    ax.text(5.0, 4.3, "lam drawn from Beta(alpha, alpha) once per batch", ha="center", fontsize=9)  # where lam comes from
    ax.text(8.7, 0.3, "only training changes: the network is tested on ordinary digits", ha="center", fontsize=9)  # the point
    ax.set_title("Day 196: one training step with mixup or CutMix", fontsize=11)       # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "mixup_cutmix_diagram.png"), dpi=110); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    X, y, XA, yA, XR, yR = setup()                                                    # the digits
    ex, raw = demo_mixing(X, y)                                                       # section 1
    res, best = demo_choose(X, y, XA, yA)                                             # section 2
    nets, table, methods = demo_seeds(X, y, XR, yR, XA, yA, res, best)                # section 3
    rel = demo_calibration(nets, XR, yR, best)                                        # section 4
    occ = demo_occlusion(nets, XR, yR)                                                # section 5
    big = demo_more_data(X, y, XR, yR, XA, yA, best)                                  # section 6
    plot_results(ex, raw, res, best, table, methods, rel, occ, big); draw_diagram()   # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
