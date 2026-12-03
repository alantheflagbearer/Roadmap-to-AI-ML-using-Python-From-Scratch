"""
Day 196 Exercise -- Mixup and CutMix

The first of Week 29's parts for Day 202's build: two ways of mixing a pair
of training images into one new picture with a mixed answer, the classic
shift for comparison, and what is needed to train and judge a network on
answers that are not one-hot.

    onehot(y, k)                    digits -> rows of zeros with a single 1
    soft_ce(L, T)                   cross-entropy against any target rows T (one-hot or mixed), and its gradient
    mixup(X, T, alpha, rng, lam)    blend two images pixel by pixel; their answers in the same proportion
    rand_box(H, W, lam, rng)        a random box covering about 1 - lam of the picture
    cutmix(X, T, alpha, rng, lam)   paste a box of one image onto another; answers by the area each shows
    shift(X, T, k, rng)             move each image by up to k pixels (the answer stays)
    digit_cnn(seed)                 Day 189's crop classifier, with 10 outputs
    train_aug(net, X, y, aug, epochs, lr, batch, seed, watch, every)   Adam with an augmentation on every batch
    ece(conf, ok, bins)             expected calibration error: how far confidence is from accuracy
    evaluate(net, X, y)             accuracy, mean negative log-likelihood, calibration error, mean confidence

Built on Day 189's layers and training pieces (Week 28). Checked by hand:
the soft cross-entropy's gradient against finite differences, a mixup of
an all-ones and an all-zeros image, a CutMix with a known box, a shift of
one pixel, and the calibration error of four predictions.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 28 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, os.path.join(HERE, "..", "week-28-computer-vision-beyond-classification"))  # Week 28's parts
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day189_exercise as d189                      # Day 189: FastConv, softmax, predict, split_digits, and Days 126 and 136
Dense, Act, Net = d189.Dense, d189.Act, d189.Net        # Day 136's layers, unchanged
Adam = d189.d126.Adam                                   # Day 126's Adam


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


def hand_check():                                       # small cases worked out on paper
    rng = np.random.RandomState(0); L = rng.randn(3, 4); T = np.array([[1, 0, 0, 0], [0, .5, .5, 0], [.2, 0, 0, .8]])  # logits; mixed targets
    _, g = soft_ce(L, T); num = np.zeros_like(L); e = 1e-6                            # the gradient, and a finite-difference copy
    for i in range(3):                                                                # each logit
        for k in range(4):                                                                # each class
            Lp = L.copy(); Lp[i, k] += e; Lm = L.copy(); Lm[i, k] -= e                # nudged up and down
            num[i, k] = (soft_ce(Lp, T)[0] - soft_ce(Lm, T)[0]) / (2 * e)             # the slope
    print(f"soft cross-entropy: largest gap between its gradient and finite differences {np.abs(g - num).max():.1e} (should be tiny)")
    X = np.stack([np.ones((1, 4, 4)), np.zeros((1, 4, 4))]); T = onehot(np.array([3, 7]))  # an all-ones '3' and an all-zeros '7'
    Xm, Tm = mixup(X, T, 1.0, np.random.RandomState(0), lam=0.7)                      # lam 0.7; seed 0 pairs each with the other (seed 1 pairs each with itself)
    a = int(np.argmax(Xm[:, 0, 0, 0]))                                                # the image that is mostly the '3'
    print(f"mixup, lam 0.7: pixels {sorted(Xm[:, 0, 0, 0].round(2).tolist())}, answers for '3' and '7' {[round(float(v), 2) for v in Tm[a, [3, 7]]]} "
          f"(by hand 0.7 x 1 + 0.3 x 0 = 0.7 and 0.3; answers 0.7, 0.3)")
    Xc, Tc = cutmix(X, T, 1.0, np.random.RandomState(0), lam=0.75, box=(0, 2, 0, 2))           # a 2 x 2 box pasted from the other image
    print(f"cutmix, 2 x 2 box on 4 x 4: ink pixels {[int(x.sum()) for x in Xc]}, answers {[[round(float(v), 2) for v in r] for r in Tc[:, [3, 7]]]} "
          f"(by hand the '3' loses 4 of 16 pixels and the '7' gains 4: 12 and 4; answers [0.75, 0.25] and [0.25, 0.75])")
    Z = np.zeros((1, 1, 5, 5)); Z[0, 0, 2, 2] = 1; out, _ = shift(Z, T[:1], 1, np.random.RandomState(3))  # one bright pixel, moved
    print(f"shift by up to 1: the pixel moved from (2, 2) to {tuple(int(v) for v in np.argwhere(out[0, 0])[0])} "
          f"(by hand any of the 9 cells (1-3, 1-3); still 1 pixel: {int(out.sum())})")
    conf = np.array([0.9, 0.9, 0.6, 0.6]); ok = np.array([True, False, True, True])   # two at 0.9 (one right), two at 0.6 (both right)
    print(f"calibration error of [0.9 right, 0.9 wrong, 0.6 right, 0.6 right]: {ece(conf, ok):.3f} "
          f"(by hand |0.9 - 0.5| x 0.5 + |0.6 - 1.0| x 0.5 = 0.400)")


if __name__ == "__main__":  # the hand checks
    hand_check()                                                                      # print them
