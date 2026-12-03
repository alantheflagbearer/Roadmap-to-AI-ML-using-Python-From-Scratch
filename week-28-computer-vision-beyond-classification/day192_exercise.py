"""
Day 192 Exercise -- Semantic Segmentation

The fourth of Week 28's parts for Day 195's build: a class for every pixel
(0 = background, d + 1 = digit d), a fully convolutional network that
predicts it in one pass, and the scores that judge it.

    Upsample(n_in, n_out)           a fixed bilinear resize, as a layer (forward and backward)
    fcn_net(seed)                   stride-2 convolutions to an 8 x 8 x 11 map, upsampled to 64 x 64
    class_weights(sem)              1 / sqrt(class share), so the average pixel weighs 1
    pixel_ce(out, sem, w)           cross-entropy at every pixel, optionally weighted by class
    segment(net, X)                 the class map: the best class at every pixel
    confusion(pred, sem)            the 11 x 11 table of true against predicted pixels
    seg_metrics(C)                  pixel accuracy, IoU per class, mean IoU

Imports Day 189's exercise (which imports Days 126 and 136).
Checked by hand: a 2 x 2 upsampled, the backward pass as a transpose,
a small confusion table and its IoUs, two class weights, the loss's
gradient against finite differences, and the network's shape.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 28 use
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Day 189 lives here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day189_exercise as d189                      # Day 189: FastConv, layers, interp_matrix, predict

FastConv, Act, Net, Dense = d189.FastConv, d189.Act, d189.Net, d189.Dense  # the layers
NC = 11                                                 # classes: 0 = background, d + 1 = digit d


class Upsample:                                         # a fixed bilinear resize from n_in x n_in to n_out x n_out, as a layer
    def __init__(self, n_in, n_out):                                                  # sizes in and out
        self.U = d189.interp_matrix(n_in, 0, n_in, n_out)                             # Day 189's bilinear matrix, (n_out, n_in)

    def params(self):                                                                 # nothing to learn
        return []                                                                     # no (W, b) pairs

    def forward(self, X):                                                             # (m, C, n_in, n_in) -> (m, C, n_out, n_out)
        return self.U @ X @ self.U.T                                                  # rows, then columns

    def backward(self, dY):                                                           # the transpose of a linear map
        return self.U.T @ dY @ self.U                                                 # back to (m, C, n_in, n_in)


def fcn_net(seed, c=(16, 32, 64)):                      # 64 x 64 scene -> 11 class scores for every pixel
    r = np.random.RandomState(seed)                                                   # the weights' start
    return Net([FastConv(1, c[0], 4, 2, 1, r, True), Act("relu"),                     # 64 -> 32; the image needs no gradient
                FastConv(c[0], c[1], 4, 2, 1, r), Act("relu"),                        # 32 -> 16
                FastConv(c[1], c[2], 4, 2, 1, r), Act("relu"),                        # 16 -> 8
                FastConv(c[2], c[2], 3, 1, 1, r), Act("relu"),                        # each position looks at its neighbours
                FastConv(c[2], NC, 1, 1, 0, r), Upsample(8, 64)])                     # 11 scores on the 8 x 8 grid, then resized to 64 x 64


def class_weights(sem):                                 # one weight per class: 1 / sqrt(its share of pixels), averaging 1 over pixels
    f = np.bincount(sem.reshape(-1).astype(int), minlength=NC) / sem.size             # each class's share of the pixels
    w = np.maximum(f, 1e-12) ** -0.5                                                  # rarer classes weigh more (square root: a softer push); absent ones never count
    return (w / (w * f).sum()).astype(np.float32)                                     # scaled so the average pixel weighs 1


def pixel_ce(out, sem, w=None):                         # cross-entropy over every pixel (optionally weighted by class), and its gradient
    m = len(out); L = out.transpose(0, 2, 3, 1).reshape(-1, NC); y = sem.reshape(-1).astype(int)  # one row of 11 scores per pixel
    L = L - L.max(1, keepdims=True); P = np.exp(L); P /= P.sum(1, keepdims=True)       # softmax, shifted so exp cannot overflow
    wt = np.ones(len(y), np.float32) if w is None else w[y]                           # each pixel's weight, from its true class
    loss = -(wt * np.log(P[np.arange(len(y)), y] + 1e-12)).sum() / wt.sum()          # weighted average of -log p(true class)
    P[np.arange(len(y)), y] -= 1; G = P * wt[:, None] / wt.sum()                      # its gradient: (p - onehot) x weight / total weight
    return loss, G.reshape(m, out.shape[2], out.shape[3], NC).transpose(0, 3, 1, 2).astype(np.float32)  # back to (m, 11, H, W)


def segment(net, X, batch=100):                         # scenes -> class maps (the best-scoring class at every pixel)
    return d189.predict(net, X, batch).argmax(1)                                      # (n, 64, 64)


def confusion(pred, sem):                               # an 11 x 11 table: row = true class, column = predicted class, counting pixels
    return np.bincount(sem.reshape(-1).astype(int) * NC + pred.reshape(-1), minlength=NC * NC).reshape(NC, NC)  # pairs counted at once


def seg_metrics(C):                                     # from a confusion table: pixel accuracy, IoU per class, and their mean
    inter = np.diag(C); union = C.sum(0) + C.sum(1) - inter                           # per class: pixels right; pixels in either map
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)                   # IoU per class (undefined if the class never appears)
    return inter.sum() / C.sum(), iou, float(np.nanmean(iou))                         # accuracy, per class, mean IoU


def hand_check():                                       # small cases worked out on paper
    up = Upsample(2, 4); X = np.array([[[[0, 1], [2, 3]]]], np.float32)               # a 2 x 2 map
    print(f"upsample [[0, 1], [2, 3]] to 4 x 4, first row: {up.forward(X)[0, 0, 0].tolist()} "
          f"(by hand output centres fall at -0.25, 0.25, 0.75, 1.25 input pixels, clipped: 0, 0.25, 0.75, 1)")
    rng = np.random.RandomState(0); a = rng.randn(1, 2, 2, 2).astype(np.float32); b = rng.randn(1, 2, 4, 4).astype(np.float32)  # random pair
    print(f"<U a, b> = {(up.forward(a) * b).sum():.5f}, <a, U^T b> = {(a * up.backward(b)).sum():.5f} "
          f"(by hand equal: backward is the transpose of forward)")
    sem = np.array([[0, 0, 1], [1, 2, 2]]); pred = np.array([[0, 1, 1], [1, 2, 0]])  # truth and a guess, 6 pixels
    acc, iou, m = seg_metrics(confusion(pred, sem))                                   # scored
    print(f"pixel accuracy {acc:.4f}, IoU of classes 0, 1, 2: {[round(float(v), 4) for v in iou[:3]]}, mean IoU {m:.4f} "
          f"(by hand 4/6 = 0.6667; 1/3, 2/3, 1/2; mean 0.5: classes that never appear are left out)")
    w = class_weights(np.array([0, 0, 0, 1]))                                         # shares 0.75 and 0.25
    print(f"class weights for shares 0.75 and 0.25: {w[0]:.4f}, {w[1]:.4f} (by hand 1/sqrt(0.75) = 1.1547 and 1/sqrt(0.25) = 2, "
          f"divided by 0.75 x 1.1547 + 0.25 x 2 = 1.3660: 0.8453 and 1.4641)")
    out = rng.randn(1, 11, 4, 4); s4 = rng.randint(0, 11, (1, 4, 4)); wt = rng.rand(11).astype(np.float32) + 0.5  # random case, float64 scores
    _, g = pixel_ce(out, s4, wt); worst = 0.0                                         # the analytic gradient
    for idx in [(0, 0, 0, 0), (0, 3, 1, 2), (0, 7, 3, 3), (0, 10, 2, 1)]:              # a few entries
        e = np.zeros_like(out); e[idx] = 1e-5                                         # a nudge
        num = (pixel_ce(out + e, s4, wt)[0] - pixel_ce(out - e, s4, wt)[0]) / 2e-5    # central difference
        worst = max(worst, abs(num - g[idx]) / max(1e-8, abs(num) + abs(g[idx])))    # relative error
    print(f"pixel_ce gradient against finite differences at 4 entries: largest relative error {worst:.1e} (by hand: near 0; "
          f"the gradient is stored in float32)")
    y = fcn_net(0).forward(np.zeros((2, 1, 64, 64), np.float32))                      # an untrained network
    print(f"fcn_net on 2 scenes: output shape {y.shape} (by hand 64 -> 8 -> upsampled 64, 11 classes: (2, 11, 64, 64))")


if __name__ == "__main__":  # the hand checks
    hand_check()            # run them
