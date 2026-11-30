"""
Day 189: Object Detection -- What Is in the Picture, and Where

A classifier answers one question about a whole image: which class? A
detector answers two questions about every object in it: what is it, and
where is it? "Where" is a bounding box: the smallest axis-aligned rectangle
around the object, written as four numbers. A picture can hold any number of
objects, so a detector's output has no fixed size.

Today's data is built from real handwritten digits (MNIST): each 64 x 64
scene holds 1 to 4 digits at random sizes and places, plus loose stroke
fragments that are not digits, plus a little noise. Because we place the
digits ourselves, every box and every pixel's label is exact. The scenes
from MNIST's training digits are split into training and validation scenes;
the test digits are kept for Day 195, the week's build.

  1. the scenes: boxes, box formats, and what the data looks like
  2. one digit: one network says what it is and where (a box regressed)
  3. that network shown two digits at once: one answer for two objects
  4. many digits: a crop classifier slid over the scene at several sizes
  5. the convolution behind every network today: Day 136's, made faster

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 27 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
for w in ("week-20-generative-models-gans", "week-19-unsupervised-learning-ii"):  # the earlier weeks used today
    sys.path.insert(0, os.path.join(HERE, "..", w))     # put each on the import path
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day136_dcgan as d136                         # Day 136: Conv, Dense, Act, Net, pad2
    import day126_autoencoders as d126                  # Day 126: mnist (the cached loader) and Adam
Dense, Act, Net = d136.Dense, d136.Act, d136.Net        # Day 136's layers, unchanged

SIZE, INK = 64, 0.4                                     # scene height and width; a digit pixel counts as ink above 0.4
N_RANGE, S_RANGE = (1, 4), (20, 36)                     # digits per scene; side of the square each digit is resized to
CROP = 28                                               # the crop classifier's input size, as MNIST
SIDES = (16, 20, 24, 28, 32, 36, 40)                    # window sides (pixels) the sliding search tries
STEP = 4                                                # window step, in 28 x 28 crop pixels
THRESHOLDS = (0.5, 0.9, 0.99)                           # score thresholds for a window to count as a hit


# =============================================================================
# THE PARTS (copied unchanged into day189_exercise.py)
# =============================================================================
def interp_matrix(n_in, start, length, n_out):          # bilinear sampling of [start, start + length) on n_out points, as a matrix
    pos = start + (np.arange(n_out) + 0.5) * length / n_out - 0.5                     # where each output pixel's centre falls in the input
    ok = (pos >= -0.5) & (pos <= n_in - 0.5); pos = np.clip(pos, 0, n_in - 1)         # outside the input: a zero row
    lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, n_in - 1)                 # the two input pixels on either side
    f = (pos - lo).astype(np.float32); r = np.arange(n_out)                           # how far towards the upper one
    M = np.zeros((n_out, n_in), np.float32)                                           # one row per output pixel
    np.add.at(M, (r, lo), (1 - f) * ok); np.add.at(M, (r, hi), f * ok)                # the two weights; add.at sums them when lo == hi
    return M                                                                          # output = M @ input


def resize(img, h, w):                                  # the whole image to h x w (bilinear), one axis at a time
    return interp_matrix(img.shape[-2], 0, img.shape[-2], h) @ img @ interp_matrix(img.shape[-1], 0, img.shape[-1], w).T  # rows, then columns


def crop(img, x0, y0, side, out=CROP):                  # the square [x0, x0 + side) x [y0, y0 + side), resampled to out x out
    return interp_matrix(img.shape[0], y0, side, out) @ img @ interp_matrix(img.shape[1], x0, side, out).T  # zero outside the image


def tight_box(mask):                                    # the smallest box around the True pixels: [x1, y1, x2, y2], x2 and y2 one past the end
    r = np.where(mask.any(1))[0]; c = np.where(mask.any(0))[0]                        # rows and columns with ink
    return np.array([c[0], r[0], c[-1] + 1, r[-1] + 1])                               # pixel edges: width = x2 - x1


def cover(a, b):                                        # the share of the smaller box that the two boxes have in common
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))  # overlap width and height
    return iw * ih / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))  # over the smaller area


def make_scene(X, y, rng, size=SIZE, n_range=N_RANGE, s_range=S_RANGE, max_cover=0.1, clutter=2, noise=0.05):  # one scene and its answers
    img = np.zeros((size, size), np.float32)                                          # the picture
    sem = np.zeros((size, size), np.int8); inst = np.zeros((size, size), np.int16)    # each pixel's class (0 = background, d + 1 = digit d) and object number
    boxes, labels = [], []                                                            # one box and one digit per object
    n = rng.randint(n_range[0], n_range[1] + 1)                                       # how many digits this scene gets
    for _ in range(50 * n):                                                           # tries: a digit that overlaps too much is drawn again
        if len(boxes) == n:                                                           # all placed
            break                                                                     # stop trying
        i = rng.randint(len(X)); s = rng.randint(s_range[0], s_range[1] + 1)          # which digit image, and its size
        d = resize(X[i].reshape(28, 28), s, s); x0, y0 = rng.randint(0, size - s + 1, 2)  # resized, and where its square goes
        m = d > INK; b = tight_box(m) + [x0, y0, x0, y0]                              # its ink, and the box around the ink, in scene pixels
        if any(cover(b, o) > max_cover for o in boxes):                               # overlaps an earlier digit too much
            continue                                                                  # draw again
        reg = (slice(y0, y0 + s), slice(x0, x0 + s))                                  # the square it occupies
        img[reg] = np.maximum(img[reg], d)                                            # ink adds as the brighter of the two
        sem[reg][m] = y[i] + 1; inst[reg][m] = len(boxes) + 1                         # its pixels' class and object number (later digits on top)
        boxes.append(b); labels.append(y[i])                                          # its answers
    for _ in range(clutter):                                                          # stroke fragments: ink that is not a digit
        for _ in range(20):                                                           # tries
            i = rng.randint(len(X)); c = rng.randint(8, 13); r0, c0 = rng.randint(0, 28 - c + 1, 2)  # a c x c piece of a random digit
            frag = X[i].reshape(28, 28)[r0:r0 + c, c0:c0 + c]; x0, y0 = rng.randint(0, size - c + 1, 2)  # the piece, and where it goes
            if frag.max() > INK and not any(cover(np.array([x0, y0, x0 + c, y0 + c]), o) > 0 for o in boxes):  # has ink; touches no digit's box
                img[y0:y0 + c, x0:x0 + c] = np.maximum(img[y0:y0 + c, x0:x0 + c], frag); break  # pasted; next fragment
    img = np.clip(img + noise * rng.randn(size, size).astype(np.float32), 0, 1)       # a little noise, kept in [0, 1]
    return img, np.array(boxes).reshape(-1, 4), np.array(labels, int), sem, inst      # picture, boxes, digits, class map, object map


def make_scenes(X, y, n, seed, **kw):                   # n scenes from one seed; kw passes make_scene's settings
    rng = np.random.RandomState(seed); out = [make_scene(X, y, rng, **kw) for _ in range(n)]  # one generator for the whole set
    return dict(img=np.stack([o[0] for o in out])[:, None], boxes=[o[1] for o in out], labels=[o[2] for o in out],  # images as (n, 1, 64, 64)
                sem=np.stack([o[3] for o in out]), inst=np.stack([o[4] for o in out]))  # class maps and object maps


def split_digits():                                     # MNIST's digits: 50,000 for training scenes, 10,000 for validation, the test 10,000 kept back
    X, y = d126.mnist()                                                               # 70,000 images; the last 10,000 are MNIST's test set
    return (X[:50000], y[:50000]), (X[50000:60000], y[50000:60000]), (X[60000:], y[60000:])  # three disjoint sets of digits


def xyxy_to_cxcywh(b):                                  # corners [x1, y1, x2, y2] -> centre and size [cx, cy, w, h]
    b = np.asarray(b, np.float32)                                                     # works on one box or many
    return np.stack([(b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2, b[..., 2] - b[..., 0], b[..., 3] - b[..., 1]], -1)  # the four numbers


def cxcywh_to_xyxy(b):                                  # centre and size -> corners
    b = np.asarray(b, np.float32)                                                     # one box or many
    return np.stack([b[..., 0] - b[..., 2] / 2, b[..., 1] - b[..., 3] / 2, b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2], -1)  # the four numbers


class FastConv(d136.Conv):                              # Day 136's Conv with the same answers, faster (section 5 times it)
    def __init__(self, cin, cout, k, s, p, rng, first=False):  # Day 136's arguments, plus first
        super().__init__(cin, cout, k, s, p, rng); self.first = first                 # Day 136's weights; first: no input-gradient needed

    def forward(self, X):                                                             # (m, Cin, H, W) -> (m, Cout, H', W')
        Xp = d136.pad2(X, self.p); m, C, H, W = Xp.shape; k, s = self.k, self.s       # padded input
        oh, ow = (H - k) // s + 1, (W - k) // s + 1                                   # output size
        v = np.lib.stride_tricks.sliding_window_view(Xp, (k, k), axis=(2, 3))[:, :, :s * oh:s, :s * ow:s]  # every k x k patch, as a view
        cols = v.transpose(0, 2, 3, 1, 4, 5).reshape(m * oh * ow, C * k * k)          # one copy into Day 136's row order
        self.cache = (X.shape, Xp.shape, cols, oh, ow)                                # kept for the backward pass
        Z = cols @ self.W.reshape(len(self.W), -1).T + self.b                         # one matrix product for every patch
        return Z.reshape(m, oh, ow, -1).transpose(0, 3, 1, 2)                         # (m, Cout, oh, ow)

    def backward(self, dZ):                                                           # dZ arrives already averaged over the batch
        xs, ps, cols, oh, ow = self.cache; F = len(self.W); k, s = self.k, self.s      # what forward kept
        dZm = dZ.transpose(0, 2, 3, 1).reshape(-1, F)                                 # (positions, Cout)
        self.grads = [((dZm.T @ cols).reshape(self.W.shape), dZm.sum(0))]             # dW and db, as Day 136
        if self.first:                                                                # the input is the image: nothing below to train
            return None                                                               # skip the costliest part
        m, C = ps[:2]; dX = np.zeros(ps, dZ.dtype)                                    # the padded input's gradient
        for i in range(k):                                                            # kernel row offset
            for j in range(k):                                                        # kernel column offset
                dX[:, :, i:i + s * oh:s, j:j + s * ow:s] += (dZm @ self.W[:, :, i, j]).reshape(m, oh, ow, C).transpose(0, 3, 1, 2)  # one small product per offset
        return dX[:, :, self.p:self.p + xs[2], self.p:self.p + xs[3]] if self.p else dX  # drop the padding


def softmax(L):                                         # rows of scores -> rows of probabilities
    e = np.exp(L - L.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)      # shifted first, so exp cannot overflow


def ce(L, y):                                           # cross-entropy of logits L against labels y, and d loss / d L
    P = softmax(L); n = len(y); loss = -np.log(P[np.arange(n), y] + 1e-12).mean()     # mean of -log p(true class)
    P[np.arange(n), y] -= 1; return float(loss), P / n                                # gradient p - onehot, averaged over the batch


def predict(net, X, batch=500):                         # the network's outputs, in batches
    return np.concatenate([net.forward(X[i:i + batch]) for i in range(0, len(X), batch)])  # stacked


def train(net, X, loss_fn, epochs, lr, batch, seed, watch=None):  # Adam over shuffled batches; loss_fn(outputs, indices) -> (loss, gradient)
    opt = d126.Adam(net.net, lr); rng = np.random.RandomState(seed); hist = []        # Day 126's Adam, on the network's (W, b) pairs
    for _ in range(epochs):                                                           # passes over the data
        o = rng.permutation(len(X))                                                   # a new order each pass
        for s in range(0, len(X), batch):                                             # each batch
            idx = o[s:s + batch]; _, d = loss_fn(net.forward(X[idx]), idx)            # forward, and the loss's gradient
            g, _ = net.backward(d); opt.step(net.net, g)                              # backward, and one Adam step
        if watch:                                                                     # measured after every pass, not only at the end
            hist.append(watch(net))                                                   # whatever watch returns
    return hist                                                                       # one entry per pass


def window_label(boxes, labels, x0, y0, side):          # what a square window shows: a digit, background (10), or unclear (-1)
    lab, loose = -1, False                                                            # nothing yet
    for b, l in zip(boxes, labels):                                                   # each digit in the scene
        cx, cy = (b[0] + b[2]) / 2 - x0, (b[1] + b[3]) / 2 - y0                       # its centre, inside the window's frame
        r = max(b[2] - b[0], b[3] - b[1]) / side                                      # its longer side, as a share of the window
        off = max(abs(cx / side - 0.5), abs(cy / side - 0.5))                         # how far its centre is from the window's centre
        if off <= 0.15 and 0.55 <= r <= 0.95:                                         # centred, and filling the window well
            lab = l if lab == -1 else -2                                              # two such digits: unclear
        if off <= 0.3 and 0.4 <= r <= 1.1:                                            # nearly so
            loose = True                                                              # then it is not background either
    if lab >= 0:                                                                      # exactly one digit fits
        return lab                                                                    # that digit
    return 10 if not loose else -1                                                    # nothing near: background; otherwise unclear


def crop_examples(D, per_scene, seed):                  # training crops: one per digit (jittered) plus per_scene background crops per scene
    rng = np.random.RandomState(seed); Xc, yc = [], []                                # reproducible
    for img, bx, lb in zip(D["img"][:, 0], D["boxes"], D["labels"]):                  # each scene
        for b in bx:                                                                  # each digit: a window around it, a little off
            side = max(b[2] - b[0], b[3] - b[1]) * rng.uniform(1.1, 1.7)              # a bit larger than the digit
            cx = (b[0] + b[2]) / 2 + rng.uniform(-0.12, 0.12) * side                  # its centre, nudged sideways
            cy = (b[1] + b[3]) / 2 + rng.uniform(-0.12, 0.12) * side                  # and up or down
            x0, y0 = cx - side / 2, cy - side / 2; lab = window_label(bx, lb, x0, y0, side)  # the window, labelled by the rule
            if lab >= 0:                                                              # a clear answer
                Xc.append(crop(img, x0, y0, side)); yc.append(lab)                    # kept
        k = 0                                                                         # background crops found so far
        for _ in range(20 * per_scene):                                               # tries
            if k == per_scene:                                                        # enough
                break                                                                 # next scene
            side = rng.uniform(16, 44); x0, y0 = rng.uniform(-side / 3, SIZE - 2 * side / 3, 2)  # a random window, possibly past the edge
            if window_label(bx, lb, x0, y0, side) == 10:                              # clearly background
                Xc.append(crop(img, x0, y0, side)); yc.append(10); k += 1             # kept
    return np.array(Xc, np.float32)[:, None], np.array(yc)                            # (n, 1, 28, 28) and labels 0..10


def cropnet(seed):                                      # a small classifier for 28 x 28 crops: 10 digits + background
    r = np.random.RandomState(seed)                                                   # its own random weights
    return Net([FastConv(1, 16, 4, 2, 1, r, True), Act("relu"), FastConv(16, 32, 4, 2, 1, r), Act("relu"),  # 28 -> 14 -> 7
                Act((-1, 32 * 49)), Dense(32 * 49, 64, r), Act("relu"), Dense(64, 11, r)])  # flatten, then 11 scores


def windows(img, sides=SIDES, step=STEP):               # every square window at every side, resampled to 28 x 28, and its box
    wins, boxes = [], []                                                              # collected over sides
    for s in sides:                                                                   # one window side at a time
        f = CROP / s; n = int(round(SIZE * f)); sc = resize(img, n, n)                # scale the scene so a side-s window becomes 28 pixels
        v = np.lib.stride_tricks.sliding_window_view(sc, (CROP, CROP))[::step, ::step]  # every 28 x 28 window, stepping by step
        gy, gx = np.mgrid[0:v.shape[0], 0:v.shape[1]]                                 # each window's grid position
        x0 = gx.ravel() * step / f; y0 = gy.ravel() * step / f                        # its corner, back in scene pixels
        wins.append(v.reshape(-1, CROP, CROP)); boxes.append(np.stack([x0, y0, x0 + s, y0 + s], 1))  # crops and boxes
    return np.concatenate(wins)[:, None], np.concatenate(boxes).astype(np.float32)   # (n, 1, 28, 28) and (n, 4)


def detect_windows(net, img, thr=0.5):                  # windows whose best digit score passes thr: boxes, digits, scores, and how many windows were tried
    W, B = windows(img); P = softmax(predict(net, W, 2000))                           # every window, classified
    c = P[:, :10].argmax(1); sc = P[np.arange(len(P)), c]; keep = sc > thr            # its best digit and that digit's probability
    return B[keep], c[keep], sc[keep], len(W)                                         # the hits


# =============================================================================
# THE DEMONSTRATIONS (lesson only)
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)  # printed


def locnet(seed):                                       # one network, two answers: 10 digit scores and 4 box numbers
    r = np.random.RandomState(seed)                                                   # its own random weights
    return Net([FastConv(1, 8, 4, 2, 1, r, True), Act("relu"), FastConv(8, 16, 4, 2, 1, r), Act("relu"),  # 64 -> 32 -> 16
                FastConv(16, 32, 4, 2, 1, r), Act("relu"), FastConv(32, 32, 3, 1, 1, r), Act("relu"),  # -> 8, then one more 3 x 3 layer
                Act((-1, 32 * 64)), Dense(32 * 64, 128, r), Act("relu"), Dense(128, 14, r)])  # flatten, then 14 numbers


def demo_scenes(tr, va):                                # section 1
    head("1. The scenes: real digits, placed by us, so every box is exact")             # banner
    t = time.time(); Str = make_scenes(*tr, 4000, 3); Sva = make_scenes(*va, 500, 4)  # training and validation scenes
    print(f"4,000 training scenes (from MNIST training digits 0-49,999) and 500 validation scenes "
          f"(digits 50,000-59,999) in {time.time() - t:.1f} s")                       # what was made
    cnt = np.bincount([len(b) for b in Str["boxes"]], minlength=5)                    # digits per scene
    print(f"digits per training scene: 1: {cnt[1]}, 2: {cnt[2]}, 3: {cnt[3]}, 4: {cnt[4]} (asked for 1-4 at random)")  # counts
    B = np.concatenate(Str["boxes"]); w, h = B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]      # every box's width and height
    print(f"box width  (pixels): min {w.min()}, median {np.median(w):.0f}, max {w.max()}")  # widths
    print(f"box height (pixels): min {h.min()}, median {np.median(h):.0f}, max {h.max()}  (digits are taller than wide)")  # heights
    print(f"share of pixels that belong to a digit: {(Str['sem'] > 0).mean():.3f}; "
          f"the rest is background, stroke fragments and noise")                     # how sparse objects are
    b = Str["boxes"][0][0]; c = xyxy_to_cxcywh(b)                                     # one box, two ways
    print(f"scene 0's first box as corners [x1, y1, x2, y2] = {b.tolist()}; as centre and size [cx, cy, w, h] = {c.tolist()}; "
          f"back to corners {cxcywh_to_xyxy(c).tolist()}")                            # the round trip
    big = np.concatenate([xyxy_to_cxcywh(x) for x in Str["boxes"]])                    # every box converted
    back = np.abs(cxcywh_to_xyxy(big) - B).max()                                      # and back
    print(f"round trip over all {len(B):,} boxes: largest change {back}")             # exact
    return Str, Sva                                                                   # for section 4


def demo_one(tr, va):                                   # sections 2 and 3
    head("2. One digit per scene: what it is AND where it is, from one network")       # banner
    S1 = make_scenes(*tr, 10000, 1, n_range=(1, 1)); V1 = make_scenes(*va, 2000, 2, n_range=(1, 1))  # one digit each
    ytr = np.concatenate(S1["labels"]); yva = np.concatenate(V1["labels"])            # their digits
    Btr = xyxy_to_cxcywh(np.concatenate(S1["boxes"])) / SIZE                          # training boxes as centre and size, scaled to [0, 1]
    Bva = np.concatenate(V1["boxes"]).astype(np.float32)                              # validation boxes as corners, in pixels
    mean_box = cxcywh_to_xyxy(Btr.mean(0) * SIZE)                                     # the average training box
    print(f"10,000 training scenes, 2,000 validation scenes, one digit each")         # data
    print(f"no-skill answer, the average training box for every scene: mean corner error {np.abs(Bva - mean_box).mean():.2f} pixels")  # baseline

    def make_loss(wc, wb):                              # cross-entropy for the digit, wb x L1 for the box
        def f(out, idx):                                # outputs of one batch, and which rows they are
            lc, dc = ce(out[:, :10], ytr[idx]); diff = out[:, 10:] - Btr[idx]         # the two parts
            d = np.zeros_like(out); d[:, :10] = wc * dc                               # digit gradient
            d[:, 10:] = wb * np.sign(diff) / (len(idx) * 4)                           # L1's gradient is the sign, averaged over rows and the 4 numbers
            return wc * lc + wb * np.abs(diff).mean(), d                              # loss and gradient
        return f                                                                      # the loss function

    def watch(net):                                     # validation accuracy and box error after each pass
        O = predict(net, V1["img"]); acc = (O[:, :10].argmax(1) == yva).mean()        # digits
        err = np.abs(cxcywh_to_xyxy(O[:, 10:] * SIZE) - Bva).mean()                   # boxes: mean distance of the four edges, in pixels
        return float(acc), float(err)                                                 # both

    runs = {}                                                                         # results by name
    for name, wc, wb in (("digit + box", 1, 1), ("digit only", 1, 0)):                # with and without the box loss
        t = time.time(); net = locnet(0); hist = train(net, S1["img"], make_loss(wc, wb), 12, 2e-3, 64, 0, watch)  # 12 passes
        runs[name] = (net, hist)                                                      # kept
        print(f"{name}: trained 12 passes in {time.time() - t:.0f} s; validation after each pass:")  # header
        print("  accuracy  " + " ".join(f"{a:.3f}" for a, _ in hist))                 # the trajectory
        if wb:                                                                        # the box was trained
            print("  box error " + " ".join(f"{e:.2f}" for _, e in hist) + "  (pixels)")  # its trajectory
    net = runs["digit + box"][0]; O = predict(net, V1["img"])                         # the two-answer network
    P = cxcywh_to_xyxy(O[:, 10:] * SIZE); err = np.abs(P - Bva).mean(1)               # each scene's box error
    sz = (Bva[:, 3] - Bva[:, 1]); small = sz < np.median(sz)                          # digit height, split at the median
    print(f"box error by digit height: below the median ({np.median(sz):.0f} px) {err[small].mean():.2f}, "
          f"at or above {err[~small].mean():.2f} pixels")                             # size and error

    head("3. The same network shown two digits at once")                              # banner
    V2 = make_scenes(*va, 1000, 7, n_range=(2, 2))                                    # two digits each
    O2 = predict(net, V2["img"]); P2 = xyxy_to_cxcywh(cxcywh_to_xyxy(O2[:, 10:] * SIZE))  # its one answer per scene
    C = np.stack([xyxy_to_cxcywh(b)[:, :2] for b in V2["boxes"]])                      # the two true centres, (1000, 2, 2)
    dn = np.linalg.norm(P2[:, None, :2] - C, axis=2).min(1)                           # distance to the nearer true centre
    dm = np.linalg.norm(P2[:, :2] - C.mean(1), axis=1)                                # distance to the point halfway between them
    sep = np.linalg.norm(C[:, 0] - C[:, 1], axis=1)                                   # how far apart the two digits are
    hit = np.mean([o in l for o, l in zip(O2[:, :10].argmax(1), V2["labels"])])       # its digit is one of the two
    print(f"1,000 scenes with two digits (centres {np.median(sep):.0f} pixels apart, median):")  # data
    print(f"  predicted centre to the nearer digit's centre: median {np.median(dn):.1f} pixels")  # near a digit?
    print(f"  predicted centre to the midpoint between them:  median {np.median(dm):.1f} pixels")  # or between?
    print(f"  scenes where its centre is closer to the midpoint than to either digit: {np.mean(dm < dn):.3f}")  # share
    print(f"  its digit is one of the two present: {hit:.3f}")                        # what it says
    print(f"  predicted box area / mean true box area: median "
          f"{np.median(P2[:, 2] * P2[:, 3] / np.array([np.mean((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])) for b in V2['boxes']])):.2f}")  # size
    return runs, V1, V2, O2                                                           # for the figure


def demo_windows(Str, Sva):                             # section 4
    head("4. Many digits: a crop classifier slid over the scene at seven sizes")      # banner
    t = time.time(); Xc, yc = crop_examples(Str, 3, 5); Xv, yv = crop_examples(Sva, 3, 6)  # crops from the scenes
    print(f"crops: {len(Xc):,} for training ({(yc < 10).sum():,} digits, {(yc == 10).sum():,} background), "
          f"{len(Xv):,} for validation, in {time.time() - t:.1f} s")                  # counts
    net = cropnet(0); t = time.time()                                                 # the classifier
    hist = train(net, Xc, lambda out, idx: ce(out, yc[idx]), 8, 2e-3, 64, 0,          # 8 passes
                 lambda n: float((predict(n, Xv).argmax(1) == yv).mean()))            # validation accuracy each pass
    print(f"trained 8 passes in {time.time() - t:.0f} s; crop accuracy (11 classes) after each pass: "
          + " ".join(f"{a:.3f}" for a in hist))                                      # trajectory
    W, B = windows(Sva["img"][0, 0])                                                  # one scene's windows
    per = [len(windows(np.zeros((SIZE, SIZE), np.float32), (s,))[1]) for s in SIDES]  # windows per side
    print(f"windows per scene: {len(W):,} = " + " + ".join(f"{p} (side {s})" for p, s in zip(per, SIDES)))  # the count
    res = {}                                                                          # per threshold
    for thr in THRESHOLDS:                                                            # each score threshold
        t = time.time(); tot = found = dup = false = hits = 0                         # counters
        for img, bx, lb in zip(Sva["img"][:200, 0], Sva["boxes"][:200], Sva["labels"][:200]):  # 200 validation scenes
            Bh, c, _, _ = detect_windows(net, img, thr); hits += len(Bh)              # the hits
            cx, cy = (Bh[:, 0] + Bh[:, 2]) / 2, (Bh[:, 1] + Bh[:, 3]) / 2; used = np.zeros(len(Bh), bool)  # their centres
            for b, l in zip(bx, lb):                                                  # each true digit
                on = (cx >= b[0]) & (cx < b[2]) & (cy >= b[1]) & (cy < b[3]) & (c == l)  # hits centred on it, with its digit
                used |= on; tot += 1; found += on.any(); dup += on.sum()              # counted
            false += (~used).sum()                                                    # hits on no digit, or the wrong digit
        ms = (time.time() - t) / 200 * 1000                                           # time per scene
        res[thr] = (found / tot, dup / tot, false / 200, hits / 200, ms)              # kept
        print(f"score > {thr}: digits found {found / tot:.3f}; correct hits per digit {dup / tot:.1f}; "
              f"other hits per scene {false / 200:.1f}; {ms:.0f} ms per scene")       # one line
    print("A digit is 'found' if at least one hit is centred inside its box with the right digit. Each digit "
          "draws many overlapping hits, and the other hits do not vanish even at 0.99: Day 190's IoU and "
          "non-max suppression turn this into one box per digit.")                    # what it means
    return net, res                                                                   # for the figure


def demo_speed():                                       # section 5
    head("5. The convolution behind every network today: Day 136's, made faster")       # banner
    r = np.random.RandomState(0); X = r.rand(64, 16, 32, 32).astype(np.float32)       # a batch shaped like locnet's second layer, with 16 channels
    dZ = r.randn(64, 32, 16, 16).astype(np.float32)                                   # a gradient for its output
    old = d136.Conv(16, 32, 4, 2, 1, r); new = FastConv(16, 32, 4, 2, 1, r); new.W[...] = old.W  # the same weights in both
    print(f"same answers: outputs differ by {np.abs(old.forward(X) - new.forward(X)).max():.1e}, "
          f"input-gradients by {np.abs(old.backward(dZ) - new.backward(dZ)).max():.1e}, "
          f"weight-gradients by {np.abs(old.grads[0][0] - new.grads[0][0]).max():.1e}")  # checked first
    res = {}                                                                          # median milliseconds
    for name, L in (("Day 136's Conv", old), ("FastConv", new)):                     # both layers
        for part in ("forward", "backward"):                                          # both passes
            ts = []                                                                   # repeated timings
            for _ in range(7):                                                        # seven runs
                L.forward(X); t = time.perf_counter()                                 # forward first, so backward has its cache
                L.forward(X) if part == "forward" else L.backward(dZ); ts.append(time.perf_counter() - t)  # the timed part
            res[(name, part)] = np.median(ts) * 1000                                  # median
        print(f"{name:15s} on a batch of 64 (16 -> 32 channels, 32 x 32 -> 16 x 16): forward {res[(name, 'forward')]:.1f} ms, "
              f"backward {res[(name, 'backward')]:.1f} ms")                           # one line
    ta = res[("Day 136's Conv", "forward")] + res[("Day 136's Conv", "backward")]     # forward + backward, old
    tb = res[("FastConv", "forward")] + res[("FastConv", "backward")]                 # and new
    print(f"FastConv is {ta / tb:.1f}x faster for a forward and backward pass. A first draft of "
          "today's script used Day 136's Conv with twice as many channels; it was too slow to train on 10,000 scenes "
          "in reasonable time, which is why every network here is narrower and uses FastConv.")  # why it matters
    return res                                                                        # for the record


def draw_boxes(a, img, boxes, labels=None, color="#e8a33d", lw=1.4):  # one scene with its boxes
    a.imshow(img, cmap="gray", vmin=0, vmax=1)                                        # the picture
    for i, b in enumerate(boxes):                                                     # each box
        a.add_patch(__import__("matplotlib").patches.Rectangle((b[0] - 0.5, b[1] - 0.5), b[2] - b[0], b[3] - b[1], fill=False, ec=color, lw=lw))  # pixel edges
        if labels is not None:                                                        # its digit
            a.text(b[0] - 0.5, b[1] - 1.5, str(labels[i]), color=color, fontsize=8, va="bottom")  # above the box
    a.set_xlim(-0.5, img.shape[1] - 0.5); a.set_ylim(img.shape[0] - 0.5, -0.5)          # the picture's own frame, even if a box strays outside
    a.set_xticks([]); a.set_yticks([])                                                # no ticks


def plot_results(Str, runs, V2, O2, cnet, Sva, res):    # six panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig = plt.figure(figsize=(17, 9.4)); gs = fig.add_gridspec(2, 4, hspace=0.32, wspace=0.28)  # a 2 x 4 grid of cells
    def group(cell, rows, cols, title):                 # a titled cell holding a small grid of images
        a = fig.add_subplot(cell); a.axis("off"); a.set_title(title, fontsize=10, pad=14)  # an empty axis that carries the title
        return cell.subgridspec(rows, cols, wspace=0.08, hspace=0.12)                 # the image slots inside it
    sub = group(gs[0, 0], 2, 2, "1. Training scenes with their true boxes")          # panel 1: four scenes
    for k in range(4):                                                                # each
        a = fig.add_subplot(sub[k // 2, k % 2]); draw_boxes(a, Str["img"][k, 0], Str["boxes"][k], Str["labels"][k])  # with true boxes
    a = fig.add_subplot(gs[0, 1]); ep = np.arange(1, 13)                              # panel 2: trajectories
    for name, c in (("digit + box", "#4a7bb7"), ("digit only", "#dd8452")):          # each run
        a.plot(ep, [h[0] for h in runs[name][1]], "o-", color=c, label=f"accuracy, {name}")  # accuracy
    a2 = a.twinx(); a2.plot(ep, [h[1] for h in runs["digit + box"][1]], "s--", color="#55a868", label="box error (right axis)")  # box error
    a.set_xlabel("pass over the training scenes"); a.set_ylabel("validation accuracy"); a2.set_ylabel("mean corner error (pixels)")  # axes
    a.set_xticks(ep)                                                                  # one tick per pass
    a.legend(loc="lower right", fontsize=8); a2.legend(loc="center right", fontsize=8)  # legends
    a.set_title("2. One digit: what and where, during training", fontsize=10)         # title
    sub = group(gs[0, 2], 2, 2, "3. One-object network on two digits\n(green: true; red: its one answer)")  # panel 3
    for k in range(4):                                                                # four two-digit scenes
        a = fig.add_subplot(sub[k // 2, k % 2]); draw_boxes(a, V2["img"][k, 0], V2["boxes"][k], V2["labels"][k], "#55a868")  # true boxes
        draw_boxes(a, V2["img"][k, 0], cxcywh_to_xyxy(O2[k:k + 1, 10:] * SIZE), [int(O2[k, :10].argmax())], "#e8463d")  # its one box
    a = fig.add_subplot(gs[0, 3]); x = np.arange(len(THRESHOLDS))                     # panel 5: hits per digit and other hits
    a.bar(x - 0.2, [res[t][1] for t in THRESHOLDS], 0.4, color="#4a7bb7", label="correct hits per digit")  # duplicates
    a.bar(x + 0.2, [res[t][2] for t in THRESHOLDS], 0.4, color="#c44e52", label="other hits per scene")  # false hits
    a.set_xticks(x); a.set_xticklabels([f"> {t}" for t in THRESHOLDS]); a.set_xlabel("score threshold"); a.legend(fontsize=8)  # axes
    a.set_title("5. Duplicates and false hits (200 scenes)", fontsize=10)             # title
    sub = group(gs[1, 0:3], 1, 3, "4. Sliding windows on one validation scene: every window that passes the threshold")  # panel 4
    for k, thr in enumerate(THRESHOLDS):                                              # one scene, three thresholds
        a = fig.add_subplot(sub[0, k]); Bh, c, _, _ = detect_windows(cnet, Sva["img"][1, 0], thr)  # its hits
        draw_boxes(a, Sva["img"][1, 0], Bh, None, "#e8463d", 0.6); a.set_title(f"score > {thr}: {len(Bh)} hits", fontsize=9)  # drawn
    a = fig.add_subplot(gs[1, 3])                                                     # panel 6: found share
    a.plot([str(t) for t in THRESHOLDS], [res[t][0] for t in THRESHOLDS], "o-", color="#55a868")  # recall
    a.set_ylim(0.8, 1.0); a.set_xlabel("score threshold"); a.set_ylabel("share of digits found")  # axes
    a.set_title("6. Digits with at least one correct hit", fontsize=10)               # title
    fig.suptitle("Day 189: object detection -- what and where, on scenes of real MNIST digits", fontsize=12)  # title
    fig.savefig(os.path.join(HERE, "detection_results.png"), dpi=120, bbox_inches="tight"); plt.close(fig)  # saved


def draw_diagram():                                     # classification, localisation, detection
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 4.8)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.8); ax.axis("off")  # a blank canvas
    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label
    def arrow(x0, y0, x1, y1):                          # an arrow
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3))  # drawn
    box(0.2, 3.2, 2.6, 1.2, "classification\nimage -> one class", "#dbe8f5")          # task 1
    box(0.2, 1.8, 2.6, 1.2, "localisation\nimage -> class + 1 box", "#fff1cc")        # task 2
    box(0.2, 0.4, 2.6, 1.2, "detection\nimage -> any number\nof (class, box)", "#f5dbdb")  # task 3
    box(3.8, 0.4, 2.8, 1.2, "sliding windows:\ncrops at 7 sizes,\n~1,100 per scene", "#e3f1dc")  # step 1
    box(7.4, 0.4, 2.6, 1.2, "crop classifier:\n10 digits or\nbackground", "#dbe8f5")  # step 2
    box(10.8, 0.4, 2.8, 1.2, "many overlapping hits\n-> Day 190: IoU, NMS\n-> Day 191: one pass", "#fff1cc")  # step 3
    box(3.8, 2.4, 4.6, 1.4, "a box: [x1, y1, x2, y2] (corners)\nor [cx, cy, w, h] (centre and size)\nx2 = one past the last ink column", "#e3f1dc")  # box formats
    arrow(2.8, 1.0, 3.8, 1.0); arrow(6.6, 1.0, 7.4, 1.0); arrow(10.0, 1.0, 10.8, 1.0)  # the pipeline
    arrow(2.8, 2.4, 3.8, 2.9)                                                         # localisation to box formats
    ax.set_title("Day 189: from 'which class?' to 'which objects, and where?'", fontsize=11)  # title
    fig.savefig(os.path.join(HERE, "detection_diagram.png"), dpi=130, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    tr, va, _ = split_digits()                                                        # the test digits are not touched today
    Str, Sva = demo_scenes(tr, va)                                                    # section 1
    runs, V1, V2, O2 = demo_one(tr, va)                                               # sections 2 and 3
    cnet, res = demo_windows(Str, Sva)                                                # section 4
    demo_speed()                                                                      # section 5
    plot_results(Str, runs, V2, O2, cnet, Sva, res); draw_diagram()                   # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
