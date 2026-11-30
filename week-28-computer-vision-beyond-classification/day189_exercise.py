"""
Day 189 Exercise -- Scenes, Boxes and Sliding Windows

The first of Week 28's parts for Day 195's build: scenes of real MNIST
digits with exact boxes and pixel labels, two box formats, a faster
convolution, a training loop, and a crop classifier slid over a scene.

    interp_matrix(n_in, start, length, n_out), resize(img, h, w), crop(img, x0, y0, side)
    tight_box(mask), cover(a, b)          the box around ink; how much two boxes share
    make_scene(X, y, rng, ...), make_scenes(X, y, n, seed, ...)   picture, boxes, digits, class map, object map
    split_digits()                        MNIST digits: training, validation, and the test digits kept back
    xyxy_to_cxcywh(b), cxcywh_to_xyxy(b)  corners <-> centre and size
    FastConv(cin, cout, k, s, p, rng, first)   Day 136's Conv, same answers, faster
    softmax(L), ce(L, y), predict(net, X), train(net, X, loss_fn, epochs, lr, batch, seed, watch)
    window_label, crop_examples, cropnet  crops labelled 0-9 or 10 (background), and their classifier
    windows(img), detect_windows(net, img, thr)   every window at 7 sizes; the ones that score above thr

Built on Day 136's layers and Day 126's MNIST loader and Adam. Checked by
hand: resizing and cropping a small array, a box around ink, box formats,
one scene's answers, FastConv against Day 136's Conv, the cross-entropy
gradient against finite differences, window labels, and the window count.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 27 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path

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


def hand_check():                                       # small cases worked out on paper
    a = np.arange(4, dtype=np.float32).reshape(2, 2)                                  # [[0, 1], [2, 3]]
    print(f"resize [[0, 1], [2, 3]] to 4 x 4, first row: {resize(a, 4, 4)[0].tolist()} "
          f"(by hand centres at -0.25, 0.25, 0.75, 1.25: clipped 0, then 0.25, 0.75, 1)")  # bilinear, edges clipped
    print(f"crop of the same array from x0 = 0, y0 = -1, side 2, to 2 x 2: {crop(a, 0, -1, 2, 2).tolist()} "
          f"(by hand row 0 falls above the image, so zeros; row 1 samples the top row: [[0, 0], [0, 1]])")  # outside is zero
    m = np.zeros((6, 6), bool); m[1:4, 2:5] = True                                    # ink in rows 1-3, columns 2-4
    print(f"tight_box of ink in rows 1-3, columns 2-4: {tight_box(m).tolist()} (by hand [2, 1, 5, 4]: x2, y2 one past the end)")
    print(f"cover([0, 0, 4, 4], [2, 2, 4, 6]): {cover([0, 0, 4, 4], [2, 2, 4, 6]):.3f} (by hand overlap 2 x 2 = 4 over the smaller area 8 = 0.500)")
    b = np.array([2, 1, 5, 4]); c = xyxy_to_cxcywh(b)                                  # one box
    print(f"[2, 1, 5, 4] as centre and size: {c.tolist()} (by hand [3.5, 2.5, 3, 3]); back: {cxcywh_to_xyxy(c).tolist()}")
    rng = np.random.RandomState(0); X = rng.rand(5, 784).astype(np.float32); y = np.arange(5)  # five fake digits
    img, bx, lb, sem, inst = make_scene(X, y, rng, n_range=(2, 2), clutter=0, noise=0)  # two digits, nothing else
    ok = all((inst[b[1]:b[3], b[0]:b[2]] == k + 1).any() for k, b in enumerate(bx))   # each object's pixels lie in its box
    print(f"a two-digit scene: {len(bx)} boxes, digits {lb.tolist()}, class map values {np.unique(sem).tolist()}, "
          f"each object's pixels inside its box: {ok}")
    r = np.random.RandomState(1); old = d136.Conv(3, 4, 4, 2, 1, r); new = FastConv(3, 4, 4, 2, 1, r); new.W[...] = old.W  # same weights
    Xi = r.rand(2, 3, 8, 8).astype(np.float32); dZ = r.randn(2, 4, 4, 4).astype(np.float32)  # an input and a gradient
    f = np.abs(old.forward(Xi) - new.forward(Xi)).max(); g = np.abs(old.backward(dZ) - new.backward(dZ)).max()  # both ways
    print(f"FastConv against Day 136's Conv: outputs differ by {f:.1e}, input-gradients by {g:.1e} (rounding only)")
    L = r.randn(3, 4); yy = np.array([0, 2, 3]); _, dL = ce(L, yy); L2 = L.copy(); L2[1, 2] += 1e-6  # one logit nudged
    print(f"cross-entropy gradient at row 1, class 2: {dL[1, 2]:.6f}; finite difference {(ce(L2, yy)[0] - ce(L, yy)[0]) / 1e-6:.6f}")
    bx2, lb2 = [np.array([10, 10, 30, 30])], [7]                                     # one 20 x 20 digit
    print(f"window_label: side 28 at (6, 6): {window_label(bx2, lb2, 6, 6, 28)} (by hand centred, 20/28 = 0.71: digit 7); "
          f"side 28 at (30, 30): {window_label(bx2, lb2, 30, 30, 28)} (far: background 10); "
          f"side 44 at (-2, -2): {window_label(bx2, lb2, -2, -2, 44)} (centred, 20/44 = 0.45: too small for a label, "
          f"too close for background: -1); side 60 at (-10, -10): {window_label(bx2, lb2, -10, -10, 60)} (20/60 = 0.33: background 10)")
    W, B = windows(np.zeros((64, 64), np.float32), (28,))                            # one side: the scene is not rescaled
    print(f"windows of side 28 on a 64 x 64 scene, step 4: {len(W)} (by hand (64 - 28) / 4 + 1 = 10 per row, 10 x 10 = 100)")


if __name__ == "__main__":  # the hand checks
    hand_check()            # run them
