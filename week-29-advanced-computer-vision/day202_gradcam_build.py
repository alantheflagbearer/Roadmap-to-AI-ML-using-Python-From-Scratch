"""
Day 202: Grad-CAM, and Week 29's Build -- Where a Network Looks, Then Every Part Once on Test Digits

Grad-CAM (Selvaraju et al., 2017) draws where a convolutional network found
the evidence for an answer. Take the feature maps of a late convolution,
ask how much the answer's score would change if each map grew (the
gradient), average that over the map to get one weight per map, and add
the maps up with those weights. Places that push the answer up light up.

  1. Grad-CAM from scratch on Day 196's CNN (trained with the 2-pixel
     shift on 10,000 digits): the maps, and the gradient checked against
     finite differences
  2. is the map faithful? erase the pixels it points at and see whether the
     answer suffers more than when erasing others; and does the map depend
     on what the network learned, or only on the picture?
  3. Grad-CAM on Day 201's fine-tuned ResNet-18, on CIFAR-10 photos, with
     the same erasing test
  4. Week 29's build: every part of the week once, on MNIST's 10,000 test
     digits (read once, here), and Day 201's network once on CIFAR-10's
     other 5,000 test pictures, with every setting fixed beforehand from
     Days 196-201

Sections 1-3 use validation digits 5,000-9,999 (R) and CIFAR-10 test
pictures 0-999 (Day 201's R); nothing is chosen there. Section 4 is the
only place the test digits and CIFAR-10 test pictures 5,000-9,999 are read.

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, threads and the offline switch, set before the libraries load
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # NumPy's threads, as Days 196-200
os.environ.setdefault("HF_HUB_OFFLINE", "1")           # use only the files already downloaded
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import copy                                            # copy: deepcopy, for the best pass
import io                                              # io: StringIO, where imported output goes
import re                                              # re: earlier days' results read from their run outputs
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: Grad-CAM by hand, and the week's NumPy networks
import torch                                           # torch: Day 201's ResNet-18

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Days 196-201 live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day196_exercise as d196                      # Day 196: digit_cnn, shift, train_aug, evaluate, onehot
    import day198_exercise as d198                      # Day 198: vit
    import day199_exercise as d199                      # Day 199: n_params, macs, translate
    import day200_exercise as d200                      # Day 200: encoder, proj_head, train_simclr, features, linear_probe
    import day201_exercise as d201                      # Day 201: cifar, to_input, load_resnet, accuracy
d189 = d196.d189                                        # Day 189: predict, softmax, train, ce, split_digits

N_TRAIN, EP_CNN, LR, BATCH, SHIFT_K = 10000, 20, 1e-3, 64, 2   # Day 196's section 6: 10,000 digits, 20 passes, the 2-pixel shift
EP_VIT, VIT_KW = 15, dict(p=4, d=64, depth=4, heads=4, mlp=128)  # Day 198/199's ViT, 15 passes, best pass on A
TAU, PRE_EPOCHS, PRE_BATCH, FEW = 1.0, 10, 256, 100     # Day 200's chosen temperature and pretraining; 100 labels
SIZE = 224                                              # Day 201's input size, chosen there on A
FRACS = (0.05, 0.10, 0.20)                              # shares of the pixels erased in the faithfulness tests
N_CHECK = 1000                                          # digits and photos used in sections 2 and 3
RESNET = os.path.join(os.path.expanduser("~"), "week29_data", "resnet18_cifar10_5000.pt")  # Day 201's fine-tuned network
AUG = lambda Xb, Tb, r: d196.shift(Xb, Tb, SHIFT_K, r)  # Day 196's classic augmentation


# =============================================================================
# GRAD-CAM (new today; no exercise file, as Day 202 is the build)
# =============================================================================
def gradcam(net, X, at=4, cls=None):                    # NumPy Grad-CAM at the output of layer `at` (Day 196's CNN: after conv 2 and ReLU)
    A = X                                                                             # the input
    for L in net.layers[:at]:                                                         # up to the chosen maps
        A = L.forward(A)                                                              # (m, K, h, w)
    S = A                                                                             # then the rest of the network
    for L in net.layers[at:]:                                                         # layers above the maps
        S = L.forward(S)                                                              # the scores (m, 10)
    c = S.argmax(1) if cls is None else np.asarray(cls)                               # the class to explain: the answer, unless told
    d = np.zeros_like(S); d[np.arange(len(S)), c] = 1                                 # d score_c / d scores: 1 at the class
    for L in reversed(net.layers[at:]):                                               # backward through the layers above
        d = L.backward(d)                                                             # ends as d score_c / d A
    alpha = d.mean((2, 3))                                                            # one weight per map: its average gradient
    cam = np.maximum((alpha[:, :, None, None] * A).sum(1), 0)                         # weighted sum of the maps; only what pushes up
    return cam, c, S, A, d                                                            # map (m, h, w), class, scores, maps, gradients


def upsample(cam, size):                                # bilinear resize of (m, h, w) maps to (m, size, size), as F.interpolate does
    h = cam.shape[-1]; src = np.clip((np.arange(size) + 0.5) * h / size - 0.5, 0, h - 1)  # where each new pixel falls on the old grid
    lo = np.floor(src).astype(int); hi = np.minimum(lo + 1, h - 1); w = src - lo      # its two neighbours and the weight of the far one
    M = np.zeros((size, h)); M[np.arange(size), lo] += 1 - w; M[np.arange(size), hi] += w  # one interpolation matrix, used on both axes
    return M @ cam @ M.T                                                              # rows, then columns


def erase(X, rank, frac):                               # set the top `frac` of pixels by `rank` (m, H*W) to 0 in every channel
    k = int(round(frac * rank.shape[1])); out = X.copy()                              # how many pixels; a copy to change
    top = np.argsort(-rank, 1)[:, :k]                                                 # the k highest-ranked pixels of each picture
    m = np.arange(len(X))[:, None]; H, W = X.shape[-2:]                               # rows to index with
    out.reshape(len(X), X.shape[1], H * W)[m, :, top] = 0                             # erased (0 = no ink, or ImageNet's average colour)
    return out                                                                        # the damaged pictures


def corr_rows(a, b):                                    # Pearson correlation of each pair of rows, averaged
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)                # centred
    r = (a * b).sum(1) / (np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-12)           # one correlation per row
    return float(r.mean())                                                            # averaged


def gradcam_torch(net, x):                              # Grad-CAM on a ResNet-18 at the output of its last stage (7 x 7 at 224)
    keep = {}; hook = net.resnet.encoder.stages[3].register_forward_hook(lambda m, i, o: keep.update(A=o))  # catch stage 4's output
    net.eval(); out = net(x).logits; c = out.argmax(1)                                # scores; the answers
    dA = torch.autograd.grad(out[torch.arange(len(x)), c].sum(), keep["A"])[0]        # d score_c / d maps, for each picture's own class
    hook.remove()                                                                     # stop catching
    cam = torch.relu((dA.mean((2, 3), keepdim=True) * keep["A"]).sum(1))              # weights times maps, summed; positive part
    return cam.detach().numpy(), c.numpy()                                            # (m, 7, 7), answers


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def earlier(day, pattern):                              # a number from an earlier day's run output
    t = open(os.path.join(HERE, f"day{day}_run_output.txt"), encoding="utf-8").read()  # its text
    return float(re.search(pattern, t).group(1))                                     # the first match


def setup():                                            # the digits: training, A, R and (for section 4 only) test
    tr, va, te = d189.split_digits()                                                  # Day 189's split
    X = tr[0].reshape(-1, 1, 28, 28); y = tr[1]                                       # 50,000 training digits
    V = va[0].reshape(-1, 1, 28, 28); w = va[1]                                       # validation digits
    return X, y, V[:5000], w[:5000], V[5000:], w[5000:], (te[0].reshape(-1, 1, 28, 28), te[1])  # training; A; R; test


def train_cnn(X, y, aug):                               # Day 196's CNN as in its section 6: seed 0, 20 passes, the last pass kept
    net = d196.digit_cnn(0); d196.train_aug(net, X[:N_TRAIN], y[:N_TRAIN], aug, EP_CNN, LR, BATCH, 0)  # trained
    return net                                                                        # ready


def best_on_A(net, X, y, XA, yA, aug, passes, lr=LR):   # Day 199's fit: Day 196's loop, the best pass on A kept
    best = dict(a=-1.0)                                                               # the best so far
    def watch(n):                                       # after every pass
        a = float((d189.predict(n, XA).argmax(1) == yA).mean())                       # accuracy on A
        if a > best["a"]:                                                             # better
            best.update(a=a, net=copy.deepcopy(n))                                    # a frozen copy
        return a                                                                      # trajectory
    d196.train_aug(net, X, y, aug, passes, lr, BATCH, 0, watch); return best["net"]   # trained; the best pass


def demo_gradcam(cnn, XR, yR):                          # section 1
    head("1. Grad-CAM from scratch on Day 196's CNN (shift, 10,000 digits)")         # banner
    r = d196.evaluate(cnn, XR, yR); print(f"the CNN on R: accuracy {r['acc']:.4f} (Day 196 seed 0: {earlier(196, r'shift *: accuracy [0-9.]+,.*?seeds: accuracy ([0-9.]+)'):.4f})")
    cam, c, S, A, dA = gradcam(cnn, XR[:8])                                           # eight digits
    print(f"maps: {A.shape[1]} feature maps of {A.shape[2]} x {A.shape[3]} after the second convolution; Grad-CAM map {cam.shape[1]} x {cam.shape[2]}, "
          f"upsampled to 28 x 28")
    up, i = cnn.layers[4:], 0                                                         # the layers above; the first digit
    def score(Ai):                                      # the class score from the maps of digit i
        Z = Ai                                                                        # start at the maps
        for L in up:                                                                  # through the layers above
            Z = L.forward(Z)                                                          # forward
        return float(Z[0, c[i]])                                                      # the explained class's score
    worst = 0.0                                                                       # the largest gap
    for k in [(5, 3, 2), (0, 1, 1), (17, 4, 5), (31, 6, 0), (12, 2, 3)]:              # five entries of the maps
        a, b = A[i:i + 1].astype(np.float64), A[i:i + 1].astype(np.float64)          # two copies in float64
        a[(0,) + k] += 1e-4; b[(0,) + k] -= 1e-4                                      # nudged up and down
        num = (score(a) - score(b)) / 2e-4; worst = max(worst, abs(num - dA[(i,) + k]) / max(1e-7, abs(num) + abs(dA[(i,) + k])))  # relative gap
    print(f"gradient of the score with respect to the maps, against finite differences: largest relative gap {worst:.1e}")
    c2 = np.argsort(-S, 1)[:, 1]; cam2, _, _, _, _ = gradcam(cnn, XR[:N_CHECK], cls=np.argsort(-d189.predict(cnn, XR[:N_CHECK]), 1)[:, 1])  # the runner-up class
    cam1, _, _, _, _ = gradcam(cnn, XR[:N_CHECK])                                     # the answer's own class
    print(f"{N_CHECK:,} R digits: map for the answer against the map for the runner-up class: correlation {corr_rows(cam1.reshape(N_CHECK, -1), cam2.reshape(N_CHECK, -1)):.3f}")
    return cam, c, c2                                                                 # for the figure


def demo_faithful(cnn, XR, yR):                         # section 2
    head(f"2. Is the map faithful? Erase pixels from {N_CHECK:,} R digits")          # banner
    X, y = XR[:N_CHECK], yR[:N_CHECK]; m = len(X)                                     # the digits
    cam, c, _, _, _ = gradcam(cnn, X); heat = upsample(cam, 28).reshape(m, -1)        # Grad-CAM, at 28 x 28
    ink = X.reshape(m, -1); rng = np.random.RandomState(0)                            # pixel values; a fixed random source
    ranks = {"Grad-CAM": heat + 1e-6 * rng.rand(m, 784),                              # the map (ties broken at random)
             "Grad-CAM, ink only": np.where(ink > 0.1, heat + 1e-3, 0) + 1e-6 * rng.rand(m, 784),  # the map, among ink pixels only
             "random ink pixels": np.where(ink > 0.1, 1, 0) + 0.5 * rng.rand(m, 784),  # ink pixels in random order
             "random pixels": rng.rand(m, 784)}                                       # any pixels in random order
    p0 = d189.softmax(d189.predict(cnn, X))[np.arange(m), c]                          # confidence in the answer, untouched
    print(f"untouched: accuracy {float((c == y).mean()):.4f}; confidence in the answer {p0.mean():.3f}; ink pixels (> 0.1) {float((ink > 0.1).mean()):.3f} of all")
    out = {}                                                                          # method -> accuracy per share erased
    for name, rk in ranks.items():                                                    # each way of choosing pixels
        accs, probs = [], []                                                          # per share
        for f in FRACS:                                                               # each share of pixels erased
            P = d189.softmax(d189.predict(cnn, erase(X, rk, f)))                      # the damaged digits' probabilities
            accs.append(float((P.argmax(1) == y).mean())); probs.append(float(P[np.arange(m), c].mean()))  # accuracy; confidence in the old answer
        out[name] = accs                                                              # kept
        print(f"{name:20s}: accuracy after erasing " + ", ".join(f"{f:.0%} {a:.4f}" for f, a in zip(FRACS, accs)) +
              "; confidence in the old answer " + ", ".join(f"{p:.3f}" for p in probs))
    rnd = d196.digit_cnn(1); camr, _, _, _, _ = gradcam(rnd, X)                       # a network with random weights (never trained)
    hr = upsample(camr, 28).reshape(m, -1)                                            # its maps at 28 x 28
    print(f"correlation of maps: trained with untrained network {corr_rows(heat, hr):.3f}; trained with the ink {corr_rows(heat, ink):.3f}; "
          f"untrained with the ink {corr_rows(hr, ink):.3f}")
    return out                                                                        # for the figure


def demo_resnet(names):                                 # section 3
    head(f"3. Grad-CAM on Day 201's fine-tuned ResNet-18: {N_CHECK:,} CIFAR-10 test pictures (Day 201's R)")  # banner
    net = d201.load_resnet(True, 10); net.load_state_dict(torch.load(RESNET)); net.eval()  # Day 201's network, 5,000 labels
    X, y, _ = d201.cifar("test", np.arange(N_CHECK)); m = len(X)                      # the first 1,000 of Day 201's R
    cams, cs = [], []                                                                 # per batch
    for s in range(0, m, 50):                                                         # batches of 50
        cm, c = gradcam_torch(net, d201.to_input(X[s:s + 50], SIZE)); cams.append(cm); cs.append(c)  # maps and answers
    cam, c = np.concatenate(cams), np.concatenate(cs)                                 # (m, 7, 7), (m,)
    heat = upsample(cam, 32).reshape(m, -1); rng = np.random.RandomState(0)           # maps at the pictures' own 32 x 32
    rr, cc = np.divmod(np.arange(1024), 32); centre = -((rr - 15.5) ** 2 + (cc - 15.5) ** 2)  # nearer the middle ranks higher
    ranks = {"Grad-CAM": heat + 1e-6 * rng.rand(m, 1024), "centre first": np.tile(centre, (m, 1)) + 1e-6 * rng.rand(m, 1024),
             "random pixels": rng.rand(m, 1024)}                                      # three ways to choose pixels
    blank = np.round(255 * np.array(d201.MEAN)).astype(np.uint8)                      # ImageNet's average colour: 0 after normalising
    def damaged(rk, f):                                 # the pictures with the top f of pixels set to the average colour
        k = int(round(f * 1024)); top = np.argsort(-rk, 1)[:, :k]; out = X.copy().reshape(m, 1024, 3)  # pixels to replace
        out[np.arange(m)[:, None], top] = blank; return out.reshape(X.shape)          # replaced
    print(f"untouched: accuracy {float((c == y).mean()):.4f}")
    out = {}                                                                          # method -> accuracies
    for name, rk in ranks.items():                                                    # each way
        accs = [d201.accuracy(net, damaged(rk, f), y, SIZE) for f in FRACS]           # accuracy after erasing
        out[name] = accs; print(f"{name:14s}: accuracy after erasing " + ", ".join(f"{f:.0%} {a:.4f}" for f, a in zip(FRACS, accs)))
    print(f"share of the map's weight in the middle 16 x 16 of the picture: {float((heat.reshape(m, 32, 32)[:, 8:24, 8:24].sum((1, 2)) / (heat.sum(1) + 1e-12)).mean()):.3f} "
          f"(even spread would give {16 * 16 / 1024:.3f})")
    return X[:6], y[:6], c[:6], heat[:6].reshape(6, 32, 32), out, net                 # for the figure and section 4


def demo_build(X, y, XA, yA, XR, yR, test, cnn_shift, rnet):  # section 4
    head("4. Week 29's build: every part once on MNIST's 10,000 test digits (read once, here)")  # banner
    Xt, yt = test; res = {}; t0 = time.time()                                         # the test digits; results; clock
    cnn = train_cnn(X, y, None)                                                       # Day 196: no augmentation
    for name, net, r_day, r_pat in (("CNN (Day 196)", cnn, 196, r"none *: accuracy [0-9.]+,.*?seeds: accuracy ([0-9.]+)"),
                                    ("CNN + shift (Day 196)", cnn_shift, 196, r"shift *: accuracy [0-9.]+,.*?seeds: accuracy ([0-9.]+)")):  # two CNNs
        res[name] = (d196.evaluate(net, Xt, yt)["acc"], earlier(r_day, r_pat))        # test, and R from Day 196 (seed 0)
    vit = best_on_A(d198.vit(0, **VIT_KW), X[:N_TRAIN], y[:N_TRAIN], XA, yA, AUG, EP_VIT)  # Day 199's ViT with the shift
    res["ViT + shift (Day 199)"] = (d196.evaluate(vit, Xt, yt)["acc"], earlier(199, r"ViT on 10,000 digits: without shift [0-9.]+, with shift ([0-9.]+)"))  # test; R
    enc, hd = d200.encoder(0), d200.proj_head(0); d200.train_simclr(enc, hd, X, PRE_EPOCHS, 1e-3, PRE_BATCH, TAU, 0)  # Day 200: no labels, tau 1
    i = np.random.RandomState(1).permutation(len(X))[:FEW]                            # Day 200's 100 labelled digits
    clf = d200.linear_probe(d200.features(enc, X[i]), y[i])                           # Day 200's linear layer
    res["SimCLR, 100 labels (Day 200)"] = (float((clf(d200.features(enc, Xt)) == yt).mean()), earlier(200, r"100 labels: .*?linear on SimCLR features ([0-9.]+)"))
    sc = d196.digit_cnn(0); d = dict(a=-1.0)                                          # Day 200's from-scratch comparison
    def watch(n):                                       # best pass on A
        a = float((d189.predict(n, XA).argmax(1) == yA).mean())                       # accuracy on A
        if a > d["a"]:                                                                # better
            d.update(a=a, net=copy.deepcopy(n))                                       # kept
        return a                                                                      # trajectory
    d189.train(sc, X[i], lambda out, idx: d189.ce(out, y[i][idx]), 200, LR, 64, 0, watch)  # Day 189's loop, 200 passes
    res["CNN from scratch, 100 labels (Day 200)"] = (d196.evaluate(d["net"], Xt, yt)["acc"], earlier(200, r"100 labels: .*?CNN from scratch ([0-9.]+)"))
    for name, (t, r) in res.items():                                                  # one line each
        print(f"{name:40s}: test {t:.4f}   (R on its day {r:.4f}; difference {t - r:+.4f})")
    moves = {}                                                                        # Day 199: digits moved right
    for name, net in (("CNN + shift", cnn_shift), ("ViT + shift", vit)):              # the two shift-trained networks
        moves[name] = [float((d189.predict(net, d199.translate(Xt, 0, s)).argmax(1) == yt).mean()) for s in (0, 2, 4)]  # 0, 2, 4 pixels
        print(f"{name:12s} on test digits moved right 0, 2, 4 pixels: " + ", ".join(f"{a:.4f}" for a in moves[name]))
    cam, c, _, _, _ = gradcam(cnn_shift, Xt); heat = upsample(cam, 28).reshape(len(Xt), -1); ink = Xt.reshape(len(Xt), -1)  # Grad-CAM on every test digit
    rng = np.random.RandomState(0); g = np.where(ink > 0.1, heat + 1e-3, 0) + 1e-6 * rng.rand(*ink.shape); rnd = np.where(ink > 0.1, 1, 0) + 0.5 * rng.rand(*ink.shape)
    ga, ra = (float((d189.predict(cnn_shift, erase(Xt, rk, 0.05)).argmax(1) == yt).mean()) for rk in (g, rnd))  # 5% erased each way
    print(f"Grad-CAM on test digits (CNN + shift), 5% of pixels erased: chosen by Grad-CAM among ink {ga:.4f}, random ink {ra:.4f}")
    ct, cy, _ = d201.cifar("test", np.arange(5000, 10000))                            # CIFAR-10's other 5,000 test pictures
    cr = earlier(201, r"5,000 labels: .*?fine-tuned ([0-9.]+)")                       # Day 201's result on its R
    res["ResNet-18 fine-tuned, CIFAR-10 (Day 201)"] = (d201.accuracy(rnet, ct, cy, SIZE), cr)  # test; R
    print(f"{'ResNet-18 fine-tuned, CIFAR-10 (Day 201)':40s}: test {res['ResNet-18 fine-tuned, CIFAR-10 (Day 201)'][0]:.4f}   (R on its day {cr:.4f})")
    print(f"cost (Day 199): CNN {d199.macs(cnn, Xt):,} multiply-adds per digit, ViT {d199.macs(vit, Xt):,}; build time {time.time() - t0:.0f} s")
    return res, moves, (ga, ra)                                                       # for the figure


def plot_results(XR, cam, c, c2, faith, rex, build, moves, names):  # six panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig = plt.figure(figsize=(17, 9.8)); gs = fig.add_gridspec(2, 3)                  # 2 x 3 panels
    sub = gs[0, 0].subgridspec(2, 4, hspace=0.3, wspace=0.1); heat = upsample(cam, 28)  # panel 1: eight digits with their maps
    for j in range(8):                                                                # each digit
        a = fig.add_subplot(sub[j // 4, j % 4]); a.imshow(XR[j, 0], cmap="gray")      # the digit
        a.imshow(heat[j], cmap="jet", alpha=0.45); a.set_xticks([]); a.set_yticks([]); a.set_title(f"answer {c[j]}", fontsize=8)  # the map over it
    fig.text(0.18, 0.93, "1. Grad-CAM on R digits (CNN + shift)", ha="center", fontsize=10)  # panel title
    a = fig.add_subplot(gs[0, 1])                                                     # panel 2: erasing digits
    for name, col in zip(faith, ("#c44e52", "#e08a3c", "#4a7bb7", "#999999")):       # each method
        a.plot([100 * f for f in FRACS], faith[name], "o-", color=col, label=name)   # accuracy after erasing
    a.set_xlabel("pixels erased (%)"); a.set_ylabel("accuracy on 1,000 R digits"); a.legend(fontsize=8)  # axes
    a.set_title("2. Erasing what the map points at (lower = more faithful)", fontsize=10)  # title
    X6, y6, c6, h6, rout, _ = rex                                                     # section 3's results
    sub = gs[0, 2].subgridspec(2, 3, hspace=0.3, wspace=0.1)                          # panel 3: six photos with maps
    for j in range(6):                                                                # each photo
        a = fig.add_subplot(sub[j // 3, j % 3]); a.imshow(X6[j]); a.imshow(h6[j], cmap="jet", alpha=0.45)  # photo and map
        a.set_xticks([]); a.set_yticks([]); a.set_title(f"{names[y6[j]]} -> {names[c6[j]]}", fontsize=8)  # true -> answer
    fig.text(0.84, 0.93, "3. Grad-CAM on CIFAR-10 (ResNet-18, Day 201)", ha="center", fontsize=10)  # panel title
    a = fig.add_subplot(gs[1, 0])                                                     # panel 4: erasing photos
    for name, col in zip(rout, ("#c44e52", "#55a868", "#999999")):                    # each method
        a.plot([100 * f for f in FRACS], rout[name], "o-", color=col, label=name)    # accuracy after erasing
    a.set_xlabel("pixels set to the average colour (%)"); a.set_ylabel("accuracy on 1,000 CIFAR R photos"); a.legend(fontsize=8)  # axes
    a.set_title("4. The same test on photos", fontsize=10)                            # title
    a = fig.add_subplot(gs[1, 1])                                                     # panel 5: the build
    res = build[0]; ks = list(res); yy = np.arange(len(ks))                           # models
    a.barh(yy - 0.2, [res[k][1] for k in ks], 0.4, color="#9fb3d1", label="R, on its day"); a.barh(yy + 0.2, [res[k][0] for k in ks], 0.4, color="#2a4f87", label="test, today")  # bars
    a.set_yticks(yy); a.set_yticklabels([k.replace(" (", "\n(") for k in ks], fontsize=7.5); a.invert_yaxis(); a.set_xlim(0.75, 1.0)  # labels
    a.set_xlabel("accuracy"); a.legend(fontsize=8, loc="lower right"); a.set_title("5. The build: test against R (axis from 0.75)", fontsize=10)  # axes
    a = fig.add_subplot(gs[1, 2])                                                     # panel 6: moved test digits
    for name, col in zip(moves, ("#c44e52", "#4a7bb7")):                              # the two networks
        a.plot((0, 2, 4), moves[name], "o-", color=col, label=name)                   # accuracy by move
    a.set_xticks((0, 2, 4)); a.set_xlabel("pixels moved right"); a.set_ylabel("accuracy on test digits"); a.legend(fontsize=8)  # axes
    a.set_title("6. Test digits moved sideways (trained with the shift)", fontsize=10)  # title
    fig.suptitle("Day 202: Grad-CAM, and Week 29's build on test digits", fontsize=12, y=0.995)  # title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "gradcam_build_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # Grad-CAM in one picture
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 4.8)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.8); ax.axis("off")  # a blank canvas
    def box(x, y, t, c, w=2.2, h=1.1):                 # a labelled box, centred at (x, y)
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=c, ec="black"))   # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9)                        # its label
    def arrow(p, q, **kw):                              # an arrow from p to q
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="->", lw=1.3, **kw))         # drawn
    box(1.2, 3.3, "picture", "#e3f1dc", w=1.6); box(3.6, 3.3, "convolutions", "#dbe8f5", w=2.0)  # forward
    box(6.3, 3.3, "feature maps A\n(K maps, h x w)", "#fff1cc", w=2.4); box(9.0, 3.3, "rest of the\nnetwork", "#dbe8f5", w=2.0)  # maps; rest
    box(11.6, 3.3, "score of the\nclass c", "#e8dff5", w=2.0)                         # the score
    for a_, b_ in ((2.0, 2.6), (4.6, 5.1), (7.5, 8.0), (10.0, 10.6)):                 # forward arrows
        arrow((a_, 3.3), (b_, 3.3))                                                   # drawn
    box(9.0, 1.4, "gradient dscore/dA,\naveraged per map\n= weight of each map", "#f5dbdb", w=2.8, h=1.3)  # backward
    arrow((11.6, 2.75), (10.4, 1.9), color="#c44e52"); ax.text(11.5, 2.2, "backward", fontsize=8.5, color="#c44e52")  # the backward pass
    box(5.4, 1.4, "sum of weight x map,\nkeep the positive part", "#fff1cc", w=2.8); arrow((7.6, 1.4), (6.8, 1.4))  # combine
    box(1.8, 1.4, "upsample to the\npicture: the heat map", "#e3f1dc", w=2.6); arrow((4.0, 1.4), (3.1, 1.4))  # the map
    arrow((6.3, 2.75), (5.6, 2.0))                                                    # the maps feed the sum
    ax.set_title("Day 202: Grad-CAM, one forward and one backward pass", fontsize=11)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "gradcam_diagram.png"), dpi=110); plt.close(fig)  # saved


def main():                                             # every section in order
    torch.set_num_threads(8); t0 = time.time()                                        # PyTorch's threads (Day 201); total time
    X, y, XA, yA, XR, yR, test = setup()                                              # the digits
    cnn_shift = train_cnn(X, y, AUG)                                                  # Day 196's CNN with the shift
    cam, c, c2 = demo_gradcam(cnn_shift, XR, yR)                                      # section 1
    faith = demo_faithful(cnn_shift, XR, yR)                                          # section 2
    names = d201.cifar("test", [0])[2]; rex = demo_resnet(names)                      # section 3
    build = demo_build(X, y, XA, yA, XR, yR, test, cnn_shift, rex[5])                 # section 4
    plot_results(XR, cam, c, c2, faith, rex, build, build[1], names); draw_diagram()  # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
