"""
Day 192: Semantic Segmentation -- A Class for Every Pixel

Detection (Days 189-191) answers with boxes. Semantic segmentation answers
with a map the size of the image: every pixel gets a class. Here there are
11 classes: background, and the ten digits. Two touching 3s are both just
"3" pixels; telling them apart is Day 194's instance segmentation.

  1. the answer and how to score it: pixel accuracy, IoU per class, mean IoU,
     and why pixel accuracy misleads when 93% of pixels are background
  2. how much context a pixel needs: classifiers that see a k x k patch
     around each pixel, from k = 1 to k = 33
  3. a fully convolutional network (FCN): one pass, a coarse 8 x 8 map of
     class scores, upsampled to 64 x 64; and the imbalance trap
  4. the FCN against the best patch classifier: quality, errors and time
  5. how much the coarse map costs: 8 x 8 (and 16 x 16, and 32 x 32) maps
     fitted to the answers directly, an estimate of the best each size allows

Settings are chosen on validation scenes 0-249 and reported on 250-499;
MNIST's test digits are still untouched.

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 28 use
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import copy                                            # copy: deepcopy, to keep the best network seen during training
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
from numpy.lib.stride_tricks import sliding_window_view  # every k x k patch of an image, as a view

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Days 189 to 191 live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day189_exercise as d189                      # Day 189: scenes (with their class maps), FastConv, training loop
FastConv, Act, Net, Dense = d189.FastConv, d189.Act, d189.Net, d189.Dense  # the layers

NC = 11                                                 # classes: 0 = background, d + 1 = digit d
N_TRAIN, EPOCHS, LR, BATCH = 4000, 10, 2e-3, 32         # FCN training scenes, passes, Adam's step size, scenes per step
K_SIZES = (1, 5, 9, 17, 33)                             # patch sizes tried in section 2
N_PATCH = 200000                                        # training pixels (with their patches) for the patch classifiers
FIT_STEPS = 300                                         # Adam steps when fitting a map directly (section 5)


# =============================================================================
# THE PARTS (copied unchanged into day192_exercise.py)
# =============================================================================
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


# =============================================================================
# THE DEMONSTRATIONS (lesson only)
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)  # printed


def evaluate(pred, sem):                                # accuracy and mean IoU of predicted maps
    a, iou, m = seg_metrics(confusion(pred, sem)); return a, m, iou                   # the three numbers


def setup():                                            # the week's digits and scenes
    tr, va, _ = d189.split_digits()                                                   # the test digits stay untouched
    Str = d189.make_scenes(*tr, N_TRAIN, 12); Sva = d189.make_scenes(*va, 500, 4)     # new training scenes; Days 189-191's validation scenes
    print(f"{N_TRAIN:,} training scenes (MNIST digits 0-49,999), 500 validation scenes (50,000-59,999, as on Days 189-191)")
    return Str, Sva                                                                   # scenes with their class maps


def demo_metrics(Str, Sva):                             # section 1
    head("1. The answer, and how to score it")                                        # banner
    f = np.bincount(Str["sem"].reshape(-1).astype(int), minlength=NC) / Str["sem"].size  # class shares in the training scenes
    print(f"share of training pixels: background {f[0]:.4f}; each digit between {f[1:].min():.4f} and {f[1:].max():.4f}")
    a, m, iou = evaluate(np.zeros_like(Sva["sem"][250:]), Sva["sem"][250:])           # answer 'background' everywhere
    print(f"answer 'background' at every pixel (scenes 250-499): pixel accuracy {a:.4f}; IoU background {iou[0]:.4f}, "
          f"every digit {np.nanmax(iou[1:]):.4f}; mean IoU {m:.4f}")                  # the trap
    print("Pixel accuracy rewards the common class; mean IoU gives each class an equal say.")
    w = class_weights(Str["sem"]); names = ["bg"] + [str(d) for d in range(10)]     # the weights, and each class's name
    print("class weights (1 / sqrt(share), average pixel weight 1): " + ", ".join(f"{c}: {v:.2f}" for c, v in zip(names, w)))
    return w                                                                          # for section 3


def patches(imgs, k, n, y, x):                          # the k x k patches centred on pixels (y, x) of scenes n, flattened
    p = k // 2; V = sliding_window_view(np.pad(imgs, ((0, 0), (p, p), (p, p))), (k, k), axis=(1, 2))  # zero border; every patch as a view
    return V[n, y, x].reshape(len(n), k * k)                                          # one row per pixel


def demo_context(Str, Sva):                             # section 2
    head("2. How much context does a pixel need?")                                    # banner
    rng = np.random.RandomState(1); n = rng.randint(0, N_TRAIN, N_PATCH)              # random training pixels: which scene
    y, x = rng.randint(0, 64, N_PATCH), rng.randint(0, 64, N_PATCH); lab = Str["sem"][n, y, x].astype(int)  # where, and its class
    res, nets = {}, {}                                                                # mean IoU on scenes 0-249, and the networks
    for k in K_SIZES:                                                                 # each patch size
        X = patches(Str["img"][:, 0], k, n, y, x); r = np.random.RandomState(0)       # its training patches
        net = Net([Dense(k * k, 128, r), Act("relu"), Dense(128, NC, r)])             # a small dense classifier of one patch
        t = time.time(); d189.train(net, X, lambda out, idx: d189.ce(out, lab[idx]), 3, 1e-3, 256, 0); tt = time.time() - t  # 3 passes
        nets[k] = net; a, m, _ = evaluate(seg_patches(net, Sva["img"][:250, 0], k), Sva["sem"][:250])  # every pixel of scenes 0-249
        res[k] = m                                                                    # kept for the choice
        print(f"  patch {k:2d} x {k:<2d}: trained in {tt:4.1f} s; scenes 0-249: pixel accuracy {a:.4f}, mean IoU {m:.4f}")
    bk = max(res, key=res.get); print(f"best patch size on scenes 0-249: {bk} x {bk}")  # chosen on A
    return nets[bk], bk, res                                                          # the chosen classifier


def seg_patches(net, imgs, k):                          # classify every pixel of each scene from its k x k patch
    p = k // 2; out = []                                                              # one map per scene
    for im in imgs:                                                                   # each scene
        V = sliding_window_view(np.pad(im, p), (k, k)).reshape(-1, k * k)             # all 4,096 patches
        out.append(net.forward(V).argmax(1).reshape(64, 64))                          # their classes, as a map
    return np.stack(out)                                                              # (n, 64, 64)


def demo_fcn(Str, Sva, w):                              # section 3
    head("3. A fully convolutional network, and the imbalance trap")                  # banner
    A = slice(0, 250); runs = {}                                                      # scenes that choose; results per loss
    for name, wt in (("plain", None), ("weighted", w)):                               # the two losses
        net = fcn_net(0); t0 = time.time(); best = dict(m=-1.0, k=0)                  # the same start for both
        def watch(n):                                   # after each pass: accuracy and mean IoU on scenes 0-249; keep the best
            a, m, _ = evaluate(segment(n, Sva["img"][A]), Sva["sem"][A]); best["k"] += 1  # measured
            if m > best["m"]:                                                         # the best so far
                best.update(m=m, net=copy.deepcopy(n), at=best["k"])                  # a frozen copy
            return a, m                                                               # the trajectory
        hist = d189.train(net, Str["img"], lambda out, idx: pixel_ce(out, Str["sem"][idx], wt), EPOCHS, LR, BATCH, 0, watch)  # train
        print(f"{name:8s} loss, scenes 0-249 after each pass, mean IoU: " + ", ".join(f"{m:.3f}" for _, m in hist))
        print(f"{'':8s}       pixel accuracy:                    " + ", ".join(f"{a:.3f}" for a, _ in hist))
        print(f"{'':8s}       best pass {best['at']} ({best['m']:.3f}); {EPOCHS} passes in {time.time() - t0:.0f} s")
        runs[name] = (best["net"], hist, best["m"])                                   # kept
    ch = max(runs, key=lambda k: runs[k][2]); print(f"chosen on scenes 0-249: the {ch} loss")  # chosen on A
    for name in runs:                                                                 # both, reported on R
        a, m, iou = evaluate(segment(runs[name][0], Sva["img"][250:]), Sva["sem"][250:])  # every pixel of scenes 250-499
        print(f"scenes 250-499, {name:8s}: pixel accuracy {a:.4f}, mean IoU {m:.4f}; IoU background {iou[0]:.3f}, "
              f"digits {np.nanmin(iou[1:]):.3f} to {np.nanmax(iou[1:]):.3f}")
    return runs[ch][0], runs                                                          # the chosen FCN, and both runs


def demo_compare(fcn, pnet, k, Sva):                    # section 4
    head("4. The FCN against the best patch classifier")                              # banner
    sem = Sva["sem"][250:]; out = {}                                                  # reported scenes
    for name, f in (("FCN", lambda X: segment(fcn, X)), (f"patch {k} x {k}", lambda X: seg_patches(pnet, X[:, 0], k))):  # both
        t = time.perf_counter(); f(Sva["img"][250:270]); ms = (time.perf_counter() - t) / 20 * 1000  # time on 20 scenes
        P = f(Sva["img"][250:]); a, m, iou = evaluate(P, sem); C = confusion(P, sem)  # every reported pixel
        dig = sem > 0; miss = (P[dig] == 0).mean(); wrong = ((P[dig] > 0) & (P[dig] != sem[dig])).mean()  # digit pixels' errors
        fa = (P[~dig] > 0).mean()                                                     # background called a digit
        edge = np.zeros_like(dig)                                                     # pixels next to a different class
        for ax_, sh in ((1, 1), (1, -1), (2, 1), (2, -1)):                            # four neighbours
            edge |= sem != np.roll(sem, sh, axis=ax_)                                 # a neighbour of another class
        out[name] = (P, a, m)                                                         # for the figure
        print(f"{name:12s}: mean IoU {m:.4f}, pixel accuracy {a:.4f}; {ms:.1f} ms per scene; digit pixels called background {miss:.3f}, "
              f"called the wrong digit {wrong:.3f}; background called a digit {fa:.4f}; accuracy on edge pixels {(P[edge] == sem[edge]).mean():.3f}, "
              f"elsewhere {(P[~edge] == sem[~edge]).mean():.3f}")
    return out                                                                        # maps, for the figure


def demo_ceiling(Sva, w):                               # section 5
    head("5. The cost of a coarse map: n x n maps fitted to the answers")             # banner
    sem = Sva["sem"][250:].astype(int); res = {}                                      # reported scenes
    for n in (8, 16, 32):                                                             # map sizes
        up = Upsample(n, 64); Z = np.zeros((len(sem), NC, n, n), np.float32)          # one free map of scores per scene
        m1, m2 = np.zeros_like(Z), np.zeros_like(Z); half = None                      # Adam's running averages
        for it in range(1, FIT_STEPS + 1):                                            # fit the maps to the answers directly
            _, G = pixel_ce(up.forward(Z), sem, w); g = up.backward(G) * len(sem)     # the weighted loss's gradient (per scene)
            m1 = 0.9 * m1 + 0.1 * g; m2 = 0.999 * m2 + 0.001 * g * g                  # Adam's two averages
            Z -= 0.1 * (m1 / (1 - 0.9 ** it)) / (np.sqrt(m2 / (1 - 0.999 ** it)) + 1e-8)  # one Adam step on the maps themselves
            if it == FIT_STEPS // 2:                                                  # halfway: has it settled?
                half = evaluate(up.forward(Z).argmax(1), sem)[1]                      # mean IoU so far
        a, m, _ = evaluate(up.forward(Z).argmax(1), sem); res[n] = m                  # what a map this size reached
        print(f"map {n:2d} x {n:<2d} upsampled to 64 x 64: after {FIT_STEPS} steps mean IoU {m:.4f} (after {FIT_STEPS // 2} steps {half:.4f}), pixel accuracy {a:.4f}")
    print("Fitted to the answers themselves, these maps estimate each size's ceiling. Not exactly: the fit lowers the weighted")
    print("loss, not mean IoU, and was still improving; a trained network is very unlikely to beat them, but it is not impossible.")
    return res                                                                        # for the figure


def plot_results(Sva, res_k, runs, cmp_, ceil, k):     # six panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    from matplotlib.colors import ListedColormap                                      # a fixed colour per class
    cmap = ListedColormap(["#111111"] + [plt.cm.tab10(i) for i in range(10)])          # background black, digits in ten colours
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))                                    # 2 x 3 panels
    j = 255; names = list(cmp_)                                                       # one reported scene; the two methods
    for a, img, t in ((ax[0, 0], Sva["sem"][j], "1. The answer: a class for every pixel"),  # truth
                      (ax[0, 1], cmp_[names[1]][0][j - 250], f"2. Patch classifier ({k} x {k})"),  # patch classifier
                      (ax[0, 2], cmp_[names[0]][0][j - 250], "3. FCN (one pass, 8 x 8 map upsampled)")):  # FCN
        a.imshow(img, cmap=cmap, vmin=0, vmax=10, interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=10)  # map
    ax[0, 0].imshow(Sva["img"][j, 0], cmap="gray", alpha=0.35)                        # the scene, faintly, under the truth
    a = ax[1, 0]                                                                      # panel 4: context
    a.plot(list(res_k), [res_k[q] for q in res_k], "o-", color="#4a7bb7")             # mean IoU by patch size
    a.set_xlabel("patch side k (pixels)"); a.set_ylabel("mean IoU (scenes 0-249)"); a.set_title("4. More context, better pixels", fontsize=10)  # axes
    a = ax[1, 1]                                                                      # panel 5: FCN training
    for name, col in (("plain", "#c44e52"), ("weighted", "#4a7bb7")):                 # two losses
        a.plot(range(1, EPOCHS + 1), [m for _, m in runs[name][1]], "o-", color=col, label=f"{name}: mean IoU")  # mean IoU
        a.plot(range(1, EPOCHS + 1), [p for p, _ in runs[name][1]], "--", color=col, alpha=0.6, label=f"{name}: pixel accuracy")  # accuracy
    a.set_xlabel("pass"); a.set_ylabel("scenes 0-249"); a.set_ylim(0, 1); a.legend(fontsize=8); a.set_title("5. The imbalance trap", fontsize=10)  # axes
    a = ax[1, 2]; ns = list(ceil)                                                     # panel 6: ceilings
    a.bar([f"{n} x {n}" for n in ns], [ceil[n] for n in ns], color="#9aa9c8", label="a map this size, fitted to the answers")  # ceilings
    a.axhline(cmp_[names[0]][2], color="#4a7bb7", ls="--", label=f"trained FCN ({cmp_[names[0]][2]:.3f})")  # the FCN
    a.axhline(cmp_[names[1]][2], color="#dd8452", ls=":", label=f"patch classifier ({cmp_[names[1]][2]:.3f})")  # the patches
    a.set_ylim(0, 1); a.set_xlabel("size of the map before upsampling"); a.set_ylabel("mean IoU (scenes 250-499)"); a.legend(fontsize=8, loc="upper left")  # axes
    a.set_title("6. A coarse map caps the result", fontsize=10)                       # title
    fig.suptitle("Day 192: semantic segmentation of scenes of real MNIST digits (11 classes)", fontsize=12)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "segmentation_results.png"), dpi=120); plt.close(fig)  # saved


def draw_diagram():                                     # the FCN, end to end
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(15, 4.2)); ax.set_xlim(0, 15); ax.set_ylim(0, 4.2); ax.axis("off")  # a blank canvas
    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label
    def arrow(x0, x1, y=2.0):                           # a left-to-right arrow
        ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="->", lw=1.3))   # drawn
    box(0.2, 1.2, 2.0, 1.6, "64 x 64 scene", "#e3f1dc")                               # input
    box(2.8, 1.2, 2.6, 1.6, "convolutions with\nstride 2, three times\n(64 -> 32 -> 16 -> 8)", "#dbe8f5")  # encoder
    box(6.0, 1.2, 2.6, 1.6, "8 x 8 x 11 class scores\n(a 1 x 1 convolution)", "#f5dbdb")  # coarse scores
    box(9.2, 1.2, 2.6, 1.6, "bilinear upsampling\n(a fixed matrix,\n8 -> 64)", "#fff1cc")  # upsample
    box(12.4, 1.2, 2.4, 1.6, "64 x 64 x 11 scores\n-> a class per pixel\n(cross-entropy at\nevery pixel)", "#e8dff5")  # output
    arrow(2.2, 2.8); arrow(5.4, 6.0); arrow(8.6, 9.2); arrow(11.8, 12.4)              # the flow
    catch = "every pixel's answer comes from the coarse 8 x 8 map: thin strokes and edges are smoothed away"  # the catch
    ax.text(7.5, 0.55, catch, ha="center", fontsize=9)                                # under the boxes
    ax.set_title("Day 192: a fully convolutional network gives every pixel a class in one pass", fontsize=11)  # title
    fig.savefig(os.path.join(HERE, "segmentation_diagram.png"), dpi=130, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    Str, Sva = setup()                                                                # data
    w = demo_metrics(Str, Sva)                                                        # section 1
    pnet, k, res_k = demo_context(Str, Sva)                                           # section 2
    fcn, runs = demo_fcn(Str, Sva, w)                                                 # section 3
    cmp_ = demo_compare(fcn, pnet, k, Sva)                                            # section 4
    ceil = demo_ceiling(Sva, w)                                                       # section 5
    plot_results(Sva, res_k, runs, cmp_, ceil, k); draw_diagram()                     # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
