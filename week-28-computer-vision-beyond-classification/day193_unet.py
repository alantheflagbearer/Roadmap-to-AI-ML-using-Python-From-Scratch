"""
Day 193: A Simplified U-Net -- Putting the Detail Back

Day 192's fully convolutional network (FCN) answered from a coarse 8 x 8
map, and an 8 x 8 map fitted to the answers themselves only reached mean IoU
0.51. A U-Net shrinks the scene the same way (the encoder), then grows it
back step by step (the decoder), and at every size it hands the decoder a
copy of the encoder's map of that size: a skip connection. The coarse maps
say what is there; the copied fine maps say exactly where.

  1. the U-Net level by level: shapes, and the cost in weights
  2. three networks trained alike: Day 192's FCN, the same encoder-decoder
     without skips, and the U-Net
  3. where the skips help: accuracy by distance from a class boundary, the
     thinnest digit, and the kinds of error
  4. what each skip carries: the trained U-Net with one skip cut at a time
  5. is it the seed? the two decoders trained again from other weights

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

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Days 189 to 192 live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day189_exercise as d189                      # Day 189: scenes (with their class maps), FastConv, training loop
    import day192_exercise as d192                      # Day 192: Upsample, fcn_net, the weighted loss and the scores
FastConv, Act, Net = d189.FastConv, d189.Act, d189.Net  # the layers
NC = d192.NC                                            # 11 classes: 0 = background, d + 1 = digit d

N_TRAIN, EPOCHS, LR, BATCH = 4000, 10, 2e-3, 32         # Day 192's training scenes and settings, unchanged
MAX_D = 3                                               # distances from a boundary are counted 0, 1, 2 and '3 or more'
SEED2 = 1                                               # the second start for the seed check (section 5)


# =============================================================================
# THE PARTS (copied unchanged into day193_exercise.py)
# =============================================================================
class UNet:                                             # encoder 64 -> 32 -> 16 -> 8, decoder 8 -> 16 -> 32 -> 64, with or without skips
    def __init__(self, seed, c=(16, 32, 64), skips=True):  # channel widths as in Day 192's FCN
        r = np.random.RandomState(seed); s = 1 if skips else 0                        # the weights' start; skips add channels
        self.enc1 = Net([FastConv(1, c[0], 4, 2, 1, r, True), Act("relu")])           # 64 -> 32; the image needs no gradient
        self.enc2 = Net([FastConv(c[0], c[1], 4, 2, 1, r), Act("relu")])              # 32 -> 16
        self.enc3 = Net([FastConv(c[1], c[2], 4, 2, 1, r), Act("relu"),               # 16 -> 8
                         FastConv(c[2], c[2], 3, 1, 1, r), Act("relu")])              # each position looks at its neighbours
        self.dec2 = Net([FastConv(c[2] + s * c[1], c[1], 3, 1, 1, r), Act("relu")])   # at 16: the upsampled map (+ the encoder's 16 x 16 map)
        self.dec1 = Net([FastConv(c[1] + s * c[0], c[0], 3, 1, 1, r), Act("relu")])   # at 32: (+ the encoder's 32 x 32 map)
        self.dec0 = Net([FastConv(c[0] + s, c[0], 3, 1, 1, r), Act("relu"),           # at 64: (+ the scene itself)
                         FastConv(c[0], NC, 1, 1, 0, r)])                             # 11 class scores at every pixel
        self.up = [d192.Upsample(8, 16), d192.Upsample(16, 32), d192.Upsample(32, 64)]  # Day 192's fixed bilinear resize, doubling
        self.parts = [self.enc1, self.enc2, self.enc3, self.dec2, self.dec1, self.dec0]  # every part with weights, in order
        self.net = [pr for p in self.parts for pr in p.net]                           # one list of (W, b) pairs for Adam
        self.c, self.skips, self.drop = c, skips, set()                               # widths; skips on or off; skips to cut (section 4)

    def join(self, a, b, name):                         # the decoder's input: the upsampled map, with the skip's copy stacked on
        if not self.skips:                                                            # no skips: the upsampled map alone
            return a                                                                  # unchanged
        return np.concatenate([a, np.zeros_like(b) if name in self.drop else b], 1)   # along the channels; a cut skip sends zeros

    def forward(self, X):                                                             # (m, 1, 64, 64) -> (m, 11, 64, 64)
        x1 = self.enc1.forward(X); x2 = self.enc2.forward(x1); x3 = self.enc3.forward(x2)  # 32 x 32, 16 x 16, 8 x 8
        d2 = self.dec2.forward(self.join(self.up[0].forward(x3), x2, "x2"))           # back to 16 x 16
        d1 = self.dec1.forward(self.join(self.up[1].forward(d2), x1, "x1"))           # back to 32 x 32
        return self.dec0.forward(self.join(self.up[2].forward(d1), X, "img"))         # back to 64 x 64

    def backward(self, d):                                                            # gradients, in self.net's order; no input gradient
        c, s = self.c, self.skips                                                     # widths; whether skips exist
        g0, du = self.dec0.backward(d)                                                # through the last stage
        g1, du = self.dec1.backward(self.up[2].backward(du[:, :c[0]]))                # the upsampled part goes back up the decoder
        s1 = du[:, c[1]:] if s else 0                                                 # the part that came through the 32 x 32 skip
        g2, du = self.dec2.backward(self.up[1].backward(du[:, :c[1]]))                # and on to the 16 x 16 stage
        s2 = du[:, c[2]:] if s else 0                                                 # the part that came through the 16 x 16 skip
        g3, dx2 = self.enc3.backward(self.up[0].backward(du[:, :c[2]]))               # into the encoder's bottom
        g4, dx1 = self.enc2.backward(dx2 + s2)                                        # a copied map gets both gradients, added
        g5, _ = self.enc1.backward(dx1 + s1)                                          # the same at 32 x 32
        return g5 + g4 + g3 + g2 + g1 + g0, None                                      # the parts' gradients, in order


def boundary_distance(sem, max_d=MAX_D):                # each pixel's distance (in 4-neighbour steps) from a class boundary, capped
    def grow(m):                                        # a mask, grown by one pixel in the four directions
        out = m.copy()                                                                # the mask itself
        for ax, sh in ((-2, 1), (-2, -1), (-1, 1), (-1, -1)):                         # four neighbours
            out |= np.roll(m, sh, axis=ax)                                            # shifted copies, as Day 192's edge test
        return out                                                                    # one pixel wider
    edge = np.zeros(sem.shape, bool)                                                  # Day 192's edge pixels
    for ax, sh in ((-2, 1), (-2, -1), (-1, 1), (-1, -1)):                             # four neighbours
        edge |= sem != np.roll(sem, sh, axis=ax)                                      # a neighbour of another class
    D = np.full(sem.shape, max_d, np.int8); D[edge] = 0; front = edge                 # edges at 0; the rest 'max_d or more' for now
    for k in range(1, max_d):                                                         # one step further each time
        front = grow(front) & (D == max_d); D[front] = k                              # newly reached pixels
    return D                                                                          # the same shape as sem


# =============================================================================
# THE DEMONSTRATIONS (lesson only)
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)  # printed


def evaluate(pred, sem):                                # Day 192's scores of predicted maps
    a, iou, m = d192.seg_metrics(d192.confusion(pred, sem)); return a, m, iou         # accuracy, mean IoU, per class


def n_weights(net):                                     # how many numbers a network learns
    return sum(W.size + b.size for W, b in net.net)                                   # every weight and bias


def make(name, seed):                                   # one of the three networks
    if name == "FCN":                                                                 # Day 192's network
        return d192.fcn_net(seed)                                                     # its own part
    return UNet(seed, skips=(name == "U-Net"))                                        # the encoder-decoder, with or without skips


def setup():                                            # the week's digits and scenes
    tr, va, _ = d189.split_digits()                                                   # the test digits stay untouched
    Str = d189.make_scenes(*tr, N_TRAIN, 12); Sva = d189.make_scenes(*va, 500, 4)     # Day 192's training scenes; Days 189-192's validation scenes
    print(f"{N_TRAIN:,} training scenes (the same as Day 192), 500 validation scenes (as on Days 189-192)")
    return Str, Sva, d192.class_weights(Str["sem"])                                   # with Day 192's class weights


def demo_build(Sva):                                    # section 1
    head("1. The U-Net, level by level")                                              # banner
    u = UNet(0); X = Sva["img"][:2]; cat = lambda a, b: np.concatenate([a, b], 1)     # an untrained U-Net; two scenes; stacking channels
    x1 = u.enc1.forward(X); x2 = u.enc2.forward(x1); x3 = u.enc3.forward(x2)          # the encoder, by hand
    print(f"encoder: scene {X.shape} -> {x1.shape} -> {x2.shape} -> {x3.shape}")
    j2 = cat(u.up[0].forward(x3), x2); d2 = u.dec2.forward(j2)                        # up to 16, the 16 x 16 skip, a convolution
    j1 = cat(u.up[1].forward(d2), x1); d1 = u.dec1.forward(j1)                        # up to 32, the 32 x 32 skip
    j0 = cat(u.up[2].forward(d1), X); out = u.dec0.forward(j0)                        # up to 64, the scene itself
    print(f"decoder: up and joined {j2.shape} -> {d2.shape}; {j1.shape} -> {d1.shape}; {j0.shape} -> {out.shape}")
    print(f"the same as UNet.forward: largest difference {np.abs(out - u.forward(X)).max():.1e}")
    for name in ("FCN", "no skips", "U-Net"):                                         # the three networks of section 2
        print(f"  {name:8s}: {n_weights(make(name, 0)):,} weights")


def train_one(name, seed, Str, Sva, w):                 # train one network as Day 192 did; keep its best pass on scenes 0-249
    net = make(name, seed); best = dict(m=-1.0, k=0); A = slice(0, 250); t0 = time.time()  # the network; the best so far; scenes that choose
    def watch(n):                                       # after each pass: mean IoU on scenes 0-249; keep the best
        a, m, _ = evaluate(d192.segment(n, Sva["img"][A]), Sva["sem"][A]); best["k"] += 1  # measured
        if m > best["m"]:                                                             # the best so far
            best.update(m=m, net=copy.deepcopy(n), at=best["k"])                      # a frozen copy
        return a, m                                                                   # the trajectory
    hist = d189.train(net, Str["img"], lambda out, idx: d192.pixel_ce(out, Str["sem"][idx], w), EPOCHS, LR, BATCH, seed, watch)  # Day 192's weighted loss
    return dict(net=best["net"], hist=hist, m=best["m"], at=best["at"], s=time.time() - t0)  # what was kept


def demo_train(Str, Sva, w):                            # section 2
    head("2. Three networks trained alike")                                           # banner
    runs = {}                                                                         # one per network
    for name in ("FCN", "no skips", "U-Net"):                                         # each network
        r = runs[name] = train_one(name, 0, Str, Sva, w)                              # trained from seed 0
        print(f"{name:8s}: scenes 0-249 after each pass, mean IoU: " + ", ".join(f"{m:.3f}" for _, m in r["hist"]))
        print(f"{'':8s}  best pass {r['at']} ({r['m']:.3f}); {EPOCHS} passes in {r['s']:.0f} s ({r['s'] / EPOCHS:.0f} s per pass)")
    for name, r in runs.items():                                                      # all three, reported on scenes 250-499
        a, m, iou = evaluate(d192.segment(r["net"], Sva["img"][250:]), Sva["sem"][250:])  # every reported pixel
        print(f"scenes 250-499, {name:8s}: pixel accuracy {a:.4f}, mean IoU {m:.4f}; IoU background {iou[0]:.3f}, "
              f"digits {np.nanmin(iou[1:]):.3f} to {np.nanmax(iou[1:]):.3f}")
    return runs                                                                       # the kept networks


def demo_where(runs, Sva):                              # section 3
    head("3. Where the skips help")                                                   # banner
    sem = Sva["sem"][250:]; D = boundary_distance(sem); dig = sem > 0; out = {}       # reported scenes; distances; digit pixels
    print("share of reported pixels at each distance from a boundary: " + ", ".join(
        f"{k if k < MAX_D else str(MAX_D) + '+'}: {(D == k).mean():.3f}" for k in range(MAX_D + 1)))  # how common each band is
    for name, r in runs.items():                                                      # each network
        P = d192.segment(r["net"], Sva["img"][250:]); _, _, iou = evaluate(P, sem)    # its maps
        acc = [(P[D == k] == sem[D == k]).mean() for k in range(MAX_D + 1)]           # accuracy in each band
        t = time.perf_counter(); d192.segment(r["net"], Sva["img"][250:270]); ms = (time.perf_counter() - t) / 20 * 1000  # time on 20 scenes
        miss = (P[dig] == 0).mean(); wrong = ((P[dig] > 0) & (P[dig] != sem[dig])).mean(); fa = (P[~dig] > 0).mean()  # Day 192's three errors
        out[name] = (P, acc)                                                          # for the figure
        print(f"{name:8s}: accuracy by distance 0, 1, 2, {MAX_D}+: " + ", ".join(f"{v:.3f}" for v in acc)
              + f"; IoU of digit 1 {iou[2]:.3f}; digit pixels called background {miss:.3f}, the wrong digit {wrong:.3f}; "
              f"background called a digit {fa:.4f}; {ms:.1f} ms per scene")
    return out                                                                        # maps and accuracies, for the figure


def demo_skips(unet, Sva):                              # section 4
    head("4. What each skip carries: the trained U-Net with skips cut")               # banner
    sem = Sva["sem"][250:]; D = boundary_distance(sem); res = {}                      # reported scenes; distances
    for cut in ((), ("x2",), ("x1",), ("img",), ("x1", "img"), ("x2", "x1", "img")):  # which copies are replaced by zeros
        unet.drop = set(cut); P = d192.segment(unet, Sva["img"][250:]); a, m, _ = evaluate(P, sem)  # run with those skips cut
        name = "none" if not cut else " + ".join({"x2": "16 x 16", "x1": "32 x 32", "img": "scene"}[c] for c in cut)  # a readable name
        res[name] = m; edge = (P[D == 0] == sem[D == 0]).mean()                       # kept; accuracy on edge pixels
        print(f"  cut: {name:26s} mean IoU {m:.4f}, pixel accuracy {a:.4f}, accuracy on edge pixels {edge:.3f}")
    unet.drop = set()                                                                 # every skip back
    print("Cutting a skip the network was trained with feeds it inputs it never saw; the drop shows reliance, not value alone.")
    return res                                                                        # for the figure


def demo_seeds(runs, Str, Sva, w):                      # section 5
    head("5. Is it the seed? Both decoders trained again from other weights")         # banner
    out = {}                                                                          # mean IoU on scenes 250-499 per network and seed
    for name in ("no skips", "U-Net"):                                                # the two decoders
        r2 = train_one(name, SEED2, Str, Sva, w); vals = []                           # trained again from another start
        for seed, r in ((0, runs[name]), (SEED2, r2)):                                # both starts
            m = evaluate(d192.segment(r["net"], Sva["img"][250:]), Sva["sem"][250:])[1]; vals.append(m)  # reported mean IoU
            print(f"{name:8s}, seed {seed}: best pass {r['at']} ({r['m']:.3f} on scenes 0-249); scenes 250-499 mean IoU {m:.4f}")
        out[name] = vals                                                              # both
    gaps = [u - n for u, n in zip(out["U-Net"], out["no skips"])]                     # the skips' gain, per seed
    print(f"the skips' gain in mean IoU, seed 0: {gaps[0]:.4f}; seed {SEED2}: {gaps[1]:.4f}; "
          f"spread between seeds: no skips {abs(out['no skips'][0] - out['no skips'][1]):.4f}, U-Net {abs(out['U-Net'][0] - out['U-Net'][1]):.4f}")
    return out                                                                        # for the figure


def plot_results(Sva, runs, where, cut, seeds):         # eight panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    from matplotlib.colors import ListedColormap                                      # a fixed colour per class
    cmap = ListedColormap(["#111111"] + [plt.cm.tab10(i) for i in range(10)])          # Day 192's colours
    fig, ax = plt.subplots(2, 4, figsize=(19, 9.5)); j = 255                          # 2 x 4 panels; one reported scene
    maps = [("1. The answer", Sva["sem"][j])] + [(f"{i + 2}. {n}", where[n][0][j - 250]) for i, n in enumerate(runs)]  # truth and three maps
    for a, (t, img) in zip(ax[0], maps):                                              # the top row
        a.imshow(img, cmap=cmap, vmin=0, vmax=10, interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=10)  # a map
    ax[0, 0].imshow(Sva["img"][j, 0], cmap="gray", alpha=0.35)                        # the scene, faintly, under the truth
    cols = {"FCN": "#c44e52", "no skips": "#dd8452", "U-Net": "#4a7bb7"}               # one colour per network
    a = ax[1, 0]                                                                      # panel 5: training
    for n, r in runs.items():                                                         # each network
        a.plot(range(1, EPOCHS + 1), [m for _, m in r["hist"]], "o-", color=cols[n], label=n)  # mean IoU per pass
    a.set_xlabel("pass"); a.set_ylabel("mean IoU (scenes 0-249)"); a.legend(fontsize=8); a.set_title("5. Training, three networks", fontsize=10)  # axes
    a = ax[1, 1]; x = np.arange(MAX_D + 1)                                            # panel 6: accuracy by distance
    for i, n in enumerate(runs):                                                      # each network
        a.bar(x + (i - 1) * 0.27, where[n][1], 0.27, color=cols[n], label=n)          # its accuracies
    a.set_xticks(x); a.set_xticklabels(["0 (edge)", "1", "2", f"{MAX_D}+"]); a.set_ylim(0, 1); a.set_xlabel("distance from a class boundary (pixels)")  # axes
    a.set_ylabel("pixel accuracy (scenes 250-499)"); a.legend(fontsize=8, loc="upper left"); a.set_title("6. Where the skips help", fontsize=10)  # labels
    a = ax[1, 2]; names = list(cut)                                                   # panel 7: skips cut
    a.barh(range(len(names)), [cut[n] for n in names], color="#4a7bb7"); a.set_yticks(range(len(names))); a.set_yticklabels(names, fontsize=8)  # bars
    a.invert_yaxis(); a.set_xlabel("mean IoU (scenes 250-499)"); a.set_title("7. The trained U-Net, skips cut", fontsize=10)  # axes
    a = ax[1, 3]                                                                      # panel 8: seeds
    for i, n in enumerate(seeds):                                                     # each decoder
        a.plot([i, i], seeds[n], "o", color=cols[n], ms=9)                            # its two seeds
    a.set_xticks([0, 1]); a.set_xticklabels(list(seeds)); a.set_xlim(-0.6, 1.6); a.set_ylabel("mean IoU (scenes 250-499)")  # axes
    a.set_title("8. Two seeds each", fontsize=10)                                     # title
    fig.suptitle("Day 193: a U-Net against the same network without skips and Day 192's FCN", fontsize=12)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "unet_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # the U-Net's shape
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(13, 7)); ax.set_xlim(0, 13); ax.set_ylim(0, 7); ax.axis("off")  # a blank canvas
    def box(x, y, t, c, w=3.0, h=1.0):                 # a labelled box, centred at (x, y)
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=c, ec="black"))   # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9)                        # its label
    def arrow(p, q, **kw):                              # an arrow from p to q
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="->", lw=1.3, **kw))         # drawn
    ys = (5.8, 4.3, 2.8)                                                              # the three upper levels: 64, 32, 16
    box(2.2, ys[0], "scene\n1 x 64 x 64", "#e3f1dc"); box(2.2, ys[1], "16 x 32 x 32", "#dbe8f5"); box(2.2, ys[2], "32 x 16 x 16", "#dbe8f5")  # encoder
    box(6.5, 1.2, "64 x 8 x 8\n(the bottom: what is there)", "#f5dbdb", w=3.4)        # the bottom
    box(10.8, ys[2], "up to 16, join the copy\n-> 32 x 16 x 16", "#fff1cc", w=3.4, h=1.1)  # decoder at 16
    box(10.8, ys[1], "up to 32, join the copy\n-> 16 x 32 x 32", "#fff1cc", w=3.4, h=1.1)  # decoder at 32
    box(10.8, ys[0], "up to 64, join the scene\n-> 11 x 64 x 64 scores", "#e8dff5", w=3.4, h=1.1)  # decoder at 64
    for y0, y1 in ((ys[0], ys[1]), (ys[1], ys[2])):                                   # encoder steps down
        arrow((2.2, y0 - 0.5), (2.2, y1 + 0.5))                                       # stride-2 convolution
    arrow((2.2, ys[2] - 0.5), (4.8, 1.2)); arrow((8.2, 1.2), (10.8, ys[2] - 0.55))    # into and out of the bottom
    for y0, y1 in ((ys[2], ys[1]), (ys[1], ys[0])):                                   # decoder steps up
        arrow((10.8, y0 + 0.55), (10.8, y1 - 0.55))                                   # upsample, join, convolve
    for y in ys:                                                                      # the skips, one per level
        arrow((3.7, y), (9.1, y), ls="--", color="#4a7bb7")                           # a copy, sent across
        ax.text(6.4, y + 0.15, "skip: a copy of this map", ha="center", fontsize=8.5, color="#4a7bb7")  # labelled
    ax.text(0.35, 4.3, "encoder (stride 2)", ha="center", va="center", rotation=90, fontsize=9)  # the left side
    ax.text(12.75, 4.3, "decoder (upsample)", ha="center", va="center", rotation=90, fontsize=9)  # the right side
    ax.set_title("Day 193: a U-Net shrinks the scene to learn what is there, then grows it back with copies of the finer maps", fontsize=11)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "unet_diagram.png"), dpi=110); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    Str, Sva, w = setup()                                                             # data, and Day 192's class weights
    demo_build(Sva)                                                                   # section 1
    runs = demo_train(Str, Sva, w)                                                    # section 2
    where = demo_where(runs, Sva)                                                     # section 3
    cut = demo_skips(runs["U-Net"]["net"], Sva)                                       # section 4
    seeds = demo_seeds(runs, Str, Sva, w)                                             # section 5
    plot_results(Sva, runs, where, cut, seeds); draw_diagram()                        # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
