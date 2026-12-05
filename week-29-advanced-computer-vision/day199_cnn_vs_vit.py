"""
Day 199: CNNs against ViTs -- Honest Tradeoffs on Real Data

A convolution is built to look at small neighbourhoods and to reuse the
same filter everywhere; that is a strong assumption about pictures (an
'inductive bias'). A vision transformer assumes almost nothing: every
patch may attend to every other, and where things are must be learned
from the position vectors. The usual claim is that the CNN wins with
little data and the ViT catches up with a lot. Today measures it on
MNIST with Day 196's CNN and Day 198's ViT, of similar size.

  1. size and cost: numbers learned, multiply-adds per image, time
  2. how much data each needs: 1,000 to 30,000 training digits, the same
     number of training examples seen
  3. does augmentation (Day 196's shift) help one more than the other?
  4. moved digits: accuracy and consistency when every digit is shifted
     by 1 to 4 pixels
  5. a summary table of the tradeoffs measured today

Settings were fixed before the run; the best pass is kept by accuracy on
validation digits 0-4,999 (A) and results are reported on validation
digits 5,000-9,999 (R). MNIST's test digits are not used today.

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 28 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import copy                                            # copy: deepcopy, to keep the best pass
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Days 196-198 live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day196_exercise as d196                      # Day 196: digit_cnn, shift, train_aug, evaluate
    import day198_exercise as d198                      # Day 198: vit; Day 197 and Day 189 inside
d197, d189 = d198.d197, d198.d189                       # Day 197's patch layers; Day 189's FastConv, predict, split_digits
Dense, Net = d189.Dense, d189.Net                       # Day 136's layers, unchanged

SIZES = (1000, 3000, 10000, 30000)                      # training digits tried in section 2
SEEN = 150000                                           # training examples seen by every run (passes = SEEN / size)
LR, BATCH = 1e-3, 64                                    # Adam's step size and batch, as Days 196-198
AUG_SIZES = (1000, 10000)                               # sizes retrained with Day 196's shift in section 3
SHIFTS = (1, 2, 3, 4)                                   # pixels moved in section 4
VIT_KW = dict(p=4, d=64, depth=4, heads=4, mlp=128)     # Day 198's MNIST ViT


# =============================================================================
# THE PARTS (copied unchanged into day199_exercise.py)
# =============================================================================
def n_params(net):                                      # how many numbers a network learns (one-number stand-ins excluded)
    return int(sum(W.size + (b.size if b.size > 1 else 0) for W, b in net.net))      # every weight and bias


def macs(net, X):                                       # multiply-adds per image for one forward pass of X[:1]
    def count(L, A):                                    # one layer's multiply-adds, given its input A; returns (count, output)
        Y = L.forward(A)                                                              # run it, to know the shapes
        if isinstance(L, d189.FastConv):                                              # rows of patches times the kernel matrix
            return L.cache[2].size * len(L.W), Y                                      # (positions x C k k) x Cout
        if isinstance(L, d197.PatchEmbed):                                            # tokens times the embedding matrix
            return L.T.size * L.W.shape[1], Y                                         # (N x C p p) x d
        if isinstance(L, Dense):                                                      # Dense and TokenDense: rows times the matrix
            return A.size * L.W.shape[1], Y                                           # (rows x a) x b
        if isinstance(L, d198.MHSA):                                                  # four projections, plus scores and mixing
            n, d = A.shape[1], A.shape[2]                                             # tokens, numbers per token
            return 4 * n * d * d + 2 * n * n * d, Y                                   # Q, K, V, O; Q K^T; A V
        if isinstance(L, d198.PostBlock):                                             # Day 78's block: attention and its MLP
            n, d = A.shape[1], A.shape[2]; mlp = L.P["W1"].shape[1]                   # sizes
            return 4 * n * d * d + 2 * n * n * d + 2 * n * d * mlp, Y                 # attention, then two MLP layers
        if isinstance(L, d198.Residual):                                              # its branch, layer by layer
            total, B = 0, A                                                           # nothing yet
            for s in L.layers:                                                        # each layer of the branch
                c, B = count(s, B); total += c                                        # its count
            return total, Y                                                           # the branch's total
        return 0, Y                                                                   # norms, activations, pooling: not counted
    total, A = 0, X[:1]                                                               # one image
    for L in net.layers:                                                              # each layer in turn
        c, A = count(L, A); total += c                                                # its multiply-adds
    return int(total)                                                                 # per image


def translate(X, dy, dx):                               # every image moved dy down and dx right; zeros come in at the edges
    out = np.zeros_like(X); H, W = X.shape[-2:]                                       # an empty canvas
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))  # rows to copy from and to
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))  # columns to copy from and to
    out[..., yd, xd] = X[..., ys, xs]                                                 # the moved picture
    return out                                                                        # same shape


def consistency(net, X, dy, dx):                        # share of images whose predicted class survives the move
    a = d189.predict(net, X).argmax(1); b = d189.predict(net, translate(X, dy, dx)).argmax(1)  # before and after
    return float((a == b).mean())                                                     # the share unchanged


def time_per_image(net, X, reps=5):                     # median seconds per image of a forward pass over X
    ts = []                                                                           # one timing per repeat
    for _ in range(reps):                                                             # several, as timings swing here
        t0 = time.perf_counter(); d189.predict(net, X); ts.append((time.perf_counter() - t0) / len(X))  # per image
    return float(np.median(ts))                                                       # the median


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


MAKERS = {"CNN": lambda: d196.digit_cnn(0), "ViT": lambda: d198.vit(0, **VIT_KW)}  # Day 196's CNN and Day 198's ViT, from seed 0


def setup():                                            # the digits used today
    tr, va, _ = d189.split_digits()                                                   # MNIST's test digits stay untouched
    X = tr[0].reshape(-1, 1, 28, 28); y = tr[1]                                       # all 50,000 training digits (the first N are used)
    V = va[0].reshape(-1, 1, 28, 28); w = va[1]                                       # validation digits
    return X, y, V[:5000], w[:5000], V[5000:], w[5000:]                               # training; A (best pass); R (report)


def fit(kind, X, y, XA, yA, aug=None):                  # train one network on X; keep its best pass on A
    net = MAKERS[kind](); passes = max(1, SEEN // len(X)); best = dict(a=-1.0)        # fresh weights; passes for the same examples seen
    def watch(n):                                       # after every pass
        a = float((d189.predict(n, XA).argmax(1) == yA).mean())                       # accuracy on A
        if a > best["a"]:                                                             # the best so far
            best.update(a=a, net=copy.deepcopy(n), ep=len(hist) + 1)                  # a frozen copy
        hist.append(a); return a                                                      # trajectory
    hist = []; t0 = time.time()                                                       # trajectory; start
    d196.train_aug(net, X, y, aug, passes, LR, BATCH, 0, watch)                       # Day 196's loop (aug None: plain training)
    return best, hist, (time.time() - t0) / passes                                    # the best pass, the trajectory, seconds a pass


def demo_cost(X):                                       # section 1
    head("1. Size and cost of the two networks")                                      # banner
    out = {}                                                                          # kind -> numbers
    for kind, make in MAKERS.items():                                                 # each kind
        net = make(); p, m, t = n_params(net), macs(net, X), time_per_image(net, X[:2000])  # size, work, time
        out[kind] = dict(params=p, macs=m, ms=1000 * t)                               # kept
        print(f"{kind}: {p:,} numbers learned; {m:,} multiply-adds per image; {1000 * t:.3f} ms per image to predict (median of 5, batches of 500)")
    print(f"ViT / CNN: {out['ViT']['params'] / out['CNN']['params']:.2f} x the numbers learned, {out['ViT']['macs'] / out['CNN']['macs']:.1f} x the "
          f"multiply-adds, {out['ViT']['ms'] / out['CNN']['ms']:.1f} x the time per image")
    return out                                                                        # for section 5


def demo_data(X, y, XA, yA, XR, yR):                    # section 2
    head(f"2. How much data each needs: every run sees {SEEN:,} training examples")   # banner
    res = {}                                                                          # (kind, size) -> results
    for n in SIZES:                                                                   # each training-set size
        for kind in MAKERS:                                                           # each kind
            best, hist, sp = fit(kind, X[:n], y[:n], XA, yA); r = d196.evaluate(best["net"], XR, yR)  # trained; reported on R
            res[(kind, n)] = dict(r=r, net=best["net"], hist=hist, sp=sp, ep=best["ep"])  # kept
            print(f"{kind} on {n:6,d} digits ({len(hist):3d} passes): accuracy on R {r['acc']:.4f}, NLL {r['nll']:.3f}; best pass on A {best['ep']}; "
                  f"{sp:.1f} s a pass")
    for n in SIZES:                                                                   # the gap at each size
        print(f"{n:6,d} digits: CNN minus ViT accuracy {res[('CNN', n)]['r']['acc'] - res[('ViT', n)]['r']['acc']:+.4f}")
    return res                                                                        # for sections 3-5


def demo_aug(X, y, XA, yA, XR, yR, res):                # section 3
    head("3. Does Day 196's 2-pixel shift help one more than the other?")             # banner
    aug = lambda Xb, Tb, r: d196.shift(Xb, Tb, 2, r)                                  # Day 196's classic augmentation
    out = {}                                                                          # (kind, size) -> results with the shift
    for n in AUG_SIZES:                                                               # two sizes
        for kind in MAKERS:                                                           # each kind
            best, _, _ = fit(kind, X[:n], y[:n], XA, yA, aug); r = d196.evaluate(best["net"], XR, yR)  # trained with the shift
            out[(kind, n)] = dict(r=r, net=best["net"]); a0 = res[(kind, n)]["r"]["acc"]  # kept; without it
            print(f"{kind} on {n:6,d} digits: without shift {a0:.4f}, with shift {r['acc']:.4f} (gain {r['acc'] - a0:+.4f})")
    return out                                                                        # for sections 4-5


def demo_moves(XR, yR, res, aug):                       # section 4
    head("4. Moved digits: every R digit shifted right by 1-4 pixels (10,000-digit networks)")  # banner
    nets = {f"{k}": res[(k, 10000)]["net"] for k in MAKERS}                           # plain training
    nets.update({f"{k} + shift": aug[(k, 10000)]["net"] for k in MAKERS})             # trained with the shift
    out = {}                                                                          # name -> accuracies by shift
    for name, net in nets.items():                                                    # each network
        accs = [float((d189.predict(net, translate(XR, 0, s)).argmax(1) == yR).mean()) for s in (0,) + SHIFTS]  # accuracy after each move
        cons = [consistency(net, XR, 0, s) for s in SHIFTS]                           # same answer as before the move?
        out[name] = (accs, cons)                                                      # kept
        print(f"{name:12s}: accuracy " + ", ".join(f"{s} px {a:.4f}" for s, a in zip((0,) + SHIFTS, accs)) +
              "; same answer as unmoved " + ", ".join(f"{c:.3f}" for c in cons))
    return out                                                                        # for the figure


def demo_summary(cost, res, aug, moves):                # section 5
    head("5. The tradeoffs measured today")                                           # banner
    for kind in MAKERS:                                                               # one line each
        small, big = res[(kind, SIZES[0])]["r"]["acc"], res[(kind, SIZES[-1])]["r"]["acc"]  # least and most data
        print(f"{kind}: {cost[kind]['params']:,} numbers, {cost[kind]['macs']:,} multiply-adds, {cost[kind]['ms']:.3f} ms per image; "
              f"accuracy {small:.4f} with {SIZES[0]:,} digits, {big:.4f} with {SIZES[-1]:,}; {res[(kind, 10000)]['sp']:.1f} s a pass on 10,000; "
              f"4-pixel move: {moves[kind][0][-1]:.4f}")


def plot_results(X, cost, res, aug, moves):             # six panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5)); col = {"CNN": "#c44e52", "ViT": "#4a7bb7"}  # 2 x 3 panels; a colour per kind
    a = ax[0, 0]                                                                      # panel 1: accuracy against data
    for k in MAKERS:                                                                  # each kind
        a.plot(SIZES, [res[(k, n)]["r"]["acc"] for n in SIZES], "o-", color=col[k], label=k)  # its curve
        a.plot(AUG_SIZES, [aug[(k, n)]["r"]["acc"] for n in AUG_SIZES], "s--", color=col[k], alpha=0.6, label=f"{k} + shift")  # with the shift
    a.set_xscale("log"); a.set_xlabel("training digits"); a.set_ylabel("accuracy on R"); a.legend(fontsize=8)  # axes and title
    a.set_title(f"1. Accuracy against data ({SEEN:,} examples seen each)", fontsize=10)  # title
    a = ax[0, 1]                                                                      # panel 2: NLL against data
    for k in MAKERS:                                                                  # each kind
        a.plot(SIZES, [res[(k, n)]["r"]["nll"] for n in SIZES], "o-", color=col[k], label=k)  # its curve
    a.set_xscale("log"); a.set_xlabel("training digits"); a.set_ylabel("NLL on R"); a.legend(fontsize=8); a.set_title("2. Surprise at the right answer", fontsize=10)  # axes and title
    a = ax[0, 2]                                                                      # panel 3: trajectories at 10,000
    for k in MAKERS:                                                                  # each kind
        h = res[(k, 10000)]["hist"]; a.plot(range(1, len(h) + 1), h, "o-", ms=3, color=col[k], label=f"{k}, 10,000 digits")  # per pass
        h = res[(k, 1000)]["hist"]; a.plot(np.arange(1, len(h) + 1) / 10, h, color=col[k], alpha=0.5, lw=1, label=f"{k}, 1,000 digits (passes / 10)")  # its trajectory
    a.set_xlabel("pass over 10,000 digits (or tenth of a pass over 1,000)"); a.set_ylabel("accuracy on A"); a.legend(fontsize=7.5)  # axes and title
    a.set_title("3. Learning during training", fontsize=10)                           # title
    a = ax[1, 0]                                                                      # panel 4: moved digits
    for name, (accs, _) in moves.items():                                             # each network
        k = name.split()[0]; a.plot((0,) + SHIFTS, accs, "o-" if "shift" not in name else "s--", color=col[k], label=name)  # accuracy by move
    a.set_xlabel("pixels moved right"); a.set_ylabel("accuracy on R"); a.legend(fontsize=8); a.set_title("4. Digits moved sideways", fontsize=10)  # axes and title
    a = ax[1, 1]                                                                      # panel 5: the same digit moved
    tiles = np.ones((30, 5 * 30))                                                     # five copies
    for i, s in enumerate((0,) + SHIFTS):                                             # each move
        tiles[1:29, i * 30 + 1:i * 30 + 29] = 1 - translate(X[:1], 0, s)[0, 0]       # dark ink on white
    a.imshow(tiles, cmap="gray", vmin=0, vmax=1); a.set_xticks([15 + 30 * i for i in range(5)]); a.set_xticklabels([f"{s} px" for s in (0,) + SHIFTS])  # the pictures, dark ink on white
    a.set_yticks([]); a.set_title("5. One digit, moved 0-4 pixels (4 = one ViT patch)", fontsize=10)  # title
    a = ax[1, 2]                                                                      # panel 6: cost
    names = ["numbers learned\n(thousands)", "multiply-adds\n(millions)", "ms per image"]  # three measures
    vals = {k: [cost[k]["params"] / 1e3, cost[k]["macs"] / 1e6, cost[k]["ms"]] for k in MAKERS}  # scaled
    xx = np.arange(3)                                                                 # positions
    for j, k in enumerate(MAKERS):                                                    # each kind
        a.bar(xx + (j - 0.5) * 0.38, vals[k], 0.38, color=col[k], label=k)           # its bars
        for i, v in enumerate(vals[k]):                                               # values on the bars
            a.text(xx[i] + (j - 0.5) * 0.38, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)  # the value on its bar
    a.set_yscale("log"); a.set_xticks(xx); a.set_xticklabels(names, fontsize=8.5); a.legend(fontsize=8); a.set_title("6. Size and cost (log scale)", fontsize=10)  # axes and title
    fig.suptitle("Day 199: Day 196's CNN against Day 198's ViT on MNIST", fontsize=12)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "cnn_vs_vit_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # what each network assumes
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 4.6)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.6); ax.axis("off")  # a blank canvas
    def box(x, y, t, c, w=3.0, h=1.1):                 # a labelled box, centred at (x, y)
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=c, ec="black"))   # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9)                        # its label
    def arrow(p, q):                                    # an arrow from p to q
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="->", lw=1.3))               # drawn
    box(1.6, 2.3, "28 x 28 digit", "#e3f1dc", w=2.2)                                  # input
    box(5.2, 3.5, "CNN: 4 x 4 filters, stride 2,\nthe same filter at every place", "#f5dbdb", w=3.6)  # CNN
    box(5.2, 1.1, "ViT: 49 patches; any patch may\nattend to any other", "#dbe8f5", w=3.6)  # ViT
    box(9.6, 3.5, "built in: nearby pixels matter,\nand a pattern means the same anywhere", "#fff1cc", w=4.2)  # CNN's assumption
    box(9.6, 1.1, "built in: almost nothing; where things are\nis learned from the position vectors", "#fff1cc", w=4.2)  # ViT's assumption
    box(12.9, 2.3, "10 scores", "#e8dff5", w=1.6)                                     # output
    arrow((2.7, 2.6), (3.4, 3.3)); arrow((2.7, 2.0), (3.4, 1.3)); arrow((7.0, 3.5), (7.5, 3.5)); arrow((7.0, 1.1), (7.5, 1.1))  # flow
    arrow((11.7, 3.2), (12.3, 2.6)); arrow((11.7, 1.4), (12.3, 2.0))                  # to the output
    ax.text(7.0, 2.3, "the question today: what does each assumption cost or buy, measured?", ha="center", fontsize=9.5)  # the point
    ax.set_title("Day 199: two ways to read a digit", fontsize=11)                     # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "cnn_vs_vit_diagram.png"), dpi=110); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    X, y, XA, yA, XR, yR = setup()                                                    # the digits
    cost = demo_cost(X)                                                               # section 1
    res = demo_data(X, y, XA, yA, XR, yR)                                             # section 2
    aug = demo_aug(X, y, XA, yA, XR, yR, res)                                         # section 3
    moves = demo_moves(XR, yR, res, aug)                                              # section 4
    demo_summary(cost, res, aug, moves)                                               # section 5
    plot_results(X, cost, res, aug, moves); draw_diagram()                            # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
