"""
Day 190: IoU and Non-Max Suppression -- One Box per Object, and How to Score a Detector

Yesterday's sliding windows found nearly every digit, but each digit drew
many overlapping hits, and some hits landed on nothing. Today builds the
three tools every detector relies on:

  IoU (intersection over union): how much two boxes agree, from 0 (no
      overlap) to 1 (the same box). It does not care how big the boxes are.
  NMS (non-max suppression): keep the highest-scoring box, delete every box
      that overlaps it by more than a threshold, repeat.
  AP (average precision): the area under a detector's precision-recall
      curve, where a detection counts as correct if its IoU with an unclaimed
      true box of its class reaches a threshold (0.5, or a stricter 0.75).

  1. IoU: worked examples, and the best IoU yesterday's square windows can reach
  2. NMS: duplicates before and after, class by class or across classes
  3. AP: precision against recall, at IoU 0.5 and 0.75
  4. soft-NMS: lowering overlapping scores instead of deleting the boxes
  5. the cost of NMS as the number of boxes grows

The data and the crop classifier are Day 189's (rebuilt with the same seeds).
Settings are chosen on the first 250 validation scenes and reported on the
other 250; the test digits are still untouched.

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
sys.path.insert(0, HERE)                                # Day 189 lives here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day189_exercise as d189                      # Day 189: scenes, crops, the crop classifier, windows

NMS_THRS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)        # NMS overlap thresholds tried
SIGMAS = (0.1, 0.3, 1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 1e4, 1e6)  # soft-NMS widths tried, far past any visible decay
MIN_SCORE = 0.05                                        # windows below this score are dropped before anything else


# =============================================================================
# THE PARTS (copied unchanged into day190_exercise.py)
# =============================================================================
def iou(A, B):                                          # every box in A against every box in B: a (len(A), len(B)) matrix of IoU
    A = np.asarray(A, np.float32).reshape(-1, 4); B = np.asarray(B, np.float32).reshape(-1, 4)  # one box or many, as [x1, y1, x2, y2]
    iw = np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)  # overlap width, 0 if apart
    ih = np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)  # overlap height
    inter = iw * ih                                                                   # overlap area
    aa = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]); ab = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])  # each box's area
    return inter / (aa[:, None] + ab[None, :] - inter)                                # intersection over union


def nms(boxes, scores, thr):                            # greedy non-max suppression: indices kept, best score first
    order = np.argsort(-scores, kind="stable"); keep = []                             # highest score first
    while len(order):                                                                 # boxes still in play
        i = order[0]; keep.append(i)                                                  # the best one stays
        order = order[1:][iou(boxes[i], boxes[order[1:]])[0] <= thr]                  # drop every box overlapping it by more than thr
    return np.array(keep, int)                                                        # what survived


def nms_by_class(boxes, scores, classes, thr):          # NMS within each class separately: a 3 never deletes a 5
    keep = [np.where(classes == c)[0][nms(boxes[classes == c], scores[classes == c], thr)] for c in np.unique(classes)]  # per class
    keep = np.concatenate(keep) if keep else np.zeros(0, int)                         # together
    return keep[np.argsort(-scores[keep], kind="stable")]                             # best score first


def soft_nms(boxes, scores, sigma, floor=MIN_SCORE):    # soft-NMS: overlapping boxes have their scores lowered, not deleted
    s = scores.astype(np.float64).copy(); idx = np.arange(len(s)); keep, ks = [], []  # working scores; boxes still in play
    while len(idx):                                                                   # until none is left
        j = np.argmax(s[idx]); i = idx[j]; keep.append(i); ks.append(s[i])            # the best remaining box, with its current score
        idx = np.delete(idx, j)                                                       # out of play
        if len(idx):                                                                  # the rest
            s[idx] *= np.exp(-iou(boxes[i], boxes[idx])[0] ** 2 / sigma)              # Gaussian decay: the more overlap, the bigger the cut
            idx = idx[s[idx] > floor]                                                 # boxes pushed below the floor are gone
    return np.array(keep, int), np.array(ks)                                          # kept boxes and their lowered scores


def match(pred, gt, thr):                               # which predictions (in score order) claim a true box with IoU >= thr
    tp = np.zeros(len(pred), bool); used = np.zeros(len(gt), bool)                    # nothing claimed yet
    if len(pred) and len(gt):                                                         # something to compare
        M = iou(pred, gt)                                                             # every pair
        for i in range(len(pred)):                                                    # best score first
            m = np.where(~used, M[i], -1); j = m.argmax()                             # the best unclaimed true box
            if m[j] >= thr:                                                           # close enough
                tp[i] = True; used[j] = True                                          # a hit; that box is taken
    return tp                                                                         # True = correct detection, False = false positive


def average_precision(dets, gts, thr):                  # one class: dets per image (boxes, scores); gts per image (boxes)
    n = sum(len(g) for g in gts)                                                      # true boxes of this class
    if n == 0:                                                                        # none at all
        return np.nan                                                                 # undefined
    S, T = [], []                                                                     # scores and hit flags, over all images
    for (b, s), g in zip(dets, gts):                                                  # each image
        o = np.argsort(-s, kind="stable"); S.append(s[o]); T.append(match(b[o], g, thr))  # matched within its own image
    s = np.concatenate(S); t = np.concatenate(T)[np.argsort(-s, kind="stable")]      # every detection, best score first
    tp = np.cumsum(t); prec = tp / np.arange(1, len(t) + 1); rec = tp / n             # precision and recall after each one
    env = np.maximum.accumulate(np.concatenate([prec, [0.0]])[::-1])[::-1]            # best precision at this recall or higher
    rec = np.concatenate([[0.0], rec])                                                # recall starts at 0
    return float(np.sum((rec[1:] - rec[:-1]) * env[:-1]))                             # area under that envelope


def mean_ap(dets, gt_boxes, gt_labels, thr, n_classes=10):  # dets per image: (boxes, scores, classes); AP averaged over classes
    aps = []                                                                          # one AP per class
    for c in range(n_classes):                                                        # each digit
        dc = [(b[k == c], s[k == c]) for b, s, k in dets]                             # that class's detections
        gc = [g[l == c] for g, l in zip(gt_boxes, gt_labels)]                         # and its true boxes
        aps.append(average_precision(dc, gc, thr))                                    # its AP
    return float(np.nanmean(aps)), aps                                                # the mean, and each class


# =============================================================================
# THE DEMONSTRATIONS (lesson only)
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)  # printed


def setup():                                            # Day 189's scenes and crop classifier, rebuilt with the same seeds
    tr, va, _ = d189.split_digits()                                                   # the test digits stay untouched
    Str = d189.make_scenes(*tr, 4000, 3); Sva = d189.make_scenes(*va, 500, 4)          # as Day 189's section 1
    Xc, yc = d189.crop_examples(Str, 3, 5); Xv, yv = d189.crop_examples(Sva, 3, 6)     # as its section 4
    net = d189.cropnet(0); t = time.time()                                            # the same start
    d189.train(net, Xc, lambda out, idx: d189.ce(out, yc[idx]), 8, 2e-3, 64, 0)       # the same 8 passes
    acc = (d189.predict(net, Xv).argmax(1) == yv).mean()                              # its crop accuracy
    print(f"Day 189's crop classifier, retrained with the same seeds in {time.time() - t:.0f} s: crop accuracy {acc:.3f}")
    t = time.time(); raw = []                                                         # every window above MIN_SCORE, per scene
    for img in Sva["img"][:, 0]:                                                      # 500 validation scenes
        B, c, s, _ = d189.detect_windows(net, img, MIN_SCORE); raw.append((B, s, c))   # boxes, scores, digits
    print(f"windows scoring above {MIN_SCORE} in 500 validation scenes: {sum(len(r[0]) for r in raw) / 500:.0f} per scene "
          f"({time.time() - t:.0f} s); scenes 0-249 choose settings, 250-499 report")  # what everything else works on
    return Sva, raw                                                                   # data and raw detections


def demo_iou(Sva, raw):                                 # section 1
    head("1. IoU: how much two boxes agree")                                          # banner
    a = np.array([[0, 0, 10, 10]]); b = np.array([[5, 0, 15, 10], [0, 0, 10, 10], [20, 20, 30, 30], [2, 2, 8, 8]])  # four partners
    print(f"[0, 0, 10, 10] against [5, 0, 15, 10], itself, [20, 20, 30, 30], [2, 2, 8, 8]: "
          f"{[round(float(v), 4) for v in iou(a, b)[0]]} (by hand 50/150 = 0.3333, 1, 0, 36/100 = 0.36)")  # worked cases
    for s in (8, 16, 32):                                                             # one box shifted 2 pixels, at three sizes
        print(f"  a {s} x {s} box against itself moved 2 pixels right: IoU {iou([0, 0, s, s], [2, 0, s + 2, s])[0, 0]:.3f}")  # same shift, different IoU
    print("The same 2-pixel error costs a small box far more IoU than a large one: IoU is a relative measure.")
    best, tall = [], []                                                               # the best any window can do, per digit
    W, Bw = d189.windows(np.zeros((d189.SIZE, d189.SIZE), np.float32))                # every window's box (the same in every scene)
    for bx in Sva["boxes"]:                                                           # each validation scene
        if len(bx):                                                                   # its digits
            best.append(iou(bx, Bw).max(1)); tall.append((bx[:, 3] - bx[:, 1]) / (bx[:, 2] - bx[:, 0]))  # best window per digit; its shape
    best = np.concatenate(best); tall = np.concatenate(tall)                          # all digits
    print(f"the best IoU any of the {len(Bw):,} square windows reaches with each validation digit ({len(best):,} digits): "
          f"median {np.median(best):.3f}; share >= 0.5: {np.mean(best >= 0.5):.3f}; share >= 0.75: {np.mean(best >= 0.75):.3f}")
    for lo, hi in ((0, 1.3), (1.3, 2.0), (2.0, 99)):                                  # by how tall and narrow the digit is
        k = (tall >= lo) & (tall < hi)                                                # those digits
        print(f"  height / width {lo:.1f}-{hi if hi < 99 else 'more':}: {k.sum():5d} digits, median best IoU {np.median(best[k]):.3f}")
    print("Square windows cannot fit tall, narrow digits such as 1s: this caps what IoU 0.75 can find.")
    return best, tall                                                                 # for the figure


def run(raw, kind, val, part):                          # one way of turning raw windows into detections, for scenes in part
    out = []                                                                          # per scene: boxes, scores, classes
    for B, s, c in (raw[i] for i in part):                                            # each scene's raw windows
        if kind == "none":                                                            # everything above MIN_SCORE
            k = np.argsort(-s, kind="stable"); out.append((B[k], s[k], c[k]))         # kept, best first
        elif kind == "class":                                                         # NMS within each class
            k = nms_by_class(B, s, c, val); out.append((B[k], s[k], c[k]))            # kept
        elif kind == "all":                                                           # NMS across classes
            k = nms(B, s, val); out.append((B[k], s[k], c[k]))                        # kept
        else:                                                                         # soft-NMS within each class
            ks, ss, cs = [], [], []                                                   # pieces per class
            for cl in np.unique(c):                                                   # each class
                w = np.where(c == cl)[0]; kk, sc = soft_nms(B[w], s[w], val)          # its boxes, rescored
                ks.append(w[kk]); ss.append(sc); cs.append(np.full(len(kk), cl))      # kept
            k = np.concatenate(ks) if ks else np.zeros(0, int)                        # together
            s2 = np.concatenate(ss) if ss else np.zeros(0); c2 = np.concatenate(cs) if cs else np.zeros(0, int)  # new scores, classes
            o = np.argsort(-s2, kind="stable"); out.append((B[k][o], s2[o], c2[o]))   # best first
    return out                                                                        # detections per scene


def score(dets, Sva, part, thr=0.5):                    # mAP at an IoU threshold, for the scenes in part
    return mean_ap(dets, [Sva["boxes"][i] for i in part], [Sva["labels"][i] for i in part], thr)[0]  # mean over the 10 digits


def demo_nms(Sva, raw):                                 # section 2
    head("2. NMS: one box per digit")                                                 # banner
    A, R = range(0, 250), range(250, 500)                                             # choose on A, report on R
    none = run(raw, "none", 0, R)                                                     # no suppression
    def per_digit(dets):                                # detections with score > 0.5 per true digit, and the share of digits with exactly one
        cnt = []                                                                      # per digit
        for (B, s, c), i in zip(dets, R):                                             # each reported scene
            for b, l in zip(Sva["boxes"][i], Sva["labels"][i]):                       # each true digit
                cnt.append(int(((iou(B[s > 0.5], b)[:, 0] >= 0.5) & (c[s > 0.5] == l)).sum()))  # its correct boxes with IoU >= 0.5
        cnt = np.array(cnt); return cnt.mean(), np.mean(cnt == 1)                     # average, and exactly one
    print(f"no NMS: boxes above 0.5 per scene {np.mean([(d[1] > 0.5).sum() for d in none]):.1f}; correct boxes (IoU >= 0.5) per digit "
          f"{per_digit(none)[0]:.2f}; mAP@0.5 {score(none, Sva, R):.3f}")            # before
    res = {}                                                                          # mAP on A by setting
    for kind in ("class", "all"):                                                     # within classes, or across them
        for t in NMS_THRS:                                                            # each overlap threshold
            res[(kind, t)] = score(run(raw, kind, t, A), Sva, A)                      # chosen on A only
        print(f"NMS {'within each class' if kind == 'class' else 'across classes  '} on scenes 0-249, mAP@0.5 by threshold: "
              + ", ".join(f"{t}: {res[(kind, t)]:.3f}" for t in NMS_THRS))           # the sweep
    bk = max(res, key=res.get); print(f"best on scenes 0-249: {'within each class' if bk[0] == 'class' else 'across classes'}, threshold {bk[1]}")
    after = run(raw, bk[0], bk[1], R)                                                 # applied to R
    pd = per_digit(after)                                                             # duplicates left
    print(f"on scenes 250-499 with that choice: boxes above 0.5 per scene {np.mean([(d[1] > 0.5).sum() for d in after]):.1f}; "
          f"correct boxes per digit {pd[0]:.2f}; digits with exactly one {pd[1]:.3f}; mAP@0.5 {score(after, Sva, R):.3f}")  # after
    strict = run(raw, "all", 0.3, R); ps = per_digit(strict)                          # a strict threshold, for comparison
    print(f"for comparison, threshold 0.3 across classes: boxes above 0.5 per scene {np.mean([(d[1] > 0.5).sum() for d in strict]):.1f}; "
          f"correct boxes per digit {ps[0]:.2f}; digits with exactly one {ps[1]:.3f}; mAP@0.5 {score(strict, Sva, R):.3f}")  # fewer duplicates, lower mAP
    top, bst = [], []                                                                 # per digit: the top-scoring window's IoU, and the best one's
    for (B, s, c), i in zip(none, R):                                                 # each reported scene, before NMS
        for b, l in zip(Sva["boxes"][i], Sva["labels"][i]):                           # each true digit
            k = (c == l) & (iou(B, b)[:, 0] > 0.3)                                    # windows of its class that overlap it
            if k.any():                                                               # some do
                v = iou(B[k], b)[:, 0]; top.append(v[np.argmax(s[k])]); bst.append(v.max())  # the most confident one, and the best placed
    top, bst = np.array(top), np.array(bst)                                           # as arrays
    print(f"per digit, among windows of its class overlapping it (IoU > 0.3): the most confident window's IoU, median {np.median(top):.3f}; "
          f"the best-placed window's IoU, median {np.median(bst):.3f}; the most confident is the best placed for "
          f"{np.mean(top == bst):.3f} of digits")                                     # why strict NMS hurts here
    return res, bk, none, after, strict                                               # for later sections


def demo_ap(Sva, raw, bk, after):                       # section 3
    head("3. Average precision: precision against recall")                            # banner
    R = range(250, 500)                                                               # reported scenes
    d1 = [(np.array([[0, 0, 10, 10], [20, 0, 30, 10], [0, 20, 10, 30]]), np.array([0.9, 0.8, 0.7]))]  # three detections in one image
    g1 = [np.array([[0, 0, 10, 10], [0, 20, 10, 30]])]                                # two true boxes
    print(f"hand case: scores 0.9 (hit), 0.8 (miss), 0.7 (hit), 2 true boxes: AP {average_precision(d1, g1, 0.5):.4f} "
          f"(by hand recall 0.5 at precision 1, then recall 1 at precision 2/3: 0.5 x 1 + 0.5 x 0.6667 = 0.8333)")
    for thr in (0.5, 0.75):                                                           # loose and strict
        m, aps = mean_ap(after, [Sva["boxes"][i] for i in R], [Sva["labels"][i] for i in R], thr)  # per class
        print(f"mAP@{thr} on scenes 250-499: {m:.3f}; per digit " + " ".join(f"{d}:{a:.2f}" for d, a in enumerate(aps)))  # one line
    curves = {}                                                                       # precision-recall curves, all classes pooled
    for thr in (0.5, 0.75):                                                           # loose and strict
        S, T, n = [], [], 0                                                           # pooled over images, matched class by class
        for (B, s, c), i in zip(after, R):                                            # each scene
            for cl in np.unique(np.concatenate([c, Sva["labels"][i]])):               # each class present
                k = c == cl; g = Sva["boxes"][i][Sva["labels"][i] == cl]; n += len(g)  # its detections and true boxes
                S.append(s[k]); T.append(match(B[k], g, thr))                         # matched
        s = np.concatenate(S); t = np.concatenate(T)[np.argsort(-s, kind="stable")]   # best first
        curves[thr] = (np.cumsum(t) / n, np.cumsum(t) / np.arange(1, len(t) + 1))     # recall, precision
        print(f"pooled over digits at IoU {thr}: highest recall reached {curves[thr][0][-1]:.3f}")  # how much the windows can find
    return curves                                                                     # for the figure


def demo_soft(Sva, raw, res, bk):                       # section 4
    head("4. Soft-NMS: lower the scores of overlapping boxes instead of deleting them")  # banner
    A, R = range(0, 250), range(250, 500)                                             # choose on A, report on R
    sres = {sg: score(run(raw, "soft", sg, A), Sva, A) for sg in SIGMAS}              # each width, on A
    print("soft-NMS within each class on scenes 0-249, mAP@0.5 by sigma: " + ", ".join(f"{sg:g}: {v:.3f}" for sg, v in sres.items()))
    nA = score(run(raw, "none", 0, A), Sva, A)                                        # no suppression at all, on A
    allsc = np.concatenate([r[1] for r in raw])                                       # every raw window's score
    print(f"no NMS on scenes 0-249: mAP@0.5 {nA:.3f}; raw windows scoring >= 0.999: {np.mean(allsc >= 0.999):.3f} of {len(allsc):,}")
    for sg in (1e4, 1e6):                                                             # widths where the decay is tiny
        print(f"  sigma {sg:g}: a box with IoU 0.9 keeps {np.exp(-0.81 / sg):.7f} of its score")  # how little the score moves
    print("A cut too small to see still moves a duplicate below another digit's untouched score: AP depends only on the order.")
    bs = max(sres, key=sres.get)                                                      # best width
    print(f"best sigma {bs:g} ({sres[bs]:.3f}) against the best hard NMS ({res[bk]:.3f}) on scenes 0-249")  # both chosen on A
    for thr in (0.5, 0.75):                                                           # report both on R
        h = score(run(raw, bk[0], bk[1], R), Sva, R, thr); sft = score(run(raw, "soft", bs, R), Sva, R, thr)  # both ways
        print(f"scenes 250-499, mAP@{thr}: hard NMS {h:.3f}, soft-NMS {sft:.3f}")      # one line
    return sres, bs, nA                                                               # for the figure


def demo_speed():                                       # section 5
    head("5. The cost of NMS")                                                        # banner
    rng = np.random.RandomState(0); out = {}                                          # random boxes
    for n in (100, 1000, 3000):                                                       # box counts
        xy = rng.uniform(0, 60, (n, 2)); wh = rng.uniform(8, 30, (n, 2))              # corners and sizes
        B = np.concatenate([xy, xy + wh], 1).astype(np.float32); s = rng.rand(n)      # boxes and scores
        ts = []                                                                       # repeated timings
        for _ in range(5):                                                            # five runs
            t = time.perf_counter(); k = nms(B, s, 0.5); ts.append(time.perf_counter() - t)  # greedy NMS
        t = time.perf_counter(); M = iou(B, B); tm = time.perf_counter() - t         # the full IoU matrix at once
        out[n] = (np.median(ts) * 1000, len(k), tm * 1000)                           # median ms, kept, matrix ms
        print(f"{n:5d} random boxes: NMS kept {len(k)} in {out[n][0]:.1f} ms (median of 5); the full {n} x {n} IoU matrix "
              f"takes {out[n][2]:.1f} ms and {M.nbytes / 1e6:.1f} MB")                # one line
    print("Greedy NMS computes one row of IoU per kept box, so its cost grows with boxes x kept boxes; "
          "throwing away low scores first (here, below 0.05) keeps it small.")
    return out                                                                        # for the figure


def plot_results(Sva, raw, best, tall, res, none, strict, curves, sres, bs, bk, nA):  # six panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.6))                                   # 2 x 3 panels
    a = ax[0, 0]                                                                      # panel 1: best IoU by shape
    a.scatter(tall, best, s=4, alpha=0.4, color="#4a7bb7"); a.axhline(0.5, color="#555555", ls=":"); a.axhline(0.75, color="#c44e52", ls=":")  # digits
    a.set_xlabel("digit box height / width"); a.set_ylabel("best IoU of any square window"); a.set_xlim(0.8, 6)  # axes
    a.set_title("1. Square windows cannot fit narrow digits", fontsize=10)            # title
    k = 255; img = Sva["img"][k, 0]                                                   # one reported scene
    for a, (B, s, c), t in ((ax[0, 1], none[k - 250], "2a. No NMS"), (ax[0, 2], strict[k - 250], "2b. NMS at 0.3")):  # before and after
        a.imshow(img, cmap="gray", vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([])  # the scene
        a.set_xlim(-0.5, 63.5); a.set_ylim(63.5, -0.5)                                # the scene's own frame
        for b, sc_, cl in zip(B[s > 0.5], s[s > 0.5], c[s > 0.5]):                    # boxes above 0.5
            a.add_patch(plt.Rectangle((b[0] - 0.5, b[1] - 0.5), b[2] - b[0], b[3] - b[1], fill=False, ec="#e8463d", lw=0.7))  # drawn
            if t.startswith("2b"):                                                    # label the survivors
                a.text(max(b[0], 0) + 0.5, max(b[1], 0) + 2.5, f"{cl} {sc_:.2f}", color="#ffd23d", fontsize=8, clip_on=True)  # digit and score, inside the box
        for b in Sva["boxes"][k]:                                                     # true boxes
            a.add_patch(plt.Rectangle((b[0] - 0.5, b[1] - 0.5), b[2] - b[0], b[3] - b[1], fill=False, ec="#55d068", lw=1.2, ls="--"))  # dashed green
        a.set_title(f"{t}: {(s > 0.5).sum()} boxes above 0.5 (green dashed: truth)", fontsize=10)  # title
    a = ax[1, 0]                                                                      # panel 3: NMS sweep
    for kind, c, lab in (("class", "#4a7bb7", "within each class"), ("all", "#dd8452", "across classes")):  # two ways
        a.plot(NMS_THRS, [res[(kind, t)] for t in NMS_THRS], "o-", color=c, label=lab)  # curves
    a.set_xlabel("NMS IoU threshold"); a.set_ylabel("mAP@0.5 (scenes 0-249)"); a.legend(fontsize=8.5)  # axes
    a.set_title("3. Choosing the NMS threshold", fontsize=10)                         # title
    a = ax[1, 1]                                                                      # panel 4: PR curves
    for thr, c in ((0.5, "#4a7bb7"), (0.75, "#c44e52")):                              # loose and strict
        a.plot(curves[thr][0], curves[thr][1], color=c, label=f"IoU >= {thr}")         # recall, precision
    a.set_xlabel("recall"); a.set_ylabel("precision"); a.set_xlim(0, 1); a.set_ylim(0, 1.02); a.legend(fontsize=8.5)  # axes
    a.set_title("4. Precision against recall, after NMS (scenes 250-499)", fontsize=10)  # title
    a = ax[1, 2]                                                                      # panel 5: soft-NMS sweep
    a.semilogx(SIGMAS, [sres[sg] for sg in SIGMAS], "s-", color="#55a868", label="soft-NMS")  # curve, on a log axis
    a.axhline(nA, color="#888888", ls="--", label=f"no NMS ({nA:.3f})")              # the other end
    a.axhline(res[bk], color="#4a7bb7", ls=":", label=f"best hard NMS ({res[bk]:.3f})")  # reference
    a.set_xlabel("soft-NMS sigma (log scale)"); a.set_ylabel("mAP@0.5 (scenes 0-249)"); a.legend(fontsize=8.5)  # axes
    a.set_title("5. Soft-NMS against hard NMS", fontsize=10)                          # title
    fig.suptitle("Day 190: IoU, non-max suppression and average precision on Day 189's sliding windows", fontsize=12)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "iou_nms_results.png"), dpi=120); plt.close(fig)  # saved


def draw_diagram():                                     # IoU and greedy NMS
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 4.8)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.8); ax.axis("off")  # a blank canvas
    ax.add_patch(plt.Rectangle((0.4, 1.6), 1.6, 1.6, fc="#dbe8f5", ec="black", alpha=0.8))  # box A
    ax.add_patch(plt.Rectangle((1.2, 1.0), 1.6, 1.6, fc="#f5dbdb", ec="black", alpha=0.8))  # box B
    ax.add_patch(plt.Rectangle((1.2, 1.6), 0.8, 1.0, fc="#b08fc7", ec="black"))       # their overlap
    ax.text(1.6, 3.6, "IoU = overlap / (A + B - overlap)", ha="center", fontsize=10)  # the formula
    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label
    def arrow(x0, y0, x1, y1):                          # an arrow
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3))  # drawn
    box(4.0, 1.8, 2.2, 1.4, "boxes with scores\n(drop < 0.05)", "#e3f1dc")             # step 1
    box(6.8, 1.8, 2.2, 1.4, "keep the highest\nscoring box", "#dbe8f5")                # step 2
    box(9.6, 1.8, 2.4, 1.4, "delete boxes with\nIoU > threshold\n(same class)", "#f5dbdb")  # step 3
    box(9.6, 0.1, 2.4, 1.2, "AP: match at IoU >= 0.5,\narea under precision-\nrecall curve", "#fff1cc")  # scoring
    arrow(6.2, 2.5, 6.8, 2.5); arrow(9.0, 2.5, 9.6, 2.5); arrow(10.8, 1.8, 10.8, 1.3)  # the flow
    ax.annotate("", (7.9, 3.2), (10.8, 3.2), arrowprops=dict(arrowstyle="->", lw=1.3, connectionstyle="arc3,rad=0.35"))  # repeat
    ax.text(9.35, 4.05, "repeat while boxes remain", ha="center", fontsize=9)         # its label
    ax.set_title("Day 190: IoU, greedy non-max suppression, and average precision", fontsize=11)  # title
    fig.savefig(os.path.join(HERE, "iou_nms_diagram.png"), dpi=130, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    Sva, raw = setup()                                                                # data, classifier, raw windows
    best, tall = demo_iou(Sva, raw)                                                   # section 1
    res, bk, none, after, strict = demo_nms(Sva, raw)                                 # section 2
    curves = demo_ap(Sva, raw, bk, after)                                             # section 3
    sres, bs, nA = demo_soft(Sva, raw, res, bk)                                       # section 4
    demo_speed()                                                                      # section 5
    plot_results(Sva, raw, best, tall, res, none, strict, curves, sres, bs, bk, nA); draw_diagram()  # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
