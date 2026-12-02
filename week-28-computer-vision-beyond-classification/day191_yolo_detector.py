"""
Day 191: A Simplified YOLO-Style Detector -- Every Object in One Pass

Day 189's sliding windows asked a classifier about 1,109 crops per scene,
and Day 190 showed their two limits: square windows cannot fit narrow
digits, and the classifier's scores do not say which window is placed best.

A YOLO-style detector ("you only look once") looks at the whole scene once.
The scene is divided into an 8 x 8 grid of cells, 8 pixels each. The cell
holding a digit's centre is responsible for it and predicts, from one
network pass:

  objectness   is a digit's centre in this cell?           (1 number)
  box          where in the cell the centre is, and the box's width and
               height (any shape, not only squares)          (4 numbers)
  digit        which digit it is                             (10 numbers)

so the network outputs 15 numbers for each of the 64 cells. Day 190's NMS
removes duplicates and its mAP scores the result.

  1. the grid: encoding boxes as targets, and decoding them back
  2. training: mAP on validation scenes 0-249 after every pass, keeping the
     best network seen
  3. against Day 190's sliding windows on the same scenes, and the time
  4. Day 190's two problems, checked again: narrow digits, and scores
     that do not rank placement
  5. crowding: more digits than training showed, overlapping digits, and
     two digit centres in one cell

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
sys.path.insert(0, HERE)                                # Days 189 and 190 live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day189_exercise as d189                      # Day 189: scenes, FastConv, training loop, sliding windows
    import day190_exercise as d190                      # Day 190: IoU, NMS, average precision
FastConv, Act, Net = d189.FastConv, d189.Act, d189.Net  # the layers

GRID, CELL, ANCHOR = 8, 8, 20.0                         # an 8 x 8 grid of 8-pixel cells; box sizes are predicted relative to 20 pixels
LAM_BOX, LAM_NOOBJ = 5.0, 0.5                           # loss weights: box error counts 5x; cells without a digit count half
N_TRAIN, EPOCHS, LR = 8000, 15, 2e-3                    # training scenes, passes, Adam's step size
NMS_THRS = (0.3, 0.4, 0.5, 0.6, 0.7)                    # NMS thresholds tried on scenes 0-249
MIN_SCORE = d190.MIN_SCORE                              # boxes scoring below 0.05 are dropped, as on Day 190


# =============================================================================
# THE PARTS (copied unchanged into day191_exercise.py)
# =============================================================================
def sig(z):                                             # the logistic sigmoid, written with tanh so it never overflows
    return 0.5 * (1 + np.tanh(0.5 * z))                                               # 1 / (1 + e^-z)


def yolo_net(seed, c=(16, 32, 64)):                     # 64 x 64 scene -> 15 numbers for each of the 8 x 8 cells
    r = np.random.RandomState(seed)                                                   # the weights' start
    return Net([FastConv(1, c[0], 4, 2, 1, r, True), Act("relu"),                     # 64 -> 32; the image needs no gradient
                FastConv(c[0], c[1], 4, 2, 1, r), Act("relu"),                        # 32 -> 16
                FastConv(c[1], c[2], 4, 2, 1, r), Act("relu"),                        # 16 -> 8: one position per cell
                FastConv(c[2], c[2], 3, 1, 1, r), Act("relu"),                        # each cell looks at its neighbours
                FastConv(c[2], 15, 1, 1, 0, r)])                                      # per cell: objectness, 4 box numbers, 10 digit scores


def encode(boxes, labels):                              # true boxes -> the (6, 8, 8) target grid, and how many digits it could not hold
    T = np.zeros((6, GRID, GRID), np.float32); lost = 0; area = np.zeros((GRID, GRID))  # rows: object, tx, ty, tw, th, digit
    for b, l in zip(boxes, labels):                                                   # each digit
        cx, cy, w, h = d189.xyxy_to_cxcywh(b); i, j = int(cy // CELL), int(cx // CELL)  # its centre, and the cell that holds it
        if T[0, i, j]:                                                                # another digit already has this cell
            lost += 1                                                                 # one of the two cannot be learned
            if w * h <= area[i, j]:                                                   # the larger digit keeps the cell
                continue                                                              # this one is dropped
        area[i, j] = w * h                                                            # the cell's digit size
        T[:, i, j] = (1, cx / CELL - j, cy / CELL - i, np.log(w / ANCHOR), np.log(h / ANCHOR), l)  # the six targets
    return T, lost                                                                    # targets, and digits lost to collisions


def yolo_loss(out, T, lam_box=LAM_BOX, lam_noobj=LAM_NOOBJ):  # out: (m, 15, 8, 8) network outputs; T: (m, 6, 8, 8) targets
    m = len(out); obj = T[:, 0]; pos = obj > 0; g = np.zeros_like(out)               # which cells hold a digit; the gradient
    o = out[:, 0]; p = sig(o); wt = np.where(pos, 1.0, lam_noobj)                     # objectness logits and their weights
    lo = (wt * (np.logaddexp(0, o) - obj * o)).sum() / m; g[:, 0] = wt * (p - obj) / m  # weighted binary cross-entropy
    px, py = sig(out[:, 1]), sig(out[:, 2])                                           # predicted centre within the cell, in [0, 1]
    dx, dy = (px - T[:, 1]) * pos, (py - T[:, 2]) * pos                               # centre errors, only where a digit is
    dw, dh = (out[:, 3] - T[:, 3]) * pos, (out[:, 4] - T[:, 4]) * pos                 # log-size errors, only where a digit is
    lb = lam_box * (dx ** 2 + dy ** 2 + dw ** 2 + dh ** 2).sum() / m                  # squared box error
    g[:, 1] = lam_box * 2 * dx * px * (1 - px) / m; g[:, 2] = lam_box * 2 * dy * py * (1 - py) / m  # through the sigmoid
    g[:, 3] = lam_box * 2 * dw / m; g[:, 4] = lam_box * 2 * dh / m                    # straight through
    L = out[:, 5:].transpose(0, 2, 3, 1)[pos]; y = T[:, 5][pos].astype(int)          # digit scores and labels of the digit cells
    lc, dL = d189.ce(L, y) if len(y) else (0.0, np.zeros_like(L))                     # Day 189's cross-entropy (averaged over those cells)
    gc = np.zeros((m, GRID, GRID, 10), out.dtype); gc[pos] = dL * len(y) / m          # rescaled to a per-scene average
    g[:, 5:] = gc.transpose(0, 3, 1, 2)                                               # back into the output's layout
    return lo + lb + lc * len(y) / m, g                                               # the loss and its gradient


def decode(out, min_score=MIN_SCORE):                   # network outputs -> per scene: boxes, scores, digits (before NMS)
    res = []                                                                          # one entry per scene
    P = d189.softmax(out[:, 5:].transpose(0, 2, 3, 1).reshape(-1, 10)).reshape(len(out), GRID, GRID, 10)  # digit probabilities per cell
    gy, gx = np.mgrid[0:GRID, 0:GRID]                                                 # each cell's row and column
    for k in range(len(out)):                                                         # each scene
        o = out[k]; c = P[k].argmax(-1); s = sig(o[0]) * P[k].max(-1)                # best digit; score = objectness x its probability
        cx = (gx + sig(o[1])) * CELL; cy = (gy + sig(o[2])) * CELL                    # the centre, in scene pixels
        w = ANCHOR * np.exp(np.clip(o[3], -5, 5)); h = ANCHOR * np.exp(np.clip(o[4], -5, 5))  # the size (clipped so a wild output cannot overflow)
        B = d189.cxcywh_to_xyxy(np.stack([cx, cy, w, h], -1)).reshape(-1, 4)          # corners, one row per cell
        s = s.ravel(); c = c.ravel(); keep = s > min_score                           # flat, and only the confident cells
        res.append((B[keep], s[keep], c[keep]))                                       # this scene's candidates
    return res                                                                        # per scene


def detect(net, X, nms_thr=0.5, min_score=MIN_SCORE):  # scenes -> per scene: boxes, scores, digits after Day 190's NMS
    out = []                                                                          # one entry per scene
    for B, s, c in decode(d189.predict(net, X), min_score):                           # one network pass for every scene
        k = d190.nms_by_class(B, s, c, nms_thr); out.append((B[k], s[k], c[k]))       # duplicates removed, best first
    return out                                                                        # detections


# =============================================================================
# THE DEMONSTRATIONS (lesson only)
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)  # printed


def score(dets, D, part, thr=0.5):                      # mAP at an IoU threshold, for the scenes in part
    return d190.mean_ap(dets, [D["boxes"][i] for i in part], [D["labels"][i] for i in part], thr)[0]  # mean over the 10 digits


def setup():                                            # the week's digits and scenes
    tr, va, _ = d189.split_digits()                                                   # the test digits stay untouched
    Str = d189.make_scenes(*tr, N_TRAIN, 11); Sva = d189.make_scenes(*va, 500, 4)     # new training scenes; Day 189's validation scenes
    print(f"{N_TRAIN:,} training scenes (MNIST digits 0-49,999), 500 validation scenes (50,000-59,999, the same as Days 189 and 190)")
    return va, Str, Sva                                                               # digits and scenes


def demo_encode(Str, Sva):                              # section 1
    head("1. The grid: which cell answers for which digit")                           # banner
    t, _ = encode(np.array([[10, 20, 30, 50]]), np.array([7])); i, j = np.argwhere(t[0])[0]  # one box by hand
    print(f"box [10, 20, 30, 50] (centre 20, 35; 20 x 30), digit 7: cell row {i}, column {j}; targets tx {t[1, i, j]:.3f}, "
          f"ty {t[2, i, j]:.3f}, tw {t[3, i, j]:.3f}, th {t[4, i, j]:.3f}, digit {int(t[5, i, j])} (by hand row 35 // 8 = 4, "
          f"column 20 // 8 = 2, tx = 20/8 - 2 = 0.5, ty = 35/8 - 4 = 0.375, tw = ln(20/20) = 0, th = ln(30/20) = 0.405)")
    TT = [encode(b, l) for b, l in zip(Str["boxes"], Str["labels"])]                  # every training scene
    T = np.stack([x[0] for x in TT]); n = sum(len(b) for b in Str["boxes"]); lost = sum(x[1] for x in TT)  # targets and counts
    print(f"training scenes: {n:,} digits; cells holding a digit: {T[:, 0].mean():.3f} of all cells; "
          f"digits lost because a larger digit's centre shares their cell: {lost} ({lost / n:.4f})")
    worst = 1.0                                                                       # the round trip: targets -> perfect outputs -> boxes
    for bx, lb in zip(Sva["boxes"], Sva["labels"]):                                   # each validation scene
        t, _ = encode(bx, lb); o = np.zeros((15, GRID, GRID), np.float32); on = t[0] > 0  # its targets, and an output that obeys them
        o[0] = np.where(on, 20, -20)                                                  # objectness sure yes or sure no
        q = np.clip(t[1:3], 1e-6, 1 - 1e-6); o[1:3] = np.log(q / (1 - q))             # the logit undoes the sigmoid
        o[3:5] = t[3:5]; o[5:] = -20; ii, jj = np.where(on); o[5 + t[5, ii, jj].astype(int), ii, jj] = 20  # sizes; the right digit
        B, s, c = decode(o[None])[0]                                                  # back to boxes
        if len(bx) and len(B):                                                        # digits held by the grid
            v = d190.iou(bx, B).max(1); worst = min(worst, v[v > 0.5].min())          # the worst kept digit's IoU with its decoded box
    print(f"round trip on the validation scenes (targets -> outputs that obey them -> boxes): smallest IoU {worst:.4f}")
    return T                                                                          # the training targets


def demo_train(Str, Sva, T):                            # section 2
    head("2. Training: one network, every cell at once")                              # banner
    net = yolo_net(0); A = range(0, 250); t0 = time.time(); best = dict(m=-1.0, k=0)  # a fresh network; the best seen so far
    def watch(n):                                       # after each pass: mAP@0.5 on scenes 0-249; keep a copy of the best network
        m = score(detect(n, Sva["img"][:250]), Sva, A); best["k"] += 1                # NMS at 0.5 while watching; the pass number
        if m > best["m"]:                                                             # better than every earlier pass
            best.update(m=m, net=copy.deepcopy(n), at=best["k"])                      # a frozen copy of this pass's network
        return m, time.time() - t0                                                    # the trajectory and the time so far
    hist = d189.train(net, Str["img"], lambda out, idx: yolo_loss(out, T[idx]), EPOCHS, LR, 64, 0, watch)  # Day 189's loop
    print("mAP@0.5 on scenes 0-249 after each pass: " + ", ".join(f"{m:.3f}" for m, _ in hist))  # the trajectory
    print(f"{EPOCHS} passes over {N_TRAIN:,} scenes in {hist[-1][1]:.0f} s ({hist[-1][1] / EPOCHS:.1f} s per pass, with the check)")
    print(f"best on scenes 0-249: pass {best['at']} ({best['m']:.3f}); the last pass gave {hist[-1][0]:.3f}; "
          f"the network from pass {best['at']} is used from here on")                 # chosen on A only
    return best["net"], hist, best["at"]                                              # the chosen network


def demo_compare(net, Sva):                             # section 3
    head("3. Against Day 190's sliding windows, on the same scenes")                  # banner
    A, R = range(0, 250), range(250, 500)                                             # choose on A, report on R
    raw = decode(d189.predict(net, Sva["img"]))                                       # every scene's candidates before NMS
    def after(thr, part):                               # NMS within each class at thr, for the scenes in part
        res = []                                                                      # per scene
        for B, s, c in (raw[i] for i in part):                                        # each scene's candidates
            k = d190.nms_by_class(B, s, c, thr); res.append((B[k], s[k], c[k]))       # kept
        return res                                                                    # detections
    res = {t: score(after(t, A), Sva, A) for t in NMS_THRS}                           # the sweep, on A
    print("NMS within each class on scenes 0-249, mAP@0.5 by threshold: " + ", ".join(f"{t}: {v:.3f}" for t, v in res.items()))
    bt = max(res, key=res.get); det = after(bt, R)                                    # chosen on A; applied to R
    print(f"best threshold on scenes 0-249: {bt}; candidates above {MIN_SCORE} per scene before NMS: "
          f"{np.mean([len(raw[i][0]) for i in R]):.1f}; boxes above 0.5 per scene after: {np.mean([(d[1] > 0.5).sum() for d in det]):.1f}")
    for thr in (0.5, 0.75):                                                           # loose and strict
        m, aps = d190.mean_ap(det, [Sva["boxes"][i] for i in R], [Sva["labels"][i] for i in R], thr)  # per digit
        print(f"scenes 250-499, mAP@{thr} {m:.3f}; per digit " + " ".join(f"{d}:{a:.2f}" for d, a in enumerate(aps)))
    cn = d189.cropnet(0); imgs = Sva["img"][250:270]                                  # Day 189's crop classifier (its cost does not depend on its weights)
    t = time.perf_counter(); [d189.detect_windows(cn, im, MIN_SCORE) for im in imgs[:, 0]]; tw = (time.perf_counter() - t) / 20  # windows
    t = time.perf_counter(); detect(net, imgs, bt); ty = (time.perf_counter() - t) / 20  # one pass, then NMS
    print(f"time per scene (20 scenes): sliding windows {tw * 1000:.0f} ms (1,109 crops); YOLO-style {ty * 1000:.1f} ms "
          f"(one pass and NMS): {tw / ty:.0f}x faster")
    return raw, det, bt, res                                                          # for later sections


def demo_diag(Sva, raw, det):                           # section 4
    head("4. Day 190's two problems, checked again")                                  # banner
    R = range(250, 500)                                                               # reported scenes
    top, bst = [], []                                                                 # per digit: the most confident box's IoU, and the best one's
    for i in R:                                                                       # each scene, before NMS
        B, s, c = raw[i]                                                              # its candidates
        for b, l in zip(Sva["boxes"][i], Sva["labels"][i]):                           # each true digit
            k = (c == l) & (d190.iou(B, b)[:, 0] > 0.3)                               # candidates of its digit overlapping it
            if k.any():                                                               # some do
                v = d190.iou(B[k], b)[:, 0]; top.append(v[np.argmax(s[k])]); bst.append(v.max())  # most confident, best placed
    top, bst = np.array(top), np.array(bst)                                           # as arrays
    print(f"per digit, among candidates of its digit overlapping it (IoU > 0.3): the most confident one's IoU, median {np.median(top):.3f}; "
          f"the best-placed one's IoU, median {np.median(bst):.3f}; the most confident is the best placed for {np.mean(top == bst):.3f} of digits")
    _, Bw = d189.windows(np.zeros((d189.SIZE, d189.SIZE), np.float32))                # Day 189's 1,109 window boxes
    got, win, tall = [], [], []                                                       # per digit: best detection, best window, shape
    for (B, s, c), i in zip(det, R):                                                  # each scene after NMS
        for b, l in zip(Sva["boxes"][i], Sva["labels"][i]):                           # each true digit
            got.append(d190.iou(B[c == l], b)[:, 0].max() if (c == l).any() else 0.0)  # the best box of its digit
            win.append(d190.iou(b, Bw).max()); tall.append((b[3] - b[1]) / (b[2] - b[0]))  # the best square window; height / width
    got, win, tall = np.array(got), np.array(win), np.array(tall)                     # as arrays
    groups = []                                                                       # for the figure
    for lo, hi in ((0, 1.3), (1.3, 2.0), (2.0, 99)):                                  # by how tall and narrow the digit is
        k = (tall >= lo) & (tall < hi); groups.append((np.median(got[k]), np.median(win[k])))  # those digits
        print(f"  height / width {lo:.1f}-{hi if hi < 99 else 'more':}: {k.sum():4d} digits; median IoU of the best detected box "
              f"of its digit {np.median(got[k]):.3f}; of the best square window {np.median(win[k]):.3f}")
    return top, bst, groups                                                           # for the figure


def demo_crowd(net, va, Sva, bt):                       # section 5
    head("5. Crowding: more digits, overlapping digits, and two centres in one cell")  # banner
    sets = (("ordinary", Sva, range(250, 500)),                                       # the reported validation scenes (1 to 4 digits)
            ("more digits", d189.make_scenes(*va, 300, 7, n_range=(5, 8)), range(300)),  # 5 to 8 digits, overlap still limited to 10%
            ("overlapping", d189.make_scenes(*va, 500, 8, n_range=(3, 6), max_cover=1.0), range(500)))  # any overlap allowed
    out = {}                                                                          # recall per set and group
    for name, D, part in sets:                                                        # each scene set
        det = detect(net, D["img"][list(part)], bt); grp = {"alone": [], "close": [], "same cell": []}  # hits by neighbourhood
        for (B, s, c), i in zip(det, part):                                           # each scene
            bx, lb = D["boxes"][i], D["labels"][i]                                    # its digits
            ctr = np.stack([(bx[:, 0] + bx[:, 2]) / 2, (bx[:, 1] + bx[:, 3]) / 2], 1)  # centres
            cell = (ctr[:, 1] // CELL) * GRID + ctr[:, 0] // CELL                     # each centre's cell, as one number
            for q, (b, l) in enumerate(zip(bx, lb)):                                  # each digit
                d = np.hypot(*(ctr - ctr[q]).T); d[q] = np.inf                        # distance to every other centre
                g = "same cell" if (cell == cell[q]).sum() > 1 else ("close" if d.min() < CELL else "alone")  # its group
                grp[g].append(bool(((c == l) & (d190.iou(B, b)[:, 0] >= 0.5)).any()) if len(B) else False)  # a box of its digit at IoU 0.5
        n = sum(len(v) for v in grp.values()); out[name] = {g: (np.mean(v) if v else np.nan, len(v)) for g, v in grp.items()}  # recall, count
        print(f"{name:11s}: {n / len(part):.2f} digits per scene, mAP@0.5 {score(det, D, part):.3f}; digits found at IoU 0.5: "
              + "; ".join(f"{g} {r:.3f} (of {k})" for g, (r, k) in out[name].items()))  # one line per set
    print("'close': another digit's centre within 8 pixels but in a different cell; 'same cell': in the same cell. One cell holds one digit.")
    return sets[2][1], out                                                            # the overlapping scenes, for the figure


def plot_results(Sva, Scr, T_hist, raw, det, groups, out, net, bt, at):  # six panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))                                    # 2 x 3 panels
    def scene(a, img, boxes, title):                    # a scene with its grid and true boxes
        a.imshow(img, cmap="gray", vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([])  # the picture
        a.set_xlim(-0.5, 63.5); a.set_ylim(63.5, -0.5)                                # its own frame
        for g in range(1, GRID):                                                      # grid lines
            a.axhline(g * CELL - 0.5, color="#4a7bb7", lw=0.5); a.axvline(g * CELL - 0.5, color="#4a7bb7", lw=0.5)  # drawn
        for b in boxes:                                                               # true boxes
            a.add_patch(plt.Rectangle((b[0] - 0.5, b[1] - 0.5), b[2] - b[0], b[3] - b[1], fill=False, ec="#55d068", lw=1.2, ls="--"))  # dashed green
        a.set_title(title, fontsize=10)                                               # title
    k = 255; a = ax[0, 0]; scene(a, Sva["img"][k, 0], Sva["boxes"][k], "1. The grid: the cell with each centre answers")  # panel 1
    for b in Sva["boxes"][k]:                                                         # the responsible cells
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2; j, i = int(cx // CELL), int(cy // CELL)  # centre and cell
        a.add_patch(plt.Rectangle((j * CELL - 0.5, i * CELL - 0.5), CELL, CELL, fc="#ffd23d", alpha=0.45))  # shaded
        a.plot(cx - 0.5, cy - 0.5, "o", color="#e8463d", ms=4)                        # the centre
    a = ax[0, 1]                                                                      # panel 2: training trajectory
    a.plot(range(1, len(T_hist) + 1), [m for m, _ in T_hist], "o-", color="#4a7bb7")  # mAP per pass
    a.plot(at, T_hist[at - 1][0], "o", ms=12, mfc="none", mec="#c44e52", mew=2, label=f"kept: pass {at}"); a.legend(fontsize=8.5)  # the chosen pass
    a.set_xlabel("pass over the training scenes"); a.set_ylabel("mAP@0.5 (scenes 0-249)")  # axes
    a.set_title("2. Training: mAP after every pass", fontsize=10)                     # title
    a = ax[0, 2]; B, s, c = det[k - 250]                                              # panel 3: detections on the same scene
    scene(a, Sva["img"][k, 0], Sva["boxes"][k], f"3. Every box left after NMS at {bt}, with its score")  # the scene
    for b, sc_, cl in zip(B, s, c):                                                   # the boxes (a few per scene)
        a.add_patch(plt.Rectangle((b[0] - 0.5, b[1] - 0.5), b[2] - b[0], b[3] - b[1], fill=False, ec="#e8463d", lw=1.2))  # drawn
        a.text(max(b[0], 0) + 0.5, max(b[1], 0) + 2.5, f"{cl} {sc_:.2f}", color="#ffd23d", fontsize=8, clip_on=True,  # the digit and its score
               bbox=dict(fc="black", alpha=0.7, pad=0.6, lw=0))                        # on a dark patch, readable over ink
    a = ax[1, 0]; x = np.arange(3)                                                    # panel 4: IoU by shape
    a.bar(x - 0.2, [g[1] for g in groups], 0.4, color="#dd8452", label="best square window (Day 189)")  # windows
    a.bar(x + 0.2, [g[0] for g in groups], 0.4, color="#4a7bb7", label="best YOLO-style box")  # grid
    a.set_xticks(x); a.set_xticklabels(["< 1.3", "1.3 - 2.0", "> 2.0"]); a.set_xlabel("digit box height / width")  # axes
    a.set_ylabel("median IoU with the digit (scenes 250-499)"); a.set_ylim(0, 1.12); a.legend(fontsize=8.5, loc="upper center", ncol=2)  # axes
    a.set_title("4. Boxes of any shape fit narrow digits", fontsize=10)               # title
    a = ax[1, 1]; j = 0; dc = detect(net, Scr["img"][j:j + 1], bt)[0]                 # panel 5: a crowded scene
    scene(a, Scr["img"][j, 0], Scr["boxes"][j], "5. An overlapping scene (green dashed: truth)")  # the scene
    for b in dc[0][dc[1] > 0.5]:                                                      # its detections
        a.add_patch(plt.Rectangle((b[0] - 0.5, b[1] - 0.5), b[2] - b[0], b[3] - b[1], fill=False, ec="#e8463d", lw=1.2))  # drawn
    a = ax[1, 2]; gs = ("alone", "close", "same cell")                                # panel 6: recall by neighbourhood
    for xi, (name, col) in enumerate((("ordinary", "#4a7bb7"), ("more digits", "#dd8452"), ("overlapping", "#c44e52"))):  # three sets
        a.bar(np.arange(3) + (xi - 1) * 0.27, [np.nan_to_num(out[name][g][0]) for g in gs], 0.27, color=col, label=name)  # one bar per group
    a.set_xticks(np.arange(3)); a.set_xticklabels(["alone", "close, other cell", "same cell"])  # labels
    a.set_ylabel("digits found (box of its digit, IoU >= 0.5)"); a.set_ylim(0, 1); a.legend(fontsize=8.5)  # axes
    a.set_title("6. Digits found, by the nearest other centre", fontsize=10)          # title
    fig.suptitle("Day 191: a simplified YOLO-style detector on scenes of real MNIST digits", fontsize=12)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "yolo_results.png"), dpi=120); plt.close(fig)  # saved


def draw_diagram():                                     # the detector, end to end
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(15, 4.2)); ax.set_xlim(0, 15); ax.set_ylim(0, 4.2); ax.axis("off")  # a blank canvas
    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label
    def arrow(x0, x1, y=2.0):                           # a left-to-right arrow
        ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="->", lw=1.3))   # drawn
    box(0.2, 1.2, 2.0, 1.6, "64 x 64 scene\n(1 to 4 digits)", "#e3f1dc")              # input
    box(2.8, 1.2, 2.6, 1.6, "3 convolutions with\nstride 2 (64 -> 8),\nthen a 3 x 3 convolution", "#dbe8f5")  # network
    box(6.0, 1.2, 2.8, 1.6, "8 x 8 cells x 15 numbers:\nobjectness, tx, ty, tw, th,\n10 digit scores", "#f5dbdb")  # output
    box(9.4, 1.2, 2.6, 1.6, "decode: centre = (cell +\nsigmoid(t)) x 8, size =\n20 x exp(t), score =\nobj x digit prob.", "#fff1cc")  # decode
    box(12.6, 1.2, 2.2, 1.6, "NMS within each\ndigit (Day 190)\n-> detections", "#e8dff5")  # NMS
    arrow(2.2, 2.8); arrow(5.4, 6.0); arrow(8.8, 9.4); arrow(12.0, 12.6)              # the flow
    ax.text(7.4, 0.55, "training: the cell holding a digit's centre learns that digit; every other cell learns 'no digit' (weighted 0.5)",  # the training rule
            ha="center", fontsize=9)                                                  # centred, under the boxes
    ax.set_title("Day 191: one pass, every cell answers for the digit whose centre it holds", fontsize=11)  # title
    fig.savefig(os.path.join(HERE, "yolo_diagram.png"), dpi=130, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    va, Str, Sva = setup()                                                            # data
    T = demo_encode(Str, Sva)                                                         # section 1
    net, hist, at = demo_train(Str, Sva, T)                                           # section 2
    raw, det, bt, res = demo_compare(net, Sva)                                        # section 3
    top, bst, groups = demo_diag(Sva, raw, det)                                       # section 4
    Scr, out = demo_crowd(net, va, Sva, bt)                                           # section 5
    plot_results(Sva, Scr, hist, raw, det, groups, out, net, bt, at); draw_diagram()  # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
