"""
Day 194: Instance Segmentation -- Which Pixels, and Which Object

A semantic map (Days 192-193) says which pixels are '3'. It cannot say how
many 3s there are: two touching 3s are one region of '3' pixels. Instance
segmentation gives every object its own mask, so it can count, measure and
track them one by one.

  1. what a class map cannot say: grouping the TRUE class map into connected
     regions, on ordinary scenes and on crowded scenes where every digit is
     the same, and the score that judges instances (panoptic quality)
  2. semantic first, then group: connected regions of the U-Net's map
  3. detect first, then segment: Day 191's boxes, filled with the U-Net's
     pixels (the idea behind Mask R-CNN), and the boxes alone as masks
  4. the crowded scenes: every method where same-class digits touch

Settings are chosen on validation scenes 0-249 and reported on 250-499 and
on the crowded scenes; MNIST's test digits are still untouched.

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
sys.path.insert(0, HERE)                                # Days 189 to 193 live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day189_exercise as d189                      # Day 189: scenes (with object maps), the training loop
    import day190_exercise as d190                      # Day 190: mean_ap
    import day191_exercise as d191                      # Day 191: the grid detector
    import day192_exercise as d192                      # Day 192: the weighted loss and the scores
    import day193_exercise as d193                      # Day 193: the U-Net

N_SEG, SEG_EPOCHS, SEG_LR = 4000, 10, 2e-3              # the U-Net as on Day 193
N_DET, DET_EPOCHS, DET_LR, NMS_THR = 8000, 15, 2e-3, 0.4  # the detector as on Day 191 (its NMS threshold, chosen there)
MIN_SIZES = (0, 5, 10, 20, 40, 60, 80, 120)            # smallest region kept, tried on scenes 0-249 (pixels)
MIN_SCORES = (0.1, 0.3, 0.5, 0.7, 0.9)                  # smallest box score kept, tried on scenes 0-249
N_CROWD = 50                                            # crowded scenes per digit (500 in all)


# =============================================================================
# THE PARTS (copied unchanged into day194_exercise.py)
# =============================================================================
def components(sem, conn=8):                            # connected regions of equal class (class 0 = background is never a region)
    s = sem.astype(np.int64); H, W = s.shape[-2:]; big = s.size + 1                   # classes; the map's size; larger than any label
    lab = np.where(s > 0, np.arange(1, s.size + 1).reshape(s.shape), 0)              # every non-background pixel its own label
    pad = [(0, 0)] * (s.ndim - 2) + [(1, 1), (1, 1)]                                  # one pixel of padding on the last two axes only
    steps = [(-1, 0), (1, 0), (0, -1), (0, 1)] + ([(-1, -1), (-1, 1), (1, -1), (1, 1)] if conn == 8 else [])  # the neighbours
    Sp = np.pad(s, pad, constant_values=-1)                                           # classes, with a border no class matches
    while True:                                                                       # until no label changes
        Lp = np.pad(lab, pad); new = lab.copy()                                       # labels with a zero border; the next labels
        for dy, dx in steps:                                                          # each neighbour
            nb = Lp[..., 1 + dy:1 + dy + H, 1 + dx:1 + dx + W]; ns = Sp[..., 1 + dy:1 + dy + H, 1 + dx:1 + dx + W]  # its label and class
            new = np.minimum(new, np.where((ns == s) & (nb > 0), nb, big))            # take the smaller label of a same-class neighbour
        new = np.where(s > 0, new, 0)                                                 # background stays unlabelled
        if (new == lab).all():                                                        # nothing moved: every region has one label
            return lab                                                                # each region labelled by its smallest pixel number
        lab = new                                                                     # spread one more pixel


def from_semantic(sem, min_size=0, conn=8):             # class map -> instances: (object map 0..K, class of each object, -1 for 0)
    lab = components(sem, conn); ids, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)  # each region and its size
    keep = (ids > 0) & (cnt >= min_size); new_id = np.cumsum(keep) * keep             # numbered 1..K; dropped regions become 0
    inst = new_id[inv.reshape(lab.shape)]                                             # the object map
    cls = np.full(keep.sum() + 1, -1)                                                 # one class per object
    cls[inst[inst > 0]] = sem[inst > 0].astype(int) - 1                               # the digit of each object's pixels
    return inst, cls                                                                  # objects and their digits


def from_boxes(boxes, scores, digits, sem=None, same=False, min_score=0.5):  # boxes -> instances, best box first
    inst = np.zeros((64, 64), np.int64); cls = [-1]                                   # the object map; classes (0 = none)
    for b, s, c in sorted(zip(boxes, scores, digits), key=lambda t: -t[1]):           # in score order
        if s < min_score:                                                             # too unsure
            continue                                                                  # skipped
        x1, y1 = np.clip(np.floor(b[:2]).astype(int), 0, 64); x2, y2 = np.clip(np.ceil(b[2:]).astype(int), 0, 64)  # whole pixels
        m = np.zeros((64, 64), bool); m[y1:y2, x1:x2] = True; m &= inst == 0          # inside the box, not taken by a better box
        if sem is not None:                                                           # with a class map: only its digit pixels
            m &= (sem == c + 1) if same else (sem > 0)                                # this box's digit, or any digit
        if m.any():                                                                   # something left to own
            cls.append(int(c)); inst[m] = len(cls) - 1                                # a new object
    return inst, np.array(cls)                                                        # objects and their digits


def pq_add(acc, pred, true):                            # add one scene's matches to per-digit counts: TP, summed IoU, FP, FN
    (pi, pc), (ti, tc) = pred, true; npd, ntr = len(pc), len(tc)                      # the two object maps and their classes
    C = np.bincount(ti.reshape(-1) * npd + pi.reshape(-1), minlength=ntr * npd).reshape(ntr, npd)  # pixels shared by each pair
    iou = C / np.maximum(C.sum(1, keepdims=True) + C.sum(0, keepdims=True) - C, 1)    # IoU of every (true, predicted) pair
    iou[0, :] = 0; iou[:, 0] = 0; iou[tc[:, None] != pc[None, :]] = 0                 # 'nothing' never matches; nor do different digits
    hit = iou > 0.5                                                                   # above 0.5 a match is unique (masks do not overlap)
    for d in range(10):                                                               # each digit
        t, p = tc == d, pc == d; h = hit[np.ix_(t, p)]                                # its objects, and their matches
        acc[d] += (h.sum(), iou[np.ix_(t, p)][h].sum(), p.sum() - h.sum(), t.sum() - h.sum())  # TP, IoU, FP, FN
    return acc                                                                        # updated in place too


def pq(acc):                                            # panoptic quality, averaged over digits; and pooled SQ, RQ
    tp, si, fp, fn = acc.T; ok = tp + fp + fn > 0                                     # per digit; digits that appear
    per = si / np.maximum(tp + 0.5 * fp + 0.5 * fn, 1e-12)                            # PQ of each digit
    T, F, N = tp.sum(), fp.sum(), fn.sum()                                            # pooled counts
    sq, rq = si.sum() / max(T, 1), T / max(T + 0.5 * F + 0.5 * N, 1e-12)              # how well matches fit; how many objects match
    return dict(PQ=per[ok].mean(), SQ=sq, RQ=rq, TP=int(T), FP=int(F), FN=int(N))     # PQ averages the digits' PQs


# =============================================================================
# THE DEMONSTRATIONS (lesson only)
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)  # printed


def truth(S, k):                                        # scene k's true objects
    return S["inst"][k].astype(np.int64), np.array([-1] + list(S["labels"][k]))      # object map; its digits


def score(preds, S, idx):                               # panoptic quality of predicted objects on scenes idx
    acc = np.zeros((10, 4))                                                           # per digit: TP, IoU, FP, FN
    for p, k in zip(preds, idx):                                                      # each scene
        pq_add(acc, p, truth(S, k))                                                   # its matches
    return pq(acc)                                                                    # the summary


def show(name, r):                                      # one result line
    print(f"  {name:34s}: PQ {r['PQ']:.4f} (SQ {r['SQ']:.3f}, RQ {r['RQ']:.3f}); objects right {r['TP']}, extra {r['FP']}, missed {r['FN']}")


def crowded(va):                                        # scenes where every digit is the same, so touching digits share a class
    X, y = va; parts = [d189.make_scenes(X[y == d], y[y == d], N_CROWD, 40 + d, n_range=(2, 4), max_cover=0.4) for d in range(10)]  # 50 per digit
    return {k: (sum((p[k] for p in parts), []) if k in ("boxes", "labels") else np.concatenate([p[k] for p in parts])) for k in parts[0]}  # joined


def touching(S):                                        # share of digits that touch another digit of the same class
    n = t = 0                                                                         # digits; touching ones
    for inst, lab in zip(S["inst"], S["labels"]):                                     # each scene
        for a in range(1, len(lab) + 1):                                              # each digit
            m = inst == a; g = m.copy()                                               # its pixels, grown by one below
            for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):                         # four neighbours
                g |= np.roll(m, sh, axis=ax)                                          # one pixel wider
            others = set(np.unique(inst[g & ~m])) - {0}                               # objects it touches
            n += 1; t += any(lab[o - 1] == lab[a - 1] for o in others)                # touches one of its own digit?
    return t / n, n                                                                   # the share, and the count


def setup():                                            # data, and the two trained networks
    tr, va, _ = d189.split_digits()                                                   # the test digits stay untouched
    Sva = d189.make_scenes(*va, 500, 4); Scr = crowded(va)                            # Days 189-193's validation scenes; crowded scenes
    Sseg = d189.make_scenes(*tr, N_SEG, 12); w = d192.class_weights(Sseg["sem"])      # Day 193's training scenes and class weights
    A = slice(0, 250); t0 = time.time(); best = dict(m=-1.0)                          # scenes that choose; the best pass so far
    def watch_seg(n):                                   # keep the U-Net's best pass on scenes 0-249 (mean IoU)
        m = d192.seg_metrics(d192.confusion(d192.segment(n, Sva["img"][A]), Sva["sem"][A]))[2]  # measured
        if m > best["m"]:                                                             # the best so far
            best.update(m=m, net=copy.deepcopy(n))                                    # a frozen copy
        return m                                                                      # the trajectory
    unet = d193.UNet(0); hist = d189.train(unet, Sseg["img"], lambda out, idx: d192.pixel_ce(out, Sseg["sem"][idx], w), SEG_EPOCHS, SEG_LR, 32, 0, watch_seg)  # Day 193's run
    unet = best["net"]                                                                # the best pass
    print("U-Net: scenes 0-249 after each pass, mean IoU: " + ", ".join(f"{m:.3f}" for m in hist))  # the trajectory
    print(f"U-Net trained as on Day 193 in {time.time() - t0:.0f} s; best mean IoU on scenes 0-249 {best['m']:.3f}")
    Sdet = d189.make_scenes(*tr, N_DET, 11); T = np.stack([d191.encode(b, l)[0] for b, l in zip(Sdet["boxes"], Sdet["labels"])])  # Day 191's scenes and targets
    t0 = time.time(); best = dict(m=-1.0)                                             # again for the detector
    def watch_det(n):                                   # keep the detector's best pass on scenes 0-249 (mAP@0.5)
        m = d190.mean_ap(d191.detect(n, Sva["img"][A]), Sva["boxes"][:250], Sva["labels"][:250], 0.5)[0]  # measured
        if m > best["m"]:                                                             # the best so far
            best.update(m=m, net=copy.deepcopy(n))                                    # a frozen copy
        return m                                                                      # the trajectory
    det = d191.yolo_net(0); hist = d189.train(det, Sdet["img"], lambda out, idx: d191.yolo_loss(out, T[idx]), DET_EPOCHS, DET_LR, 64, 0, watch_det)  # Day 191's run
    det = best["net"]                                                                 # the best pass
    print("detector: scenes 0-249 after each pass, mAP@0.5: " + ", ".join(f"{m:.3f}" for m in hist))  # the trajectory
    print(f"detector trained as on Day 191 in {time.time() - t0:.0f} s; best mAP@0.5 on scenes 0-249 {best['m']:.3f}")
    return Sva, Scr, unet, det                                                        # scenes and networks


def demo_limit(Sva, Scr):                               # section 1
    head("1. What a class map cannot say")                                            # banner
    for name, S, idx in (("ordinary scenes 250-499", Sva, range(250, 500)), ("crowded same-digit scenes", Scr, range(len(Scr["img"])))):  # both sets
        sh, n = touching({k: S[k][idx.start:idx.stop] for k in ("inst", "labels")})  # the share of digits touching their own class
        r = score([from_semantic(S["sem"][k]) for k in idx], S, idx)                  # regions of the TRUE class map
        split = sum(len(np.unique(components(S["inst"][k])[S["inst"][k] == a])) > 1 for k in idx for a in range(1, len(S["labels"][k]) + 1))  # digits in pieces (broken strokes, or cut by a digit on top)
        print(f"{name}: {n} digits, {sh:.3f} touch a digit of their own class, {split} lie in more than one piece; "
              "regions of the true class map:")
        show("  (a perfect class map, grouped)", r)                                   # the oracle
    print("Touching digits of one class become one region: no grouping of a class map can split them.")


def demo_semantic(Sva, unet):                           # section 2
    head("2. Semantic first, then group: regions of the U-Net's map")                 # banner
    P = d192.segment(unet, Sva["img"]); A, R = range(0, 250), range(250, 500); res = {}  # the U-Net's maps for all 500 scenes
    for ms in MIN_SIZES:                                                              # smallest region kept
        res[ms] = score([from_semantic(P[k], ms) for k in A], Sva, A)                 # on scenes 0-249
        show(f"smallest region {ms:2d} pixels, scenes 0-249", res[ms])                # printed
    bm = max(res, key=lambda m: res[m]["PQ"]); print(f"chosen on scenes 0-249: smallest region {bm} pixels")  # chosen on A
    r = score([from_semantic(P[k], bm) for k in R], Sva, R); show("scenes 250-499", r)  # reported
    return bm, res, r, P                                                              # for later


RULES = {"box alone as the mask": (False, False),       # rule name -> (use the U-Net's map?, only the box's own digit?)
         "box x U-Net, any digit": (True, False),
         "box x U-Net, the box's digit": (True, True)}


def box_objects(D, P, rule, min_score, idx):            # objects from boxes for scenes idx, by one rule
    use, same = RULES[rule]                                                           # the rule's two choices
    return [from_boxes(*D[k], sem=P[k] if use else None, same=same, min_score=min_score) for k in idx]  # one per scene


def demo_detect(Sva, det, P):                           # section 3
    head("3. Detect first, then segment: boxes filled with the U-Net's pixels")       # banner
    D = d191.detect(det, Sva["img"], NMS_THR); A, R = range(0, 250), range(250, 500); res = {}  # Day 191's boxes for all 500 scenes
    for rule in RULES:                                                                # each rule
        for s in MIN_SCORES:                                                          # smallest score kept
            res[(rule, s)] = score(box_objects(D, P, rule, s, A), Sva, A)             # on scenes 0-249
            show(f"{rule}, score >= {s}", res[(rule, s)])                             # printed
    best = {rule: max(MIN_SCORES, key=lambda s: res[(rule, s)]["PQ"]) for rule in RULES}  # each rule's best score on A
    pick = max(["box x U-Net, any digit", "box x U-Net, the box's digit"], key=lambda r: res[(r, best[r])]["PQ"])  # the better U-Net rule on A
    print(f"chosen on scenes 0-249: '{pick}', score >= {best[pick]}; boxes alone: score >= {best['box alone as the mask']}")
    out = {}                                                                          # reported results
    for rule in (pick, "box alone as the mask"):                                      # the chosen rule, and boxes alone
        out[rule] = score(box_objects(D, P, rule, best[rule], R), Sva, R)             # on scenes 250-499
        show(f"{rule}, scenes 250-499", out[rule])                                    # printed
    return pick, best, out, res                                                       # for later


def demo_crowded(Scr, unet, det, bm, pick, best):       # section 4
    head("4. The crowded scenes: every digit the same, digits touching")              # banner
    P = d192.segment(unet, Scr["img"]); D = d191.detect(det, Scr["img"], NMS_THR); idx = range(len(Scr["img"]))  # both networks' answers
    a, _, m = d192.seg_metrics(d192.confusion(P, Scr["sem"]))                         # how good the class maps still are
    print(f"U-Net on these scenes: pixel accuracy {a:.4f}, mean IoU {m:.4f} (as a semantic map)")
    print(f"detector on these scenes: mAP@0.5 {d190.mean_ap(D, Scr['boxes'], Scr['labels'], 0.5)[0]:.3f}")
    res = {"regions of the true class map": score([from_semantic(Scr["sem"][k]) for k in idx], Scr, idx),  # the oracle again
           "regions of the U-Net's map": score([from_semantic(P[k], bm) for k in idx], Scr, idx)}  # semantic first
    for rule in (pick, "box alone as the mask"):                                      # detect first, and boxes alone
        res[rule] = score(box_objects(D, P, rule, best[rule], idx), Scr, idx)         # with the settings chosen on scenes 0-249
    use, same = RULES[pick]                                                           # the chosen rule, now with perfect parts
    Dt = [(np.array(Scr["boxes"][k], float), np.ones(len(Scr["labels"][k])), np.array(Scr["labels"][k])) for k in idx]  # the true boxes, all score 1
    res["detector's boxes x true class map"] = score([from_boxes(*D[k], sem=Scr["sem"][k], same=same, min_score=best[pick]) for k in idx], Scr, idx)  # a perfect class map
    res["true boxes x true class map"] = score([from_boxes(*Dt[k], sem=Scr["sem"][k], same=same, min_score=0) for k in idx], Scr, idx)  # perfect boxes too
    for name, r in res.items():                                                       # each method
        show(name, r)                                                                 # printed
    return res, P, D                                                                 # for the figure


def plot_results(Scr, Pc, Dc, bm, pick, best, res_ms, res_det, crowd, ordinary):  # eight panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 4, figsize=(19, 9.5)); j = 37                           # 2 x 4 panels; one crowded scene
    rng = np.random.RandomState(3); pal = np.vstack([[0.07, 0.07, 0.07], rng.uniform(0.25, 1, (40, 3))])  # a colour per object, black for none
    maps = [("1. The answer: one colour per digit", truth(Scr, j)[0]),                 # the true objects
            ("2. Regions of the U-Net's map", from_semantic(Pc[j], bm)[0]),           # semantic first
            ("3. Boxes filled with U-Net pixels", box_objects(Dc, Pc, pick, best[pick], [j])[0][0]),  # detect first
            ("4. Boxes alone as masks", box_objects(Dc, Pc, "box alone as the mask", best["box alone as the mask"], [j])[0][0])]  # boxes alone
    for a, (t, m) in zip(ax[0], maps):                                                # the top row
        a.imshow(pal[m % len(pal)], interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=10)  # objects as colours
    ax[0, 0].imshow(Scr["img"][j, 0], cmap="gray", alpha=0.3)                         # the scene, faintly, under the truth
    a = ax[1, 0]                                                                      # panel 5: smallest region
    a.plot(list(res_ms), [res_ms[m]["PQ"] for m in res_ms], "o-", color="#4a7bb7"); a.set_xlabel("smallest region kept (pixels)")  # PQ by size
    a.set_ylabel("PQ (scenes 0-249)"); a.set_title("5. Regions: dropping small ones", fontsize=10)  # axes
    a = ax[1, 1]                                                                      # panel 6: box rules
    for rule, col in zip(("box alone as the mask", "box x U-Net, any digit", "box x U-Net, the box's digit"), ("#999999", "#4a7bb7", "#55a868")):  # each rule
        a.plot(MIN_SCORES, [res_det[(rule, s)]["PQ"] for s in MIN_SCORES], "o-", color=col, label=rule)  # PQ by score
    a.set_xlabel("smallest box score kept"); a.set_ylabel("PQ (scenes 0-249)"); a.legend(fontsize=8); a.set_title("6. Boxes: which pixels, which scores", fontsize=10)  # axes
    names = list(crowd); x = np.arange(len(names))                                    # panel 7: PQ on both sets
    TICKS = ["true map\nregions", "U-Net\nregions", "boxes x\nU-Net", "boxes\nalone", "boxes x\ntrue map", "true boxes\nx true map"][:len(names)]  # short names, in section 4's order
    a = ax[1, 2]                                                                      # the panel
    a.bar(x - 0.2, [ordinary.get(n, np.nan) for n in names], 0.4, color="#9aa9c8", label="ordinary scenes 250-499")  # ordinary
    a.bar(x + 0.2, [crowd[n]["PQ"] for n in names], 0.4, color="#c44e52", label="crowded same-digit scenes")  # crowded
    a.set_xticks(x); a.set_xticklabels(TICKS, fontsize=7.5)  # labels
    a.set_ylim(0, 1.2); a.set_ylabel("PQ"); a.legend(fontsize=8, loc="upper center", ncol=2); a.set_title("7. Ordinary against crowded", fontsize=10)  # axes, legend above the bars
    a = ax[1, 3]                                                                      # panel 8: what goes wrong on crowded scenes
    a.bar(x - 0.25, [crowd[n]["TP"] for n in names], 0.25, color="#55a868", label="right")  # right
    a.bar(x, [crowd[n]["FP"] for n in names], 0.25, color="#dd8452", label="extra")   # extra
    a.bar(x + 0.25, [crowd[n]["FN"] for n in names], 0.25, color="#c44e52", label="missed")  # missed
    a.set_xticks(x); a.set_xticklabels(TICKS, fontsize=7.5)  # labels
    a.set_ylabel("objects (crowded scenes)"); a.legend(fontsize=8); a.set_title("8. Crowded: right, extra, missed", fontsize=10)  # axes
    fig.suptitle("Day 194: instance segmentation, one mask per digit, on scenes where same-class digits touch", fontsize=12)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "instance_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # the two routes to instances
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 5)); ax.set_xlim(0, 14); ax.set_ylim(0, 5); ax.axis("off")  # a blank canvas
    def box(x, y, t, c, w=2.6, h=1.1):                 # a labelled box, centred at (x, y)
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=c, ec="black"))   # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9)                        # its label
    def arrow(p, q):                                    # an arrow from p to q
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="->", lw=1.3))               # drawn
    box(1.6, 2.5, "64 x 64 scene", "#e3f1dc", w=2.4)                                  # the input
    box(5.0, 3.7, "U-Net (Day 193):\na class per pixel", "#dbe8f5"); box(8.6, 3.7, "connected regions\nof one class", "#fff1cc")  # route 1
    box(5.0, 1.3, "grid detector (Day 191):\nboxes, best first", "#f5dbdb"); box(8.6, 1.3, "inside each box:\nthe U-Net's digit pixels", "#fff1cc")  # route 2
    box(12.3, 2.5, "objects:\na mask and a digit each\n(scored by PQ)", "#e8dff5", w=2.8, h=1.3)  # the output
    arrow((2.8, 2.7), (3.7, 3.5)); arrow((2.8, 2.3), (3.7, 1.5)); arrow((6.3, 3.7), (7.3, 3.7)); arrow((6.3, 1.3), (7.3, 1.3))  # into each route
    arrow((5.0, 3.15), (7.6, 1.85)); arrow((9.9, 3.7), (10.9, 2.9)); arrow((9.9, 1.3), (10.9, 2.1))  # the U-Net's map feeds route 2; both to the output
    ax.text(8.6, 4.55, "semantic first, then group: touching same-class digits merge", ha="center", fontsize=9)  # route 1's catch
    ax.text(8.6, 0.35, "detect first, then segment: one object per box, even when they touch", ha="center", fontsize=9)  # route 2's point
    ax.set_title("Day 194: two routes from pixels to separate objects", fontsize=11)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "instance_diagram.png"), dpi=110); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    Sva, Scr, unet, det = setup()                                                     # data and the two networks
    demo_limit(Sva, Scr)                                                              # section 1
    bm, res_ms, r_sem, P = demo_semantic(Sva, unet)                                   # section 2
    pick, best, r_det, res_det = demo_detect(Sva, det, P)                             # section 3
    crowd, Pc, Dc = demo_crowded(Scr, unet, det, bm, pick, best)                      # section 4
    R = range(250, 500)                                                               # the reported ordinary scenes
    ordinary = {"regions of the true class map": score([from_semantic(Sva["sem"][k]) for k in R], Sva, R)["PQ"],  # section 1's oracle, again
                "regions of the U-Net's map": r_sem["PQ"], pick: r_det[pick]["PQ"], "box alone as the mask": r_det["box alone as the mask"]["PQ"]}  # for panel 7
    plot_results(Scr, Pc, Dc, bm, pick, best, res_ms, res_det, crowd, ordinary); draw_diagram()  # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
