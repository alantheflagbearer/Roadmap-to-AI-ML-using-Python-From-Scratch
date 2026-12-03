"""
Day 194 Exercise -- Instance Segmentation

The sixth of Week 28's parts for Day 195's build: turning class maps and
boxes into separate objects (a mask and a digit each), and the score that
judges objects rather than pixels.

    components(sem, conn=8)         connected regions of equal class, labelled (works on one map or a stack)
    from_semantic(sem, min_size)    class map -> objects: its regions, small ones dropped
    from_boxes(boxes, scores, digits, sem, same, min_score)
                                    boxes -> objects, best box first: the box, or the class map's pixels inside it
    pq_add(acc, pred, true)         add one scene's matches (IoU > 0.5, same digit) to per-digit counts
    pq(acc)                         panoptic quality (mean over digits), with pooled SQ, RQ and counts

Needs only numpy.
Checked by hand: regions with 8 and 4 neighbours, small regions dropped,
two overlapping boxes, a box limited to the class map, and one scene's
panoptic quality.
"""
import numpy as np                                     # numpy: every array operation below is built on this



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


def hand_check():                                       # small cases worked out on paper
    sem = np.array([[1, 1, 0, 2], [0, 1, 0, 2], [3, 0, 0, 0], [0, 3, 1, 0]])          # a 4 x 4 class map
    n8, n4 = (len(np.unique(components(sem, c))) - 1 for c in (8, 4))                 # regions, not counting background
    print(f"regions in [[1,1,0,2],[0,1,0,2],[3,0,0,0],[0,3,1,0]]: {n8} with 8 neighbours, {n4} with 4 "
          f"(by hand the 1s at top left, the 2s, the diagonal 3s, the lone 1: 4; with 4 neighbours the 3s split: 5)")
    inst, cls = from_semantic(sem, min_size=2)                                         # regions of 2 pixels or more
    print(f"from_semantic, smallest region 2: {int(inst.max())} objects, digits {cls[1:].tolist()} "
          f"(by hand the lone 1 is dropped; classes 1, 2, 3 are digits 0, 1, 2 in order of their first pixel: 3 objects, [0, 1, 2])")
    B = np.array([[0, 0, 10, 10], [5, 5, 15, 15]], float); s = np.array([0.9, 0.8]); c = np.array([3, 7])  # two overlapping boxes
    inst, cls = from_boxes(B, s, c, min_score=0.5)                                    # boxes alone as masks
    print(f"two 10 x 10 boxes overlapping by 5 x 5: pixels {int((inst == 1).sum())} and {int((inst == 2).sum())}, digits {cls[1:].tolist()} "
          f"(by hand the better box keeps all 100, the other 100 - 25 = 75: 100 and 75, [3, 7])")
    print(f"with score >= 0.85: {int(from_boxes(B, s, c, min_score=0.85)[0].max())} object (by hand the 0.8 box is dropped: 1)")
    sm = np.zeros((64, 64), int); sm[2:6, 2:6] = 4; sm[8:10, 8:10] = 8                 # a class map: 16 pixels of digit 3, 4 of digit 7
    i_any = from_boxes(B, s, c, sem=sm)[0]; i_same = from_boxes(B, s, c, sem=sm, same=True)[0]  # inside the boxes: any digit, or the box's own
    print(f"boxes limited to the class map: any digit {[int((i_any == k).sum()) for k in (1, 2)]}, the box's digit "
          f"{[int((i_same == k).sum()) for k in (1, 2)]} (by hand box 1, rows and columns 0-9, also covers the 4 '7' pixels at 8-9: "
          f"taking any digit it gets all 20 and box 2 nothing, [20, 0]; taking only its own digit, [16, 4])")
    ti = np.zeros((1, 30), int); ti[0, :10] = 1; ti[0, 10:20] = 2; tc = np.array([-1, 3, 3])  # truth: two 10-pixel 3s
    pi = np.zeros((1, 30), int); pi[0, :12] = 1; pi[0, 16:20] = 2; pc = np.array([-1, 3, 3])  # guess: 12 pixels over the first, 4 of the second
    r = pq(pq_add(np.zeros((10, 4)), (pi, pc), (ti, tc)))                             # scored
    print(f"one scene: PQ {r['PQ']:.4f}, SQ {r['SQ']:.4f}, RQ {r['RQ']:.4f}, right {r['TP']}, extra {r['FP']}, missed {r['FN']} "
          f"(by hand IoUs 10/12 = 0.8333, 2/(12 + 10 - 2) = 0.1 and 4/10 = 0.4: one match; "
          f"PQ = 0.8333 / (1 + 0.5 + 0.5) = 0.4167, SQ 0.8333, RQ 0.5, 1 right, 1 extra, 1 missed)")


if __name__ == "__main__":  # the hand checks
    hand_check()            # run them
