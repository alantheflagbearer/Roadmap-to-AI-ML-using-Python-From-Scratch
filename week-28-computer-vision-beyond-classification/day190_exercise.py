"""
Day 190 Exercise -- IoU, Non-Max Suppression and Average Precision

The second of Week 28's parts for Day 195's build: how much two boxes
agree, keeping one box per object, and scoring a detector.

    iou(A, B)                           every box in A against every box in B
    nms(boxes, scores, thr)             greedy: keep the best, drop overlaps above thr, repeat
    nms_by_class(boxes, scores, classes, thr)   the same within each class
    soft_nms(boxes, scores, sigma)      lower overlapping scores instead of dropping them
    match(pred, gt, thr)                which predictions (best first) claim a true box
    average_precision(dets, gts, thr)   area under the precision-recall envelope, one class
    mean_ap(dets, gt_boxes, gt_labels, thr)   averaged over the 10 digits

NumPy only. Checked by hand: four IoUs, NMS on three boxes, two classes kept
apart, one soft-NMS decay, a greedy match, and two AP values.
"""
import numpy as np                                     # numpy: every array operation below is built on this

MIN_SCORE = 0.05                                        # windows below this score are dropped before anything else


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


def hand_check():                                       # small cases worked out on paper
    a = np.array([[0, 0, 10, 10]]); b = np.array([[5, 0, 15, 10], [0, 0, 10, 10], [20, 20, 30, 30], [2, 2, 8, 8]])  # four partners
    print(f"IoU of [0, 0, 10, 10] with four boxes: {[round(float(v), 4) for v in iou(a, b)[0]]} "
          f"(by hand 50/150 = 0.3333, 1, 0, 36/100 = 0.36)")
    B = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [20, 0, 30, 10]], np.float32); s = np.array([0.9, 0.8, 0.7])  # two overlap, one apart
    print(f"NMS at 0.5 keeps {nms(B, s, 0.5).tolist()} (by hand box 1 overlaps box 0 by 90/110 = 0.82: dropped; box 2 is apart: kept)")
    c = np.array([3, 5, 3])                                                           # boxes 0 and 1 are different digits
    print(f"NMS within each class keeps {nms_by_class(B, s, c, 0.5).tolist()} (by hand a 5 never removes a 3: all three, best first)")
    k, ks = soft_nms(B, s, 0.5)                                                       # Gaussian decay
    print(f"soft-NMS (sigma 0.5): order {k.tolist()}, scores {np.round(ks, 4).tolist()} "
          f"(by hand box 1: IoU 90/110 = 0.8182, 0.8 x exp(-0.8182^2 / 0.5) = 0.8 x 0.2621 = 0.2097)")
    g = np.array([[0, 0, 10, 10], [20, 0, 30, 10]])                                   # two true boxes
    print(f"match at 0.5: {match(B, g, 0.5).tolist()} (by hand box 0 claims the first, box 1 finds it taken, box 2 claims the second)")
    d1 = [(np.array([[0, 0, 10, 10], [20, 0, 30, 10], [0, 20, 10, 30]]), np.array([0.9, 0.8, 0.7]))]  # hit, miss, hit
    g1 = [np.array([[0, 0, 10, 10], [0, 20, 10, 30]])]                                # two true boxes
    print(f"AP for hit, miss, hit with 2 true boxes: {average_precision(d1, g1, 0.5):.4f} "
          f"(by hand 0.5 x 1 + 0.5 x 2/3 = 0.8333)")
    d2 = [(np.array([[20, 0, 30, 10], [0, 0, 10, 10], [0, 20, 10, 30]]), np.array([0.9, 0.8, 0.7]))]  # miss, hit, hit
    print(f"AP for miss, hit, hit with 2 true boxes: {average_precision(d2, g1, 0.5):.4f} "
          f"(by hand recall 0.5 at precision 1/2, then 1 at 2/3: the envelope gives 0.5 x 2/3 + 0.5 x 2/3 = 0.6667)")
    dets = [(B, s, c)]; gb = [np.array([[0, 0, 10, 10], [1, 0, 11, 10]])]; gl = [np.array([3, 5])]  # two digits, three detections
    m, aps = mean_ap(dets, gb, gl, 0.5)                                               # classes 3 and 5 present
    print(f"mean AP over the digits present: {m:.4f}; digit 3: {aps[3]:.4f}, digit 5: {aps[5]:.4f} "
          f"(by hand digit 3: hit then a miss, AP 1; digit 5: one hit, AP 1)")


if __name__ == "__main__":  # the hand checks
    hand_check()            # run them
