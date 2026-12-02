"""
Day 191 Exercise -- A Simplified YOLO-Style Detector

The third of Week 28's parts for Day 195's build: one network pass that
gives every 8 x 8-pixel cell of a 64 x 64 scene an objectness score, a box
and a digit, decoded into boxes and cleaned up with Day 190's NMS.

    sig(z)                          the logistic sigmoid
    yolo_net(seed)                  4 convolutions (FastConv, Day 189) + a 1 x 1 head: 15 numbers per cell
    encode(boxes, labels)           true boxes -> (6, 8, 8) targets: object, tx, ty, tw, th, digit
    yolo_loss(out, T)               weighted objectness cross-entropy + 5 x squared box error + digit cross-entropy
    decode(out)                     outputs -> boxes, scores (objectness x digit probability), digits
    detect(net, X)                  one pass, decode, NMS within each digit

Imports Days 189 and 190's exercises (which import Days 126 and 136).
Checked by hand: one box's targets, a collision, the round trip, the
loss's gradient against finite differences, and the network's shape.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 28 use
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Days 189 and 190 live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day189_exercise as d189                      # Day 189: FastConv, layers, box formats, softmax, cross-entropy
    import day190_exercise as d190                      # Day 190: IoU and NMS

FastConv, Act, Net = d189.FastConv, d189.Act, d189.Net  # the layers
GRID, CELL, ANCHOR = 8, 8, 20.0                         # an 8 x 8 grid of 8-pixel cells; box sizes are predicted relative to 20 pixels
LAM_BOX, LAM_NOOBJ = 5.0, 0.5                           # loss weights: box error counts 5x; cells without a digit count half
MIN_SCORE = d190.MIN_SCORE                              # boxes scoring below 0.05 are dropped, as on Day 190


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


def hand_check():                                       # small cases worked out on paper
    print(f"sig(0) = {sig(0.0):.4f}, sig(2) = {sig(2.0):.4f} (by hand 1 / (1 + e^-2) = 1 / 1.1353 = 0.8808)")
    t, lost = encode(np.array([[10, 20, 30, 50]]), np.array([7])); i, j = np.argwhere(t[0])[0]  # one box
    print(f"box [10, 20, 30, 50], digit 7 -> cell ({i}, {j}), targets {[round(float(v), 3) for v in t[1:, i, j]]} "
          f"(by hand cell (35 // 8, 20 // 8) = (4, 2); tx 0.5, ty 0.375, tw ln 1 = 0, th ln 1.5 = 0.405, digit 7)")
    t2, lost2 = encode(np.array([[16, 16, 24, 24], [12, 12, 28, 28]]), np.array([1, 2]))  # both centres at (20, 20)
    print(f"two boxes centred in the same cell: lost {lost2}, the cell keeps digit {int(t2[5, 2, 2])} "
          f"(by hand both centres fall in cell (2, 2); the 16 x 16 box beats the 8 x 8 one)")
    o = np.full((1, 15, GRID, GRID), -20.0, np.float32); o[0, 1:3, 4, 2] = (0.0, np.log(0.375 / 0.625))  # tx 0.5, ty 0.375
    o[0, 0, 4, 2] = 20; o[0, 3, 4, 2] = 0.0; o[0, 4, 4, 2] = np.log(1.5); o[0, 5 + 7, 4, 2] = 20  # sure object, size 20 x 30, digit 7
    B, s, c = decode(o)[0]                                                            # back to a box
    print(f"decoded: {[round(float(v), 3) for v in B[0]]}, digit {int(c[0])}, score {s[0]:.3f}, boxes {len(B)} "
          f"(by hand centre ((2 + 0.5) x 8, (4 + 0.375) x 8) = (20, 35), size 20 x 30: [10, 20, 30, 50])")
    rng = np.random.RandomState(0); out = rng.randn(2, 15, GRID, GRID)                # random outputs, in float64 for the check
    T = np.stack([encode(np.array([[10, 20, 30, 50], [40, 8, 56, 40]]), np.array([7, 1]))[0],  # scene 1: two digits
                  encode(np.array([[30, 30, 50, 44]]), np.array([4]))[0]]).astype(np.float64)  # scene 2: one digit
    _, g = yolo_loss(out, T); worst = 0.0                                             # the analytic gradient
    for idx in [(0, 0, 4, 2), (0, 1, 4, 2), (0, 4, 4, 2), (0, 12, 4, 2), (1, 0, 0, 0), (1, 3, 4, 5), (1, 9, 4, 5)]:  # a few entries
        e = np.zeros_like(out); e[idx] = 1e-5                                         # a nudge
        num = (yolo_loss(out + e, T)[0] - yolo_loss(out - e, T)[0]) / 2e-5            # central difference
        worst = max(worst, abs(num - g[idx]) / max(1e-8, abs(num) + abs(g[idx])))    # relative error
    print(f"yolo_loss gradient against finite differences at 7 entries: largest relative error {worst:.1e} (by hand: should be near 0)")
    net = yolo_net(0); y = net.forward(np.zeros((2, 1, 64, 64), np.float32))          # an untrained network
    print(f"yolo_net on 2 scenes: output shape {y.shape} (by hand 64 / 2 / 2 / 2 = 8: (2, 15, 8, 8))")


if __name__ == "__main__":  # the hand checks
    hand_check()            # run them
