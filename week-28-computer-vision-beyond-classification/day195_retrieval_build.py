"""
Day 195: Image Retrieval with Embeddings, and Week 28's Build -- Look-Alikes, Then Every Part Once on Test Scenes

An embedding turns an image into a short list of numbers, chosen so that
images that look alike get lists that point the same way. Retrieval is then
just nearest neighbours: to find look-alikes of a picture, find the vectors
closest to its vector. What 'alike' means depends on where the numbers come
from.

  1. four embeddings of a digit crop (raw pixels, a random network, and Day
     189's trained crop classifier at two depths), judged by how often the
     nearest neighbours show the same digit
  2. what 'similar' means: finding the very same handwritten digit again,
     drawn at another size and framed a little differently
  3. Week 28's build: test scenes made from MNIST's test digits, read once,
     through every part of the week -- the detector (Day 191), the U-Net
     (Day 193), the objects (Day 194) and retrieval among the objects found

Choices are made on validation scenes 0-249 (here and on earlier days);
validation scenes 250-499 are reported next to the test scenes for
comparison. The test scenes are made and scored once, at the end.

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
sys.path.insert(0, HERE)                                # Days 189 to 194 live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day189_exercise as d189                      # Day 189: scenes, crops, the crop classifier, the training loop
    import day190_exercise as d190                      # Day 190: iou and mean_ap
    import day191_exercise as d191                      # Day 191: the grid detector
    import day192_exercise as d192                      # Day 192: the weighted loss and the pixel scores
    import day193_exercise as d193                      # Day 193: the U-Net
    import day194_exercise as d194                      # Day 194: objects from class maps and boxes, and panoptic quality

N_SEG, SEG_EPOCHS, SEG_LR = 4000, 10, 2e-3              # the U-Net as on Day 193
N_DET, DET_EPOCHS, DET_LR, NMS_THR = 8000, 15, 2e-3, 0.4  # the detector as on Day 191 (its NMS threshold, chosen there)
CROP_EPOCHS, CROP_LR = 8, 2e-3                          # the crop classifier as on Day 189
MIN_SIZE, MIN_SCORE, SAME = 40, 0.5, False              # Day 194's choices on scenes 0-249: smallest region; box score; any digit inside a box
GROW = 1.4                                              # a crop's side: 1.4 x the box's longer side (the middle of Day 189's 1.1-1.7)
EMBEDS = ("pixels", "random network", "trained, 64 features", "trained, 11 scores")  # the four embeddings compared
JITTERS = (0.0, 0.06, 0.12)                             # how far a twin's crop may shift, as a share of its side
N_TWINS = 500                                           # validation digits drawn twice for section 2
N_CROWD = 50                                            # crowded scenes per digit, as on Day 194
TEST_SEED, CROWD_TEST_SEED = 5, 60                      # seeds no earlier day used: the test scenes are new


# =============================================================================
# RETRIEVAL
# =============================================================================
def crop_box(img, b, grow=GROW):                        # a square crop centred on box b, resampled to 28 x 28
    side = max(b[2] - b[0], b[3] - b[1]) * grow                                       # a little larger than the box
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2                                     # the box's centre
    return d189.crop(img, cx - side / 2, cy - side / 2, side)                         # Day 189's crop


def true_crops(S):                                      # one crop per true digit of every scene, its digit, and its scene
    X = [crop_box(img[0], b) for img, bx in zip(S["img"], S["boxes"]) for b in bx]    # each digit's crop
    sc = np.concatenate([[k] * len(bx) for k, bx in enumerate(S["boxes"])]).astype(int)  # the scene each came from
    return np.array(X, np.float32)[:, None], np.concatenate(S["labels"]), sc          # (n, 1, 28, 28), the digits, the scenes


def features(net, X, upto, batch=500):                  # the outputs of the first `upto` layers, in batches
    out = []                                                                          # one block per batch
    for s in range(0, len(X), batch):                                                 # each batch
        h = X[s:s + batch]                                                            # its crops
        for L in net.layers[:upto]:                                                   # through the chosen layers only
            h = L.forward(h)                                                          # one layer
        out.append(h)                                                                 # kept
    return np.concatenate(out)                                                        # every crop's vector


def embed(kind, X, nets):                               # crops -> one vector each, by one of the four embeddings
    if kind == "pixels":                                                              # the picture itself
        return X.reshape(len(X), -1)                                                  # 784 numbers
    if kind == "random network":                                                      # Day 189's classifier, untrained
        return features(nets["random"], X, 7)                                         # its 64 hidden numbers
    return features(nets["trained"], X, 7 if kind == "trained, 64 features" else 8)   # trained: 64 hidden numbers, or the 11 scores


def unit(E):                                            # every vector scaled to length 1, so a dot product is a cosine
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)           # divided by its length


def retrieval(E, y):                                    # nearest neighbours by cosine: P@1, P@10 and mean AP over items with a digit
    E = unit(E); S = E @ E.T; np.fill_diagonal(S, -np.inf)                            # every pair's similarity; an item never finds itself
    q = np.flatnonzero(y >= 0); o = np.argsort(-S[q], 1)[:, :-1]                      # queries with a known digit; all others, most similar first
    rel = y[o] == y[q, None]                                                          # neighbours showing the query's digit
    ap = (np.cumsum(rel, 1) * rel / np.arange(1, rel.shape[1] + 1)).sum(1) / np.maximum(rel.sum(1), 1)  # each query's average precision
    return rel[:, 0].mean(), rel[:, :10].mean(), ap.mean(), len(q)                    # P@1, P@10, mAP, and how many queries


def view(x, rng, jit):                                  # one MNIST digit drawn at a random size, with noise, cropped around its ink
    s = rng.randint(20, 37); d = d189.resize(x.reshape(28, 28), s, s)                 # a size from the scenes' range
    img = np.zeros((64, 64), np.float32); x0, y0 = rng.randint(0, 64 - s + 1, 2); img[y0:y0 + s, x0:x0 + s] = d  # placed on a blank scene
    img = np.clip(img + 0.05 * rng.randn(64, 64).astype(np.float32), 0, 1)            # the scenes' noise
    b = d189.tight_box(d > 0.4) + [x0, y0, x0, y0]                                    # the box around its ink
    side = max(b[2] - b[0], b[3] - b[1]) * rng.uniform(1.2, 1.6)                      # a crop a little larger, by a random amount
    cx = (b[0] + b[2]) / 2 + rng.uniform(-jit, jit) * side; cy = (b[1] + b[3]) / 2 + rng.uniform(-jit, jit) * side  # its centre, shifted by up to jit
    return d189.crop(img, cx - side / 2, cy - side / 2, side)                         # 28 x 28


def twin_ranks(E, n):                                   # items k and k + n show one digit twice: how many items beat each one's twin
    E = unit(E); S = E @ E.T; np.fill_diagonal(S, -np.inf)                            # cosine similarities, self excluded
    twin = np.r_[np.arange(n, 2 * n), np.arange(n)]                                   # each item's twin
    return (S > S[np.arange(2 * n), twin][:, None]).sum(1)                            # 0 = the twin came first


# =============================================================================
# THE BUILD
# =============================================================================
def crowded(digits, base):                              # Day 194's crowded scenes: every scene one digit, digits allowed to touch
    X, y = digits; parts = [d189.make_scenes(X[y == d], y[y == d], N_CROWD, base + d, n_range=(2, 4), max_cover=0.4) for d in range(10)]  # 50 per digit
    return {k: (sum((p[k] for p in parts), []) if k in ("boxes", "labels") else np.concatenate([p[k] for p in parts])) for k in parts[0]}  # joined


def take(S, a, b):                                      # scenes a to b - 1 of a set
    return {k: v[a:b] for k, v in S.items()}                                          # lists and arrays slice alike


def pq_of(objs, S):                                     # panoptic quality of one object map per scene
    acc = np.zeros((10, 4))                                                           # per digit: TP, IoU, FP, FN
    for p, inst, lab in zip(objs, S["inst"], S["labels"]):                            # each scene
        d194.pq_add(acc, p, (inst.astype(np.int64), np.array([-1] + list(lab))))      # its matches
    return d194.pq(acc)                                                               # the summary


def found_objects(S, D):                                # crops of the detector's kept boxes, the true digit each found (-1: none), their scenes
    X, y, sc = [], [], []                                                             # crops, digits, scenes
    for k, (img, (B, s, c), T, L) in enumerate(zip(S["img"], D, S["boxes"], S["labels"])):  # each scene
        B = B[s >= MIN_SCORE]; I = d190.iou(B, T) if len(T) else np.zeros((len(B), 0))  # kept boxes; their IoU with every true box
        for b, row in zip(B, I):                                                      # each kept box
            X.append(crop_box(img[0], b)); y.append(L[row.argmax()] if row.size and row.max() >= 0.5 else -1); sc.append(k)  # its crop; the digit it found; its scene
    return np.array(X, np.float32)[:, None], np.array(y), np.array(sc)                # (n, 1, 28, 28), digits, scenes


def grouped(E, y, sc, n_scenes):                        # retrieval within groups of 250 scenes (as in section 1), averaged over queries
    g = sc % (n_scenes // 250)                                                        # interleaved groups: scenes 0, 2, 4 ... and 1, 3, 5 ...
    r = [retrieval(E[g == k], y[g == k]) for k in np.unique(g)]                       # each group searches only itself
    n = np.array([x[3] for x in r])                                                   # queries per group
    return tuple(float((np.array([x[i] for x in r]) * n).sum() / n.sum()) for i in range(3))  # P@1, P@10, mAP over all queries


def evaluate(name, S, unet, det, nets, kind):           # every part of the week on one set of scenes, printed
    P = d192.segment(unet, S["img"]); D = d191.detect(det, S["img"], NMS_THR)         # class maps and boxes
    m50, m75 = (d190.mean_ap(D, S["boxes"], S["labels"], t)[0] for t in (0.5, 0.75))  # detection
    acc, _, miou = d192.seg_metrics(d192.confusion(P, S["sem"]))                     # segmentation
    pr = pq_of([d194.from_semantic(p, MIN_SIZE) for p in P], S)                       # objects: regions of the U-Net's map
    pb = pq_of([d194.from_boxes(*d, sem=p, same=SAME, min_score=MIN_SCORE) for d, p in zip(D, P)], S)  # objects: boxes x U-Net
    n = len(S["img"]); Xt, yt, st = true_crops(S); rt = grouped(embed(kind, Xt, nets), yt, st, n)  # retrieval among the true digits
    Xf, yf, sf = found_objects(S, D); rf = grouped(embed(kind, Xf, nets), yf, sf, n)  # retrieval among the objects the detector found
    print(f"{name}: {n} scenes, {len(yt)} digits; retrieval searches within groups of 250 scenes")  # the set
    print(f"  detector (Day 191)   : mAP@0.5 {m50:.3f}, mAP@0.75 {m75:.3f}")          # detection
    print(f"  U-Net (Day 193)      : pixel accuracy {acc:.4f}, mean IoU {miou:.4f}")  # segmentation
    print(f"  objects (Day 194)    : PQ {pb['PQ']:.4f} boxes x U-Net, {pr['PQ']:.4f} regions of the U-Net's map")  # instances
    print(f"  retrieval (Day 195)  : true digits P@1 {rt[0]:.3f}, P@10 {rt[1]:.3f}, mAP {rt[2]:.3f}; "
          f"{len(yf)} objects found ({(yf >= 0).mean():.3f} on a digit): P@1 {rf[0]:.3f}, P@10 {rf[1]:.3f}, mAP {rf[2]:.3f}")
    return dict(m50=m50, m75=m75, acc=acc, miou=miou, pqb=pb["PQ"], pqr=pr["PQ"], rt=rt, rf=rf, P=P, D=D, Xf=Xf, yf=yf)  # for the figure


# =============================================================================
# THE DEMONSTRATIONS
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)  # printed


def best_pass(net, data, loss, epochs, lr, batch, score, name, what):  # train with d189.train, keep the pass scoring best on scenes 0-249
    t0 = time.time(); best = dict(m=-1.0)                                             # the best pass so far
    def watch(n):                                       # after every pass
        m = score(n)                                                                  # measured
        if m > best["m"]:                                                             # the best so far
            best.update(m=m, net=copy.deepcopy(n))                                    # a frozen copy
        return m                                                                      # the trajectory
    hist = d189.train(net, data, loss, epochs, lr, batch, 0, watch)                   # the training run
    print(f"{name}: after each pass, {what}: " + ", ".join(f"{m:.3f}" for m in hist))  # the trajectory
    print(f"{name}: {epochs} passes in {time.time() - t0:.0f} s; best {best['m']:.3f}")  # time, and the pass kept
    return best["net"]                                                                # the best pass


def setup():                                            # data, and the three trained networks
    tr, va, te = d189.split_digits()                                                  # te is not touched until section 3
    Sva = d189.make_scenes(*va, 500, 4); A = slice(0, 250)                            # Days 189-194's validation scenes; the half that chooses
    Sseg = d189.make_scenes(*tr, N_SEG, 12); w = d192.class_weights(Sseg["sem"])      # Day 193's training scenes and class weights
    seg_loss = lambda out, idx: d192.pixel_ce(out, Sseg["sem"][idx], w)              # Day 192's weighted loss
    seg_score = lambda n: d192.seg_metrics(d192.confusion(d192.segment(n, Sva["img"][A]), Sva["sem"][A]))[2]  # mean IoU on scenes 0-249
    unet = best_pass(d193.UNet(0), Sseg["img"], seg_loss, SEG_EPOCHS, SEG_LR, 32, seg_score, "U-Net", "mean IoU on scenes 0-249")  # Day 193's run
    Sdet = d189.make_scenes(*tr, N_DET, 11); T = np.stack([d191.encode(b, l)[0] for b, l in zip(Sdet["boxes"], Sdet["labels"])])  # Day 191's scenes and targets
    det_score = lambda n: d190.mean_ap(d191.detect(n, Sva["img"][A]), Sva["boxes"][:250], Sva["labels"][:250], 0.5)[0]  # mAP@0.5 on scenes 0-249
    det = best_pass(d191.yolo_net(0), Sdet["img"], lambda out, idx: d191.yolo_loss(out, T[idx]), DET_EPOCHS, DET_LR, 64, det_score, "detector", "mAP@0.5 on scenes 0-249")  # Day 191's run
    Str = d189.make_scenes(*tr, 4000, 3); Xc, yc = d189.crop_examples(Str, 3, 5); Xv, yv = d189.crop_examples(Sva, 3, 6)  # Day 189's crops
    crop_score = lambda n: float((d189.predict(n, Xv).argmax(1) == yv).mean())        # accuracy on validation crops, as on Day 189
    crop = best_pass(d189.cropnet(0), Xc, lambda out, idx: d189.ce(out, yc[idx]), CROP_EPOCHS, CROP_LR, 64, crop_score, "crop classifier", "crop accuracy (11 classes)")  # Day 189's run
    return va, te, Sva, unet, det, dict(trained=crop, random=d189.cropnet(1))         # the digits, scenes and networks


def demo_embed(Sva, nets):                              # section 1
    head("1. Four embeddings of a digit crop: do the nearest neighbours show the same digit?")  # banner
    XA, yA, _ = true_crops(take(Sva, 0, 250)); XR, yR, _ = true_crops(take(Sva, 250, 500))  # every true digit, cropped, in each half
    print(f"crops: {len(yA)} digits in scenes 0-249, {len(yR)} in scenes 250-499; each searches the others of its half")
    res = {}                                                                          # per embedding: (A, R)
    for kind in EMBEDS:                                                               # each embedding
        EA = embed(kind, XA, nets); res[kind] = (retrieval(EA, yA), retrieval(embed(kind, XR, nets), yR))  # both halves
        a, r = res[kind]                                                              # unpacked
        print(f"  {kind:21s}: {EA.shape[1]:3d} numbers; scenes 0-249 P@1 {a[0]:.3f}, P@10 {a[1]:.3f}, mAP {a[2]:.3f}; "
              f"scenes 250-499 P@1 {r[0]:.3f}, P@10 {r[1]:.3f}, mAP {r[2]:.3f}")
    kind = max(EMBEDS, key=lambda k: res[k][0][2]); print(f"chosen on scenes 0-249 (mAP): '{kind}'")  # the build's embedding
    return kind, res, XR, yR                                                          # for later


def demo_twins(va, nets):                               # section 2
    head("2. What 'similar' means: the same handwritten digit, drawn twice")         # banner
    X, _ = va; out = {}                                                               # validation digits; results
    ids = np.random.RandomState(7).choice(len(X), N_TWINS, replace=False)             # 500 different digits
    print(f"{N_TWINS} validation digits, each drawn twice (sizes 20-36, crop 1.2-1.6 x the box); each of the {2 * N_TWINS} "
          "searches the rest for its twin")
    for jit in JITTERS:                                                               # how far the crop may shift
        rng = np.random.RandomState(8); V = np.array([view(X[i], rng, jit) for i in np.r_[ids, ids]], np.float32)[:, None]  # both views
        for kind in EMBEDS:                                                           # each embedding
            r = twin_ranks(embed(kind, V, nets), N_TWINS); out[(jit, kind)] = r       # where each twin ranked
            print(f"  shift up to {jit:.2f}, {kind:21s}: twin first {(r == 0).mean():.3f}, in the top 10 {(r < 10).mean():.3f}, "
                  f"median rank {int(np.median(r))}")
    return out                                                                        # for the figure


def demo_build(te, va, Sva, unet, det, nets, kind):    # section 3
    head("3. Week 28's build: every part once on test scenes")                        # banner
    print(f"settings fixed before the test scenes were made: NMS {NMS_THR}, box score {MIN_SCORE}, smallest region {MIN_SIZE}, "
          f"embedding '{kind}'")
    Svc = crowded(va, 40)                                                             # Day 194's crowded validation scenes, for comparison
    Ste = d189.make_scenes(*te, 500, TEST_SEED); Stc = crowded(te, CROWD_TEST_SEED)   # made from MNIST's test digits, now and only now
    out = {}                                                                          # per set
    sets = (("validation scenes 250-499", take(Sva, 250, 500)), ("validation crowded scenes (Day 194)", Svc),  # two validation sets
            ("TEST scenes", Ste), ("TEST crowded scenes", Stc))                       # and the two test sets
    for name, S in sets:                                                              # four sets
        out[name] = evaluate(name, S, unet, det, nets, kind)                          # every part
    for v, t in (("validation scenes 250-499", "TEST scenes"), ("validation crowded scenes (Day 194)", "TEST crowded scenes")):  # each pair
        v, t, k = out[v], out[t], "ordinary" if t == "TEST scenes" else "crowded"     # its two results
        print(f"test minus validation, {k:8s}: mAP@0.5 {t['m50'] - v['m50']:+.3f}, mean IoU {t['miou'] - v['miou']:+.4f}, "
              f"PQ boxes x U-Net {t['pqb'] - v['pqb']:+.4f}, PQ regions {t['pqr'] - v['pqr']:+.4f}, retrieval mAP {t['rt'][2] - v['rt'][2]:+.3f}")
    return out, Ste                                                                   # for the figure


# =============================================================================
# FIGURES
# =============================================================================
def mosaic(ax, Xq, yq, E, title, k=5, rows=(0, 1, 2, 3)):  # queries and their k nearest neighbours, wrong digits marked
    from matplotlib.patches import Rectangle                                          # the red frames
    E = unit(E); S = E @ E.T; np.fill_diagonal(S, -np.inf); o = np.argsort(-S, 1)    # neighbours of every crop
    tiles = np.ones((len(rows) * 30, (k + 1) * 30 + 6))                               # a white sheet
    for i, q in enumerate(rows):                                                      # each query
        for j, c in enumerate([q] + list(o[q, :k])):                                  # the query, then its neighbours
            x = j * 30 + (6 if j else 0); tiles[i * 30 + 1:i * 30 + 29, x + 1:x + 29] = 1 - Xq[c, 0]  # ink dark on white
            if j and yq[c] != yq[q]:                                                  # a neighbour with another digit
                ax.add_patch(Rectangle((x - 0.5, i * 30 + 0.5), 29, 29, fill=False, ec="red", lw=1.5))  # framed in red
    ax.imshow(tiles, cmap="gray", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10)  # drawn


def plot_results(kind, res, twins, build, Ste, XR, yR, nets):  # eight panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 4, figsize=(19, 9.5)); rows = (0, 7, 21, 40)            # 2 x 4 panels; four query crops of scenes 250-499
    mosaic(ax[0, 0], XR, yR, embed("pixels", XR, nets), "1. Pixels: a query and its 5 nearest (red = other digit)", rows=rows)  # pixels
    mosaic(ax[0, 1], XR, yR, embed(kind, XR, nets), f"2. '{kind}': the same queries", rows=rows)  # the chosen embedding
    a = ax[0, 2]; x = np.arange(len(EMBEDS))                                          # panel 3: class retrieval
    a.bar(x - 0.2, [res[k][0][2] for k in EMBEDS], 0.4, color="#9aa9c8", label="scenes 0-249 (chooses)")  # A
    a.bar(x + 0.2, [res[k][1][2] for k in EMBEDS], 0.4, color="#4a7bb7", label="scenes 250-499")  # R
    a.set_xticks(x); a.set_xticklabels(["pixels", "random\nnetwork", "trained,\n64 features", "trained,\n11 scores"], fontsize=8)  # labels
    a.set_ylim(0, 1.1); a.set_ylabel("mAP: same digit"); a.legend(fontsize=8, loc="upper left"); a.set_title("3. Finding the same digit", fontsize=10)  # axes
    a = ax[0, 3]                                                                      # panel 4: twins
    for k, col in zip(EMBEDS, ("#999999", "#dd8452", "#4a7bb7", "#55a868")):          # each embedding
        a.plot(JITTERS, [(twins[(j, k)] < 10).mean() for j in JITTERS], "o-", color=col, label=k)  # twin in the top 10
    a.set_xlabel("crop shift, up to (share of side)"); a.set_ylabel("twin in the top 10"); a.set_ylim(0, 1); a.legend(fontsize=8)  # axes
    a.set_title("4. Finding the same handwriting again", fontsize=10)                 # title
    j = 3; t = build["TEST scenes"]                                                   # one test scene, and the test results
    a = ax[1, 0]; a.imshow(Ste["img"][j, 0], cmap="gray"); a.set_xticks([]); a.set_yticks([])  # panel 5: the scene and its boxes
    B, s, c = t["D"][j]                                                               # its detections
    for b, sc, cl in zip(B, s, c):                                                    # each box
        if sc >= MIN_SCORE:                                                           # kept by the build's rule
            a.add_patch(plt.Rectangle((b[0] - 0.5, b[1] - 0.5), b[2] - b[0], b[3] - b[1], fill=False, ec="#ffcc00", lw=1.5))  # drawn
            a.text(b[0], b[1] - 1.5, f"{cl} {sc:.2f}", color="#ffcc00", fontsize=8, clip_on=True)  # digit and score, inside the panel
    a.set_title("5. A test scene: the detector's boxes", fontsize=10)                 # title
    a = ax[1, 1]; inst, _ = d194.from_boxes(*t["D"][j], sem=t["P"][j], same=SAME, min_score=MIN_SCORE)  # panel 6: its objects
    pal = np.vstack([[0.07, 0.07, 0.07], np.random.RandomState(3).uniform(0.25, 1, (40, 3))])  # a colour per object
    a.imshow(pal[inst % len(pal)], interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.set_title("6. Its objects: boxes x U-Net", fontsize=10)  # drawn
    a = ax[1, 2]; names = list(build); keys = ("m50", "miou", "pqb", "pqr")           # panel 7: every part on four sets
    labels = ["mAP@0.5", "mean IoU", "PQ boxes\nx U-Net", "PQ\nregions", "retrieval\nmAP"]  # the five numbers
    for i, (n, col) in enumerate(zip(names, ("#9aa9c8", "#e8a3a5", "#4a7bb7", "#c44e52"))):  # each set: validation pale, test dark
        vals = [build[n][k] for k in keys] + [build[n]["rt"][2]]                      # its five numbers
        a.bar(np.arange(5) + (i - 1.5) * 0.2, vals, 0.2, color=col, label=n.replace("TEST", "test"))  # bars
    a.set_xticks(np.arange(5)); a.set_xticklabels(labels, fontsize=8); a.set_ylim(0, 1.3); a.legend(fontsize=7.5, loc="upper center", ncol=2)  # axes
    a.set_title("7. Every part: validation against test", fontsize=10)                # title
    q8 = tuple(np.flatnonzero(t["yf"] >= 0)[[0, 5, 10, 15]])                          # four test objects that sit on a digit
    mosaic(ax[1, 3], t["Xf"], t["yf"], embed(kind, t["Xf"], nets), "8. Test: objects found, and look-alikes among them", rows=q8)  # retrieval on the build's own crops
    fig.suptitle("Day 195: retrieval with embeddings, and Week 28's parts on test scenes", fontsize=12)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "retrieval_build_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # the week's build, end to end
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(15, 5)); ax.set_xlim(0, 15); ax.set_ylim(0, 5); ax.axis("off")  # a blank canvas
    def box(x, y, t, c, w=2.5, h=1.1):                 # a labelled box, centred at (x, y)
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=c, ec="black"))   # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9)                        # its label
    def arrow(p, q):                                    # an arrow from p to q
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="->", lw=1.3))               # drawn
    box(1.5, 2.5, "64 x 64 test scene\n(MNIST test digits)", "#e3f1dc", w=2.4)        # the input
    box(4.8, 3.7, "grid detector\n(Days 189-191)", "#f5dbdb"); box(4.8, 1.3, "U-Net\n(Days 192-193)", "#dbe8f5")  # the two networks
    box(8.2, 2.5, "objects: each box keeps\nthe U-Net's digit pixels\n(Day 194)", "#fff1cc", w=2.9, h=1.3)  # instances
    box(11.2, 2.5, "crop each object;\nembed it (Day 195)", "#e8dff5", w=2.4)         # embedding
    box(13.8, 2.5, "nearest\nneighbours:\nlook-alikes", "#e3f1dc", w=1.9, h=1.3)      # retrieval
    arrow((2.7, 2.8), (3.55, 3.5)); arrow((2.7, 2.2), (3.55, 1.5)); arrow((6.05, 3.5), (6.75, 2.9)); arrow((6.05, 1.5), (6.75, 2.1))  # into the networks; into objects
    arrow((9.65, 2.5), (10.0, 2.5)); arrow((12.4, 2.5), (12.85, 2.5))                 # to embedding; to retrieval
    ax.text(4.8, 4.55, "boxes, scores, digits (mAP)", ha="center", fontsize=9); ax.text(4.8, 0.45, "a class per pixel (mean IoU)", ha="center", fontsize=9)  # what each gives
    ax.text(8.2, 1.5, "(PQ)", ha="center", fontsize=9); ax.text(12.5, 1.5, "(P@1, P@10, mAP)", ha="center", fontsize=9)  # their scores
    ax.set_title("Day 195: Week 28's parts end to end, on test scenes read once", fontsize=11)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "retrieval_build_diagram.png"), dpi=110); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    va, te, Sva, unet, det, nets = setup()                                            # data and the three networks
    kind, res, XR, yR = demo_embed(Sva, nets)                                         # section 1
    twins = demo_twins(va, nets)                                                      # section 2
    build, Ste = demo_build(te, va, Sva, unet, det, nets, kind)                       # section 3
    plot_results(kind, res, twins, build, Ste, XR, yR, nets); draw_diagram()          # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
