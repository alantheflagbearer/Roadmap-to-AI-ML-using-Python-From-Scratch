"""
Day 201: Transfer Learning -- a ResNet-18 Pretrained on ImageNet, Used on CIFAR-10

Days 196-200 trained every network from nothing, on MNIST. Real projects
rarely do: they start from a network someone else trained on millions of
labelled photos (ImageNet: 1,000 kinds of object) and reuse it. Today uses
PyTorch and a pretrained ResNet-18 (Microsoft's weights, 11.7 million
numbers) on small colour photos from CIFAR-10 (10 kinds: airplane to truck).

  1. the pretrained network: where its numbers are, and what it makes of
     CIFAR pictures with its own 1,000 ImageNet classes
  2. frozen features: the network's 512 numbers per picture, a linear layer
     on top, at four input sizes (CIFAR pictures are 32 x 32; ImageNet's
     were 224 x 224), chosen on A
  3. few labels: 100, 1,000 or 5,000 labelled pictures, four ways: a linear
     layer on a random network's features, a linear layer on the pretrained
     features, the whole pretrained network fine-tuned, and the same
     ResNet-18 trained from scratch
  4. fine-tuning only the last stage, against the whole network

Data: CIFAR-10 from the Hugging Face cache (downloaded once, outside the
repo). Labelled pictures: the first n of a fixed shuffle of CIFAR-10's
50,000 training pictures. A (choices): 2,000 other training pictures. R
(reported once): CIFAR-10's test pictures 0-4,999; test pictures
5,000-9,999 are left for Day 202. The fine-tuned network is saved outside
the repo for Day 202's Grad-CAM.

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, threads and the offline switch, set before the libraries load
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # NumPy's threads (the linear layer is Day 200's NumPy code)
os.environ.setdefault("HF_HUB_OFFLINE", "1")           # use only the files already downloaded; never reach the internet
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import copy                                            # copy: deepcopy, for the best checkpoint
import io                                              # io: BytesIO for the PNG bytes, StringIO for quiet imports
import json                                            # json: the class names stored in the parquet file
import sys                                             # sys: the import path
import textwrap                                        # textwrap: long class names over two lines in the figure
import time                                            # time: timings

import numpy as np                                     # numpy: arrays, and the linear layer
import pyarrow.parquet as pq                           # pyarrow: reads CIFAR-10's parquet files
import torch                                           # torch: the network, its gradients and its optimiser
import torch.nn.functional as F                        # F: resizing and cross-entropy
from huggingface_hub import hf_hub_download            # finds a downloaded file in the Hugging Face cache
from PIL import Image                                  # PIL: decodes the PNG pictures
from transformers import ResNetConfig, ResNetForImageClassification  # Microsoft's ResNet-18, and its shape without weights
from transformers.utils import logging as hf_logging   # the library's notices and progress bars

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Day 200 lives here
with contextlib.redirect_stdout(io.StringIO()):         # the imported script prints its checks
    import day200_exercise as d200                      # Day 200: linear_probe (a Dense layer on frozen features, in NumPy)
hf_logging.set_verbosity_error(); hf_logging.disable_progress_bar()  # no notices or progress bars in the output

MODEL, DATA = "microsoft/resnet-18", "uoft-cs/cifar10"  # the two downloads approved for this day
THREADS = 8                                             # PyTorch's threads (8 was fastest on this machine)
SIZES = (32, 64, 112, 224)                              # input sizes tried in section 2
LABELS = (100, 1000, 5000)                              # labelled pictures in section 3
N_A, N_R = 2000, 5000                                   # pictures in A (choices) and R (report)
SEEN, MAX_PASSES, BATCH = 10000, 50, 32                 # training pictures seen per run (at most 50 passes); batch
LR_FT, LR_SCRATCH = 1e-4, 1e-3                          # Adam's step size: small for pretrained weights, the usual one from scratch
SAVE = os.path.join(os.path.expanduser("~"), "week29_data", "resnet18_cifar10_5000.pt")  # for Day 202, outside the repo


# =============================================================================
# THE PARTS (copied unchanged into day201_exercise.py)
# =============================================================================
def cifar(split, rows=None):                            # CIFAR-10 pictures (n, 32, 32, 3) uint8, labels, and the class names
    path = hf_hub_download(DATA, f"plain_text/{split}-00000-of-00001.parquet", repo_type="dataset")  # the cached file
    t = pq.read_table(path)                                                           # the whole table (pictures as PNG bytes)
    names = json.loads(t.schema.metadata[b"huggingface"])["info"]["features"]["label"]["names"]  # class names, from the file
    rows = np.arange(t.num_rows) if rows is None else np.asarray(rows)                # which pictures to decode
    img, lab = t.column("img").to_pylist(), np.array(t.column("label").to_pylist())   # PNG bytes and labels
    X = np.stack([np.array(Image.open(io.BytesIO(img[i]["bytes"])).convert("RGB")) for i in rows])  # decoded
    return X, lab[rows], names                                                        # pictures, labels, names


def norm_stats():                                       # the mean and spread ImageNet pictures were normalised with
    cfg = json.load(open(hf_hub_download(MODEL, "preprocessor_config.json")))       # the model's own preprocessing file
    return cfg["image_mean"], cfg["image_std"]                                        # three numbers each, for R, G, B


MEAN, STD = norm_stats()                                # read once


def to_input(X, size):                                  # uint8 pictures -> the network's input: (n, 3, size, size), normalised
    x = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255                         # channels first, in [0, 1]
    if size != x.shape[-1]:                                                           # a new size
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)  # resized smoothly
    m, s = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)    # per colour
    return (x - m) / s                                                                # as ImageNet's pictures were


def load_resnet(pretrained=True, classes=None, seed=0):  # ResNet-18: ImageNet weights or random ones; optionally a new head
    torch.manual_seed(seed)                                                           # the same random numbers every run
    if pretrained:                                                                    # Microsoft's ImageNet weights
        net = ResNetForImageClassification.from_pretrained(MODEL)                     # from the cache
    else:                                                                             # the same shape, random weights
        net = ResNetForImageClassification(ResNetConfig.from_pretrained(MODEL))       # nothing learned
    if classes:                                                                       # a new last layer for our classes
        net.classifier[1] = torch.nn.Linear(512, classes)                             # 512 features -> classes, random
    return net                                                                        # ready


def batches(X, size, bs=100):                           # the inputs, a batch at a time (all of them at 224 would need GBs)
    for s in range(0, len(X), bs):                                                    # each batch
        yield to_input(X[s:s + bs], size)                                             # resized and normalised


def features(net, X, size):                             # the 512 numbers per picture before the last layer (no gradients)
    net.eval(); out = []                                                              # batch norm in its fixed mode
    with torch.no_grad():                                                             # no gradients needed
        for x in batches(X, size):                                                    # each batch
            out.append(net.resnet(x).pooler_output.flatten(1).numpy())                # averaged over places: (b, 512)
    return np.concatenate(out)                                                        # (n, 512)


def scores(net, X, size):                               # the last layer's scores for each picture
    net.eval(); out = []                                                              # fixed mode
    with torch.no_grad():                                                             # no gradients
        for x in batches(X, size):                                                    # each batch
            out.append(net(x).logits.numpy())                                         # (b, classes)
    return np.concatenate(out)                                                        # (n, classes)


def accuracy(net, X, y, size):                          # share of pictures whose highest score is the right class
    return float((scores(net, X, size).argmax(1) == y).mean())                        # share right


def n_trainable(net):                                   # numbers the optimiser will change
    return sum(p.numel() for p in net.parameters() if p.requires_grad)                # only those that need gradients


def finetune(net, X, y, XA, yA, size, lr, seed=0, seen=SEEN):  # train on labels; check A up to 10 times; keep the best
    params = [p for p in net.parameters() if p.requires_grad]                         # what may change
    opt = torch.optim.Adam(params, lr); rng = np.random.RandomState(seed); torch.manual_seed(seed)  # optimiser; batch order
    passes = int(min(MAX_PASSES, max(1, seen // len(X)))); every = max(1, passes // 10)  # passes; how often to check A
    best, hist, t_train = dict(a=-1.0), [], 0.0                                       # best so far; (pass, accuracy on A); seconds
    for p in range(1, passes + 1):                                                    # each pass
        net.train(); o = rng.permutation(len(X)); t0 = time.time()                   # training mode; new order; clock
        for s in range(0, len(X), BATCH):                                             # each batch
            idx = o[s:s + BATCH]; x = to_input(X[idx], size)                          # inputs
            loss = F.cross_entropy(net(x).logits, torch.from_numpy(y[idx]))           # how wrong
            opt.zero_grad(); loss.backward(); opt.step()                              # one step
        t_train += time.time() - t0                                                   # training time only
        if p % every == 0 or p == passes:                                             # a check on A
            a = accuracy(net, XA, yA, size); hist.append((p, a))                      # accuracy on A
            if a > best["a"]:                                                         # the best so far
                best = dict(a=a, p=p, state=copy.deepcopy(net.state_dict()))          # a frozen copy of its weights
    net.load_state_dict(best["state"])                                                # back to the best check
    return net, dict(hist=hist, best_pass=best["p"], passes=passes, s_pass=t_train / passes)  # the network and how it went


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def setup():                                            # the pictures used today
    order = np.random.RandomState(0).permutation(50000)                               # one fixed shuffle of the training pictures
    lab_rows, a_rows = order[:max(LABELS)], order[45000:45000 + N_A]                  # labelled pool; A
    XL, yL, names = cifar("train", lab_rows); XA, yA, _ = cifar("train", a_rows)       # decoded
    XR, yR, _ = cifar("test", np.arange(N_R))                                         # R: test pictures 0-4,999
    print(f"labelled pool {len(XL):,} (first n of a fixed shuffle of the 50,000 training pictures), A {len(XA):,} other training pictures, "
          f"R {len(XR):,} test pictures; pictures {XL.shape[1]} x {XL.shape[2]} x {XL.shape[3]}")
    print("classes: " + ", ".join(names) + f"; R has {np.bincount(yR, minlength=10).min()}-{np.bincount(yR, minlength=10).max()} of each")
    return XL, yL, XA, yA, XR, yR, names                                              # everything


def demo_network(XR, yR, names):                        # section 1
    head("1. The pretrained network, and what it makes of CIFAR pictures")           # banner
    net = load_resnet(); r = net.resnet                                               # Microsoft's weights
    parts = [("stem (7 x 7 convolution)", r.embedder)] + [(f"stage {i + 1}", s) for i, s in enumerate(r.encoder.stages)] + [("last layer (512 -> 1,000)", net.classifier)]  # the parts
    for name, m in parts:                                                             # each part
        print(f"  {name:26s}: {sum(p.numel() for p in m.parameters()):>10,} numbers")  # its size
    print(f"  {'total':26s}: {sum(p.numel() for p in net.parameters()):>10,} numbers, trained on ImageNet's 1,000 classes")
    k = [int(np.where(yR == c)[0][0]) for c in range(10)]                            # the first R picture of each class
    P = torch.softmax(torch.from_numpy(scores(net, XR[k], 224)), 1).numpy()           # its 1,000-class probabilities
    guesses = []                                                                      # for the figure
    for j, i in enumerate(k):                                                         # each picture
        top = int(P[j].argmax()); g = net.config.id2label[top].split(",")[0]          # the most likely ImageNet class
        guesses.append(g); print(f"  {names[yR[i]]:10s} -> ImageNet's guess: {g} ({P[j, top]:.2f})")  # printed
    return net, k, guesses                                                            # for sections 2-3 and the figure


def demo_sizes(net, XL, yL, XA, yA, XR, yR):            # section 2
    head(f"2. Frozen features at four input sizes: {len(XL):,} labels, a linear layer on the 512 features")  # banner
    res = {}                                                                          # size -> results
    for size in SIZES:                                                                # each input size
        t0 = time.time(); FL, FA = features(net, XL, size), features(net, XA, size)   # features of the labelled pictures and of A
        ms = 1000 * (time.time() - t0) / (len(XL) + len(XA))                          # milliseconds per picture
        clf = d200.linear_probe(FL, yL); a = float((clf(FA) == yA).mean())            # Day 200's linear layer; accuracy on A
        res[size] = dict(a=a, clf=clf, ms=ms)                                         # kept
        print(f"input {size:3d} x {size:<3d}: accuracy on A {a:.4f}; {ms:.2f} ms per picture for the features")
    size = max(SIZES, key=lambda s: res[s]["a"])                                      # chosen on A
    r = float((res[size]["clf"](features(net, XR, size)) == yR).mean())              # reported once on R
    print(f"chosen on A: {size} x {size}; accuracy on R {r:.4f}")
    return size, res, r                                                               # for sections 3-4


def demo_labels(XL, yL, XA, yA, XR, yR, size):         # section 3
    head(f"3. Few labels: four ways to use them, input {size} x {size} (reported on R)")  # banner
    rnd, pre = load_resnet(False), load_resnet()                                      # a random network and the pretrained one
    FRr, FRp = features(rnd, XR, size), features(pre, XR, size)                       # R features from both
    out, kept = {}, None                                                              # results; the network saved for Day 202
    for n in LABELS:                                                                  # each label budget
        X, y = XL[:n], yL[:n]                                                         # the first n labelled pictures
        p_r = float((d200.linear_probe(features(rnd, X, size), y)(FRr) == yR).mean())  # linear layer on random features
        p_p = float((d200.linear_probe(features(pre, X, size), y)(FRp) == yR).mean())  # linear layer on pretrained features
        ft, ift = finetune(load_resnet(True, 10), X, y, XA, yA, size, LR_FT); a_ft = accuracy(ft, XR, yR, size)  # fine-tuned
        sc, isc = finetune(load_resnet(False, 10), X, y, XA, yA, size, LR_SCRATCH); a_sc = accuracy(sc, XR, yR, size)  # from scratch
        out[n] = dict(random=p_r, probe=p_p, ft=a_ft, scratch=a_sc, ift=ift, isc=isc)  # kept
        print(f"{n:5,d} labels: linear on random features {p_r:.4f}; linear on pretrained features {p_p:.4f}; "
              f"fine-tuned {a_ft:.4f}; from scratch {a_sc:.4f}")
        print(f"{'':13s}{ift['passes']} passes; best check on A: fine-tuned pass {ift['best_pass']}, from scratch pass {isc['best_pass']}; "
              f"{ift['s_pass']:.0f} and {isc['s_pass']:.0f} s a pass")
        kept = ft                                                                     # the last one: 5,000 labels
    pred = scores(kept, XR, size).argmax(1)                                           # its answers on R
    out["per_class"] = [float((pred[yR == c] == c).mean()) for c in range(10)]        # accuracy per class
    os.makedirs(os.path.dirname(SAVE), exist_ok=True); torch.save(kept.state_dict(), SAVE)  # for Day 202, outside the repo
    print(f"fine-tuned network ({max(LABELS):,} labels) saved for Day 202, outside the repo ({os.path.getsize(SAVE) / 1e6:.1f} MB)")
    return out                                                                        # for section 4 and the figure


def demo_partial(XL, yL, XA, yA, XR, yR, size, lab):    # section 4
    n = 1000; head(f"4. Fine-tune only the last stage ({n:,} labels), against the whole network")  # banner
    net = load_resnet(True, 10)                                                       # pretrained, new last layer
    for name, p in net.named_parameters():                                            # each weight tensor
        p.requires_grad = name.startswith(("resnet.encoder.stages.3", "classifier"))  # only stage 4 and the last layer learn
    k = n_trainable(net); total = sum(p.numel() for p in net.parameters())            # how many numbers learn
    net, info = finetune(net, XL[:n], yL[:n], XA, yA, size, LR_FT); a = accuracy(net, XR, yR, size)  # trained; reported on R
    print(f"last stage + last layer: {k:,} of {total:,} numbers learn ({k / total:.0%}); accuracy on R {a:.4f}; {info['s_pass']:.0f} s a pass")
    print(f"whole network (section 3): accuracy on R {lab[n]['ft']:.4f}, {lab[n]['ift']['s_pass']:.0f} s a pass; "
          f"linear layer only: {lab[n]['probe']:.4f}")
    return dict(acc=a, k=k, total=total, s=info["s_pass"])                            # for the figure


def plot_results(XR, yR, names, k, guesses, sres, size, lab, part):  # six panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig = plt.figure(figsize=(17, 9.5)); gs = fig.add_gridspec(2, 3)                  # 2 x 3 panels
    sub = gs[0, 0].subgridspec(2, 5, hspace=0.45)                                     # panel 1: ten small pictures
    for j, i in enumerate(k):                                                         # one per class
        a = fig.add_subplot(sub[j // 5, j % 5]); a.imshow(XR[i]); a.set_xticks([]); a.set_yticks([])  # the picture
        a.set_title(names[yR[i]] + "\n" + textwrap.fill("-> " + guesses[j], 15), fontsize=7.5)  # its class and ImageNet's guess, wrapped
    fig.text(0.18, 0.925, "1. CIFAR pictures (32 x 32) and ImageNet's guess", ha="center", fontsize=10)  # panel title
    a = fig.add_subplot(gs[0, 1])                                                     # panel 2: input size
    a.plot(SIZES, [sres[s]["a"] for s in SIZES], "o-", color="#4a7bb7")               # accuracy on A
    for s in SIZES:                                                                   # values
        a.text(s, sres[s]["a"] + 0.01, f"{sres[s]['a']:.3f}", ha="center", fontsize=8)  # on the points
    a.set_xscale("log", base=2); a.set_xticks(SIZES); a.set_xticklabels([str(s) for s in SIZES])  # sizes
    a.set_xlabel("input size (pixels a side)"); a.set_ylabel(f"accuracy on A (linear layer, {max(LABELS):,} labels)")  # axes
    lo, hi = min(sres[s]["a"] for s in SIZES), max(sres[s]["a"] for s in SIZES); a.set_ylim(lo - 0.03, hi + 0.04)  # room for the values
    a.set_title("2. Frozen features: the input size matters", fontsize=10)            # title
    a = fig.add_subplot(gs[0, 2])                                                     # panel 3: labels
    for key, col, lbl in (("random", "#999999", "linear on random features"), ("probe", "#4a7bb7", "linear on pretrained features"),
                          ("ft", "#2a4f87", "pretrained, fine-tuned"), ("scratch", "#c44e52", "ResNet-18 from scratch")):  # four methods
        a.plot(LABELS, [lab[n][key] for n in LABELS], "o-", color=col, label=lbl)      # accuracy against labels
    a.set_xscale("log"); a.set_xlabel("labelled pictures"); a.set_ylabel("accuracy on R"); a.legend(fontsize=8)  # axes
    a.set_title(f"3. Few labels (input {size} x {size})", fontsize=10)                # title
    a = fig.add_subplot(gs[1, 0])                                                     # panel 4: training on A
    for key, col, lbl in (("ift", "#2a4f87", "fine-tuned"), ("isc", "#c44e52", "from scratch")):  # two runs
        h = lab[1000][key]["hist"]; a.plot([p for p, _ in h], [v for _, v in h], "o-", color=col, label=lbl)  # accuracy on A per check
    a.set_xlabel("pass over 1,000 labelled pictures"); a.set_ylabel("accuracy on A"); a.legend(fontsize=8)  # axes
    a.set_title("4. Training with 1,000 labels", fontsize=10)                         # title
    a = fig.add_subplot(gs[1, 1])                                                     # panel 5: what to fine-tune
    vals = [lab[1000]["probe"], part["acc"], lab[1000]["ft"]]                         # three ways
    lbls = [f"linear layer only\n({512 * 10 + 10:,} learn)",f"last stage + layer\n({part['k']:,} learn)", f"whole network\n({part['total']:,} learn)"]  # labels
    a.bar(range(3), vals, color=["#9fb3d1", "#5b85c0", "#2a4f87"])                     # bars
    for i, v in enumerate(vals):                                                      # values
        a.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)                     # on the bars
    a.set_xticks(range(3)); a.set_xticklabels(lbls, fontsize=8.5); a.set_ylim(0, 1); a.set_ylabel("accuracy on R (1,000 labels)")  # axes
    a.set_title("5. How much of the network to fine-tune", fontsize=10)               # title
    a = fig.add_subplot(gs[1, 2])                                                     # panel 6: per class
    a.barh(range(10), lab["per_class"], color="#2a4f87"); a.set_yticks(range(10)); a.set_yticklabels(names, fontsize=8.5)  # bars
    a.invert_yaxis(); a.set_xlim(0, 1); a.set_xlabel("accuracy on R")                 # axes
    a.set_title(f"6. Per class, fine-tuned on {max(LABELS):,} labels", fontsize=10)   # title
    fig.suptitle("Day 201: transfer learning, a ResNet-18 pretrained on ImageNet used on CIFAR-10", fontsize=12, y=0.995)  # title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "transfer_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # what is reused and what is new
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 4.6)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.6); ax.axis("off")  # a blank canvas
    def box(x, y, t, c, w=2.2, h=1.1):                 # a labelled box, centred at (x, y)
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, fc=c, ec="black"))   # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9)                        # its label
    def arrow(p, q):                                    # an arrow from p to q
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="->", lw=1.3))               # drawn
    box(1.3, 2.3, "CIFAR picture\n32 x 32, resized", "#e3f1dc", w=2.0)                # input
    box(3.9, 2.3, "stem\n7 x 7 conv", "#dbe8f5", w=1.8); box(6.1, 2.3, "stages 1-3\n(early, general)", "#dbe8f5", w=2.0)  # pretrained parts
    box(8.4, 2.3, "stage 4\n(late, specific)", "#c9dcf0", w=1.9); box(10.5, 2.3, "512 features\n(average)", "#fff1cc", w=1.8)  # last stage; features
    box(12.75, 2.3, "new last layer\n512 -> 10", "#f5dbdb", w=2.0)                    # new head
    for a_, b_ in ((2.3, 3.0), (4.8, 5.1), (7.1, 7.45), (9.35, 9.6), (11.4, 11.75)):  # the flow
        arrow((a_, 2.3), (b_, 2.3))                                                   # an arrow
    ax.text(6.4, 3.45, "pretrained on ImageNet: frozen, or fine-tuned with a small step", ha="center", fontsize=9)  # note
    ax.plot([2.9, 9.4], [3.1, 3.1], color="#4a7bb7", lw=2)                            # bracket over the pretrained part
    ax.text(12.75, 1.25, "trained on our labels", ha="center", fontsize=9)            # note
    ax.text(7.0, 0.55, "frozen features: only the new layer learns   |   fine-tuning: everything learns   |   last stage: stage 4 + new layer",
            ha="center", fontsize=9)                                                  # the three ways
    ax.set_title("Day 201: reusing a network trained on someone else's labels", fontsize=11)  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "transfer_diagram.png"), dpi=110); plt.close(fig)  # saved


def main():                                             # every section in order
    torch.set_num_threads(THREADS); t0 = time.time()                                  # threads; total time
    XL, yL, XA, yA, XR, yR, names = setup()                                           # the pictures
    net, k, guesses = demo_network(XR, yR, names)                                     # section 1
    size, sres, _ = demo_sizes(net, XL, yL, XA, yA, XR, yR)                           # section 2
    lab = demo_labels(XL, yL, XA, yA, XR, yR, size)                                   # section 3
    part = demo_partial(XL, yL, XA, yA, XR, yR, size, lab)                            # section 4
    plot_results(XR, yR, names, k, guesses, sres, size, lab, part); draw_diagram()    # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
