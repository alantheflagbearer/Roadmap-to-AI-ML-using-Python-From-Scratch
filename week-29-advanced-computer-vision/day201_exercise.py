"""
Day 201 Exercise -- Transfer Learning with a Pretrained ResNet-18

The sixth of Week 29's parts for Day 202's build: reusing a network that
was trained on ImageNet's 1.2 million labelled photos, in PyTorch, on
CIFAR-10's small colour pictures.

    cifar(split, rows)              CIFAR-10 pictures (uint8), labels and class names, from the Hugging Face cache
    norm_stats(), MEAN, STD         the normalisation ImageNet pictures were given, read from the model's own file
    to_input(X, size)               uint8 pictures -> (n, 3, size, size), resized and normalised
    load_resnet(pretrained, classes, seed)   Microsoft's ResNet-18 (or the same shape with random weights), optionally a new last layer
    batches(X, size), features(net, X, size), scores(net, X, size)   inputs a batch at a time; the 512 features; the scores
    accuracy(net, X, y, size), n_trainable(net)
    finetune(net, X, y, XA, yA, size, lr, seed, seen)   Adam on the numbers that may learn; the best of up to 10 checks on A

Uses only files already in the Hugging Face cache (HF_HUB_OFFLINE). Checked
by hand: the normalisation of a white pixel, a resize that keeps a flat
picture flat, the size of the new last layer and of the whole network,
the feature map's size after the stem and four stages, and a frozen
network with only its last layer free.
"""
import os                                              # os: threads and the offline switch, set before the libraries load
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # NumPy's threads
os.environ.setdefault("HF_HUB_OFFLINE", "1")           # use only the files already downloaded
import copy                                            # copy: deepcopy, for the best checkpoint
import io                                              # io: BytesIO for the PNG bytes
import json                                            # json: the class names stored in the parquet file
import time                                            # time: timings

import numpy as np                                     # numpy: arrays
import pyarrow.parquet as pq                           # pyarrow: reads CIFAR-10's parquet files
import torch                                           # torch: the network, its gradients and its optimiser
import torch.nn.functional as F                        # F: resizing and cross-entropy
from huggingface_hub import hf_hub_download            # finds a downloaded file in the Hugging Face cache
from PIL import Image                                  # PIL: decodes the PNG pictures
from transformers import ResNetConfig, ResNetForImageClassification  # Microsoft's ResNet-18, and its shape without weights
from transformers.utils import logging as hf_logging   # the library's notices and progress bars
hf_logging.set_verbosity_error(); hf_logging.disable_progress_bar()  # no notices or progress bars in the output

MODEL, DATA = "microsoft/resnet-18", "uoft-cs/cifar10"  # the two downloads approved for this day
SEEN, MAX_PASSES, BATCH = 10000, 50, 32                 # training pictures seen per run (at most 50 passes); batch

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

def hand_check():                                       # small cases worked out on paper
    X, y, names = cifar("test", [0, 1, 2])                                            # three test pictures
    print(f"cifar: {X.shape} {X.dtype}, labels {y.tolist()} = {[names[k] for k in y]}")  # what came back
    white = np.full((1, 2, 2, 3), 255, np.uint8); x = to_input(white, 2)              # one white picture, no resize
    print(f"white pixel, red channel: {x[0, 0, 0, 0]:.4f} (by hand (1 - {MEAN[0]}) / {STD[0]} = {(1 - MEAN[0]) / STD[0]:.4f})")
    flat = np.full((1, 32, 32, 3), 77, np.uint8); x = to_input(flat, 224)             # a flat picture made 7 times larger
    print(f"flat picture resized 32 -> 224: shape {tuple(x.shape)}, spread of each channel {float(x.std((2, 3)).max()):.1e} (by hand 0)")
    net = load_resnet(True, 10); total = sum(p.numel() for p in net.parameters())     # pretrained, new last layer
    print(f"new last layer: {sum(p.numel() for p in net.classifier.parameters()):,} numbers (by hand 512 x 10 + 10 = {512 * 10 + 10:,}); "
          f"whole network {total:,} (by hand 11,689,512 - 513,000 + 5,130 = {11689512 - 513000 + 5130:,})")
    net.eval()                                                                        # fixed batch norm
    with torch.no_grad():                                                             # no gradients
        h = net.resnet(to_input(X[:1], 224), output_hidden_states=True).hidden_states  # the map after the stem and each stage
    side = (224 + 2 * 3 - 7) // 2 + 1; side = (side + 2 - 3) // 2 + 1                 # by hand: 7 x 7 conv stride 2, then 3 x 3 pool stride 2
    print(f"map sides after the stem and stages 1-4 at 224: {[t.shape[-1] for t in h]} (by hand {side}, {side}, {side // 2}, {side // 4}, {side // 8})")
    print(f"features of two pictures: shape {features(net, X[:2], 64).shape} (by hand (2, 512))")
    for name, p in net.named_parameters():                                            # freeze everything
        p.requires_grad = name.startswith("classifier")                               # except the new last layer
    print(f"only the last layer free: {n_trainable(net):,} numbers learn (by hand {512 * 10 + 10:,})")


if __name__ == "__main__":  # the hand checks
    torch.set_num_threads(4)                                                          # a few threads are plenty here
    hand_check()                                                                      # print them
