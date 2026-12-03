"""
Day 193 Exercise -- A Simplified U-Net

The fifth of Week 28's parts for Day 195's build: an encoder that shrinks
the scene to 8 x 8, a decoder that grows it back to 64 x 64, and skip
connections that hand the decoder a copy of the encoder's map at each size.

    UNet(seed, skips=True)          encoder-decoder for 11 classes per pixel; skips=False drops the copies;
                                    .drop = {"x2", "x1", "img"} replaces chosen copies with zeros
    boundary_distance(sem)          each pixel's distance (4-neighbour steps) from a class boundary, capped at 3

Imports Day 189's exercise (scenes, FastConv, layers) and Day 192's
(Upsample, the weighted loss, the scores).
Checked by hand: the shapes, the number of weights with and without skips,
the backward pass against finite differences (copied maps included), a cut
skip, and the distances on a small map.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 28 use
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Days 189 and 192 live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day189_exercise as d189                      # Day 189: FastConv and the layers
    import day192_exercise as d192                      # Day 192: Upsample, and the number of classes

FastConv, Act, Net = d189.FastConv, d189.Act, d189.Net  # the layers
NC = d192.NC                                            # 11 classes: 0 = background, d + 1 = digit d
MAX_D = 3                                               # distances from a boundary are counted 0, 1, 2 and '3 or more'


class UNet:                                             # encoder 64 -> 32 -> 16 -> 8, decoder 8 -> 16 -> 32 -> 64, with or without skips
    def __init__(self, seed, c=(16, 32, 64), skips=True):  # channel widths as in Day 192's FCN
        r = np.random.RandomState(seed); s = 1 if skips else 0                        # the weights' start; skips add channels
        self.enc1 = Net([FastConv(1, c[0], 4, 2, 1, r, True), Act("relu")])           # 64 -> 32; the image needs no gradient
        self.enc2 = Net([FastConv(c[0], c[1], 4, 2, 1, r), Act("relu")])              # 32 -> 16
        self.enc3 = Net([FastConv(c[1], c[2], 4, 2, 1, r), Act("relu"),               # 16 -> 8
                         FastConv(c[2], c[2], 3, 1, 1, r), Act("relu")])              # each position looks at its neighbours
        self.dec2 = Net([FastConv(c[2] + s * c[1], c[1], 3, 1, 1, r), Act("relu")])   # at 16: the upsampled map (+ the encoder's 16 x 16 map)
        self.dec1 = Net([FastConv(c[1] + s * c[0], c[0], 3, 1, 1, r), Act("relu")])   # at 32: (+ the encoder's 32 x 32 map)
        self.dec0 = Net([FastConv(c[0] + s, c[0], 3, 1, 1, r), Act("relu"),           # at 64: (+ the scene itself)
                         FastConv(c[0], NC, 1, 1, 0, r)])                             # 11 class scores at every pixel
        self.up = [d192.Upsample(8, 16), d192.Upsample(16, 32), d192.Upsample(32, 64)]  # Day 192's fixed bilinear resize, doubling
        self.parts = [self.enc1, self.enc2, self.enc3, self.dec2, self.dec1, self.dec0]  # every part with weights, in order
        self.net = [pr for p in self.parts for pr in p.net]                           # one list of (W, b) pairs for Adam
        self.c, self.skips, self.drop = c, skips, set()                               # widths; skips on or off; skips to cut (section 4)

    def join(self, a, b, name):                         # the decoder's input: the upsampled map, with the skip's copy stacked on
        if not self.skips:                                                            # no skips: the upsampled map alone
            return a                                                                  # unchanged
        return np.concatenate([a, np.zeros_like(b) if name in self.drop else b], 1)   # along the channels; a cut skip sends zeros

    def forward(self, X):                                                             # (m, 1, 64, 64) -> (m, 11, 64, 64)
        x1 = self.enc1.forward(X); x2 = self.enc2.forward(x1); x3 = self.enc3.forward(x2)  # 32 x 32, 16 x 16, 8 x 8
        d2 = self.dec2.forward(self.join(self.up[0].forward(x3), x2, "x2"))           # back to 16 x 16
        d1 = self.dec1.forward(self.join(self.up[1].forward(d2), x1, "x1"))           # back to 32 x 32
        return self.dec0.forward(self.join(self.up[2].forward(d1), X, "img"))         # back to 64 x 64

    def backward(self, d):                                                            # gradients, in self.net's order; no input gradient
        c, s = self.c, self.skips                                                     # widths; whether skips exist
        g0, du = self.dec0.backward(d)                                                # through the last stage
        g1, du = self.dec1.backward(self.up[2].backward(du[:, :c[0]]))                # the upsampled part goes back up the decoder
        s1 = du[:, c[1]:] if s else 0                                                 # the part that came through the 32 x 32 skip
        g2, du = self.dec2.backward(self.up[1].backward(du[:, :c[1]]))                # and on to the 16 x 16 stage
        s2 = du[:, c[2]:] if s else 0                                                 # the part that came through the 16 x 16 skip
        g3, dx2 = self.enc3.backward(self.up[0].backward(du[:, :c[2]]))               # into the encoder's bottom
        g4, dx1 = self.enc2.backward(dx2 + s2)                                        # a copied map gets both gradients, added
        g5, _ = self.enc1.backward(dx1 + s1)                                          # the same at 32 x 32
        return g5 + g4 + g3 + g2 + g1 + g0, None                                      # the parts' gradients, in order


def boundary_distance(sem, max_d=MAX_D):                # each pixel's distance (in 4-neighbour steps) from a class boundary, capped
    def grow(m):                                        # a mask, grown by one pixel in the four directions
        out = m.copy()                                                                # the mask itself
        for ax, sh in ((-2, 1), (-2, -1), (-1, 1), (-1, -1)):                         # four neighbours
            out |= np.roll(m, sh, axis=ax)                                            # shifted copies, as Day 192's edge test
        return out                                                                    # one pixel wider
    edge = np.zeros(sem.shape, bool)                                                  # Day 192's edge pixels
    for ax, sh in ((-2, 1), (-2, -1), (-1, 1), (-1, -1)):                             # four neighbours
        edge |= sem != np.roll(sem, sh, axis=ax)                                      # a neighbour of another class
    D = np.full(sem.shape, max_d, np.int8); D[edge] = 0; front = edge                 # edges at 0; the rest 'max_d or more' for now
    for k in range(1, max_d):                                                         # one step further each time
        front = grow(front) & (D == max_d); D[front] = k                              # newly reached pixels
    return D                                                                          # the same shape as sem


def as_float64(u):                                      # the same U-Net with every weight in float64, for a precise check
    for p in u.parts:                                                                 # each part with weights
        for L in p.layers:                                                            # each layer
            if hasattr(L, "W"):                                                       # a convolution
                L.W = L.W.astype(np.float64); L.b = L.b.astype(np.float64)            # new float64 arrays
        p.net = [pr for L in p.layers for pr in L.params()]                           # the part's list, pointing at the new arrays
    u.net = [pr for p in u.parts for pr in p.net]                                     # and the network's
    return u                                                                          # changed in place


def hand_check():                                       # small cases worked out on paper
    y = UNet(0).forward(np.zeros((2, 1, 64, 64), np.float32))                         # an untrained U-Net
    print(f"UNet on 2 scenes: output shape {y.shape} (by hand 64 -> 32 -> 16 -> 8 -> 16 -> 32 -> 64, 11 classes: (2, 11, 64, 64))")
    n_w = [sum(W.size + b.size for W, b in UNet(0, skips=s).net) for s in (True, False)]  # weights with and without skips
    print(f"weights: U-Net {n_w[0]:,}, without skips {n_w[1]:,} (by hand, (in x 16 + 1) x out per 4 x 4 conv, (in x 9 + 1) x out per 3 x 3, (in + 1) x out for the last 1 x 1: "
          f"272 + 8,224 + 32,832 + 36,928 + 27,680 + 6,928 + 2,464 + 187 = 115,515; without skips the decoder sees 64, 32, 16 "
          f"channels instead of 96, 48, 17: 103,851)")
    u = as_float64(UNet(1)); rng = np.random.RandomState(0)                            # float64 copy; random numbers
    X = rng.rand(1, 1, 64, 64); R = rng.randn(1, NC, 64, 64)                           # a scene and a random loss: L = sum(out * R)
    u.forward(X); g, _ = u.backward(R); worst = 0.0                                   # the analytic gradient (dL/dout = R)
    for k in range(len(u.net)):                                                       # one weight in every layer, encoder ones included
        Wk = u.net[k][0]; idx = tuple(rng.randint(0, s) for s in Wk.shape)            # a random entry
        Wk[idx] += 1e-5; lp = (u.forward(X) * R).sum(); Wk[idx] -= 2e-5; lm = (u.forward(X) * R).sum(); Wk[idx] += 1e-5  # nudged both ways
        num = (lp - lm) / 2e-5; worst = max(worst, abs(num - g[k][0][idx]) / max(1e-8, abs(num) + abs(g[k][0][idx])))  # relative error
    print(f"backward against finite differences, one weight in each of the {len(u.net)} layers: largest relative error {worst:.1e} "
          f"(by hand: near 0; the encoder's weights get gradient through the skips and the bottom, added)")
    u.drop = {"x1"}; j = u.join(np.ones((1, 16, 32, 32)), np.ones((1, 16, 32, 32)), "x1")  # the 32 x 32 copy cut
    print(f"a cut skip: joined shape {j.shape}, sum of the copied half {j[:, 16:].sum():.0f} (by hand (1, 32, 32, 32) and 0: zeros take its place)")
    sem = np.zeros((7, 7), int); sem[2:5, 2:5] = 1; D = boundary_distance(sem)       # a 3 x 3 square in a 7 x 7 map
    print(f"distances in a 7 x 7 map with a 3 x 3 square: middle row {D[3].tolist()}, pixels at 0, 1, 2, 3+: "
          f"{[int((D == k).sum()) for k in range(4)]} (by hand the square's 8 border pixels and the 12 outside them are 0; "
          f"the centre, 12 next to those and 4 diagonal are 1; 8 more are 2; the 4 corners 3+: [1, 0, 0, 1, 0, 0, 1] and [20, 17, 8, 4])")


if __name__ == "__main__":  # the hand checks
    hand_check()            # run them
