"""
Day 206: Deep Q-Networks (DQN) -- Q-Learning with a Neural Network

Day 205's Q-learning kept one number per state and action. CartPole's
state is four real numbers, so there is no table to keep: a DQN replaces
the table with a neural network (Day 136's layers, Day 126's Adam) and adds
two tricks to keep it stable, a REPLAY MEMORY of past steps sampled at
random, and a TARGET NETWORK, a frozen copy of the network used for the
learning targets. Every setting is fixed in advance, not tuned.

  1. the loss and its gradient, checked numerically through the whole
     network
  2. one DQN run: the greedy policy measured every 2,000 steps during
     training, how it fails, and why the last snapshot is not the best
  3. the two tricks removed, one at a time and together: 3 training runs
     each, the best snapshot chosen on stream A, reported on stream R
  4. against Day 203's hand-written CartPole rules

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread: these small matrices are fastest that way
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import re                                              # re: numbers from Day 203's run output
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.patches import FancyBboxPatch          # rounded boxes for the diagram

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # this week's parts
for w in ("week-20-generative-models-gans", "week-19-unsupervised-learning-ii"):  # the earlier weeks used today
    sys.path.insert(0, os.path.join(HERE, "..", w))     # put each on the import path
with contextlib.redirect_stdout(io.StringIO()):         # imported scripts may print
    import day136_exercise as d136                      # Day 136: Dense, Act, Net
    import day126_autoencoders as d126                  # Day 126: Adam
import day203_exercise as d203                          # Day 203: CartPole, run_episode
Dense, Act, Net, Adam = d136.Dense, d136.Act, d136.Net, d126.Adam  # the layers and the optimiser, unchanged
A_EVAL, R_EVAL = [0, 7], [1, 7]                         # evaluation episodes: stream A (choices) and stream R (reports)
N_RUNS = 3                                              # training runs per setting


# =============================================================================
# THE PARTS (copied unchanged into day206_exercise.py)
# =============================================================================
SCALE = np.array([2.4, 3.0, 0.21, 3.0], np.float32)    # rough size of each state number: inputs near -1..1


def qnet(seed, h=64):                                   # 4 state numbers -> 64 -> 64 -> one Q value per action
    rng = np.random.RandomState(seed)                                                 # the initial weights' dice
    return Net([Dense(4, h, rng), Act("relu"), Dense(h, h, rng), Act("relu"), Dense(h, 2, rng)])  # Day 136's layers


def copy_params(dst, src):                              # make dst's weights equal src's, in place
    for (W1, b1), (W2, b2) in zip(dst.net, src.net):                                  # layer by layer
        W1[...] = W2; b1[...] = b2                                                    # [...] writes into the same arrays


class Replay:                                           # a ring buffer of past steps, sampled at random
    def __init__(self, cap, rng):                       # cap steps; rng for sampling
        self.S, self.S2 = np.zeros((cap, 4), np.float32), np.zeros((cap, 4), np.float32)  # states and next states
        self.A, self.R, self.D = np.zeros(cap, int), np.zeros(cap, np.float32), np.zeros(cap, np.float32)  # actions, rewards, ended
        self.cap, self.n, self.rng = cap, 0, rng                                      # size, steps stored so far, dice

    def add(self, s, a, r, s2, d):                      # store one step (oldest overwritten once full)
        i = self.n % self.cap; self.S[i], self.A[i], self.R[i], self.S2[i], self.D[i] = s, a, r, s2, d  # into slot i
        self.n += 1; return i                                                         # count it; where it went

    def sample(self, m):                                # m random slots among those filled
        return self.rng.randint(min(self.n, self.cap), size=m)                        # with replacement


def dqn_loss_grad(net, tgt, S, A, R, S2, D, gamma):     # Huber loss on the chosen actions, and d loss / d Q
    y = R + gamma * (1 - D) * tgt.forward(S2).max(1)                                  # targets: reward + discounted best next Q
    Q = net.forward(S); m = len(A); d = Q[np.arange(m), A] - y                        # Q of the actions taken; the errors
    loss = np.where(np.abs(d) <= 1, 0.5 * d * d, np.abs(d) - 0.5).mean()              # Huber: square near 0, straight beyond 1
    dQ = np.zeros_like(Q); dQ[np.arange(m), A] = np.clip(d, -1, 1) / m                # gradient only where an action was taken
    return loss, dQ                                                                   # for backward


def train_dqn(seed, steps=40000, replay=True, target=True, lr=1e-3, batch=64, cap=20000, sync=500, gamma=0.99,  # every setting, fixed in advance
              eps_end=0.05, eps_steps=10000, start=1000, every=2000, watch=None):  # DQN on CartPole; watch(net) every `every` steps
    rng = np.random.RandomState(seed); env = d203.CartPole(seed)                      # the agent's dice; the training episodes
    net = qnet(seed); tgt = qnet(seed); copy_params(tgt, net); opt = Adam(net.net, lr)  # network, its frozen copy, Adam
    mem = Replay(cap, rng); s = env.reset() / SCALE; hist, snaps = [], []             # memory; first state (scaled); records
    for t in range(steps):                                                            # one environment step at a time
        eps = max(eps_end, 1 - (1 - eps_end) * t / eps_steps)                         # exploration: 1 falling to 0.05
        a = rng.randint(2) if rng.rand() < eps else int(net.forward(s[None])[0].argmax())  # epsilon-greedy
        s2, r, done, info = env.step(a); s2 = s2 / SCALE                              # act
        i = mem.add(s, a, r, s2, float(done and info["fell"]))                       # a time-limit cut is not an end: keep the future
        s = env.reset() / SCALE if done else s2                                       # next episode, or carry on
        if mem.n >= start:                                                            # learn once there is some memory
            idx = mem.sample(batch) if replay else np.array([i])                      # random past steps, or just this one
            _, dQ = dqn_loss_grad(net, tgt if target else net, mem.S[idx], mem.A[idx], mem.R[idx], mem.S2[idx], mem.D[idx], gamma)  # targets from the frozen copy (or the network itself)
            grads, _ = net.backward(dQ); opt.step(net.net, grads)                     # one Adam step (backward follows the last forward)
            if target and t % sync == 0:                                              # every `sync` steps...
                copy_params(tgt, net)                                                 # ...the target catches up
        if watch is not None and (t + 1) % every == 0:                                # measured during training
            hist.append(watch(net)); snaps.append([p.copy() for pr in net.net for p in pr])  # the measurement; a snapshot
    return net, hist, snaps                                                           # final network, history, snapshots


def evaluate(net, seed, n):                             # n greedy episodes: lengths, and how each failed
    env = d203.CartPole(seed); L, pole, cart, q0 = [], 0, 0, []                       # episodes from this seed
    for _ in range(n):                                                                # each episode
        s = env.reset(); q0.append(net.forward((s / SCALE)[None])[0].max())           # best Q at the start state
        for t in range(1, 10 ** 6):                                                   # until it ends
            s, r, done, info = env.step(int(net.forward((s / SCALE)[None])[0].argmax()))  # greedy action
            if done:                                                                  # over
                break                                                                 # stop
        L.append(t); f = info["fell"]                                                 # length; a failure (not the time limit)?
        pole += bool(f and abs(s[2]) > d203.TH_MAX); cart += bool(f and abs(s[0]) > d203.X_MAX)  # which limit was crossed
    return np.array(L), pole, cart, float(np.mean(q0))                                # lengths, causes, start Q


def load(net, snap):                                    # put a snapshot's weights into net
    for p, v in zip([p for pr in net.net for p in pr], snap):                          # each array
        p[...] = v                                                                    # in place
    return net                                                                        # for chaining


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def demo_gradcheck():                                   # section 1
    head("1. The DQN loss and its gradient, checked through the whole network")      # banner
    net, tgt = qnet(0), qnet(1)                                                       # a network and a different target
    for L in net.layers + tgt.layers:                                                 # float64 for a clean numerical check
        if isinstance(L, Dense):                                                      # layers with weights
            L.W, L.b = L.W.astype(np.float64), L.b.astype(np.float64)                 # new arrays...
    net, tgt = Net(net.layers), Net(tgt.layers)                                       # ...so rebuild the parameter lists
    rng = np.random.RandomState(0); m = 16                                            # a batch of 16 made-up steps
    S, S2 = rng.randn(m, 4), rng.randn(m, 4); A = rng.randint(2, size=m)              # states, next states, actions
    R, D = np.ones(m), (rng.rand(m) < 0.2).astype(float)                              # rewards; a few that end
    loss, dQ = dqn_loss_grad(net, tgt, S, A, R, S2, D, 0.99); grads, _ = net.backward(dQ)  # analytic gradient
    worst, n = 0.0, 0                                                                 # largest relative error; entries checked
    for (W, b), (gW, gb) in zip(net.net, grads):                                      # every layer
        for P, G in ((W, gW), (b, gb)):                                               # weights and biases
            for j in rng.choice(P.size, min(5, P.size), replace=False):               # 5 random entries
                old = P.flat[j]; P.flat[j] = old + 1e-6; lp = dqn_loss_grad(net, tgt, S, A, R, S2, D, 0.99)[0]  # nudge up
                P.flat[j] = old - 1e-6; lm = dqn_loss_grad(net, tgt, S, A, R, S2, D, 0.99)[0]; P.flat[j] = old  # down; restore
                num = (lp - lm) / 2e-6; worst = max(worst, abs(num - G.flat[j]) / max(1e-8, abs(num) + abs(G.flat[j])))  # numerical slope; relative error
                n += 1                                                                # counted
    print(f"loss {loss:.4f}; {n} weights checked by central differences; largest relative error {worst:.1e}")
    big = np.abs(dQ[np.arange(m), A] * m)                                             # per-step gradient sizes
    print(f"per-step gradient sizes: largest {big.max():.3f} (Huber caps each at 1); steps at the cap: {int((big >= 1).sum())} of {m}")


def demo_one():                                         # section 2
    head("2. One DQN run (40,000 steps), the greedy policy measured every 2,000 steps on stream A")  # banner
    t0 = time.time()                                                                  # timing
    net, hist, snaps = train_dqn([1, 0], watch=lambda net: evaluate(net, A_EVAL, 10))  # run 1 of the report runs
    print(f"trained in {time.time() - t0:.0f} s")                                     # how long
    for k, (L, p, c, q) in enumerate(hist):                                           # the measurements
        n = len(range(1000, 2000 * (k + 1), 500))                                     # target copies so far (from step 1,000, every 500)
        print(f"after {2000 * (k + 1):6,d} steps: length on A {L.mean():5.1f}; fails: pole {p:2d}, cart {c:2d}; "
              f"start Q {q:5.1f}; one backup per copy {(1 - 0.99 ** (n + 1)) / 0.01:5.1f} ({n} copies)")
    best = int(np.argmax([h[0].mean() for h in hist]))                                # the best snapshot on A (the first, on a tie)
    fin, _, _, qf = evaluate(net, R_EVAL, 100)                                        # the final network on R
    Lb, pb, cb, qb = evaluate(load(qnet(0), snaps[best]), R_EVAL, 100)                # the chosen snapshot on R
    print(f"final network on R (100 episodes): mean length {fin.mean():.1f}, reached 500 in {int((fin == 500).sum())}")
    print(f"best snapshot on A (after {2000 * (best + 1):,} steps), on R: mean length {Lb.mean():.1f}, reached 500 in "
          f"{int((Lb == 500).sum())}; failures: pole {pb}, cart {cb}")
    print(f"a policy that always lasts 500 steps is worth 1 + 0.99 + ... + 0.99^499 = {(1 - 0.99 ** 500) / 0.01:.1f} "
          f"at the start; the chosen snapshot's Q there {qb:.1f}")
    return hist                                                                       # for the figure


def demo_ablate():                                      # section 3
    head("3. Replay memory and target network removed: 3 runs each, snapshot chosen on A, reported on R")  # banner
    cfg = {"DQN": {}, "no target network": {"target": False}, "no replay memory": {"replay": False},  # setting name -> what is switched off
           "neither": {"replay": False, "target": False}}                            # the four settings
    out = {}                                                                          # name -> results
    for name, kw in cfg.items():                                                      # each setting
        t0 = time.time(); best, final, hists, qmax = [], [], [], []                   # per run
        for k in range(N_RUNS):                                                       # 3 runs
            net, hist, snaps = train_dqn([1, k], watch=lambda net: evaluate(net, A_EVAL, 10), **kw)  # train
            b = int(np.argmax([h[0].mean() for h in hist]))                           # chosen on A
            best.append(evaluate(load(qnet(0), snaps[b]), R_EVAL, 100)[0].mean())     # chosen snapshot on R
            final.append(evaluate(net, R_EVAL, 100)[0].mean())                        # last snapshot on R
            hists.append([h[0].mean() for h in hist]); qmax.append(max(abs(h[3]) for h in hist))  # curve; largest start Q
        out[name] = dict(best=best, final=final, hists=hists)                         # kept for the figure
        print(f"{name:17s}: chosen snapshot on R {np.mean(best):5.1f} (runs " + ", ".join(f"{x:.1f}" for x in best)
              + f"); last snapshot on R {np.mean(final):5.1f} (runs " + ", ".join(f"{x:.1f}" for x in final) + ")")
        print(f"{'':17s}  largest start Q seen during training {max(qmax):,.1f}; "
              f"time {time.time() - t0:.0f} s")
    return out                                                                        # for the figure


def demo_baselines(out):                                # section 4
    head("4. Against Day 203's hand-written rules (each on its own day's stream R episodes)")           # banner
    d = open(os.path.join(HERE, "day203_run_output.txt"), encoding="utf-8").read()    # Day 203's printed results
    for name in ("random", "lean (theta)", "lean + spin (theta, theta')"):            # three of its rules
        print(f"Day 203, {name:28s}: mean length {re.search(re.escape(name) + r' *: mean length on R +([0-9.]+)', d).group(1)}")
    print(f"Day 203, all four numbers (weights chosen on A): mean length "
          f"{re.search(r'on R: mean ([0-9.]+), reached the limit', d).group(1)}")
    print(f"Day 206, DQN (chosen snapshots, 3 runs): mean length {np.mean(out['DQN']['best']):.1f}; told nothing but +1 a step")


def plot_results(hist1, out):                           # six panels
    fig = plt.figure(figsize=(17, 9.6)); x = np.arange(1, 21) * 2000                  # canvas; measurement points
    ax = fig.add_subplot(2, 3, 1)                                                     # 1: one run, length on A
    ax.plot(x, [h[0].mean() for h in hist1], "o-"); ax.axhline(500, color="k", ls=":", lw=1)  # the curve; the limit
    ax.set_xlabel("training steps"); ax.set_ylabel("mean length, 10 episodes of A"); ax.set_title("1. One run, measured during training", fontsize=10)  # labels for panel 1
    ax = fig.add_subplot(2, 3, 2)                                                     # 2: failure causes
    ax.bar(x - 400, [h[1] for h in hist1], 800, label="pole fell"); ax.bar(x + 400, [h[2] for h in hist1], 800, label="cart left the track")  # two bars per measurement
    ax.set_xlabel("training steps"); ax.set_ylabel("failures in 10 episodes"); ax.set_ylim(0, 12.5)  # labels; room for the legend
    ax.legend(fontsize=8, ncol=2, loc="upper center")                                 # above the bars
    ax.set_title("2. How the greedy policy fails", fontsize=10)                       # title
    ax = fig.add_subplot(2, 3, 3)                                                     # 3: start Q against the ideal
    ax.plot(x, [h[3] for h in hist1], "o-", label="best Q at the start")              # the learned value
    ax.axhline((1 - 0.99 ** 500) / 0.01, color="k", ls="--", lw=1, label="value of lasting 500 steps")  # the ideal
    ax.set_xlabel("training steps"); ax.set_ylabel("Q"); ax.legend(fontsize=8); ax.set_title("3. The value it learns", fontsize=10)  # labels for panel 3
    names, cols, styles = list(out), ["C0", "C3", "C2", "C7"], ["-", "-", "-", "--"]  # settings; colours; dashes, so equal curves both show
    ax = fig.add_subplot(2, 3, 4)                                                     # 4: curves for every setting
    for nm, c, ls in zip(names, cols, styles):                                        # each setting
        ax.plot(x, np.mean(out[nm]["hists"], axis=0), color=c, ls=ls, lw=2.5 if ls == "-" else 1.5, label=nm)  # mean over 3 runs
    ax.set_xlabel("training steps"); ax.set_ylabel("mean length on A (3 runs)"); ax.legend(fontsize=8)  # labels
    ax.set_title("4. Removing the replay memory or the target network", fontsize=10)  # title
    ax = fig.add_subplot(2, 3, 5); w = 0.38                                           # 5: chosen vs last snapshot on R
    ax.bar(np.arange(4) - w / 2, [np.mean(out[n]["best"]) for n in names], w, label="snapshot chosen on A")  # chosen
    ax.bar(np.arange(4) + w / 2, [np.mean(out[n]["final"]) for n in names], w, label="last snapshot")  # last
    ax.set_xticks(range(4)); ax.set_xticklabels([n.replace(" ", "\n", 1) for n in names], fontsize=8); ax.legend(fontsize=8)  # two-line labels
    ax.set_ylabel("mean length on R (100 episodes, 3 runs)"); ax.set_title("5. Reported on stream R", fontsize=10)  # labels for panel 5
    ax = fig.add_subplot(2, 3, 6)                                                     # 6: every run's chosen snapshot
    for j, (nm, c) in enumerate(zip(names, cols)):                                    # each setting
        ax.plot(np.full(N_RUNS, j), out[nm]["best"], "o", color=c, ms=8)              # one dot per run
    ax.set_xticks(range(4)); ax.set_xticklabels([n.replace(" ", "\n", 1) for n in names], fontsize=8)  # labels
    ax.set_ylabel("mean length on R, chosen snapshot"); ax.set_title("6. Each run, chosen snapshot", fontsize=10)  # title
    fig.suptitle("Day 206: a deep Q-network on CartPole, in NumPy", fontsize=12)      # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "dqn_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # the DQN loop
    fig, ax = plt.subplots(figsize=(12, 5)); ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.axis("off")  # canvas

    def box(x, y, w, h, t, c):                          # a labelled box centred at (x, y)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=c, ec="k"))  # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9.5)                      # its label

    box(1.5, 3.8, 2.3, 0.9, "CartPole\n(Day 203)", "#E6F1FB")                         # the environment
    box(5.0, 3.8, 2.6, 0.9, "Q-network\nepsilon-greedy action", "#FFF3D6")            # the acting network
    box(5.0, 1.4, 2.6, 0.9, "replay memory\n20,000 steps", "#E1F5EE")                 # the memory
    box(9.6, 1.4, 3.6, 0.9, "random batch of 64:\ny = r + 0.99 max Q_target(s', a')", "#F4EEFC")  # the targets
    box(9.6, 3.8, 3.6, 0.9, "target network\n(copied every 500 steps)", "#FDE7E7")    # the frozen copy
    for a, b in (((2.65, 4.0), (3.7, 4.0)), ((3.7, 3.6), (2.65, 3.6)), ((5.0, 3.35), (5.0, 1.85)), ((6.3, 1.4), (7.8, 1.4)),  # the flows, as (from, to)
                 ((9.6, 3.35), (9.6, 1.85))):                                         # the flows
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->"))                       # an arrow
    ax.annotate("", (6.3, 3.6), (7.8, 1.85), arrowprops=dict(arrowstyle="->"))        # the gradient step back to the network
    ax.text(3.2, 4.25, "action", fontsize=8.5, ha="center"); ax.text(3.2, 3.25, "s', r, done", fontsize=8.5, ha="center")  # labels
    ax.text(7.25, 2.75, "Huber loss, Adam step", fontsize=8.5, ha="left")            # label
    ax.text(6, 0.25, "every step: act, store, sample a batch, one gradient step; every 500 steps: copy to the target",  # the loop in words
            ha="center", fontsize=10)                                                 # the loop in words
    fig.savefig(os.path.join(HERE, "dqn_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    demo_gradcheck()                                                                  # section 1
    hist1 = demo_one()                                                                # section 2
    out = demo_ablate()                                                               # section 3
    demo_baselines(out)                                                               # section 4
    plot_results(hist1, out); draw_diagram()                                          # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
