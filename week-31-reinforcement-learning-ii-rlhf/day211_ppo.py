"""
Day 211: PPO -- Reusing a Batch Without Wrecking the Policy

Day 207's REINFORCE used each batch of experience for one gradient step and
then threw it away. Taking many steps on the same batch would be cheaper,
but the batch was collected by the OLD policy: once the policy has moved,
the batch no longer describes what the new policy would do, and the
gradient can keep pushing in a direction that no longer helps.

PROXIMAL POLICY OPTIMIZATION (Schulman et al., 2017) weights each step by
the ratio rho = pi_new(a|s) / pi_old(a|s) and CLIPS it: once rho has moved
more than epsilon (0.2) away from 1 in the helpful direction, that step
stops contributing a gradient. Advantages come from GAE (generalised
advantage estimation, Schulman et al., 2016), which blends Day 208's
n-step look-aheads with one dial, lambda.

  1. checks: the clipped objective's gradient through the network, and GAE
     against Day 208's advantages at lambda = 1 and lambda = 0
  2. one batch reused for up to 40 passes, with and without clipping:
     how far the policy moves and what that does to its real performance
  3. learning on CartPole: settings chosen on stream A, 10 runs reported on
     stream R, against the same method without clipping and against
     Days 207 and 208

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread: these small matrices are fastest that way
import copy                                            # copy: deepcopy, to branch a policy
import re                                              # re: numbers from Days 207 and 208's run outputs
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.patches import FancyBboxPatch          # rounded boxes for the diagram

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
W30 = os.path.join(HERE, "..", "week-30-reinforcement-learning-i")  # Week 30's folder
sys.path.insert(0, W30)                                 # Week 30's parts
import day208_exercise as d208                          # Day 208: nstep_advantage (and Day 207's parts, as it imported them)
d207 = d208.d207; d203 = d207.d203                      # Day 207: policy_net, probs, score_grads, evaluate; Day 203: CartPole
Dense, Net, Adam = d207.Dense, d207.Net, d207.Adam      # Day 136's layers and Day 126's Adam, unchanged
SCALE, GAMMA, R_EVAL = d207.SCALE, 0.99, [1, 7]         # state scale; discount; Day 206's evaluation episodes of R


# =============================================================================
# THE PARTS (copied unchanged into day211_exercise.py)
# =============================================================================
def gae(R, V, V2, fell, done, gamma=GAMMA, lam=0.95):  # generalised advantage estimates for a batch, worked backwards
    A, nxt = np.zeros(len(R)), 0.0                                                    # one per step; the running estimate
    for t in range(len(R) - 1, -1, -1):                                               # last step first
        delta = R[t] + gamma * (0.0 if fell[t] else V2[t]) - V[t]                     # one-step TD error (0 future after a fall)
        cut = done[t] or t == len(R) - 1                                              # the episode or the batch ends here
        nxt = delta + (0.0 if cut else gamma * lam * nxt); A[t] = nxt                 # delta_t + gamma lambda A_t+1
    return A                                                                          # one advantage per step


def clipped_weights(rho, adv, clip=0.2):                # d(clipped objective)/d(log pi), per step (clip 0: no clipping)
    if not clip:                                                                      # plain importance-weighted objective
        return rho * adv                                                              # every step counts
    off = ((rho > 1 + clip) & (adv > 0)) | ((rho < 1 - clip) & (adv < 0))             # moved far enough the helpful way
    return np.where(off, 0.0, rho * adv)                                              # those steps give no gradient


def surrogate(rho, adv, clip=0.2):                      # the clipped objective: mean of min(rho A, clip(rho) A)
    if not clip:                                                                      # no clipping
        return np.mean(rho * adv)                                                     # plain
    return np.mean(np.minimum(rho * adv, np.clip(rho, 1 - clip, 1 + clip) * adv))    # PPO's objective


def collect(env, pol, rng, N, s, ep=0):                 # N steps with the current policy, from state s, across episode ends
    B = {k: [] for k in ("S", "A", "R", "S2", "F", "D", "P0")}; lens = []           # the batch; finished episodes' lengths
    for _ in range(N):                                                                # N steps
        p = d207.probs(pol, [s])[0]; a = int(rng.rand() < p[1]); s2, r, done, info = env.step(a)  # act
        for k, v in zip(B, (s, a, r, s2, info["fell"], done, p[a])):                  # keep the step...
            B[k].append(v)                                                            # ...field by field
        ep += 1                                                                       # this episode's length so far
        if done:                                                                      # the episode ended
            lens.append(ep); ep, s = 0, env.reset()                                   # its length; a new one
        else:                                                                         # it goes on
            s = s2                                                                    # next state
    return {k: np.array(v) for k, v in B.items()}, lens, s, ep                        # arrays; lengths; where play stopped; its length so far


def ppo(seed, steps=100_000, N=1024, epochs=4, mb=64, clip=0.2, lr=3e-3, vlr=1e-2, lam=0.95, gamma=GAMMA):  # train
    rng = np.random.RandomState(list(seed) + [0]); env = d203.CartPole(list(seed) + [1])  # actions' dice; starting states (as Day 207)
    pol = d207.policy_net(seed); opt = Adam(pol.net, lr)                              # the actor (Day 207's network) and its optimiser
    vnet = d207.policy_net(list(seed) + [2], out=1); vopt = Adam(vnet.net, vlr)       # the critic and its optimiser
    lens, t, s, ep, frac = [], 0, env.reset(), 0, []                                  # finished lengths; steps; state; its length; clipped share
    while t < steps:                                                                  # one batch at a time
        B, done_lens, s, ep = collect(env, pol, rng, N, s, ep); lens += done_lens; t += N  # play N steps
        X, X2 = ((B[k] / SCALE).astype(np.float32) for k in ("S", "S2"))              # scaled states
        V, V2 = vnet.forward(X)[:, 0], vnet.forward(X2)[:, 0]                         # the critic, before this batch's updates
        adv = gae(B["R"], V, V2, B["F"], B["D"], gamma, lam); ret = adv + V           # advantages; the critic's targets
        an = (adv - adv.mean()) / (adv.std() + 1e-8); off = 0                         # advantages normalised per batch; clipped count
        for _ in range(epochs):                                                       # several passes over the batch
            for b in np.split(rng.permutation(N), N // mb):                           # minibatches in random order
                rho = d207.probs(pol, B["S"][b])[np.arange(len(b)), B["A"][b]] / B["P0"][b]  # pi_new / pi_old
                w = clipped_weights(rho, an[b], clip); off += np.sum((w == 0) & (an[b] != 0))  # PPO's weights; how many clipped
                opt.step(pol.net, d207.score_grads(pol, B["S"][b], B["A"][b], w / len(b)))  # ascend the clipped objective
                Vb = vnet.forward(X[b])[:, 0]                                         # the critic on this minibatch
                gv, _ = vnet.backward(((Vb - ret[b]) / len(b))[:, None].astype(np.float32)); vopt.step(vnet.net, gv)  # squared error
        frac.append(off / (epochs * N))                                               # share of updates clipped, this batch
    return pol, vnet, np.array(lens), np.array(frac)                                  # actor, critic, lengths, clipped shares


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def to64(net):                                          # a float64 copy of a network's layers, for exact checks (Day 208's)
    for L in net.layers:                                                              # every layer
        if isinstance(L, Dense):                                                      # layers with weights
            L.W, L.b = L.W.astype(np.float64), L.b.astype(np.float64)                 # new arrays...
    return Net(net.layers)                                                            # ...so rebuild the parameter list


def demo_checks():                                      # section 1
    head("1. The clipped objective's gradient, and GAE against Day 208's advantages")  # banner
    pol = to64(d207.policy_net([0, 0])); pol.layers[-1].W *= 100                     # a policy with full-size scores
    rng = np.random.RandomState(0); S = rng.randn(40, 4) * SCALE; A = rng.randint(2, size=40)  # made-up states and actions
    adv = rng.randn(40); p = d207.probs(pol, S)[np.arange(40), A]                    # made-up advantages; current probabilities
    P0 = np.clip(p * rng.uniform(0.6, 1.4, 40), 0.01, 0.99)                           # an 'old' policy some way off, so clipping bites
    rho = p / P0; w = clipped_weights(rho, adv)                                       # ratios; PPO's weights
    print(f"40 made-up steps: {np.sum(w == 0)} clipped (ratio outside 0.8-1.2 the helpful way), {np.sum(w != 0)} not")
    loss = lambda: -surrogate(d207.probs(pol, S)[np.arange(40), A] / P0, adv)        # minus the objective (a loss)
    G = d207.score_grads(pol, S, A, w / 40); worst, n = 0.0, 0                        # analytic gradient; largest error; count
    for (Wm, b), (gW, gb) in zip(pol.net, G):                                         # every layer
        for P, g in ((Wm, gW), (b, gb)):                                              # weights and biases
            for j in rng.choice(P.size, min(6, P.size), replace=False):               # 6 random entries
                old = P.flat[j]; P.flat[j] = old + 1e-6; up = loss(); P.flat[j] = old - 1e-6; dn = loss(); P.flat[j] = old  # nudge
                num = (up - dn) / 2e-6; worst = max(worst, abs(num - g.flat[j]) / max(1e-8, abs(num) + abs(g.flat[j]))); n += 1  # compare
    print(f"clipped objective: {n} weights checked by central differences; largest relative error {worst:.1e}")
    e = d203.run_episode(d203.CartPole(3), lambda s, rng: rng.randint(2), np.random.RandomState(3))  # a random episode that falls
    R = np.array(e["rewards"]); T = len(R); V = np.random.RandomState(1).randn(T + 1) * 3  # made-up critic values, one per state
    F = np.zeros(T, bool); F[-1] = True                                               # only the last step is a fall
    for lam, n_ in ((1.0, T), (0.0, 1)):                                              # GAE's two ends
        g_ = gae(R, V[:-1], V[1:], F, F, GAMMA, lam)                                  # GAE
        d_ = d208.nstep_advantage(R, V[:-1], n_)                                      # Day 208: n rewards, then the critic, minus V
        print(f"{T}-step episode ending in a fall, lambda = {lam:g}: largest difference from Day 208's n = "
              f"{'all' if n_ == T else 1} advantage {np.abs(g_ - d_).max():.1e}")


def demo_reuse():                                       # section 2
    head("2. One batch of 4,096 steps reused for 40 passes (lr 0.003, minibatches of 256): starts after 0, 10,240 and "  # the banner's first half
         "30,720 steps of PPO; 3 batches each")                                        # banner
    out = {}                                                                          # (start, clip) -> measurements
    for start in (0, 10_240, 30_720):                                                 # three starting policies
        pol0, vnet, _, _ = ppo([0, 0], steps=start)                                   # PPO's policy and critic at that point
        base = d207.evaluate(pol0, [1, 9], 100, greedy=False).mean()                  # its real performance: sampled, 100 fixed episodes
        print(f"start after {start:,} steps: mean length {base:.1f} (sampled actions, 100 episodes)")
        for clip in (0.2, 0.0):                                                       # with and without clipping
            rows = []                                                                 # one row per batch
            for k in range(3):                                                        # three batches
                env = d203.CartPole([0, 20, k]); rng = np.random.RandomState([0, 21, k])  # the batch's episodes and dice
                B = collect(env, pol0, rng, 4096, env.reset())[0]                     # 4,096 steps with the starting policy
                X, X2 = ((B[c] / SCALE).astype(np.float32) for c in ("S", "S2"))      # scaled states
                adv = gae(B["R"], vnet.forward(X)[:, 0], vnet.forward(X2)[:, 0], B["F"], B["D"]); an = (adv - adv.mean()) / (adv.std() + 1e-8)  # advantages
                pol = copy.deepcopy(pol0); opt = Adam(pol.net, 3e-3); row = []        # a copy to update; its optimiser
                for ep in range(1, 41):                                               # 40 passes over the same batch
                    for b in np.split(rng.permutation(4096), 16):                     # minibatches of 256
                        rho = d207.probs(pol, B["S"][b])[np.arange(256), B["A"][b]] / B["P0"][b]  # ratios
                        opt.step(pol.net, d207.score_grads(pol, B["S"][b], B["A"][b], clipped_weights(rho, an[b], clip) / 256))  # a step
                    if ep in (1, 4, 10, 40):                                          # measure
                        Pn, Po = d207.probs(pol, B["S"]), d207.probs(pol0, B["S"])    # new and old probabilities on the batch
                        kl = np.mean((Po * np.log(Po / Pn)).sum(1))                   # KL(old || new), averaged over the batch's states
                        rho = Pn[np.arange(4096), B["A"]] / B["P0"]                   # every step's ratio
                        perf = d207.evaluate(pol, [1, 9], 100, greedy=False).mean()   # real performance, same 100 episodes
                        row.append((ep, kl, rho.min(), rho.max(), surrogate(rho, an, clip), perf - base))  # kept
                rows.append(row)                                                      # this batch
            R_ = np.array(rows)                                                       # batch x checkpoint x measure
            for i, ep in enumerate(R_[0, :, 0].astype(int)):                          # each checkpoint
                print(f"   clip {clip:g}, after {ep:2d} passes: KL {R_[:, i, 1].mean():.3f}; ratios {R_[:, i, 2].min():.2f} to "
                      f"{R_[:, i, 3].max():.2f}; objective on the batch {R_[:, i, 4].mean():+.3f}; change in mean length "
                      + ", ".join(f"{x:+.1f}" for x in R_[:, i, 5]) + f" (mean {R_[:, i, 5].mean():+.1f})")
            out[(start, clip)] = (base, R_)                                           # kept
    return out                                                                        # for the figure


def demo_learning():                                    # section 3
    head("3. Learning, 100,000 steps, minibatches of 64: settings chosen on A (5 runs each), reported on R (10 runs)")  # banner
    grid = [(lr, ep) for lr in (1e-3, 3e-3) for ep in (4, 10, 20)]                    # step sizes x passes per batch
    out = {}                                                                          # results
    for name, clip in (("PPO, clip 0.2", 0.2), ("no clipping", 0.0)):                 # PPO, and the same without its clip
        t0, score = time.time(), {}                                                   # timing; setting -> last 100 training episodes on A
        for lr, ep in grid:                                                           # each setting
            score[(lr, ep)] = np.mean([ppo([0, k], lr=lr, epochs=ep, clip=clip)[2][-100:].mean() for k in range(5)])  # mean of 5 runs
        lr, ep = max(grid, key=score.get)                                             # chosen on A, for this method
        print(f"{name:13s} on A, last 100 training episodes: " + ", ".join(f"lr {a:g} x {b} passes {score[(a, b)]:.1f}" for a, b in grid)
              + f"; chosen lr {lr:g}, {ep} passes")
        runs = [ppo([1, k], lr=lr, epochs=ep, clip=clip) for k in range(10)]          # stream R
        g = np.array([d207.evaluate(r[0], R_EVAL, 100).mean() for r in runs])        # final actor, greedy, 100 episodes of R
        last = np.array([r[2][-100:].mean() for r in runs]); fr = np.mean([r[3].mean() for r in runs])  # last 100; clipped share
        print(f"{name:13s} on R: final policies, greedy, 100 episodes of R: mean length {g.mean():5.1f} (runs "
              + ", ".join(f"{x:.0f}" for x in g) + f"); {np.sum(g == 500)} of 10 at 500")
        print(f"{'':13s}       last 100 training episodes {last.mean():5.1f}; updates clipped {fr:.1%}; {time.time() - t0:.0f} s")
        out[name] = dict(score=score, lr=lr, ep=ep, g=g, last=last, lens=[r[2] for r in runs], frac=[r[3] for r in runs])  # kept
    d7 = open(os.path.join(W30, "day207_run_output.txt"), encoding="utf-8").read()  # Day 207's printed results
    d8 = open(os.path.join(W30, "day208_run_output.txt"), encoding="utf-8").read()  # Day 208's printed results
    m7 = re.search(r"Day 207, REINFORCE baseline: final policy, 10 runs: mean length ([0-9.]+); environment steps used, mean ([0-9,]+)", d7)  # Day 207's line
    m8 = re.search(r"K =  32: on A.*?greedy, 100 episodes of R: mean length +([0-9.]+)[^;]*; (\d+) of 10 at 500\n.*?steps used, mean ([0-9,]+)", d8, re.S)  # Day 208's K = 32 lines
    print(f"Day 207, REINFORCE with a baseline, same R runs: final policies {m7.group(1)}; environment steps used, mean {m7.group(2)}")
    print(f"Day 208, actor-critic K = 32, same R runs: final policies {m8.group(1)}; {m8.group(2)} of 10 at 500; "
          f"environment steps used, mean {m8.group(3)}")
    return out                                                                        # for the figure


def plot_results(reuse, learn):                         # six panels
    fig = plt.figure(figsize=(17, 9.6)); starts = (0, 10_240, 30_720)                 # canvas; the starting policies
    for j, (key, lab, log) in enumerate(((1, "KL(old || new) on the batch", True), (5, "change in mean length (100 sampled episodes)", False))):  # two panels
        ax = fig.add_subplot(2, 3, j + 1)                                             # panels 1 and 2
        for start, c in zip(starts, ("C0", "C1", "C2")):                              # each start
            for clip, ls in ((0.2, "-"), (0.0, "--")):                                # with and without clipping
                R_ = reuse[(start, clip)][1]; x = R_[0, :, 0]                         # measurements; checkpoints
                ax.plot(x, R_[:, :, key].mean(0), ls, marker="o", color=c, label=f"start {start:,}, clip {clip:g}")  # mean of 3 batches
        ax.set_xscale("log"); ax.set_xlabel("passes over the same batch"); ax.set_ylabel(lab)  # labels
        if log: ax.set_yscale("log")                                                  # KL spans orders of magnitude
        ax.axhline(0 if not log else 0.01, color="k", lw=0.6, ls=":"); ax.legend(fontsize=7)  # reference line
        ax.set_title(("1. How far the policy moves (dotted: KL 0.01)" if j == 0 else "2. What that does to its real performance"), fontsize=10)  # titles
    ax = fig.add_subplot(2, 3, 3)                                                     # 3: ratio range
    for start, c in zip(starts, ("C0", "C1", "C2")):                                  # each start
        for clip, ls in ((0.2, "-"), (0.0, "--")):                                    # with and without clipping
            R_ = reuse[(start, clip)][1]; ax.plot(R_[0, :, 0], R_[:, :, 3].max(0), ls, marker="o", color=c)  # largest ratio
    ax.set_xscale("log"); ax.set_yscale("log"); ax.axhline(1.2, color="k", ls=":", lw=1)  # 1 + clip
    ax.set_xlabel("passes over the same batch"); ax.set_ylabel("largest ratio pi_new / pi_old on the batch")  # labels
    ax.set_title("3. Ratios (dotted: 1 + 0.2; solid clip 0.2, dashed none)", fontsize=10)  # title
    ax = fig.add_subplot(2, 3, 4); grid = list(learn["PPO, clip 0.2"]["score"])     # 4: settings on A
    for j, (name, c) in enumerate((("PPO, clip 0.2", "C0"), ("no clipping", "C3"))):  # both methods
        ax.bar(np.arange(len(grid)) + 0.4 * (j - 0.5), [learn[name]["score"][g] for g in grid], 0.4, color=c, label=name)  # one bar per setting
    ax.set_xticks(range(len(grid))); ax.set_xticklabels([f"lr {a:g}\n{b} passes" for a, b in grid], fontsize=7)  # labels
    ax.set_ylabel("last 100 training episodes (A, 5 runs)"); ax.legend(fontsize=8); ax.set_title("4. Settings, chosen on A", fontsize=10)  # labels
    ax = fig.add_subplot(2, 3, 5); k10 = np.ones(20) / 20                             # 5: learning curves
    for name, c in (("PPO, clip 0.2", "C0"), ("no clipping", "C3")):                  # two methods
        for L in learn[name]["lens"]:                                                 # each run
            x = np.cumsum(L); ax.plot(x[19:], np.convolve(L, k10, "valid"), color=c, lw=0.7, alpha=0.6)  # 20-episode average against steps
        ax.plot([], [], color=c, label=name)                                          # legend entry
    ax.axhline(500, color="k", ls=":", lw=1); ax.set_xlabel("environment steps"); ax.set_ylabel("episode length (20-episode average)")  # labels
    ax.legend(fontsize=8); ax.set_title("5. Learning on R, each run", fontsize=10)    # title
    ax = fig.add_subplot(2, 3, 6)                                                     # 6: final policies
    for j, (name, c) in enumerate((("PPO, clip 0.2", "C0"), ("no clipping", "C3"))):  # two methods
        ax.plot(j + np.linspace(-0.15, 0.15, 10), learn[name]["g"], "o", color=c, ms=7)  # one dot per run
    ax.set_xticks([0, 1]); ax.set_xticklabels(["PPO, clip 0.2", "no clipping"]); ax.set_ylabel("mean length, greedy, 100 episodes of R")  # labels
    ax.set_xlim(-0.6, 1.6); ax.set_title("6. Each run's final policy", fontsize=10)   # title
    fig.suptitle("Day 211: PPO on CartPole, in NumPy", fontsize=12)                   # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "ppo_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # one PPO iteration
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")  # canvas

    def box(x, y, w, h, t, c):                          # a labelled box centred at (x, y)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=c, ec="k"))  # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9.5)                      # its label

    box(1.7, 3.5, 2.8, 1.0, "play N = 1,024 steps\nwith pi_old; keep pi_old(a|s)", "#E6F1FB")  # collect
    box(5.4, 3.5, 3.2, 1.0, "critic V -> GAE advantages A_t\n(lambda = 0.95), normalised", "#E1F5EE")  # advantages
    box(9.6, 3.5, 3.6, 1.0, "several passes, minibatches of 64:\nrho = pi_new(a|s) / pi_old(a|s)", "#FFF3D6")  # passes
    box(9.6, 1.2, 4.3, 1.1, "ascend mean min(rho A, clip(rho, 0.8, 1.2) A)\n(a step that has moved far enough\nthe helpful way gives no gradient)", "#FDE7E7")  # the clip
    box(4.2, 1.2, 3.8, 1.0, "critic: move V(s_t) towards A_t + V(s_t)\nthen pi_old <- pi_new", "#F4EEFC")  # the critic, then repeat
    for a, b in (((3.15, 3.5), (3.75, 3.5)), ((7.05, 3.5), (7.75, 3.5)), ((9.6, 2.95), (9.6, 1.8)), ((7.4, 1.2), (6.15, 1.2)),  # the flows
                 ((1.7, 1.2), (1.7, 2.95))):                                          # back to collecting
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->"))                       # an arrow
    ax.plot([2.25, 1.7], [1.2, 1.2], color="k", lw=1)                                 # the line back to collecting
    ax.text(6, 0.15, "no clip and one minibatch: a plain actor-critic step on GAE advantages; many passes and no clip: the policy can run off", ha="center", fontsize=10)  # the contrast
    fig.savefig(os.path.join(HERE, "ppo_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    demo_checks()                                                                     # section 1
    reuse = demo_reuse()                                                              # section 2
    learn = demo_learning()                                                           # section 3
    plot_results(reuse, learn); draw_diagram()                                        # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
