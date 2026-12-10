"""
Day 208: Actor-Critic -- a Critic's Guess in Place of the Rest of the Episode

Day 207's REINFORCE waited for each episode to end and weighted every step
by what actually followed it, minus a baseline. An ACTOR-CRITIC method uses
the critic (a value network) more boldly: after K steps it adds the rewards
it has seen to the critic's guess for the state it reached, and updates at
once, without waiting for the episode to end. With K = 1 this is the
one-step temporal-difference (TD) actor-critic; as K grows it becomes
Day 207's REINFORCE with a baseline.

  1. the critic's gradient checked through the network, and the K-step
     targets checked against Day 203's returns
  2. a new critic under random play: whether its advantages favour the
     right actions, with 1-step and with 32-step targets
  3. the advantage estimate at three fixed policies, 2,000 episodes each:
     noise and bias for look-aheads of n = 1, 4, 16 and 64 steps
  4. learning with K = 1, 8, 32 and 128: step size chosen on stream A,
     10 runs reported on stream R, against Day 207

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread: these small matrices are fastest that way
import re                                              # re: numbers from Day 207's run output
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.patches import FancyBboxPatch          # rounded boxes for the diagram

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # this week's parts
import day207_exercise as d207                          # Day 207: policy_net, probs, score_grads, evaluate (and Day 136's layers, Adam)
d203 = d207.d203                                        # Day 203: CartPole, run_episode, discounted_returns (as Day 207 imported it)
Dense, Net, Adam = d207.Dense, d207.Net, d207.Adam      # the layers and the optimiser, unchanged
SCALE, GAMMA, R_EVAL = d207.SCALE, 0.99, [1, 7]         # state scale; discount; Day 206's evaluation episodes of R


# =============================================================================
# THE PARTS (copied unchanged into day208_exercise.py)
# =============================================================================
def critic_grads(vnet, S, y):                           # gradients of 1/2 mean (V(s) - y)^2, targets y held fixed
    V = vnet.forward((np.asarray(S) / SCALE).astype(np.float32))[:, 0]               # the critic's guesses
    grads, _ = vnet.backward(((V - y) / len(y))[:, None].astype(V.dtype))            # back through the network
    return grads, V                                                                   # gradients, and the guesses


def kstep_targets(R, fell, done, V2, gamma=GAMMA):      # targets for a chunk of K steps, worked backwards
    y, G = np.zeros(len(R)), 0.0                                                      # one target per step; the running return
    for i in range(len(R) - 1, -1, -1):                                               # last step first
        if fell[i]:                                                                   # the pole fell: nothing follows
            nxt = 0.0                                                                 # no future
        elif done[i] or i == len(R) - 1:                                              # cut at 500 steps, or the chunk's last step
            nxt = V2[i]                                                               # the critic's guess for the next state
        else:                                                                         # the episode goes on inside the chunk
            nxt = G                                                                   # the target already worked out for step i + 1
        G = R[i] + gamma * nxt; y[i] = G                                              # this reward plus the discounted rest
    return y                                                                          # one target per step


def actor_critic(seed, episodes=300, K=32, lr=3e-3, vlr=1e-2, gamma=GAMMA):  # train; one update per K steps
    rng = np.random.RandomState(list(seed) + [0]); env = d203.CartPole(list(seed) + [1])  # actions' dice; starting states (as Day 207)
    pol = d207.policy_net(seed); opt = Adam(pol.net, lr)                              # the actor and its optimiser (Day 207's)
    vnet = d207.policy_net(list(seed) + [2], out=1); vopt = Adam(vnet.net, vlr)       # the critic and its optimiser
    lens, t, s = [], 0, env.reset()                                                   # finished lengths; steps so far; the state
    while len(lens) < episodes:                                                       # until enough episodes have ended
        S, A, R, S2, F, D = [], [], [], [], [], []                                    # one chunk of K steps
        for _ in range(K):                                                            # K steps, across episode ends
            a = int(rng.rand() < d207.probs(pol, [s])[0, 1]); s2, r, done, info = env.step(a); t += 1  # act
            S.append(s); A.append(a); R.append(r); S2.append(s2); F.append(info["fell"]); D.append(done)  # keep the step
            s = s2                                                                    # move on
            if done:                                                                  # an episode ended
                lens.append(t); t = 0; s = env.reset()                                # record it; start the next
        V2 = vnet.forward((np.array(S2) / SCALE).astype(np.float32))[:, 0]           # the critic's guesses for the next states
        y = kstep_targets(np.array(R), F, D, V2, gamma)                               # targets
        gv, V = critic_grads(vnet, S, y); vopt.step(vnet.net, gv)                     # the critic moves towards them
        opt.step(pol.net, d207.score_grads(pol, np.array(S), np.array(A), (y - V) / len(y)))  # the actor: advantage y - V
    return pol, np.array(lens[:episodes])                                             # the final actor; the lengths


def nstep_advantage(R, V, n, gamma=GAMMA):              # n rewards, then the critic, minus the critic now (a whole episode)
    T = len(R); G = d203.discounted_returns(R, gamma)                                 # G_t for every step
    Gp, Vp = np.append(G, np.zeros(n)), np.append(V, np.zeros(n))                     # nothing after the episode's end
    return G - gamma ** n * Gp[n:n + T] + gamma ** n * Vp[n:n + T] - V                # sum of n rewards + gamma^n V(s_t+n) - V(s_t)


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def to64(net):                                          # a float64 copy of a network's layers, for exact checks
    for L in net.layers:                                                              # every layer
        if isinstance(L, Dense):                                                      # layers with weights
            L.W, L.b = L.W.astype(np.float64), L.b.astype(np.float64)                 # new arrays...
    return Net(net.layers)                                                            # ...so rebuild the parameter list


def flat(grads):                                        # all gradients as one long vector
    return np.concatenate([g.ravel() for pr in grads for g in pr])                    # weights and biases, layer by layer


def demo_checks():                                      # section 1
    head("1. The critic's gradient, and the K-step targets")                          # banner
    vnet = to64(d207.policy_net([0, 0, 2], out=1)); vnet.layers[-1].W *= 100         # a critic with full-size outputs
    rng = np.random.RandomState(0); S = rng.randn(20, 4) * SCALE; y = rng.randn(20) * 5  # made-up states and targets
    loss = lambda: 0.5 * np.mean((vnet.forward((S / SCALE).astype(np.float32))[:, 0] - y) ** 2)            # the critic's loss
    G, _ = critic_grads(vnet, S, y); worst, n = 0.0, 0                                # analytic gradient; largest error; count
    for (W, b), (gW, gb) in zip(vnet.net, G):                                         # every layer
        for P, g in ((W, gW), (b, gb)):                                               # weights and biases
            for j in rng.choice(P.size, min(6, P.size), replace=False):               # 6 random entries
                old = P.flat[j]; P.flat[j] = old + 1e-6; up = loss(); P.flat[j] = old - 1e-6; dn = loss(); P.flat[j] = old  # nudge
                num = (up - dn) / 2e-6; worst = max(worst, abs(num - g.flat[j]) / max(1e-8, abs(num) + abs(g.flat[j]))); n += 1  # numerical slope; relative error; counted
    print(f"critic: {n} weights checked by central differences; largest relative error {worst:.1e}")
    e = d203.run_episode(d203.CartPole(3), lambda s, rng: rng.randint(2), np.random.RandomState(3))  # a random episode that falls
    R = e["rewards"]; F = [False] * (len(R) - 1) + [True]                             # only the last step is a fall
    y = kstep_targets(R, F, F, np.full(len(R), 123.0))                                # one chunk holding the whole episode
    print(f"one chunk holding a whole {len(R)}-step episode that ends in a fall: K-step targets vs Day 203's returns, "
          f"largest difference {np.abs(y - d203.discounted_returns(R, GAMMA)).max():.1e} (the critic's guess, 123, never used)")
    y = kstep_targets(np.ones(3), [False] * 3, [False] * 3, np.array([7.0, 8.0, 10.0]), 0.5)  # a chunk cut mid-episode
    print(f"three steps, gamma 0.5, cut mid-episode with the critic guessing 10 after the last: targets {y.tolist()}")


def demo_early_critic():                                # section 2
    head("2. New critics under random play: do their advantages favour the right actions?")  # banner
    print("a 'right' action pushes the cart towards the side the pole is falling (theta + 0.5 theta' > 0);")
    print("each line: mean advantage of right actions minus wrong ones, in a window of 1,536 steps, for 5 new critics")
    out = {}                                                                          # K -> the measurements
    for K in (1, 32):                                                                 # one-step and 32-step targets
        rows = np.zeros((8, 5))                                                       # 8 windows x 5 critics
        for c in range(5):                                                            # five critics, five streams of play
            vnet = d207.policy_net([0, c, 2], out=1); vopt = Adam(vnet.net, 1e-2)     # a fresh critic
            env, rng = d203.CartPole([4, c]), np.random.RandomState([4, c, 0]); s = env.reset()  # random play
            sums = np.zeros(4)                                                        # running sums for the window
            for it in range(12288 // K):                                              # 12,288 steps in chunks of K
                S, A, R, S2, F, D = [], [], [], [], [], []                            # one chunk
                for _ in range(K):                                                    # K random steps
                    a = rng.randint(2); s2, r, done, info = env.step(a)               # act at random
                    S.append(s); A.append(a); R.append(r); S2.append(s2); F.append(info["fell"]); D.append(done)  # keep it
                    s = env.reset() if done else s2                                   # next state, or a new episode
                V2 = vnet.forward((np.array(S2) / SCALE).astype(np.float32))[:, 0]   # guesses for the next states
                y = kstep_targets(np.array(R), F, D, V2); gv, V = critic_grads(vnet, S, y); vopt.step(vnet.net, gv)  # learn
                S, A = np.array(S), np.array(A); right = A == (S[:, 2] + 0.5 * S[:, 3] > 0)  # which actions were right
                sums += [(y - V)[right].sum(), right.sum(), (y - V)[~right].sum(), (~right).sum()]  # advantages by kind
                if ((it + 1) * K) % 1536 == 0:                                        # every 1,536 steps
                    rows[(it + 1) * K // 1536 - 1, c] = sums[0] / sums[1] - sums[2] / sums[3]; sums[:] = 0  # right minus wrong
        for w in range(8):                                                            # one line per window
            print(f"K = {K:2d}, steps {1536 * w + 1:6,d} to {1536 * (w + 1):6,d}: mean {rows[w].mean():+6.3f} "
                  f"(critics " + ", ".join(f"{x:+.2f}" for x in rows[w]) + f"); {int((rows[w] > 0).sum())} of 5 the right way round")
        out[K] = rows                                                                 # kept
    return out                                                                        # for the figure


def demo_bias_variance():                               # section 3
    head("3. The advantage estimate at three fixed policies, 2,000 episodes each")   # banner
    ns, out = (1, 4, 16, 64), {}                                                      # look-aheads; results
    for upd in (0, 5, 15):                                                            # Day 207's three policies
        pol = d207.reinforce([0, 0], episodes=10 * upd, kind="plain", batch=10)[0] if upd else d207.policy_net([0, 0])  # trained 10 episodes per update, or untrained
        pol = to64(pol)                                                               # exact arithmetic for the estimates
        env, rng = d203.CartPole([2, upd]), np.random.RandomState([2, upd, 0])        # Day 207's episodes for the critic
        fit = [d207.play(env, pol, rng) for _ in range(200)]                          # 200 episodes of this policy
        X = np.concatenate([e[0] for e in fit]); Gf = np.concatenate([d203.discounted_returns(e[2], GAMMA) for e in fit])  # data
        vnet = d207.policy_net([2, upd, 1], h=64, out=1); vnet.layers[-1].W *= 100; vopt = Adam(vnet.net, 1e-2)  # as Day 207
        r2 = np.random.RandomState(0)                                                 # minibatch dice
        for _ in range(300):                                                          # 300 minibatch steps
            i = r2.randint(len(X), size=256); gv, _ = critic_grads(vnet, X[i], Gf[i]); vopt.step(vnet.net, gv)  # one step
        env, rng = d203.CartPole([3, upd]), np.random.RandomState([3, upd, 0])        # Day 207's fresh episodes
        est = {k: [] for k in ["plain"] + [f"n={n}" for n in ns] + ["n=all"]}          # per-episode gradient vectors
        for _ in range(2000):                                                         # 2,000 episodes
            S, A, R = d207.play(env, pol, rng)                                        # one episode
            V = vnet.forward((S / SCALE).astype(np.float32))[:, 0].astype(np.float64)  # the critic along it
            w = {"plain": d203.discounted_returns(R, GAMMA), "n=all": d203.discounted_returns(R, GAMMA) - V}  # Day 207's two
            w.update({f"n={n}": nstep_advantage(R, V, n) for n in ns})                # the n-step advantages
            for k in est:                                                             # every weighting of the same episode
                est[k].append(-flat(d207.score_grads(pol, S, A, w[k])))               # the ascent direction
        est = {k: np.array(v) for k, v in est.items()}                                # 2,000 x (number of weights)
        var = {k: np.var(v, 0).sum() for k, v in est.items()}                         # total variance
        ratio = {}                                                                    # gap to plain's average / its noise level
        for k in est:                                                                 # each n
            d = est[k] - est["plain"]; ratio[k] = np.linalg.norm(d.mean(0)) / np.sqrt(np.var(d, 0).sum() / len(d)) if k != "plain" else 0.0  # gap and its noise level
        print(f"policy after {upd:2d} updates:")                                      # which policy
        for k in est:                                                                 # one line per weighting
            if k != "plain":                                                          # plain is the reference
                print(f"  {k:5s}: total variance {var[k]:9,.0f}; gap to plain's average / its noise level {ratio[k]:5.1f}")
        print(f"  plain: total variance {var['plain']:9,.0f} (the reference: Day 207 showed n=all has the same average)")
        out[upd] = dict(var=var, ratio=ratio)                                         # kept
    return out                                                                        # for the figure


def demo_learning():                                    # section 4
    head("4. Learning, 300 episodes, one update per K steps: step size chosen on A (5 runs), reported on R (10 runs)")  # banner
    Ks, lrs, out = (1, 8, 32, 128), (1e-3, 3e-3, 1e-2), {}                            # chunk sizes; step sizes; results
    for K in Ks:                                                                      # each chunk size
        t0 = time.time(); score = {}                                                  # timing; lr -> score on A
        for lr in lrs:                                                                # each step size
            score[lr] = np.mean([actor_critic([0, k], K=K, lr=lr)[1][-100:].mean() for k in range(5)])  # last 100 episodes
        best = max(lrs, key=score.get)                                                # chosen on A
        runs = [actor_critic([1, k], K=K, lr=best) for k in range(10)]                # stream R
        L = np.array([r[1] for r in runs]); last = L[:, -100:].mean(1)                # lengths; last 100 per run
        g = [d207.evaluate(r[0], R_EVAL, 100).mean() for r in runs]                   # final actor, greedy, 100 episodes of R
        print(f"K = {K:3d}: on A " + ", ".join(f"lr {lr:g} {score[lr]:6.1f}" for lr in lrs) + f"; chosen lr {best:g}")
        print(f"{'':8s} on R: last 100 training episodes, mean length {last.mean():5.1f} (runs " + ", ".join(f"{x:.0f}" for x in last) + ")")
        print(f"{'':8s} final policies, greedy, 100 episodes of R: mean length {np.mean(g):5.1f} (runs "
              + ", ".join(f"{x:.0f}" for x in g) + f"); {sum(x == 500 for x in g)} of 10 at 500")
        print(f"{'':8s} environment steps used, mean {L.sum(1).mean():,.0f}; actor updates, mean {L.sum(1).mean() / K:,.0f}; "
              f"time {time.time() - t0:.0f} s")
        out[K] = dict(score=score, best=best, L=L, last=last, greedy=g)               # kept
    d = open(os.path.join(HERE, "day207_run_output.txt"), encoding="utf-8").read()    # Day 207's printed results
    m = re.search(r"baseline: on A.*?mean length ([0-9.]+) \(runs[^\n]*\n.*?\n.*?greedy, 100 episodes of R: mean length +([0-9.]+)[^;]*; (\d+) of 10", d, re.S)  # Day 207's baseline results, by pattern
    print(f"Day 207, REINFORCE with a baseline (one update per episode), same R runs: last 100 episodes {m.group(1)}; "
          f"final policies {m.group(2)}; {m.group(3)} of 10 at 500")
    return out                                                                        # for the figure


def plot_results(early, bv, learn):                     # six panels
    fig = plt.figure(figsize=(17, 9.6))                                               # canvas
    ax = fig.add_subplot(2, 3, 1)                                                     # 1: the early critic
    for K, c in ((1, "C0"), (32, "C3")):                                              # each target length
        x = np.arange(1, len(early[K]) + 1) * 1536                                    # window ends
        ax.plot(x, early[K], color=c, lw=0.8, alpha=0.4)                              # each critic, faint
        ax.plot(x, early[K].mean(1), "o-", color=c, lw=2, label=f"K = {K} (mean of 5 critics)")  # their mean
    ax.axhline(0, color="k", lw=1); ax.set_xlabel("steps of random play"); ax.legend(fontsize=8)  # zero line; labels
    ax.set_ylabel("advantage of right actions minus wrong ones"); ax.set_title("1. A new critic: is its signal the right way round?", fontsize=10)  # labels for panel 1
    ups, keys = list(bv), [k for k in bv[0]["var"] if k != "plain"]                   # policies; weightings
    ax = fig.add_subplot(2, 3, 2)                                                     # 2: variance by n
    for u, c in zip(ups, ("C0", "C1", "C2")):                                         # each policy
        ax.plot(range(len(keys)), [bv[u]["var"][k] / bv[u]["var"]["plain"] for k in keys], "o-", color=c, label=f"after {u} updates")  # variance relative to plain
    ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys); ax.set_yscale("log"); ax.legend(fontsize=8)  # labels
    ax.set_ylabel("total variance / plain REINFORCE's"); ax.set_title("2. Noise: shorter look-ahead, less noise", fontsize=10)  # labels for panel 2
    ax = fig.add_subplot(2, 3, 3)                                                     # 3: bias by n
    for u, c in zip(ups, ("C0", "C1", "C2")):                                         # each policy
        ax.plot(range(len(keys)), [bv[u]["ratio"][k] for k in keys], "o-", color=c, label=f"after {u} updates")  # gap over noise
    ax.axhline(1, color="k", ls=":", lw=1); ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys); ax.legend(fontsize=8)  # noise level; labels
    ax.set_ylabel("gap to plain's average / its noise level"); ax.set_title("3. Bias: shorter look-ahead, more bias", fontsize=10)  # labels for panel 3
    Ks, cols = list(learn), ["C0", "C1", "C2", "C3"]                                  # chunk sizes; colours
    ax = fig.add_subplot(2, 3, 4)                                                     # 4: step size on A
    for K, c in zip(Ks, cols):                                                        # each K
        ax.plot(range(3), list(learn[K]["score"].values()), "o-", color=c, label=f"K = {K}")  # score per step size
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{lr:g}" for lr in learn[Ks[0]]["score"]]); ax.set_xlabel("step size")  # step sizes as labels
    ax.set_ylabel("mean length, last 100 episodes (A, 5 runs)"); ax.legend(fontsize=8); ax.set_title("4. Step size, chosen on A", fontsize=10)  # labels for panel 4
    ax = fig.add_subplot(2, 3, 5); k10 = np.ones(10) / 10                             # 5: learning on R
    for K, c in zip(Ks, cols):                                                        # each K
        ax.plot(np.arange(10, 301), np.convolve(learn[K]["L"].mean(0), k10, "valid"), color=c, label=f"K = {K}")  # 10-episode average
    ax.axhline(500, color="k", ls=":", lw=1); ax.set_xlabel("training episode"); ax.set_ylabel("episode length (R, mean of 10 runs)")  # the limit; labels
    ax.legend(fontsize=8); ax.set_title("5. Learning on R (10-episode moving average)", fontsize=10)  # labels
    ax = fig.add_subplot(2, 3, 6)                                                     # 6: final policies
    for j, (K, c) in enumerate(zip(Ks, cols)):                                        # each K
        ax.plot(j + np.linspace(-0.15, 0.15, 10), learn[K]["greedy"], "o", color=c, ms=7)  # one dot per run
    ax.set_xticks(range(len(Ks))); ax.set_xticklabels([f"K = {K}" for K in Ks]); ax.set_ylabel("mean length, greedy, 100 episodes of R")  # labels for panel 6
    ax.set_title("6. Each run's final policy", fontsize=10)                           # title
    fig.suptitle("Day 208: actor-critic on CartPole, in NumPy", fontsize=12)          # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "actor_critic_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # one actor-critic update
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")  # canvas

    def box(x, y, w, h, t, c):                          # a labelled box centred at (x, y)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=c, ec="k"))  # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9.5)                      # its label

    box(1.6, 3.5, 2.6, 1.0, "actor\np(left), p(right)", "#FFF3D6")                    # the actor
    box(5.2, 3.5, 2.8, 1.0, "play K steps\n(across episode ends)", "#E6F1FB")         # the chunk
    box(9.3, 3.5, 3.4, 1.0, "target y_t = rewards up to the\nchunk's end + gamma^k V(s)", "#E1F5EE")  # the targets
    box(9.3, 1.2, 3.4, 1.0, "critic V: move V(s_t)\ntowards y_t", "#F4EEFC")         # the critic
    box(3.4, 1.2, 4.4, 1.0, "actor: raise log p(a_t | s_t)\nin proportion to y_t - V(s_t)", "#FDE7E7")  # the actor's step
    for a, b in (((2.95, 3.5), (3.75, 3.5)), ((6.65, 3.5), (7.55, 3.5)), ((9.3, 2.95), (9.3, 1.75)), ((7.55, 1.2), (5.65, 1.2)),  # the flows, as (from, to)
                 ((1.6, 1.75), (1.6, 2.95))):                                         # the flows, as (from, to)
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->"))                       # an arrow
    ax.text(6, 0.15, "K = 1: the one-step TD actor-critic; K = a whole episode: Day 207's REINFORCE with a baseline",  # the two ends of the dial
            ha="center", fontsize=10)                                                 # the two ends of the dial
    fig.savefig(os.path.join(HERE, "actor_critic_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    demo_checks()                                                                     # section 1
    early = demo_early_critic()                                                       # section 2
    bv = demo_bias_variance()                                                         # section 3
    learn = demo_learning()                                                           # section 4
    plot_results(early, bv, learn); draw_diagram()                                    # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
