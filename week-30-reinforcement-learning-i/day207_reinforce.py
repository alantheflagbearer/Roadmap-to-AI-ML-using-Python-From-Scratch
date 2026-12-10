"""
Day 207: REINFORCE -- Learning the Policy Itself, With and Without a Baseline

Day 206 learned values and acted greedily on them. A policy-gradient method
learns the policy directly: a network outputs the probability of each
action, and after every episode the actions are made more or less likely
according to how the episode went. REINFORCE (Williams, 1992) is the
simplest such method; its weakness is noise, and a BASELINE (subtracting a
learned guess of the return from it) is the standard cure.

  1. the policy's gradient, checked numerically through the whole network
  2. the gradient estimate at three fixed policies, 2,000 episodes each:
     four ways to weight each step, which of them agree on average (no
     bias) and how noisy each one is
  3. learning: the plain, the textbook and the baseline versions, step size
     chosen on stream A, 10 training runs each reported on stream R
  4. against Day 206's DQN

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread: these small matrices are fastest that way
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import re                                              # re: numbers from Day 206's run output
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
import day203_exercise as d203                          # Day 203: CartPole, run_episode, discounted_returns
Dense, Act, Net, Adam = d136.Dense, d136.Act, d136.Net, d126.Adam  # the layers and the optimiser, unchanged
R_EVAL = [1, 7]                                         # greedy evaluation episodes on stream R (Day 206's)
GAMMA = 0.99                                            # the discount, as on Day 206


# =============================================================================
# THE PARTS (copied unchanged into day207_exercise.py)
# =============================================================================
SCALE = np.array([2.4, 3.0, 0.21, 3.0], np.float32)    # rough size of each state number (Day 206's)


def policy_net(seed, h=32, out=2):                      # 4 state numbers -> 32 -> one score per action (or 1 value)
    rng = np.random.RandomState(seed)                                                 # the initial weights' dice
    net = Net([Dense(4, h, rng), Act("relu"), Dense(h, out, rng)])                    # Day 136's layers
    net.layers[-1].W *= 0.01                                                          # tiny last layer: start near 50/50 (or V near 0)
    return net                                                                        # ready


def softmax(z):                                         # scores -> probabilities, row by row
    e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)       # shifted first, so exp cannot overflow


def probs(net, S):                                      # action probabilities for a batch of raw states
    return softmax(net.forward((np.asarray(S) / SCALE).astype(np.float32)))          # scaled, as on Day 206


def sampler(net):                                       # the stochastic policy as Day 203's policy(state, rng)
    return lambda s, rng: int(rng.rand() < probs(net, [s])[0, 1])                     # push right with probability p(right)


def play(env, net, rng):                                # one episode: states, actions, rewards
    e = d203.run_episode(env, sampler(net), rng)                                      # Day 203's episode loop
    return np.array(e["states"][:-1]), np.array(e["actions"]), e["rewards"]          # the last state is never acted in


def weights(R, kind, V=None, gamma=GAMMA):              # how much each step's log-probability gradient counts
    G = d203.discounted_returns(R, gamma)                                             # G_t: discounted reward from step t on
    if kind == "whole":                                                               # the episode's whole return, at every step
        return np.full(len(R), G[0])                                                  # G_0
    if kind == "textbook":                                                            # Sutton and Barto: discounted from the start
        return gamma ** np.arange(len(R)) * G                                         # gamma^t G_t
    if kind == "plain":                                                               # what most code does: gamma^t dropped
        return G                                                                      # G_t
    return G - V                                                                      # "baseline": G_t minus a guess of it


def score_grads(net, S, A, w):                          # gradients of -sum_t w_t log pi(a_t | s_t) (a loss to descend)
    P = probs(net, S); d = P.copy(); d[np.arange(len(A)), A] -= 1                     # d(-log pi)/d scores = p - onehot(a)
    grads, _ = net.backward((d * w[:, None]).astype(P.dtype))                         # back through the network
    return grads                                                                      # one (dW, db) per layer


def reinforce(seed, episodes=300, kind="plain", lr=1e-2, vlr=1e-2, gamma=GAMMA, batch=1):  # train; one update per `batch` episodes
    rng = np.random.RandomState(list(seed) + [0]); env = d203.CartPole(list(seed) + [1])  # actions' dice; starting states
    pol = policy_net(seed); opt = Adam(pol.net, lr)                                   # the policy and its optimiser
    if kind == "baseline":                                                            # a second network guesses G_t from s_t
        vnet = policy_net(list(seed) + [2], out=1); vopt = Adam(vnet.net, vlr)        # the value network, V near 0 at first
    lens = []                                                                         # every training episode's length
    for _ in range(episodes // batch):                                                # one update per batch of episodes
        eps = [play(env, pol, rng) for _ in range(batch)]; lens += [len(e[2]) for e in eps]  # play
        S = np.concatenate([e[0] for e in eps]); A = np.concatenate([e[1] for e in eps])  # all states and actions
        if kind == "baseline":                                                        # value network first
            X = (S / SCALE).astype(np.float32); V = vnet.forward(X)[:, 0]             # its guesses, before it learns from this batch
            w = np.concatenate([weights(e[2], kind, V[k:k + len(e[2])]) for e, k in  # each episode with its own slice of V
                                zip(eps, np.cumsum([0] + [len(e[2]) for e in eps[:-1]]))])  # each episode's slice of V
            G = np.concatenate([d203.discounted_returns(e[2], gamma) for e in eps])    # targets for the value network
            gv, _ = vnet.backward(((V - G) / len(G))[:, None].astype(np.float32)); vopt.step(vnet.net, gv)  # squared error
        else:                                                                         # no value network
            w = np.concatenate([weights(e[2], kind) for e in eps])                    # the weights alone
        opt.step(pol.net, score_grads(pol, S, A, w / batch))                          # one Adam step for the policy
    return pol, np.array(lens)                                                        # the final policy, the lengths


def evaluate(net, seed, n, greedy=True):                # n episodes: always the likelier action, or sampled
    env = d203.CartPole(seed); rng = np.random.RandomState(list(seed) + [0])         # the episodes; dice if sampling
    pick = (lambda s, rng: int(probs(net, [s])[0].argmax())) if greedy else sampler(net)  # which policy
    return np.array([len(d203.run_episode(env, pick, rng)["rewards"]) for _ in range(n)])  # the lengths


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


def demo_gradcheck():                                   # section 1
    head("1. The policy's gradient, checked through the whole network")              # banner
    net = to64(policy_net([0, 0]))                                                    # a policy, in float64
    rng = np.random.RandomState(0); S = rng.randn(20, 4) * SCALE; A = rng.randint(2, size=20); w = rng.randn(20)  # made-up steps
    loss = lambda: -(w * np.log(probs(net, S)[np.arange(20), A])).sum()               # the loss whose gradient is used
    G = score_grads(net, S, A, w); worst, n = 0.0, 0                                  # analytic gradient; largest error; count
    for (W, b), (gW, gb) in zip(net.net, G):                                          # every layer
        for P, g in ((W, gW), (b, gb)):                                               # weights and biases
            for j in rng.choice(P.size, min(6, P.size), replace=False):               # 6 random entries
                old = P.flat[j]; P.flat[j] = old + 1e-6; up = loss(); P.flat[j] = old - 1e-6; dn = loss(); P.flat[j] = old  # nudge
                num = (up - dn) / 2e-6; worst = max(worst, abs(num - g.flat[j]) / max(1e-8, abs(num) + abs(g.flat[j]))); n += 1  # numerical slope; relative error; counted
    print(f"{n} weights checked by central differences; largest relative error {worst:.1e}")
    p = probs(net, S[:1])[0]                                                          # one state's probabilities
    print(f"at a random start the policy is near 50/50: p(left), p(right) = {p[0]:.3f}, {p[1]:.3f}")


def demo_variance():                                    # section 2
    head("2. The gradient estimate at three fixed policies, 2,000 episodes each")    # banner
    out = {}                                                                          # results for the figure
    for upd in (0, 5, 15):                                                            # three policies, each better than the last
        pol = reinforce([0, 0], episodes=10 * upd, kind="plain", batch=10)[0] if upd else policy_net([0, 0])  # trained 10 episodes per update
        pol = to64(pol)                                                               # exact arithmetic for the estimates
        env, rng = d203.CartPole([2, upd]), np.random.RandomState([2, upd, 0])        # separate episodes to fit the baseline
        fit = [play(env, pol, rng) for _ in range(200)]                               # 200 episodes of this policy
        X = np.concatenate([e[0] for e in fit]) / SCALE; Gf = np.concatenate([d203.discounted_returns(e[2], GAMMA) for e in fit])  # inputs; returns to fit
        vnet = policy_net([2, upd, 1], h=64, out=1); vnet.layers[-1].W *= 100; vopt = Adam(vnet.net, 1e-2)  # a value network
        r2 = np.random.RandomState(0)                                                 # minibatch dice
        for _ in range(300):                                                          # 300 minibatch steps of squared error
            i = r2.randint(len(X), size=256); V = vnet.forward(X[i].astype(np.float32))[:, 0]  # a minibatch
            gv, _ = vnet.backward(((V - Gf[i]) / 256)[:, None].astype(np.float32)); vopt.step(vnet.net, gv)  # one step
        Vf = vnet.forward(X.astype(np.float32))[:, 0]; fit_r2 = 1 - np.mean((Vf - Gf) ** 2) / np.var(Gf)  # how well it fits
        env, rng = d203.CartPole([3, upd]), np.random.RandomState([3, upd, 0])        # fresh episodes for the estimates
        est = {k: [] for k in ("whole", "textbook", "plain", "baseline")}; L = []     # per-episode gradient vectors
        for _ in range(2000):                                                         # 2,000 episodes
            S, A, R = play(env, pol, rng); L.append(len(R))                           # one episode
            V = vnet.forward((S / SCALE).astype(np.float32))[:, 0]                    # the baseline's guesses along it
            for k in est:                                                             # the same episode, four weightings
                est[k].append(-flat(score_grads(pol, S, A, weights(R, k, V))))        # minus: the ascent direction
        est = {k: np.array(v) for k, v in est.items()}                                # 2,000 x (number of weights)
        print(f"policy after {upd:2d} updates: mean length {np.mean(L):5.1f}; baseline fitted on 200 other episodes, R^2 {fit_r2:.2f}")
        var = {k: np.var(v, 0).sum() for k, v in est.items()}                         # total variance of each estimate
        print("  total variance: " + "; ".join(f"{k} {v:,.0f}" for k, v in var.items()))
        pairs = (("whole", "textbook"), ("plain", "baseline"), ("whole", "plain"))   # which averages should agree
        gap = {}                                                                      # pair -> (gap, noise level)
        for a, b in pairs:                                                            # each pair
            d = est[a] - est[b]; gap[(a, b)] = (np.linalg.norm(d.mean(0)), np.sqrt(np.var(d, 0).sum() / len(d)))  # gap; its noise
            print(f"  {a} vs {b}: average gradients differ by {gap[(a, b)][0]:6.2f}; noise level of that difference "
                  f"{gap[(a, b)][1]:6.2f}; ratio {gap[(a, b)][0] / gap[(a, b)][1]:.1f}")
        out[upd] = dict(var=var, gap=gap, L=np.mean(L), r2=fit_r2, V=Vf, G=Gf)        # kept
    return out                                                                        # for the figure


def demo_learning():                                    # section 3
    head("3. Learning, 300 episodes, one update per episode: step size chosen on A (5 runs), reported on R (10 runs)")  # banner
    kinds, lrs, out = ("plain", "textbook", "baseline"), (3e-3, 1e-2, 3e-2), {}       # methods; step sizes; results
    for kind in kinds:                                                                # each method
        t0 = time.time(); score = {}                                                  # timing; lr -> score on A
        for lr in lrs:                                                                # each step size
            score[lr] = np.mean([reinforce([0, k], kind=kind, lr=lr)[1][-100:].mean() for k in range(5)])  # last 100 episodes
        best = max(lrs, key=score.get)                                                # chosen on A
        runs = [reinforce([1, k], kind=kind, lr=best) for k in range(10)]             # stream R
        L = np.array([r[1] for r in runs]); last = L[:, -100:].mean(1)                # lengths; last 100 per run
        first = [int(np.argmax(l >= 500)) + 1 if (l >= 500).any() else None for l in L]  # first episode to reach 500
        g = [evaluate(r[0], R_EVAL, 100).mean() for r in runs]                        # final policy, greedy, 100 episodes of R
        print(f"{kind:8s}: on A " + ", ".join(f"lr {lr:g} {score[lr]:6.1f}" for lr in lrs) + f"; chosen lr {best:g}")
        print(f"{'':8s}  on R: last 100 training episodes, mean length {last.mean():5.1f} (runs " + ", ".join(f"{x:.0f}" for x in last) + ")")
        print(f"{'':8s}  first episode to last 500 steps: {first}")
        print(f"{'':8s}  final policies, greedy, 100 episodes of R: mean length {np.mean(g):5.1f} (runs "
              + ", ".join(f"{x:.0f}" for x in g) + f"); {sum(x == 500 for x in g)} of 10 at 500; time {time.time() - t0:.0f} s")
        out[kind] = dict(score=score, best=best, L=L, last=last, greedy=g)            # kept
    return out                                                                        # for the figure


def demo_dqn(out):                                      # section 4
    head("4. Against Day 206's DQN (both on stream R)")                               # banner
    d = open(os.path.join(HERE, "day206_run_output.txt"), encoding="utf-8").read()    # Day 206's printed results
    print(f"Day 206, DQN: snapshot chosen on A, 3 runs: mean length {re.search(r'DQN +: chosen snapshot on R +([0-9.]+)', d).group(1)}; "
          f"last snapshot {re.search(r'DQN .*last snapshot on R +([0-9.]+)', d).group(1)}; 40,000 steps each")
    for kind in out:                                                                  # each REINFORCE version
        print(f"Day 207, REINFORCE {kind:8s}: final policy, 10 runs: mean length {np.mean(out[kind]['greedy']):5.1f}; "
              f"environment steps used, mean {out[kind]['L'].sum(1).mean():,.0f}")


def plot_results(var, learn):                           # six panels
    fig = plt.figure(figsize=(17, 9.6)); ks = ("whole", "textbook", "plain", "baseline"); ups = list(var)  # canvas; names; policies
    ax = fig.add_subplot(2, 3, 1); w = 0.2                                            # 1: total variance
    for j, k in enumerate(ks):                                                        # each weighting
        ax.bar(np.arange(3) + (j - 1.5) * w, [var[u]["var"][k] for u in ups], w, label=k)  # one bar per policy
    ax.set_yscale("log"); ax.set_xticks(range(3)); ax.set_xticklabels([f"after {u} updates\n(length {var[u]['L']:.0f})" for u in ups])  # log axis; labels
    ax.set_ylabel("total variance of one episode's gradient"); ax.legend(fontsize=8); ax.set_title("1. How noisy each estimate is", fontsize=10)  # labels for panel 1
    ax = fig.add_subplot(2, 3, 2)                                                     # 2: gaps over noise
    prs = list(var[0]["gap"])                                                         # the three pairs
    for j, pr in enumerate(prs):                                                      # each pair
        ax.bar(np.arange(3) + (j - 1) * 0.27, [var[u]["gap"][pr][0] / var[u]["gap"][pr][1] for u in ups], 0.27, label=f"{pr[0]} vs {pr[1]}")  # gap / noise, per policy
    ax.axhline(1, color="k", ls=":", lw=1); ax.set_xticks(range(3)); ax.set_xticklabels([f"after {u} updates" for u in ups])  # noise level
    ax.set_ylabel("gap between averages / its noise level"); ax.legend(fontsize=8)  # labels
    ax.set_title("2. Which averages agree (about 1 = only noise)", fontsize=10)      # title
    ax = fig.add_subplot(2, 3, 3); u = ups[-1]                                        # 3: the baseline's fit
    ax.plot(var[u]["G"][::5], var[u]["V"][::5], ".", ms=2, alpha=0.4)                 # every 5th step
    m = var[u]["G"].max(); ax.plot([0, m], [0, m], "k--", lw=1)                       # where V would equal G
    ax.set_xlabel("G_t (what happened)"); ax.set_ylabel("V(s_t) (the baseline's guess)")  # labels
    ax.set_title(f"3. Baseline after {u} updates: R^2 {var[u]['r2']:.2f}", fontsize=10)  # title
    cols = {"plain": "C2", "textbook": "C1", "baseline": "C3"}                        # one colour per method
    ax = fig.add_subplot(2, 3, 4)                                                     # 4: step size on A
    for k in learn:                                                                   # each method
        ax.plot(range(3), [learn[k]["score"][lr] for lr in learn[k]["score"]], "o-", color=cols[k], label=k)  # score on A per step size
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{lr:g}" for lr in learn["plain"]["score"]]); ax.set_xlabel("step size")  # step sizes as labels
    ax.set_ylabel("mean length, last 100 episodes (A, 5 runs)"); ax.legend(fontsize=8); ax.set_title("4. Step size, chosen on A", fontsize=10)  # labels for panel 4
    ax = fig.add_subplot(2, 3, 5); k10 = np.ones(10) / 10                             # 5: learning curves on R
    for k in learn:                                                                   # each method
        ax.plot(np.arange(10, 301), np.convolve(learn[k]["L"].mean(0), k10, "valid"), color=cols[k], label=k)  # 10-episode average
    ax.axhline(500, color="k", ls=":", lw=1); ax.set_xlabel("training episode"); ax.set_ylabel("episode length (R, mean of 10 runs)")  # the limit; labels
    ax.legend(fontsize=8); ax.set_title("5. Learning on R (10-episode moving average)", fontsize=10)  # labels
    ax = fig.add_subplot(2, 3, 6)                                                     # 6: final policies on R
    for j, k in enumerate(learn):                                                     # each method
        ax.plot(j + np.linspace(-0.15, 0.15, 10), learn[k]["greedy"], "o", color=cols[k], ms=7)  # one dot per run
    ax.set_xticks(range(3)); ax.set_xticklabels(list(learn)); ax.set_ylabel("mean length, greedy, 100 episodes of R")  # labels for panel 6
    ax.set_title("6. Each run's final policy", fontsize=10)                           # title
    fig.suptitle("Day 207: REINFORCE on CartPole, in NumPy", fontsize=12)             # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "reinforce_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # one REINFORCE update
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")  # canvas

    def box(x, y, w, h, t, c):                          # a labelled box centred at (x, y)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=c, ec="k"))  # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9.5)                      # its label

    box(1.6, 3.5, 2.6, 1.0, "policy network\np(left), p(right)", "#FFF3D6")           # the policy
    box(5.2, 3.5, 2.8, 1.0, "play one episode\n(sample each action)", "#E6F1FB")      # the episode
    box(9.3, 3.5, 3.4, 1.0, "returns G_t\n(discounted reward from t on)", "#E1F5EE")  # the returns
    box(9.3, 1.2, 3.4, 1.0, "weight w_t = G_t - V(s_t)\n(V: value network, the baseline)", "#F4EEFC")  # the weights
    box(3.4, 1.2, 4.4, 1.0, "step: raise log p(a_t | s_t) in proportion to w_t\n(actions in better-than-expected steps)", "#FDE7E7")  # the update
    for a, b in (((2.95, 3.5), (3.75, 3.5)), ((6.65, 3.5), (7.55, 3.5)), ((9.3, 2.95), (9.3, 1.75)), ((7.55, 1.2), (5.65, 1.2)),  # the flows, as (from, to)
                 ((1.6, 1.75), (1.6, 2.95))):                                         # the flows, as (from, to)
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->"))                       # an arrow
    ax.text(6, 0.15, "without a baseline, w_t = G_t: the same direction on average, but far noisier", ha="center", fontsize=10)  # note
    fig.savefig(os.path.join(HERE, "reinforce_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    demo_gradcheck()                                                                  # section 1
    var = demo_variance()                                                             # section 2
    learn = demo_learning()                                                           # section 3
    demo_dqn(learn)                                                                   # section 4
    plot_results(var, learn); draw_diagram()                                          # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
