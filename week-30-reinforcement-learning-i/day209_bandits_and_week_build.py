"""
Day 209: Exploration (epsilon-greedy against UCB), and the Week's Build

Every agent this week had to explore: try actions it is unsure of, at the
cost of reward it could have had. The cleanest place to study that cost is
the k-armed bandit, a problem with one state: pull one of 10 levers, get a
random reward, repeat. Sutton and Barto's 10-armed testbed is used here:
2,000 tasks, each lever's true mean drawn from N(0, 1), rewards N(mean, 1).

  1. the testbed, checked: the best lever's average mean, worked out exactly
  2. epsilon-greedy against UCB over 1,000 steps: epsilon and c chosen on
     stream A, reported on stream R, with paired standard errors
  3. a longer horizon (10,000 steps): epsilon-greedy's regret per step
     against its floor, epsilon x 1.5388, which no amount of learning lowers
  4. the week's build: the cliff walk (Days 204-205) and CartPole
     (Days 203, 206, 207, 208) rerun with the settings each day chose, once,
     on streams no day has seen: choices on prefix 8, reports on prefix 9

No exercise today: Days 203-208's parts are imported unchanged from their
exercise files. Every line of code below carries its own comment,
continuing Day 52's convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread: these small matrices are fastest that way
import math                                            # math: erf and exp for the exact expected maximum
import re                                              # re: numbers from Days 203-208's run outputs
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.patches import FancyBboxPatch          # rounded boxes for the diagram

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # this week's parts
import day208_exercise as d208                          # Day 208: actor_critic (and, through it, Days 207, 203, 136, 126)
import day206_exercise as d206                          # Day 206: train_dqn, evaluate, load, qnet
import day205_exercise as d205                          # Day 205: td_control, greedy_walk, eps_policy
d207, d203 = d208.d207, d208.d203                       # Days 207 and 203, as Day 208 imported them
d204 = d205.d204                                        # Day 204, as Day 205 imported it

K_ARMS, TASKS = 10, 2000                                # levers per task; tasks per stream
EPS_GRID, C_GRID = (0.01, 0.03, 0.1, 0.3), (0.5, 1, 2, 4)  # epsilon and c, to choose from on stream A
CHOOSE, REPORT = [8, 99], [9, 99]                       # the build's evaluation episodes: choices, reports (no day used 8 or 9)
SETTINGS = dict(q_alpha=0.9, sarsa_alpha=0.5, cliff_eps=0.1, rule=[0.1, 0.1, 1, 1],  # chosen on A on Days 205 and 203
                rf_lr=0.003, ac_K=32, ac_lr=0.001)      # chosen on A on Days 207 and 208


# =============================================================================
# THE PARTS
# =============================================================================
def testbed(seed, tasks=TASKS, k=K_ARMS):               # each task's true lever means, drawn from N(0, 1)
    return np.random.RandomState(list(seed) + [0]).randn(tasks, k)                    # tasks x levers


def pick(score, rng):                                   # the best-scoring lever in each task, ties broken at random
    top = score == score.max(1, keepdims=True)                                        # every lever tied for the top
    return np.argmax(np.where(top, rng.rand(*score.shape), -1.0), 1)                  # a random one of them


def bandit(q, method, param, seed, steps=1000):         # play every task at once: "eps" (param = epsilon) or "ucb" (param = c)
    n, k = q.shape; i = np.arange(n); best = q.argmax(1)                              # sizes; row index; the best lever
    rr, ra = np.random.RandomState(list(seed) + [1]), np.random.RandomState(list(seed) + [2])  # reward noise; the agent's dice
    Q, N = np.zeros((n, k)), np.zeros((n, k))                                         # average reward seen; pulls, per lever
    reward, optimal, step_regret, regret = np.zeros(steps), np.zeros(steps), np.zeros(steps), np.zeros(n)  # per step; per task
    for t in range(steps):                                                            # one pull in every task
        u, rand_a, noise = ra.rand(n), ra.randint(k, size=n), rr.randn(n, k)          # drawn every step for every method alike
        if method == "eps":                                                           # epsilon-greedy
            a = np.where(u < param, rand_a, pick(Q, ra))                              # random with chance epsilon, else the best so far
        else:                                                                         # UCB: the average plus a bonus for few pulls
            with np.errstate(divide="ignore", invalid="ignore"):                      # 0 pulls: an infinite bonus, on purpose
                a = pick(np.where(N == 0, np.inf, Q + param * np.sqrt(np.log(t + 1) / N)), ra)  # untried levers first
        r = q[i, a] + noise[i, a]; N[i, a] += 1; Q[i, a] += (r - Q[i, a]) / N[i, a]   # reward; one more pull; running average
        gap = q[i, best] - q[i, a]; regret += gap                                     # regret: the true means, not the noisy reward
        reward[t], optimal[t], step_regret[t] = r.mean(), (a == best).mean(), gap.mean()  # records
    return reward, optimal, regret, step_regret                                       # per-step means; each task's total regret


def expected_max(k=K_ARMS):                             # E[max of k standard normals] = integral of x k phi(x) Phi(x)^(k-1) dx
    x = np.linspace(-10, 10, 200001)                                                  # a fine grid
    phi = np.exp(-x ** 2 / 2) / math.sqrt(2 * math.pi)                                # the normal density
    Phi = 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))                        # its cumulative distribution
    y = x * k * phi * Phi ** (k - 1); return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))  # trapezoid rule


def greedy_lengths(act, seed, n=100):                   # n CartPole episodes with a deterministic policy act(state)
    env = d203.CartPole(seed); out = []                                               # the episodes; their lengths
    for _ in range(n):                                                                # each episode
        e = d203.run_episode(env, lambda s, rng: act(s), None); out.append(len(e["rewards"]))  # played to the end
    return np.array(out)                                                              # lengths


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def demo_testbed():                                     # section 1
    head("1. The 10-armed testbed: 2,000 tasks, true means N(0, 1), rewards N(mean, 1)")  # banner
    e = expected_max(); qa, qr = testbed([0]), testbed([1])                           # exact value; streams A and R
    print(f"expected mean of the best lever, worked out exactly: {e:.4f}; average over the 2,000 tasks of A "
          f"{qa.max(1).mean():.4f}, of R {qr.max(1).mean():.4f}")
    print(f"a random lever: expected mean 0; regret per pull = E[best] - E[random] = {e:.4f}")
    print("first task of R, the 10 true means: " + ", ".join(f"{x:+.2f}" for x in qr[0]) + f" (best lever {qr[0].argmax()})")
    return e, qa, qr                                                                  # for later sections


def demo_choose(qa, qr):                                # section 2
    head("2. epsilon-greedy against UCB, 1,000 steps: chosen on A by total regret, reported on R")  # banner
    out, chosen = {}, {}                                                              # results; chosen parameters
    for m, grid in (("eps", EPS_GRID), ("ucb", C_GRID)):                              # both methods
        score = {p: bandit(qa, m, p, [0])[2].mean() for p in grid}                    # mean total regret on A
        chosen[m] = min(grid, key=score.get)                                          # the lowest
        name = "epsilon" if m == "eps" else "c"                                       # for printing
        print(f"{m:3s} on A, mean total regret over 1,000 steps: " + ", ".join(f"{name} {p:g} {score[p]:6.1f}" for p in grid)
              + f"; chosen {name} {chosen[m]:g}")
        out[m + "_A"] = score                                                         # kept
    runs = {"greedy": ("eps", 0.0), f"epsilon {chosen['eps']:g}": ("eps", chosen["eps"]), f"UCB c {chosen['ucb']:g}": ("ucb", chosen["ucb"])}  # the reference and the two chosen
    for name, (m, p) in runs.items():                                                 # each on R
        rw, op, rg, sr = bandit(qr, m, p, [1]); out[name] = (rw, op, rg, sr)          # 1,000 steps, 2,000 tasks
        print(f"{name:12s} on R: reward per step {rw.mean():.4f}; best lever chosen, last 100 steps {100 * op[-100:].mean():5.1f}%; "
              f"total regret {rg.mean():6.1f} (standard error {rg.std() / math.sqrt(len(rg)):.1f})")
    e_name, u_name = list(runs)[1], list(runs)[2]                                     # the two chosen methods
    d = out[e_name][2] - out[u_name][2]                                               # paired: the same 2,000 tasks and noise
    print(f"{e_name} minus UCB, total regret per task: {d.mean():.1f} (paired standard error {d.std() / math.sqrt(len(d)):.1f})")
    rw = out[u_name][0]                                                               # UCB's reward per step
    print("UCB's reward at steps 9 to 13: " + ", ".join(f"{x:.3f}" for x in rw[8:13])
          + " (steps 1 to 10 try each lever once; step 11 is the first choice by the bonus)")
    return out, chosen                                                                # for the figure


def demo_horizon(qr, chosen, e):                        # section 3
    head("3. 10,000 steps on R: epsilon-greedy's regret per step has a floor")      # banner
    out = {}                                                                          # results
    for name, (m, p) in {"epsilon 0.01": ("eps", 0.01), f"epsilon {chosen['eps']:g}": ("eps", chosen["eps"]),  # a small epsilon, and the chosen ones
                         f"UCB c {chosen['ucb']:g}": ("ucb", chosen["ucb"])}.items():  # a small epsilon, the chosen ones
        t0 = time.time(); rw, op, rg, sr = bandit(qr, m, p, [1], steps=10000)         # 10,000 steps
        last = sr[-1000:].mean()                                                      # regret per step over the last 1,000
        floor = f"; floor epsilon x {e:.4f} = {p * e:.4f}, on these tasks {p * (qr.max(1) - qr.mean(1)).mean():.4f}" if m == "eps" else ""  # its floor
        print(f"{name:12s}: total regret {rg.mean():7.1f}; regret per step over steps 9,001-10,000 {last:.4f}{floor}; "
              f"best lever chosen there {100 * op[-1000:].mean():5.1f}% ({time.time() - t0:.0f} s)")
        out[name] = (rw, op, rg, sr)                                                  # kept
    return out                                                                        # for the figure


def cliff_runs(method, alpha):                          # 10 runs of Day 205's learner on the build's stream
    env = d203.GridWorld(); P, R, end = d204.mdp_from_grid(env); res = []             # the grid and its exact model
    for k in range(10):                                                               # runs 0-9 of prefix 9
        env = d203.GridWorld(seed=[9, k]); rng = np.random.RandomState([9, k])        # the environment's and agent's dice
        Q, rets, lens, _ = d205.td_control(env, 500, alpha, 1.0, SETTINGS["cliff_eps"], rng, method)  # 500 episodes
        exact = d204.evaluate_exact(P, R, d205.eps_policy(Q, SETTINGS["cliff_eps"]), 1.0, end)[env.start]  # its behaviour, exactly
        res.append((rets, d205.greedy_walk(env, Q)[0], exact))                        # rewards; greedy route; exact value
    return res                                                                        # one tuple per run


def demo_build():                                       # section 4
    head("4. The week's build: settings chosen on Days 203-208, run once on prefix 9 (choices on prefix 8)")  # banner
    env = d203.GridWorld(); P, R, end = d204.mdp_from_grid(env)                       # Day 204: the grid's model
    V, _, _ = d204.value_iteration(P, R, 1.0, end); print(f"Day 204, value iteration: best return from the start {V[env.start]:.0f}")  # Day 204's exact answer
    out = {}                                                                          # results
    for name, m, al in (("Q-learning", "q", SETTINGS["q_alpha"]), ("SARSA", "sarsa", SETTINGS["sarsa_alpha"])):  # Day 205
        res = cliff_runs(m, al); out[name] = res                                      # 10 runs
        allr = np.array([r[0].mean() for r in res]); walks = sorted(set(r[1] for r in res))  # reward per episode; routes
        print(f"Day 205, {name:10s} (alpha {al:g}), 10 runs: reward per episode over 500 episodes {allr.mean():.2f} "
              f"(runs {allr.min():.2f} to {allr.max():.2f}); final greedy routes' returns {walks}; "
              f"exact value of its epsilon-greedy behaviour {np.mean([r[2] for r in res]):.2f}")
    t0 = time.time(); w = np.array(SETTINGS["rule"])                                  # Day 203's rule
    L = greedy_lengths(lambda s: int(w @ s > 0), REPORT); out["rule"] = [L.mean()]     # 100 episodes
    print(f"Day 203, the hand-written rule w = {SETTINGS['rule']}: mean length {L.mean():.1f}; {int((L == 500).sum())} of 100 at 500")
    dq = []                                                                           # Day 206
    for k in range(3):                                                                # 3 runs, as Day 206
        net, hist, snaps = d206.train_dqn([9, k], watch=lambda net: d206.evaluate(net, CHOOSE, 10))  # snapshots watched on prefix 8
        b = int(np.argmax([h[0].mean() for h in hist]))                               # the best on the choice episodes
        dq.append((d206.evaluate(d206.load(d206.qnet(0), snaps[b]), REPORT, 100)[0].mean(), d206.evaluate(net, REPORT, 100)[0].mean(), b))  # chosen snapshot and last, on prefix 9
    out["DQN"] = [x[0] for x in dq]                                                   # chosen snapshots
    print(f"Day 206, DQN, 3 runs: snapshot chosen on prefix 8 (after {', '.join(f'{2000 * (x[2] + 1):,}' for x in dq)} steps), "
          f"mean length {np.mean(out['DQN']):.1f} (runs {', '.join(f'{x[0]:.1f}' for x in dq)}); "
          f"last snapshot {np.mean([x[1] for x in dq]):.1f}")
    for name, train in (("REINFORCE with a baseline", lambda k: d207.reinforce([9, k], kind="baseline", lr=SETTINGS["rf_lr"])),  # Day 207's part
                        (f"actor-critic K = {SETTINGS['ac_K']}", lambda k: d208.actor_critic([9, k], K=SETTINGS["ac_K"], lr=SETTINGS["ac_lr"]))):  # Day 208's part
        runs = [train(k) for k in range(10)]                                          # 10 runs
        g = np.array([d207.evaluate(r[0], REPORT, 100).mean() for r in runs]); out[name] = list(g)  # final policies, greedy
        day = "Day 207" if name.startswith("REINFORCE") else "Day 208"                # whose part
        print(f"{day}, {name}, 10 runs: final policies mean length {g.mean():.1f} (runs " + ", ".join(f"{x:.0f}" for x in g)
              + f"); {int((g == 500).sum())} of 10 at 500; last 100 training episodes {np.mean([r[1][-100:].mean() for r in runs]):.1f}")
    print(f"CartPole part of the build: {time.time() - t0:.0f} s")
    return out                                                                        # for the figure and the table


def demo_compare():                                     # section 5
    head("5. The same settings on each day's own stream R, from the days' run outputs")  # banner
    rd = lambda d: open(os.path.join(HERE, f"day{d}_run_output.txt"), encoding="utf-8").read()  # a day's printed results
    t203, t205, t206, t207, t208 = (rd(d) for d in (203, 205, 206, 207, 208))        # five days
    m = re.search(r"chosen on A: a = 0.1, b = 0.1 .*?on R: mean ([0-9.]+), reached the limit (\d+) of 100", t203)  # Day 203
    print(f"Day 203, the hand-written rule: mean length {m.group(1)}; {m.group(2)} of 100 at 500")
    for name in ("Q-learning: alpha 0.9", "SARSA: alpha 0.5"):                         # Day 205's two chosen settings
        m = re.search(rf"for {name} .*?over 500 episodes (-[0-9.]+)", t205)           # reward per episode on R
        print(f"Day 205, {name.replace(':', ',')}: reward per episode over 500 episodes {m.group(1)}")
    m = re.search(r"DQN +: chosen snapshot on R ([0-9.]+) \(runs ([^)]*)\); last snapshot on R ([0-9.]+)", t206)  # Day 206
    print(f"Day 206, DQN, 3 runs: chosen snapshots mean length {m.group(1)} (runs {m.group(2)}); last snapshot {m.group(3)}")
    for day, t, key in ((207, t207, "baseline: on A"), (208, t208, "K =  32: on A")):   # Days 207 and 208
        m = re.search(re.escape(key) + r".*?last 100 training episodes, mean length +([0-9.]+).*?greedy, 100 episodes of R: "  # the day's lines
                      r"mean length +([0-9.]+) \(runs ([^)]*)\); (\d+) of 10", t, re.S)  # last 100 episodes; final policies
        print(f"Day {day}, {'REINFORCE with a baseline' if day == 207 else 'actor-critic K = 32'}, 10 runs: final policies mean "
              f"length {m.group(2)} (runs {m.group(3)}); {m.group(4)} of 10 at 500; last 100 training episodes {m.group(1)}")


def plot_bandits(ch, hz, e):                            # bandit_results.png
    fig = plt.figure(figsize=(17, 9.6)); names = [k for k in ch if not k.endswith("_A")]  # canvas; the three methods on R
    cols = dict(zip(names, ("0.5", "C0", "C3")))                                      # greedy grey, epsilon blue, UCB red
    ax = fig.add_subplot(2, 3, 1)                                                     # 1: reward per step
    for n in names:                                                                   # each method
        ax.plot(np.arange(1, 1001), ch[n][0], color=cols[n], lw=0.8, label=n)        # mean over 2,000 tasks
    ax.axhline(e, color="k", ls=":", lw=1); ax.set_xlabel("step"); ax.set_ylabel("reward per step (mean of 2,000 tasks, R)")  # the best
    ax.legend(fontsize=8); ax.set_title("1. Reward per step (dotted: the best lever's)", fontsize=10)  # labels
    ax = fig.add_subplot(2, 3, 2)                                                     # 2: the best lever chosen
    for n in names:                                                                   # each method
        ax.plot(np.arange(10, 1001), 100 * np.convolve(ch[n][1], np.ones(10) / 10, "valid"), color=cols[n], label=n)  # 10-step average
    ax.set_xlabel("step"); ax.set_ylabel("best lever chosen (%, 10-step average)"); ax.legend(fontsize=8)  # labels
    ax.set_title("2. How often the best lever is chosen", fontsize=10)               # title
    ax = fig.add_subplot(2, 3, 3)                                                     # 3: UCB's first steps
    for n in names:                                                                   # each method
        ax.plot(np.arange(1, 31), ch[n][0][:30], "o-", color=cols[n], ms=4, label=n)  # the first 30 steps
    ax.set_xlabel("step"); ax.set_ylabel("reward per step"); ax.legend(fontsize=8); ax.set_title("3. The first 30 steps", fontsize=10)  # labels for panel 3
    ax = fig.add_subplot(2, 3, 4)                                                     # 4: the choices on A
    for m, c in (("eps", "C0"), ("ucb", "C3")):                                       # each method's grid
        s = ch[m + "_A"]; ax.plot(range(4), list(s.values()), "o-", color=c,          # mean total regret per setting
                                  label=("epsilon " if m == "eps" else "c ") + " / ".join(f"{p:g}" for p in s))  # the settings, in order
    ax.set_xticks(range(4)); ax.set_xticklabels(["1st", "2nd", "3rd", "4th"]); ax.set_xlabel("setting (in the order of the legend)")  # ticks and labels
    ax.set_ylabel("mean total regret, 1,000 steps (A)"); ax.legend(fontsize=8); ax.set_title("4. Chosen on A", fontsize=10)  # labels
    ax = fig.add_subplot(2, 3, 5)                                                     # 5: regret over 10,000 steps
    for n, c in zip(hz, ("C2", "C0", "C3")):                                          # each method
        ax.plot(np.arange(1, 10001), np.cumsum(hz[n][3]), color=c, label=n)  # cumulative
    ax.set_xlabel("step"); ax.set_ylabel("cumulative regret (R, mean of 2,000 tasks)"); ax.legend(fontsize=8)  # labels
    ax.set_title("5. 10,000 steps: epsilon-greedy's regret keeps growing", fontsize=10)  # title
    ax = fig.add_subplot(2, 3, 6)                                                     # 6: per-step regret against the floor
    for n, c in zip(hz, ("C2", "C0", "C3")):                                          # each method
        ax.plot(np.arange(1000, 10001), np.convolve(hz[n][3], np.ones(1000) / 1000, "valid"), color=c, label=n)  # moving average
        if n.startswith("epsilon"):                                                   # its floor
            ax.axhline(float(n.split()[1]) * e, color=c, ls=":", lw=1)                # epsilon x E[best]
    ax.set_xlabel("step"); ax.set_ylabel("regret per step (1,000-step average)"); ax.legend(fontsize=8)  # labels
    ax.set_title("6. Regret per step; dotted: epsilon x 1.5388", fontsize=10)        # title
    fig.suptitle("Day 209: epsilon-greedy against UCB on the 10-armed testbed", fontsize=12)  # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "bandit_results.png"), dpi=110); plt.close(fig)  # saved


def plot_build(b):                                      # week_build.png
    fig = plt.figure(figsize=(17, 5.2)); k10 = np.ones(10) / 10                       # canvas; a moving average
    ax = fig.add_subplot(1, 2, 1)                                                     # 1: the cliff walk
    for name, c in (("Q-learning", "C0"), ("SARSA", "C3")):                           # both learners
        ax.plot(np.arange(10, 501), np.convolve(np.mean([r[0] for r in b[name]], 0), k10, "valid"), color=c, label=name)  # 10-episode average
    ax.set_ylim(-120, 0); ax.set_xlabel("episode"); ax.set_ylabel("reward per episode (mean of 10 runs, prefix 9)")  # labels
    ax.legend(fontsize=8); ax.set_title("1. Cliff walk: reward while learning (10-episode average)", fontsize=10)  # title
    ax = fig.add_subplot(1, 2, 2); names = ["rule", "DQN", "REINFORCE with a baseline", f"actor-critic K = {SETTINGS['ac_K']}"]  # 2: CartPole
    for j, n in enumerate(names):                                                     # each CartPole method
        y = b[n]; ax.plot(j + np.linspace(-0.15, 0.15, len(y)) if len(y) > 1 else [j], y, "o", ms=7, color=f"C{j}")  # one dot per run
    ax.set_xticks(range(len(names))); ax.set_xticklabels(["Day 203 rule", "Day 206 DQN", "Day 207 REINFORCE\n+ baseline",  # one tick per method
                                                          "Day 208 actor-critic\nK = 32"])  # labels
    ax.set_ylabel("mean length, greedy, 100 episodes (prefix 9)"); ax.set_ylim(0, 520)  # axis
    ax.set_title("2. CartPole: each run's final policy on unseen episodes", fontsize=10)  # title
    fig.suptitle("Day 209: the week's parts, run once on streams no day had seen", fontsize=12)  # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(HERE, "week_build.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # how each method picks a lever
    fig, ax = plt.subplots(figsize=(12, 4.2)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.2); ax.axis("off")  # canvas

    def box(x, y, w, h, t, c):                          # a labelled box centred at (x, y)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=c, ec="k"))  # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9.5)                      # its label

    box(1.5, 2.1, 2.4, 1.0, "for each lever:\naverage reward Q,\npulls N", "#E6F1FB")  # the estimates
    box(5.6, 3.3, 3.8, 1.0, "epsilon-greedy: with chance epsilon\na random lever, else the largest Q", "#FFF3D6")  # method 1
    box(5.6, 0.9, 3.8, 1.0, "UCB: the largest\nQ + c sqrt(ln t / N)", "#FDE7E7")     # method 2
    box(10.2, 2.1, 3.0, 1.0, "pull it, get a reward;\nupdate that lever's Q, N", "#E1F5EE")  # the update
    for a, b in (((2.75, 2.4), (3.65, 3.2)), ((2.75, 1.8), (3.65, 1.0)), ((7.55, 3.2), (8.65, 2.4)), ((7.55, 1.0), (8.65, 1.8))):  # flows
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->"))                       # an arrow
    ax.text(6, 0.05, "epsilon-greedy explores at a fixed rate for ever; UCB explores a lever less as it is pulled more",  # the difference
            ha="center", fontsize=10)                                                 # the difference
    fig.savefig(os.path.join(HERE, "bandit_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    e, qa, qr = demo_testbed()                                                        # section 1
    ch, chosen = demo_choose(qa, qr)                                                  # section 2
    hz = demo_horizon(qr, chosen, e)                                                  # section 3
    b = demo_build()                                                                  # section 4
    demo_compare()                                                                    # section 5
    plot_bandits(ch, hz, e); plot_build(b); draw_diagram()                            # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
