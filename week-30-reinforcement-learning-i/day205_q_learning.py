"""
Day 205: Q-Learning from Scratch -- Learning the Grid Without a Model

Day 204 solved the cliff walk with the whole model in hand. Today the
agent gets no model: only the reward and next state after each of its own
steps. Q-LEARNING learns the action values Q(s, a) from those steps alone,
and Day 204's exact Q* is the answer key to check it against. SARSA, its
on-policy twin, learns a different route on the same cliff, for a reason
that Day 204 can also compute exactly.

  1. one Q-learning run: how long the first episode takes, when the greedy
     route settles, and how close the learned Q is to the exact Q*
  2. Q-learning against SARSA, 10 runs each on stream R: the reward each
     collects while learning, the routes they learn, and the exact value
     of acting with 10% exploration (Day 204's slippery grid in disguise)
  3. the step size alpha, chosen on stream A and reported on stream R
  4. the slippery grid: what each method learns when moves go astray,
     scored exactly against Day 204's best value

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 29 used
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.patches import FancyBboxPatch          # rounded boxes for the diagram

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # this week's parts
import day203_exercise as d203                          # Day 203: GridWorld and the cliff walk
import day204_exercise as d204                          # Day 204: the MDP, exact evaluation, value iteration
A_SEED, R_SEED = 0, 1                                   # the stream of runs for choices (A) and the one for reports (R)
N_RUNS, N_EP, EPS = 10, 500, 0.1                        # runs per setting, episodes per run, exploration rate


# =============================================================================
# THE PARTS (copied unchanged into day205_exercise.py)
# =============================================================================
def eps_greedy(q, eps, rng):                            # epsilon-greedy: a random action with chance eps, else the best
    if rng.rand() < eps:                                                              # explore
        return rng.randint(len(q))                                                    # any action, the best one included
    best = np.flatnonzero(q == q.max())                                               # every action tied for best
    return best[0] if len(best) == 1 else best[rng.randint(len(best))]                # ties broken at random


def td_control(env, episodes, alpha, gamma, eps, rng, method="q", Q=None, max_steps=10 ** 5, probe=None):  # learn Q from steps
    Q = np.zeros((env.n_states, env.n_actions)) if Q is None else Q                   # start from 0 (or continue)
    rets, lens, probes = np.zeros(episodes), np.zeros(episodes, int), []              # per episode: return, length, probe
    for ep in range(episodes):                                                        # one episode after another
        s = env.reset(); a = eps_greedy(Q[s], eps, rng); G = 0.0                      # start; first action; reward so far
        for t in range(max_steps):                                                    # step by step
            s2, r, done, _ = env.step(a); G += r                                      # act; the environment answers
            if method == "sarsa":                                                     # SARSA: the next action first...
                a2 = eps_greedy(Q[s2], eps, rng)                                      # ...the one it will really take
                Q[s, a] += alpha * (r + (0 if done else gamma * Q[s2, a2]) - Q[s, a])  # target uses that action
            else:                                                                     # Q-learning
                Q[s, a] += alpha * (r + (0 if done else gamma * Q[s2].max()) - Q[s, a])  # target uses the best action
                a2 = eps_greedy(Q[s2], eps, rng)                                      # then choose what to do next
            s, a = s2, a2                                                             # move on
            if done:                                                                  # reached the goal
                break                                                                 # episode over
        rets[ep], lens[ep] = G, t + 1                                                 # what this episode collected, how long
        if probe is not None:                                                         # a measurement during training
            probes.append(probe(Q))                                                   # e.g. the greedy route's return
    return Q, rets, lens, probes                                                      # the learned table and its history


def greedy_walk(env, Q, cap=100):                       # follow argmax Q from the start without slips; (return, steps)
    s, G = env.start, 0.0                                                             # at the start, nothing collected
    for t in range(cap):                                                              # at most cap steps
        s2 = env.move(s, int(Q[s].argmax())); fell = env.grid.flat[s2] == "C"         # the greedy move; over the edge?
        G += env.cliff_r if fell else env.step_r; s = env.start if fell else s2       # its reward; where the agent ends up
        if env.grid.flat[s] == "G":                                                   # arrived
            return G, t + 1                                                           # the route's return and length
    return G, cap                                                                     # never arrived: a loop (return -cap or worse)


def eps_policy(Q, eps):                                 # the epsilon-greedy policy of Q as an S x A table
    pi = np.full(Q.shape, eps / Q.shape[1])                                           # eps spread over every action
    pi[np.arange(len(Q)), Q.argmax(1)] += 1 - eps                                     # the rest on the best action
    return pi                                                                         # rows sum to 1


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def arrows(env, Q, end):                                # the greedy policy as text: one arrow per open cell
    g = env.grid.copy()                                                               # the layout
    for s in np.flatnonzero(~end):                                                    # every state that acts
        r, c = divmod(s, env.W); g[r, c] = d203.ARROWS[Q[s].argmax()]                 # its best action
    return ["   " + "".join(row) for row in g]                                        # one string per row


def route_rows(env, Q):                                 # the rows the greedy route passes through (None if it loops)
    s, rows = env.start, set()                                                        # walk from the start
    for _ in range(100):                                                              # at most 100 steps
        s = env.move(s, int(Q[s].argmax())); rows.add(divmod(s, env.W)[0])            # one greedy move; its row
        if env.grid.flat[s] == "G":                                                   # arrived
            return min(rows)                                                          # the highest row reached
        if env.grid.flat[s] == "C":                                                   # fell
            return None                                                               # not a route
    return None                                                                       # a loop


def settled(probes, best):                              # the episode after which the greedy return stayed at best
    bad = np.flatnonzero(np.array(probes) != best)                                    # episodes where it was not
    return 1 if len(bad) == 0 else int(bad[-1]) + 2                                   # one past the last miss (1-based)


def runs(method, alpha, seed, n=N_RUNS, episodes=N_EP, slip=0.0):  # n independent runs of one setting on one stream
    out = []                                                                          # one dict per run
    for k in range(n):                                                                # run k of the stream
        env = d203.GridWorld(slip=slip, seed=[seed, k]); rng = np.random.RandomState([seed, k])  # env and agent dice
        Q, rets, lens, pr = td_control(env, episodes, alpha, 1.0, EPS, rng, method,    # learn
                                       probe=lambda Q: greedy_walk(env, Q)[0])        # greedy route's return each episode
        out.append(dict(Q=Q, rets=rets, lens=lens, probes=np.array(pr)))              # keep the history
    return out                                                                        # all runs


def model():                                            # Day 204's exact answers for the cliff walk
    env = d203.GridWorld(); P, R, end = d204.mdp_from_grid(env)                       # the deterministic grid
    V, pi, _ = d204.value_iteration(P, R, 1.0, end); Qs = d204.q_values(P, R, V, 1.0)  # V* and Q*
    Ps, Rs, end_s = d204.mdp_from_grid(d203.GridWorld(slip=EPS))                      # the grid with slip 0.1
    Vs, _, _ = d204.value_iteration(Ps, Rs, 1.0, end_s)                               # its best values
    return env, P, R, end, Qs, Ps, Rs, Vs                                             # everything the checks need


def demo_one(env, end, Qs):                             # section 1
    head("1. One Q-learning run on the cliff walk (alpha 0.5, epsilon 0.1, gamma 1, 500 episodes)")  # banner
    t0 = time.time(); r = runs("q", 0.5, R_SEED, n=1)[0]; Q = r["Q"]                  # the first run of stream R
    print(f"{N_EP} episodes, {r['lens'].sum():,} steps in {time.time() - t0:.1f} s; first episode {r['lens'][0]} steps, "
          f"return {r['rets'][0]:,.0f}; last 100 episodes: mean return {r['rets'][-100:].mean():.2f}")
    print(f"the greedy route's return first reached -13 at episode {int(np.argmax(r['probes'] == -13)) + 1} "
          f"and stayed there from episode {settled(r['probes'], -13)}")
    for line in arrows(env, Q, end):                                                  # the learned greedy policy
        print(line)                                                                   # one row a line
    route, s = [], env.start                                                          # the optimal route's 13 state-actions
    for _ in range(13):                                                               # 13 steps
        a = int(Qs[s].argmax()); route.append((s, a)); s = env.move(s, a)             # Q*'s action; next cell
    gap = max(abs(Q[s, a] - Qs[s, a]) for s, a in route)                              # learned against exact, on the route
    live = ~end; err = np.abs(Q - Qs)[live]                                           # every pair of a live state
    print(f"learned Q against Day 204's exact Q*: largest gap on the 13 steps of the best route {gap:.1e}; "
          f"over all {err.size} state-action pairs {err.max():.1f} (median {np.median(err):.2f})")
    print(f"Q(start, up) = {Q[36, 0]:.2f}, Q*(start, up) = {Qs[36, 0]:.2f}; Q(start, right) = {Q[36, 1]:.2f}, "
          f"Q*(start, right) = {Qs[36, 1]:.2f}")
    return r                                                                          # for the figure


def demo_compare(env, P, R, end, Vs):                   # section 2
    head("2. Q-learning against SARSA, 10 runs each on stream R (alpha 0.5, epsilon 0.1)")  # banner
    res = {}                                                                          # method -> runs
    for m in ("q", "sarsa"):                                                          # both methods
        rs = runs(m, 0.5, R_SEED); res[m] = rs                                        # 10 runs
        last = np.array([r["rets"][-100:].mean() for r in rs])                        # reward collected, last 100 episodes
        allm = np.array([r["rets"].mean() for r in rs])                               # and over all 500
        walk = [greedy_walk(env, r["Q"])[0] for r in rs]                              # where the final greedy policy goes
        vals, cnt = np.unique(walk, return_counts=True)                               # how many runs end on each route
        flips = [len(np.unique(r["probes"][-100:])) for r in rs]                      # distinct greedy returns, last 100 episodes
        exact = [d204.evaluate_exact(P, R, eps_policy(r["Q"], EPS), 1.0, end)[env.start] for r in rs]  # exact eps-greedy value
        name = "Q-learning" if m == "q" else "SARSA"                                  # for printing
        print(f"{name:10s}: reward while learning, last 100 episodes {last.mean():7.2f} (runs {last.min():.2f} to {last.max():.2f}); "
              f"all 500 {allm.mean():7.2f}")
        print(f"{'':10s}  final greedy route's return: " + ", ".join(f"{v:.0f} in {c} runs" for v, c in zip(vals, cnt))
              + f"; distinct greedy returns over the last 100 episodes: {min(flips)} to {max(flips)}")
        print(f"{'':10s}  exact value of its epsilon-greedy policy (the way it behaves): mean {np.mean(exact):.2f} "
              f"(runs {min(exact):.2f} to {max(exact):.2f})")
        rows = [route_rows(env, r["Q"]) for r in rs]                                  # the highest row of each final route
        print(f"{'':10s}  highest row of the final greedy route: {sorted(rows, key=lambda x: -1 if x is None else x)} (None = a loop)")
        for k in (10, 25, 50, 100, 200, 500):                                         # the greedy route during training
            print(f"{'':10s}  after {k:3d} episodes: greedy route's return, mean over runs {np.mean([r['probes'][k - 1] for r in rs]):8.2f}")
    print("best policy for an agent that acts at random 1 time in 10 = Day 204's slip-0.1 grid: value of the start "
          f"{Vs[env.start]:.2f}")
    Ps, Rs, end_s = d204.mdp_from_grid(d203.GridWorld(slip=EPS))                      # check the equivalence on one table
    Q = res["q"][0]["Q"]; a = d204.evaluate_exact(P, R, eps_policy(Q, EPS), 1.0, end)  # eps-greedy on the plain grid
    b = d204.evaluate_exact(Ps, Rs, eps_policy(Q, 0.0), 1.0, end_s)                   # greedy on the slippery grid
    print(f"check: epsilon-greedy on the plain grid against greedy on the slip-0.1 grid, largest gap {np.abs(a - b).max():.1e}")
    for m in ("q", "sarsa"):                                                          # the first run's policy, drawn
        print(("Q-learning" if m == "q" else "SARSA") + ", run 1 of stream R:")       # which
        for line in arrows(env, res[m][0]["Q"], end):                                 # arrows
            print(line)                                                               # one row a line
    return res                                                                        # for the figure


def demo_alpha():                                       # section 3
    head("3. The step size alpha: chosen on stream A, reported on stream R")         # banner
    alphas, table = (0.1, 0.25, 0.5, 0.9, 1.0), {}                                    # five step sizes
    for m in ("q", "sarsa"):                                                          # both methods
        for al in alphas:                                                             # each step size
            rs = runs(m, al, A_SEED); env = d203.GridWorld()                          # 10 runs on A
            score = np.mean([r["rets"].mean() for r in rs])                           # mean reward per episode over all 500
            st = np.mean([settled(r["probes"], -13) for r in rs])                     # when the greedy route settled on -13
            loops = sum(greedy_walk(env, r["Q"])[1] == 100 for r in rs)               # final greedy policies that loop
            table[(m, al)] = score                                                    # kept for the choice
            print(f"{'Q-learning' if m == 'q' else 'SARSA':10s} alpha {al:4}: on A, reward per episode over 500 episodes {score:8.2f}; "
                  f"greedy route settled on -13 at episode {st:5.1f} (501 = never); final greedy policies that loop {loops}")
    chosen = {}                                                                       # method -> alpha
    for m in ("q", "sarsa"):                                                          # choose on A
        chosen[m] = max(alphas, key=lambda al: table[(m, al)])                        # the most reward while learning
        rs = runs(m, chosen[m], R_SEED)                                               # reported on R
        print(f"chosen on A for {'Q-learning' if m == 'q' else 'SARSA'}: alpha {chosen[m]} (A {table[(m, chosen[m])]:.2f}); "
              f"on R: reward per episode over 500 episodes {np.mean([r['rets'].mean() for r in rs]):.2f}")
    return table, alphas                                                              # for the figure


def demo_slip(Ps, Rs, Vs):                              # section 4
    head("4. The slippery grid (slip 0.1): learned policies scored exactly")         # banner
    end_s = np.isin(d203.GridWorld().grid.ravel(), ["G", "C"]); env = d203.GridWorld(slip=EPS)  # ends; the grid
    best_row = route_rows(env, d204.q_values(Ps, Rs, Vs, 1.0))                        # the best route's highest row
    alphas, out = (0.05, 0.1, 0.25), {}                                               # three step sizes
    for m in ("q", "sarsa"):                                                          # both methods
        sc = {}                                                                       # alpha -> mean exact value on A
        for al in alphas:                                                             # each step size, 5 runs of 3,000 episodes on A
            rs = runs(m, al, A_SEED, n=5, episodes=3000, slip=EPS)                    # learn on the slippery grid
            sc[al] = np.mean([d204.evaluate_exact(Ps, Rs, eps_policy(r["Q"], 0), 1.0, end_s)[env.start] for r in rs])  # exact
        al = max(alphas, key=sc.get)                                                  # the best on A
        rs = runs(m, al, R_SEED, episodes=3000, slip=EPS)                             # 10 runs on R
        v = np.array([d204.evaluate_exact(Ps, Rs, eps_policy(r["Q"], 0), 1.0, end_s)[env.start] for r in rs])  # exact values
        rows = [route_rows(env, r["Q"]) for r in rs]                                  # each route's highest row
        out[m] = v                                                                    # for the figure
        print(f"{'Q-learning' if m == 'q' else 'SARSA':10s}: on A (5 runs) " + ", ".join(f"alpha {a} {sc[a]:.2f}" for a in alphas)
              + f"; chosen alpha {al}")
        print(f"{'':10s}  on R (10 runs, 3,000 episodes): exact value of the learned greedy policy mean {v.mean():.2f} "
              f"(runs {v.min():.2f} to {v.max():.2f}); best possible {Vs[env.start]:.2f}; gap {v.mean() - Vs[env.start]:.2f}")
        print(f"{'':10s}  highest row of the learned route: {sorted(rows, key=lambda x: -1 if x is None else x)}; "
              f"the best route's: {best_row}")
    both = 1 - (1 - EPS) * (1 - EPS)                                                  # exploring AND slipping: a random move this often
    Pb, Rb, end_b = d204.mdp_from_grid(d203.GridWorld(slip=both))                     # the grid as SARSA experiences it
    Vb, _, _ = d204.value_iteration(Pb, Rb, 1.0, end_b)                               # its best values
    print(f"random moves when 10% exploration meets 10% slip: 1 - 0.9 x 0.9 = {both:.2f}; on that grid the best route climbs to "
          f"row {route_rows(env, d204.q_values(Pb, Rb, Vb, 1.0))} (value {Vb[env.start]:.2f})")
    return out                                                                        # for the figure


def plot_results(env, end, Vs, one, res, table, alphas, slip):  # six panels
    fig = plt.figure(figsize=(17, 9.6)); c = {"q": "C0", "sarsa": "C3"}               # the canvas; a colour per method
    name = {"q": "Q-learning", "sarsa": "SARSA"}                                      # labels
    ax = fig.add_subplot(2, 3, 1); k = np.ones(10) / 10                               # 1: reward while learning
    for m in ("q", "sarsa"):                                                          # both methods
        mean = np.mean([r["rets"] for r in res[m]], axis=0)                           # mean over 10 runs, per episode
        ax.plot(np.arange(10, N_EP + 1), np.convolve(mean, k, "valid"), color=c[m], label=name[m])  # 10-episode average
    ax.axhline(Vs[env.start], color="k", ls="--", lw=1, label=f"best with 10% random actions ({Vs[env.start]:.2f})")  # Day 204
    ax.set_ylim(-120, 0); ax.set_xlabel("episode"); ax.set_ylabel("return (10-episode average, 10 runs)")  # labels
    ax.legend(fontsize=8); ax.set_title("1. Reward collected while learning (stream R)", fontsize=10)  # legend; title
    for j, m in enumerate(("q", "sarsa")):                                            # 2 and 3: the learned routes
        ax = fig.add_subplot(2, 3, 2 + j); Q = res[m][0]["Q"]                         # run 1 of stream R
        M = np.where(end, np.nan, Q.max(1)).reshape(env.H, env.W)                     # max Q per cell; ends blank
        im = ax.imshow(M, cmap="viridis"); fig.colorbar(im, ax=ax, fraction=0.025)    # values
        for s in np.flatnonzero(~end):                                                # each cell that acts
            r, cc = divmod(s, env.W); dr, dc = d203.MOVES[Q[s].argmax()] * 0.3        # its greedy action
            ax.arrow(cc - dc / 2, r - dr / 2, dc, dr, head_width=0.18, color="w", length_includes_head=True)  # drawn
        g = greedy_walk(env, Q)[0]                                                    # the route's return
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{2 + j}. {name[m]}: max Q and greedy action (route {g:.0f})", fontsize=10)  # no ticks; title with the route's return
    ax = fig.add_subplot(2, 3, 4)                                                     # 4: the greedy route during training
    for m in ("q", "sarsa"):                                                          # both methods
        ax.plot(np.arange(1, N_EP + 1), np.mean([r["probes"] for r in res[m]], axis=0), color=c[m], label=name[m])  # mean
    ax.axhline(-13, color="k", ls=":", lw=1, label="best route (-13)"); ax.set_xscale("log")  # the optimum; log episodes
    ax.set_xlabel("episode"); ax.set_ylabel("greedy route's return (mean of 10 runs)"); ax.legend(fontsize=8)  # labels
    ax.set_title("4. Following argmax Q during training (loops count -100)", fontsize=10)  # title
    ax = fig.add_subplot(2, 3, 5)                                                     # 5: step size on A
    for m in ("q", "sarsa"):                                                          # both methods
        ax.plot([str(a) for a in alphas], [table[(m, a)] for a in alphas], "o-", color=c[m], label=name[m])  # scores
    ax.set_xlabel("step size alpha"); ax.set_ylabel("reward per episode over 500 (stream A)"); ax.legend(fontsize=8)  # labels
    ax.set_title("5. The step size, chosen on A", fontsize=10)                       # title
    ax = fig.add_subplot(2, 3, 6)                                                     # 6: slippery grid, exact values
    for j, m in enumerate(("q", "sarsa")):                                            # both methods
        ax.plot(np.full(len(slip[m]), j) + np.linspace(-0.15, 0.15, len(slip[m])), slip[m], "o", color=c[m])  # one dot per run
    ax.axhline(Vs[env.start], color="k", ls="--", lw=1, label=f"best possible ({Vs[env.start]:.2f})")  # Day 204's V*
    ax.set_xticks([0, 1]); ax.set_xticklabels([name["q"], name["sarsa"]]); ax.legend(fontsize=8)  # labels
    ax.set_ylabel("exact value of the learned greedy policy"); ax.set_title("6. Slippery grid: 10 runs each on R", fontsize=10)  # labels for panel 6
    fig.suptitle("Day 205: Q-learning and SARSA on the cliff walk, checked against Day 204's exact answers", fontsize=12)  # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "q_learning_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # the two update rules side by side
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")  # canvas

    def box(x, y, w, h, t, col):                        # a labelled box centred at (x, y)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=col, ec="k"))  # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9.5)                      # its label

    for y, title, tgt in ((3.4, "Q-learning (off-policy)", "target = r + gamma * max over a' of Q(s', a')\n(the best next action, whatever is done next)"),  # one row per method
                          (1.2, "SARSA (on-policy)", "target = r + gamma * Q(s', a')\n(a' = the action actually taken next)")):  # two rows
        box(1.5, y, 2.2, 0.9, "state s,\naction a", "#E6F1FB")                        # where the step starts
        box(4.3, y, 2.0, 0.9, "reward r,\nnext state s'", "#FFF3D6")                  # what the environment says
        box(8.6, y, 5.2, 0.9, tgt, "#E1F5EE")                                         # the target
        ax.annotate("", (3.25, y), (2.65, y), arrowprops=dict(arrowstyle="->"))       # s, a -> r, s'
        ax.annotate("", (5.95, y), (5.35, y), arrowprops=dict(arrowstyle="->"))       # r, s' -> target
        ax.text(0.4, y + 0.65, title, fontsize=10, fontweight="bold")                 # the method's name
    ax.text(6, 0.1, "both:  Q(s, a)  <-  Q(s, a) + alpha * ( target - Q(s, a) )", ha="center", fontsize=10.5)  # the shared update
    fig.savefig(os.path.join(HERE, "td_update_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    env, P, R, end, Qs, Ps, Rs, Vs = model()                                          # Day 204's exact answers
    one = demo_one(env, end, Qs)                                                      # section 1
    res = demo_compare(env, P, R, end, Vs)                                            # section 2
    table, alphas = demo_alpha()                                                      # section 3
    slip = demo_slip(Ps, Rs, Vs)                                                      # section 4
    plot_results(env, end, Vs, one, res, table, alphas, slip); draw_diagram()         # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
