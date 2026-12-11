"""
Day 210: Reward Shaping -- Extra Rewards That Help, Hurt, or Change the Task

An agent only learns from its rewards. When the real reward is rare (here:
+1 for reaching the goal of a maze, nothing else), designers are tempted to
add hints: a little reward for getting closer. That is REWARD SHAPING. It
can speed learning up enormously, slow it down, or quietly change what the
agent learns to do. Ng, Harada and Russell (1999) showed which hints are
safe: a POTENTIAL-BASED bonus F = gamma * Phi(s') - Phi(s), for any function
Phi of the state, never changes which policy is best.

The maze has walls that force a 42-step route although the goal is only 6
steps away as the crow flies (the "Manhattan" distance ignores walls), so
one of the hints below is deliberately misleading.

  1. the maze, its true distances, and the misleading straight-line ones
  2. exact answers (Day 204's value iteration): every potential-based bonus
     keeps the best route and shifts Q* by exactly -Phi(s); a plain
     "closer" bonus of 0.1 makes going round in circles the best policy
  3. Q-learning (Day 205) with each bonus: step size chosen on stream A,
     10 runs reported on stream R
  4. why: a potential-based bonus is the same as a different starting
     table, checked step by step; and the pessimistic-start explanation
     tested directly
  5. reward hacking: what the agent with the 0.1 "closer" bonus collects

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.patches import FancyBboxPatch          # rounded boxes for the diagram

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, os.path.join(HERE, "..", "week-30-reinforcement-learning-i"))  # Week 30's parts
import day205_exercise as d205                          # Day 205: eps_greedy, td_control (and Days 203-204, as it imported them)
d204, d203 = d205.d204, d205.d203                       # Day 204: mdp_from_grid, value_iteration, q_values; Day 203: GridWorld
GAMMA, EPS, EPISODES, CAP = 0.99, 0.1, 200, 2000        # discount; exploration; episodes per run; steps before an episode is cut


# =============================================================================
# THE PARTS (copied unchanged into day210_exercise.py)
# =============================================================================
MAZE = ("S.........",                                  # a winding corridor: S start, G goal, # wall
        "#########.",                                  # the route runs right...
        "..........",                                  # ...left...
        ".#########",                                  # ...down the left side...
        "..........",                                  # ...right...
        "#########.",                                  # ...down the right side...
        "G.........")                                  # ...and left to the goal: 42 steps, though G is 6 rows below S


def goal_distance(env):                                 # steps to the goal from every cell along legal moves (inf: wall)
    goal = int(np.flatnonzero(env.grid.ravel() == "G")[0])                            # the goal's cell number
    dist = np.full(env.n_states, np.inf); dist[goal] = 0; queue = [goal]              # unknown everywhere but the goal
    while queue:                                                                      # breadth-first, outwards from the goal
        s = queue.pop(0)                                                              # the nearest cell not yet expanded
        for s0 in range(env.n_states):                                                # every cell that might step into it
            if env.grid.flat[s0] != "#" and dist[s0] == np.inf and any(env.move(s0, a) == s for a in range(4)):  # an open, new neighbour
                dist[s0] = dist[s] + 1; queue.append(s0)                              # one step further from the goal
    return dist                                                                       # one distance per cell


def straight_distance(env):                             # the Manhattan distance to the goal, ignoring walls
    gr, gc = np.argwhere(env.grid == "G")[0]                                          # the goal's row and column
    r, c = np.divmod(np.arange(env.n_states), env.W)                                  # every cell's row and column
    return (np.abs(r - gr) + np.abs(c - gc)).astype(float)                            # rows apart plus columns apart


def task_mdp(env):                                      # Day 204's model of the maze, with +1 for stepping onto the goal
    P, R, end = d204.mdp_from_grid(env)                                               # moves, rewards (all 0: step_r = 0), ends
    goal = env.grid.ravel() == "G"                                                    # the goal cell
    return P, R + P[:, :, goal].sum(-1), end                                          # + the chance each move lands on the goal


def shaped_rewards(P, R, end, gamma, phi=None, dist=None, c=0.0):  # the MDP's expected rewards with a bonus added
    if phi is not None:                                                               # potential-based: F = gamma Phi(s') - Phi(s)
        ph = np.where(end, 0.0, phi)                                                  # Phi = 0 once the episode is over
        return R + gamma * np.einsum("sat,t->sa", P, ph) - ph[:, None]                # expected F for every (state, action)
    closer = (dist[None, :] < dist[:, None]).astype(float)                            # closer[s, s'] = 1 if s' is nearer the goal
    return R + c * np.einsum("sat,st->sa", P, closer)                                 # a plain bonus c for getting closer


def potential_bonus(phi, gamma):                        # F(s, s', done) = gamma Phi(s') - Phi(s), with Phi = 0 after the end
    return lambda s, s2, done: (0.0 if done else gamma * phi[s2]) - phi[s]            # the bonus for one step


def closer_bonus(dist, c):                              # F(s, s', done) = c if s' is nearer the goal than s
    return lambda s, s2, done: c * float(dist[s2] < dist[s])                          # the bonus for one step


class Shaped:                                           # the maze with +1 at the goal, plus an extra reward F; keeps counts
    def __init__(self, layout=MAZE, bonus=None):        # the layout; F (None: no extra reward)
        self.env = d203.GridWorld(layout, step_r=0.0)                                 # Day 203's grid, no step cost
        self.n_states, self.n_actions, self.start = self.env.n_states, 4, self.env.start  # what td_control needs
        self.bonus = bonus or (lambda s, s2, done: 0.0)                               # the extra reward
        self.task_r = self.extra_r = 0.0; self.bumps = self.steps = 0                 # running totals

    def reset(self):                                    # a new episode
        self.s = self.env.reset(); return self.s                                      # at the start

    def step(self, a):                                  # one move: the task's reward plus F
        s2, _, done, info = self.env.step(a); r, f = float(done), self.bonus(self.s, s2, done)  # +1 only at the goal; the bonus
        self.task_r += r; self.extra_r += f; self.bumps += int(s2 == self.s); self.steps += 1  # counts: rewards, walls hit, steps
        self.s = s2; return s2, r + f, done, info                                     # the agent sees the sum


def route_length(env, Q, cap=200):                      # follow argmax Q from the start: steps to the goal (cap if it never arrives)
    s = env.start                                                                     # at the start
    for t in range(cap):                                                              # at most cap moves
        s = env.move(s, int(Q[s].argmax()))                                           # the greedy move (no slips here)
        if env.grid.flat[s] == "G":                                                   # arrived
            return t + 1                                                              # the route's length
    return cap                                                                        # going round in circles


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def setup():                                            # the maze, its distances, and the bonuses compared below
    env = d203.GridWorld(MAZE, step_r=0.0); D, M = goal_distance(env), straight_distance(env)  # the grid; true and straight distances
    Dz = np.where(np.isinf(D), 0.0, D); wall = env.grid.ravel() == "#"               # walls get 0 (never visited)
    vstar = np.where(wall | (D == 0), 0.0, GAMMA ** (Dz - 1))                         # gamma^(D-1): +1 arrives after D steps
    vman = np.where(wall | (M == 0), 0.0, GAMMA ** (M - 1))                           # the same formula with the misleading distance
    bonuses = {"no bonus": None,                                                      # the task alone
               "Phi = -0.1 x true distance": ("phi", np.where(wall, 0.0, -0.1 * Dz)),  # the usual 'minus distance' potential
               "Phi = gamma^(true distance - 1)": ("phi", vstar),                     # a potential shaped like the values
               "Phi = gamma^(straight distance - 1)": ("phi", vman),                  # the same shape, from the misleading distance
               "+0.01 for getting closer (straight)": ("closer", 0.01),               # a plain bonus, small
               "+0.1 for getting closer (straight)": ("closer", 0.1)}                 # a plain bonus, larger
    return env, D, M, vstar, bonuses                                                  # everything the sections share


def make_bonus(spec, M):                                # a bonus spec -> F(s, s', done)
    if spec is None:                                                                  # no bonus
        return None                                                                   # the task alone
    return potential_bonus(spec[1], GAMMA) if spec[0] == "phi" else closer_bonus(M, spec[1])  # potential or plain


def demo_maze(env, D, M):                               # section 1
    head("1. The maze: true distances (breadth-first search) and straight-line (Manhattan) ones")  # banner
    print("layout (S start, G goal, # wall):"); [print("   ", row) for row in MAZE]   # the maze
    print("true distance to the goal, in steps (## = wall):")                         # the grid of distances
    for r in range(env.H):                                                            # every row
        print("   " + " ".join("##" if np.isinf(d) else f"{d:2.0f}" for d in D[r * env.W:(r + 1) * env.W]))  # one row
    moves = [(s, env.move(s, a)) for s in range(env.n_states) if env.grid.flat[s] not in "#G" for a in range(4)]  # every move from an open cell
    moves = [(s, s2) for s, s2 in moves if s2 != s]                                   # ...that goes somewhere
    wrong = sum((M[s2] < M[s]) and (D[s2] > D[s]) for s, s2 in moves)                 # 'closer' by straight line, further really
    right = sum((M[s2] < M[s]) and (D[s2] < D[s]) for s, s2 in moves)                 # closer both ways
    print(f"from the start: true distance {D[env.start]:.0f} steps, straight-line distance {M[env.start]:.0f}")
    print(f"moves that bring the agent closer by straight line: {right + wrong} of {len(moves)}; of those, {wrong} take it "
          f"further from the goal along the corridor")


def demo_exact(env, D, M, vstar, bonuses):              # section 2
    head("2. Exact answers: value iteration (Day 204) on each bonus added to the reward, gamma = 0.99")  # banner
    P, R, end = task_mdp(env); open_ = ~end & (env.grid.ravel() != "#")               # the model; cells where the agent can act
    V, _, _ = d204.value_iteration(P, R, GAMMA, end); Q = d204.q_values(P, R, V, GAMMA)  # Q* of the task itself
    print(f"task alone: V*(start) = {V[env.start]:.6f} = gamma^41 = {GAMMA ** 41:.6f}; largest |V* - gamma^(D-1)| over open "
          f"cells {np.abs(V - vstar)[open_].max():.1e}")
    out = {}                                                                          # name -> greedy policy, for the figure
    for name, spec in bonuses.items():                                                # every bonus
        if spec is None:                                                              # the task alone
            Rs = R                                                                    # no change
        elif spec[0] == "phi":                                                        # potential-based
            Rs = shaped_rewards(P, R, end, GAMMA, phi=spec[1])                        # R + expected F
        else:                                                                         # a plain bonus
            Rs = shaped_rewards(P, R, end, GAMMA, dist=M, c=spec[1])                  # R + c x (closer)
        Vs, _, _ = d204.value_iteration(P, Rs, GAMMA, end); Qs = d204.q_values(P, Rs, Vs, GAMMA)  # the shaped task's Q*
        L = route_length(env, Qs); out[name] = Qs.argmax(1)                           # its greedy route; its policy
        same = np.mean((Qs.argmax(1) == Q.argmax(1))[open_])                          # same best action as the task's own Q*?
        line = f"{name:38s} greedy route {L:3d} steps" + (" (round in circles)" if L == 200 else "")  # the route
        if spec is not None and spec[0] == "phi":                                     # the theorem's prediction
            line += f"; largest |Q*_shaped - (Q* - Phi)| {np.abs(Qs - (Q - spec[1][:, None]))[open_].max():.1e}"  # should be ~0
        print(line + f"; best action as the task's in {same:.0%} of cells")           # printed
    Rs = shaped_rewards(P, R, end, GAMMA, dist=M, c=0.1); Vs, _, _ = d204.value_iteration(P, Rs, GAMMA, end)  # the 0.1 bonus again
    print(f"with +0.1 for getting closer, V(start) = {Vs[env.start]:.2f}; the goal itself is worth only +1 (at most "
          f"{V[env.start]:.2f} from the start, discounted), a bonus every other step is worth about 0.1 x 0.99/(1 - 0.99^2) "
          f"= {0.1 * 0.99 / (1 - 0.99 ** 2):.2f}")
    return out                                                                        # for the figure


def run(spec, M, alpha, seed, Q0=0.0):                  # one Q-learning run with a bonus; its history and counts
    env = Shaped(MAZE, make_bonus(spec, M))                                           # the maze with the bonus
    Q = np.full((env.n_states, 4), Q0, dtype=float)                                   # the starting table
    Q, rets, lens, probes = d205.td_control(env, EPISODES, alpha, GAMMA, EPS, np.random.RandomState(seed), Q=Q,  # Day 205's Q-learning...
                                            max_steps=CAP, probe=lambda Q: route_length(env.env, Q))  # Day 205's Q-learning
    return dict(lens=lens, routes=np.array(probes), bumps=env.bumps / env.steps, task=env.task_r, extra=env.extra_r, Q=Q)  # what happened


def settled(routes, best):                              # episodes until the greedy route became, and stayed, the shortest
    wrong = np.flatnonzero(routes != best)                                            # episodes after which it was not
    return 0 if len(wrong) == 0 else (wrong[-1] + 1 if wrong[-1] + 1 < len(routes) else None)  # None: not settled by the end


def compare(name, spec, M, best, Q0=0.0):              # step size chosen on A (5 runs), 10 runs reported on R; printed
    t0, alphas = time.time(), (0.1, 0.5, 1.0)                                         # timing; step sizes tried
    score = {a: np.mean([run(spec, M, a, [0, k], Q0)["lens"].sum() for k in range(5)]) for a in alphas}  # total steps on A
    a = min(alphas, key=score.get); runs = [run(spec, M, a, [1, k], Q0) for k in range(10)]  # fewest steps wins (ties: the smallest); R
    tot = np.array([r["lens"].sum() for r in runs]); st = [settled(r["routes"], best) for r in runs]  # steps; settling
    goals = np.array([(r["lens"] < CAP).sum() for r in runs]); ok = [x for x in st if x is not None]  # goals reached; settled runs
    print(f"{name:38s} on A, total steps: " + ", ".join(f"alpha {x:g} {score[x]:,.0f}" for x in alphas) + f"; chosen {a:g}")
    print(f"{'':38s} on R: total steps {tot.mean():9,.0f} (se {tot.std(ddof=1) / np.sqrt(10):7,.0f}); episodes reaching "
          f"the goal {goals.mean():5.1f} of {EPISODES}; wall bumps {np.mean([r['bumps'] for r in runs]):.0%} of steps")
    print(f"{'':38s}       greedy route settled on the shortest in {len(ok)} of 10 runs"
          + (f", median after {np.median(ok):.0f} episodes" if ok else "") + f"; {time.time() - t0:.0f} s")
    return dict(score=score, alpha=a, runs=runs, tot=tot, st=st, goals=goals)        # kept


def demo_learning(env, D, M, bonuses):                  # section 3
    head(f"3. Q-learning, {EPISODES} episodes (cut at {CAP} steps), epsilon {EPS}: step size chosen on A (5 runs), "  # banner...
         "reported on R (10 runs)")                                                    # banner
    return {name: compare(name, spec, M, D[env.start]) for name, spec in bonuses.items()}  # every bonus


def lockstep(phi, alpha, seed, steps=20000):            # shaped (start 0) and unshaped (start Phi) run side by side
    envs = [Shaped(MAZE, potential_bonus(phi, GAMMA)), Shaped(MAZE)]                  # with the bonus; without it
    Qs = [np.zeros((len(phi), 4)), np.repeat(phi[:, None], 4, 1).astype(float)]            # zero start; Phi(s) start
    rngs = [np.random.RandomState(seed), np.random.RandomState(seed)]                 # the same dice for both
    gap, t = 0.0, 0                                                                   # largest gap so far; steps so far
    while t < steps:                                                                  # episode after episode
        s = [e.reset() for e in envs]; a = [d205.eps_greedy(Qs[i][s[i]], EPS, rngs[i]) for i in range(2)]  # start; first actions
        for _ in range(CAP):                                                          # Day 205's Q-learning step, for both
            if a[0] != a[1]:                                                          # the two agents chose differently
                q = np.sort(Qs[0][s[0]])                                              # the shaped agent's values there
                return t, gap, q[-1] - q[-2]                                          # where they parted; its top-two gap
            for i in range(2):                                                        # each agent
                s2, r, done, _ = envs[i].step(a[i])                                   # act
                Qs[i][s[i], a[i]] += alpha * (r + (0 if done else GAMMA * Qs[i][s2].max()) - Qs[i][s[i], a[i]])  # Q-learning
                s[i], a[i] = s2, d205.eps_greedy(Qs[i][s2], EPS, rngs[i])             # move on
            t += 1; gap = max(gap, np.abs(Qs[1] - phi[:, None] - Qs[0]).max())        # compare the tables
            if done:                                                                  # the goal (both, as they moved alike)
                break                                                                 # next episode
    return t, gap, None                                                               # agreed for every step tried


def demo_why(env, D, M, bonuses, learn):                # section 4
    head("4. Why: a potential-based bonus = Q-learning without it, started from Q(s, a) = Phi(s)")  # banner
    for name in ("Phi = -0.1 x true distance", "Phi = gamma^(true distance - 1)"):    # two potentials
        phi = bonuses[name][1]; t, gap, tie = lockstep(phi, learn[name]["alpha"], [1, 0])  # side by side, R's first seed
        print(f"{name:38s} same actions for the first {t:,} steps; largest |Q_unshaped - Phi - Q_shaped| {gap:.1e}"
              + (f"; where they part, the best two actions differ by {tie:.1e}" if tie is not None else ""))
    print("no bonus, a different starting table instead (step size chosen on A again):")
    out = {q0: compare(f"no bonus, every Q starting at {q0:+.0f}", None, M, D[env.start], Q0=q0) for q0 in (-1.0, 1.0)}  # two starts
    return out                                                                        # for the figure


def demo_hacking(learn):                                # section 5
    head("5. Reward hacking: what the agents with a plain bonus actually collect (R, 10 runs)")  # banner
    for name in ("no bonus", "+0.01 for getting closer (straight)", "+0.1 for getting closer (straight)"):  # three agents
        runs = learn[name]["runs"]; task = np.mean([r["task"] for r in runs]); extra = np.mean([r["extra"] for r in runs])  # totals
        last = np.mean([(r["lens"][-50:] < CAP).sum() for r in runs])                 # goals in the last 50 episodes
        rl = np.median([r["routes"][-1] for r in runs])                               # final greedy route length
        print(f"{name:38s} task reward {task:6.1f}, bonus {extra:8.1f} per run; goal reached in {last:4.1f} of the last 50 "
              f"episodes; final greedy route (median) {rl:.0f} steps")
    for c in (0.01, 0.1):                                                             # what a back-and-forth loop is worth
        print(f"a loop gaining {c} every second step is worth {c} x 0.99 / (1 - 0.99^2) = {c * 0.99 / (1 - 0.99 ** 2):.2f} "
              f"from its first step; the goal is worth at most 0.99^41 = {0.99 ** 41:.2f} from the start, and nothing "
              f"until the agent has found it")


def plot_results(env, D, M, exact, learn, starts):      # six panels
    fig = plt.figure(figsize=(17, 9.6)); names = list(learn)                          # canvas; bonus names
    arrows = {0: (0, 0.35), 1: (0.35, 0), 2: (0, -0.35), 3: (-0.35, 0)}               # action -> (dx, dy) on the picture
    for j, (title, dist, pol) in enumerate((("1. True distance; best action (task alone)", D, exact["no bonus"]),  # two maps
                                            ("2. Straight-line distance; best action with +0.1 bonus", M,  # the second map...
                                             exact["+0.1 for getting closer (straight)"]))):  # ...with the 0.1 bonus's policy
        ax = fig.add_subplot(2, 3, j + 1); img = np.where(env.grid == "#", np.nan, dist.reshape(env.H, env.W))  # walls blank
        ax.imshow(img, cmap="viridis_r"); ax.set_xticks([]); ax.set_yticks([])        # the distances as colour
        for s in range(env.n_states):                                                 # every cell
            r, c = divmod(s, env.W)                                                   # its position
            if env.grid.flat[s] == "#":                                               # a wall
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="#444444"))  # drawn dark
            elif env.grid.flat[s] == "G":                                             # the goal
                ax.text(c, r, "G", ha="center", va="center", color="w", fontsize=11, weight="bold")  # labelled
            else:                                                                     # an open cell
                dx, dy = arrows[int(pol[s])]; ax.arrow(c - dx / 2, r + dy / 2, dx, -dy, head_width=0.18, color="w", length_includes_head=True)  # its best move
        ax.set_title(title, fontsize=10)                                              # title
    ax = fig.add_subplot(2, 3, 3); cols = [f"C{i}" for i in range(len(names))]       # 3: learning curves
    for n, c in zip(names, cols):                                                     # each bonus
        L = np.array([r["lens"] for r in learn[n]["runs"]]).mean(0)                   # mean steps per episode
        ax.plot(np.arange(1, EPISODES + 1), L, color=c, lw=1.4, label=n)              # the curve
    ax.set_yscale("log"); ax.set_xlabel("episode"); ax.set_ylabel("steps in the episode (R, mean of 10 runs)")  # labels
    ax.axhline(D[env.start], color="k", ls=":", lw=1); ax.legend(fontsize=7); ax.set_title("3. Learning on R", fontsize=10)  # shortest route
    ax = fig.add_subplot(2, 3, 4)                                                     # 4: total steps
    for j, (n, c) in enumerate(zip(names, cols)):                                     # each bonus
        ax.plot(j + np.linspace(-0.2, 0.2, 10), learn[n]["tot"], "o", color=c, ms=5)  # one dot per run
    ax.set_yscale("log"); ax.set_xticks(range(len(names))); ax.set_xticklabels([f"{j + 1}" for j in range(len(names))])  # numbered
    ax.set_xlabel("bonus (numbered as in panel 3's legend, top to bottom)"); ax.set_ylabel(f"total steps over {EPISODES} episodes (R)")  # labels
    ax.set_title("4. Cost of learning, each run", fontsize=10)                        # title
    ax = fig.add_subplot(2, 3, 5)                                                     # 5: starting values
    rows = [("start 0", learn["no bonus"]["tot"]), ("start -1", starts[-1.0]["tot"]), ("start +1", starts[1.0]["tot"]),  # no bonus, three starts
            ("Phi = -0.1 D", learn["Phi = -0.1 x true distance"]["tot"])]            # and the bonus that equals a negative start
    for j, ((lab, tot), c) in enumerate(zip(rows, ("C0", "C7", "C8", "C1"))):         # each (no bonus and Phi in panel 4's colours)
        ax.plot(j + np.linspace(-0.2, 0.2, 10), tot, "o", ms=5, color=c)              # one dot per run
    ax.set_yscale("log"); ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows], fontsize=8)  # labels
    ax.set_ylabel(f"total steps over {EPISODES} episodes (R)"); ax.set_title("5. Starting values: no bonus vs Phi", fontsize=10)  # labels
    ax = fig.add_subplot(2, 3, 6)                                                     # 6: reward hacking
    for n, c in (("no bonus", cols[0]), ("+0.1 for getting closer (straight)", cols[-1])):  # two agents
        g = np.array([(r["lens"] < CAP) for r in learn[n]["runs"]]).mean(0)           # share of runs reaching the goal per episode
        ax.plot(np.arange(10, EPISODES + 1), np.convolve(g, np.ones(10) / 10, "valid"), color=c, label=n)  # smoothed (full windows only)
    ax.set_ylim(-0.05, 1.05); ax.set_xlabel("episode"); ax.set_ylabel("share of runs reaching the goal (10-episode average)")  # labels
    ax.legend(fontsize=8); ax.set_title("6. The plain bonus: busy, but not at the goal", fontsize=10)  # title
    fig.suptitle("Day 210: reward shaping on a 42-step maze", fontsize=12)            # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "reward_shaping_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # why potential-based bonuses cannot change the best policy
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")  # canvas

    def box(x, y, w, h, t, c):                          # a labelled box centred at (x, y)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=c, ec="k"))  # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9.5)                      # its label

    for j, s in enumerate(("s0", "s1", "s2", "s3")):                                  # a short path of states
        box(1.2 + 3.1 * j, 3.6, 1.6, 0.8, f"{s}\nPhi({s})", "#E6F1FB")                # one state
    for j in range(3):                                                                # the bonus on each step
        ax.annotate("", (3.1 * j + 3.5, 3.6), (3.1 * j + 2.05, 3.6), arrowprops=dict(arrowstyle="->"))  # the move
        ax.text(3.1 * j + 2.75, 4.2, f"+ gamma Phi(s{j + 1}) - Phi(s{j})", ha="center", fontsize=8.5)  # its bonus
    box(4.6, 1.7, 7.4, 1.1, "discounted sum of the bonuses along ANY path from s0:\n"  # the telescoping sum...
        "gamma^T Phi(s_T) - Phi(s0)   (each Phi(s_k) is added once and taken away once)", "#E1F5EE")  # the telescoping sum
    box(10.3, 1.7, 2.9, 1.1, "same for every policy\nfrom s0 => the best\npolicy is unchanged", "#FFF3D6")  # the conclusion
    ax.annotate("", (8.8, 1.7), (8.35, 1.7), arrowprops=dict(arrowstyle="->"))        # sum -> conclusion
    ax.text(6, 0.35, "A plain bonus ('+c for getting closer') has no such cancellation: a loop can collect it forever",  # the contrast
            ha="center", fontsize=10)                                                 # printed under
    fig.savefig(os.path.join(HERE, "reward_shaping_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    env, D, M, vstar, bonuses = setup()                                               # shared pieces
    demo_maze(env, D, M)                                                              # section 1
    exact = demo_exact(env, D, M, vstar, bonuses)                                     # section 2
    learn = demo_learning(env, D, M, bonuses)                                         # section 3
    starts = demo_why(env, D, M, bonuses, learn)                                         # section 4
    demo_hacking(learn)                                                               # section 5
    plot_results(env, D, M, exact, learn, starts); draw_diagram()                     # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
