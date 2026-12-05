"""
Day 203: What Is Reinforcement Learning -- Two Real Toy Environments

Supervised learning is given the right answer for every example.
Reinforcement learning is not: an AGENT acts in an ENVIRONMENT, the
environment answers each action with a new STATE and a number, the
REWARD, and the agent must find out by trying which actions lead to the
most reward over time. Nobody says which action was right; a reward may
arrive many steps after the action that earned it.

Today builds the two environments the whole week uses, from scratch, with
the same reset/step interface that Gym made standard:

  1. the agent-environment loop on a grid with a cliff (Sutton and Barto's
     cliff walk): states, actions, rewards, an episode, and the RETURN
  2. hand-written policies on the grid, and what the discount does to
     which path looks best
  3. CartPole, written from the physics (Barto, Sutton and Anderson 1983):
     a check that the simulated pole falls as fast as the equations say
  4. hand-written CartPole policies: a rule's weights chosen on one
     stream of episodes (A) and reported on another (R)
  5. how many episodes it takes to trust an average: the noise in RL
     results, and the rule this week follows

No learning yet: Days 204-208 add it. Every line of code below carries
its own comment, continuing Day 52's convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 29 used
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.patches import FancyBboxPatch          # rounded boxes for the diagram

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
A_SEED, R_SEED = 0, 1                                   # the stream of episodes for choices (A) and the one for reports (R)
N_EP = 100                                              # episodes per stream


# =============================================================================
# THE PARTS (copied unchanged into day203_exercise.py)
# =============================================================================
MOVES = np.array([[-1, 0], [0, 1], [1, 0], [0, -1]])    # actions 0-3: up, right, down, left, as (row, column) steps
ARROWS = "^>v<"                                         # how each action is drawn
CLIFF = ("............",                                # Sutton and Barto's cliff walk, 4 x 12:
         "............",                                # '.' open ground
         "............",                                # S start, G goal, C cliff
         "SCCCCCCCCCCG")                                # the cliff runs along the bottom between them


class GridWorld:                                        # a grid of cells; one agent; four moves
    def __init__(self, layout=CLIFF, slip=0.0, step_r=-1.0, cliff_r=-100.0, seed=0):  # the layout, the slip chance, the two rewards, a seed
        self.grid = np.array([list(row) for row in layout])                           # the layout as a 2-D array of characters
        self.H, self.W = self.grid.shape                                              # rows and columns
        self.n_states, self.n_actions = self.H * self.W, 4                            # one state per cell; four moves
        self.start = int(np.flatnonzero(self.grid.ravel() == "S")[0])                 # the start cell's number
        self.slip, self.step_r, self.cliff_r = slip, step_r, cliff_r                  # chance of a random move; the two rewards
        self.rng = np.random.RandomState(seed)                                        # the environment's own randomness

    def move(self, s, a):                               # where action a leads from cell s, ignoring slips and the cliff
        r, c = divmod(s, self.W); r2, c2 = r + MOVES[a, 0], c + MOVES[a, 1]           # row and column, then the step
        if not (0 <= r2 < self.H and 0 <= c2 < self.W) or self.grid[r2, c2] == "#":   # off the grid, or into a wall
            return s                                                                  # stay put
        return int(r2 * self.W + c2)                                                  # the new cell's number

    def reset(self):                                    # a new episode
        self.s = self.start; return self.s                                            # back at the start

    def step(self, a):                                  # one action -> (next state, reward, episode over?, extra facts)
        if self.slip and self.rng.rand() < self.slip:                                 # sometimes the ground is slippery
            a = self.rng.randint(4)                                                   # a random move instead
        s2 = self.move(self.s, a); cell = self.grid.flat[s2]                          # where it leads; what is there
        if cell == "C":                                                               # over the edge
            self.s = self.start; return self.s, self.cliff_r, False, {"fell": True}   # -100, and back to the start
        self.s = s2                                                                   # the agent moves
        return s2, self.step_r, bool(cell == "G"), {"fell": False}                    # -1 a step; the goal ends the episode


GRAV, M_CART, M_POLE, HALF_LEN, FORCE, DT = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02  # CartPole's constants (Barto et al. 1983)
X_MAX, TH_MAX, T_MAX = 2.4, 12 * np.pi / 180, 500      # the track's half-length, the angle that counts as fallen, the time limit


def cartpole_deriv(s, force):                           # the equations of motion: d/dt of (x, x', theta, theta')
    x, xd, th, thd = s; m_tot = M_CART + M_POLE                                       # the state; total mass
    cos, sin = np.cos(th), np.sin(th)                                                 # the pole's angle (0 = upright)
    temp = (force + M_POLE * HALF_LEN * thd ** 2 * sin) / m_tot                       # the push and the pole's swing, per unit mass
    thacc = (GRAV * sin - cos * temp) / (HALF_LEN * (4 / 3 - M_POLE * cos ** 2 / m_tot))  # the pole's angular acceleration
    xacc = temp - M_POLE * HALF_LEN * thacc * cos / m_tot                             # the cart's acceleration
    return np.array([xd, xacc, thd, thacc])                                           # rates of change of the four numbers


class CartPole:                                         # a pole hinged on a cart; push the cart left or right to keep it up
    n_actions = 2                                                                     # 0 = push left, 1 = push right

    def __init__(self, seed=0):  # a seed for the starting states
        self.rng = np.random.RandomState(seed)                                        # where each episode starts

    def reset(self):                                    # a new episode: nearly upright, nearly still
        self.s = self.rng.uniform(-0.05, 0.05, 4); self.t = 0                         # four small random numbers; the clock
        return self.s.copy()                                                          # a copy, so the agent cannot change it

    def step(self, a):                                  # one push for 0.02 s
        f = FORCE if a == 1 else -FORCE                                               # 10 newtons right or left
        self.s = self.s + DT * cartpole_deriv(self.s, f); self.t += 1                 # Euler's method: one small step along the rates
        fell = bool(abs(self.s[0]) > X_MAX or abs(self.s[2]) > TH_MAX)                # off the track, or the pole past 12 degrees
        cut = bool(self.t >= T_MAX and not fell)                                      # the time limit: stopped, not failed
        return self.s.copy(), 1.0, fell or cut, {"fell": fell, "truncated": cut}      # +1 for every step the pole stayed up


def run_episode(env, policy, rng, max_steps=10 ** 6):   # one episode with policy(state, rng) -> action
    s = env.reset(); S, A, R = [s], [], []                                            # the first state; lists to fill
    for _ in range(max_steps):                                                        # until the episode ends (or a safety cap)
        a = policy(s, rng); s, r, done, info = env.step(a)                            # act; the environment answers
        S.append(s); A.append(a); R.append(r)                                         # keep everything
        if done:                                                                      # over
            break                                                                     # stop
    return dict(states=S, actions=A, rewards=np.array(R), info=info, done=done)       # the whole story of the episode


def discounted_returns(rewards, gamma):                 # G_t = r_t + gamma * G_(t+1), worked backwards from the end
    G, out = 0.0, np.zeros(len(rewards))                                              # nothing after the last step
    for t in range(len(rewards) - 1, -1, -1):                                         # last step first
        G = rewards[t] + gamma * G; out[t] = G                                        # this reward plus the discounted future
    return out                                                                        # one return per step


def linear_rule(w):                                     # a CartPole policy: push right when w . state > 0
    return lambda s, rng: int(np.dot(w, s) > 0)                                       # deterministic; ignores rng


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def path_policy(env, path):                             # a fixed route as a policy: the action to take in each cell
    table = {}; s = env.start                                                         # cell -> action; walk from the start
    for a in path:                                                                    # each move of the route
        table[s] = a; s = env.move(s, a)                                              # remember it; follow it
    return lambda s, rng: table.get(s, rng.randint(4))                                # off the route: a random move


def show_path(env, states):                             # the grid as text with the visited cells marked
    g = env.grid.copy()                                                               # the layout
    for s in states[1:-1]:                                                            # cells passed through
        r, c = divmod(s, env.W); g[r, c] = "*" if g[r, c] == "." else g[r, c]         # marked
    return ["   " + "".join(row) for row in g]                                        # one string per row


def demo_loop():                                        # section 1
    head("1. The agent-environment loop on the cliff walk (4 x 12)")                 # banner
    env = GridWorld(); rng = np.random.RandomState(0)                                 # the grid; the agent's dice
    print(f"states {env.n_states}, actions {env.n_actions} (up, right, down, left); rewards: {env.step_r:.0f} a step, "
          f"{env.cliff_r:.0f} for falling (and back to the start)")
    for row in env.grid:                                                              # the layout
        print("   " + "".join(row))                                                   # one row a line
    s = env.reset(); print("first five steps of a random agent:")                    # the start
    for t in range(5):                                                                # five steps
        a = rng.randint(4); s2, r, done, info = env.step(a)                           # a random move; the answer
        print(f"  t={t}: state {s:2d} -> action {ARROWS[a]} -> state {s2:2d}, reward {r:+.0f}{', fell' if info['fell'] else ''}")
        s = s2                                                                        # move on
    ep = run_episode(GridWorld(), lambda s, r: r.randint(4), np.random.RandomState(1))  # one whole random episode
    R = ep["rewards"]; G = discounted_returns(R, 0.9)                                 # its rewards; returns with gamma 0.9
    print(f"one random episode: {len(R):,} steps, {int((R == -100).sum())} falls, return (gamma 1) {R.sum():,.0f}")
    by_hand = sum(0.9 ** t * r for t, r in enumerate(R))                              # the same return, summed forwards
    print(f"  discounted return from the start, gamma 0.9: {G[0]:.4f} backwards, {by_hand:.4f} summed forwards")
    return ep                                                                         # for the figure


def demo_paths():                                       # section 2
    head("2. Hand-written policies on the grid, and the discount")                   # banner
    env = GridWorld(); routes = {"edge": [0] + [1] * 11 + [2], "safe": [0] * 3 + [1] * 11 + [2] * 3}  # along the cliff, or along the top
    res = {}                                                                          # name -> episode
    for name, route in routes.items():                                                # each route
        ep = run_episode(env, path_policy(env, route), np.random.RandomState(0)); res[name] = ep  # walked once (no randomness)
        print(f"{name:5s} route: {len(ep['rewards'])} steps, return {ep['rewards'].sum():.0f}")
        for line in show_path(env, ep["states"]):                                     # drawn
            print(line)                                                               # one row a line
    rng = np.random.RandomState(0); rets, falls, steps = [], [], []                   # the random agent, many times
    for _ in range(N_EP):                                                             # 100 episodes
        ep = run_episode(env, lambda s, r: r.randint(4), rng)                         # random moves until the goal
        rets.append(ep["rewards"].sum()); falls.append((ep["rewards"] == -100).sum()); steps.append(len(ep["rewards"]))  # kept
    print(f"random policy, {N_EP} episodes: return mean {np.mean(rets):,.0f} (median {np.median(rets):,.0f}); "
          f"falls a median {np.median(falls):.0f}; steps a median {np.median(steps):,.0f}")
    print("discounted return of each route from the start:")                         # the discount
    for g in (1.0, 0.99, 0.9, 0.5):                                                   # four discounts
        e, s = (discounted_returns(res[k]["rewards"], g)[0] for k in ("edge", "safe"))  # both routes
        print(f"  gamma {g:4}: edge {e:8.3f}, safe {s:8.3f}; edge better by {e - s:.5f}")
    slip_env = GridWorld(slip=0.1, seed=0); out = {}                                  # a slippery grid: 1 move in 10 is random
    for name, route in routes.items():                                                # the same two routes
        pol = path_policy(slip_env, route); rng = np.random.RandomState(0)            # each as a policy (random off the route)
        R = [run_episode(slip_env, pol, rng, 10 ** 4)["rewards"].sum() for _ in range(1000)]  # 1,000 episodes
        out[name] = R; print(f"slippery grid (1 move in 10 random), {name} route, 1,000 episodes: mean return {np.mean(R):.1f}")  # kept; reported
    return res, rets, out                                                             # for the figure


def physics_check():                                    # section 3
    head("3. CartPole from the equations of motion: does the pole fall as it should?")  # banner
    s = np.zeros(4); print(f"upright and still, no push, 100 steps: angle stays {abs(_coast(s, 100)[-1, 2]):.1e} rad")  # exactly upright: nothing should happen
    th0 = 1e-3; traj = _coast(np.array([0, 0, th0, 0.0]), 25)                         # tipped by 0.001 rad, then let go for 0.5 s
    lam = np.sqrt(GRAV / (HALF_LEN * (4 / 3 - M_POLE / (M_CART + M_POLE))))          # small-angle growth rate (per second)
    print(f"small tip, no push: theta'' = lambda^2 theta, lambda = sqrt(g / (l (4/3 - m / (M + m)))) = {lam:.4f} per second")
    print(f"  after 0.5 s: simulated angle {traj[-1, 2]:.6f} rad; equation theta0 cosh(lambda t) = {th0 * np.cosh(lam * 0.5):.6f} rad")
    fine = _coast(np.array([0, 0, th0, 0.0]), 250, dt=DT / 10)                       # the same 0.5 s in steps ten times smaller
    print(f"  with steps ten times smaller: {fine[-1, 2]:.6f} rad (Euler's method lags; the gap shrinks with the step)")
    t_fall = np.argmax(np.abs(_coast(np.array([0, 0, 0.01, 0.0]), 200)[:, 2]) > TH_MAX) * DT  # from 0.01 rad, no push
    print(f"from 0.01 rad with no push the pole passes 12 degrees after {t_fall:.2f} s ({t_fall / DT:.0f} steps)")
    return traj, th0, lam                                                             # for the figure


def _coast(s, n, dt=DT, force=0.0):                     # n Euler steps with a constant push (0: none); the states visited
    out = [np.array(s, float)]                                                        # the start
    for _ in range(n):                                                                # each step
        out.append(out[-1] + dt * cartpole_deriv(out[-1], force))                     # the same update as CartPole.step
    return np.array(out)                                                              # (n + 1, 4)


def lengths(policy, seed, n=N_EP):                      # episode lengths of a policy over one stream of n episodes
    env, rng = CartPole(seed), np.random.RandomState(seed + 100)                      # the stream; the agent's dice
    eps = [run_episode(env, policy, rng) for _ in range(n)]                           # n episodes
    off = sum(e["info"]["fell"] and abs(e["states"][-1][0]) > X_MAX for e in eps)  # failures by leaving the track
    pole = sum(e["info"]["fell"] for e in eps) - off                                  # failures by the pole falling
    return np.array([len(e["rewards"]) for e in eps]), sum(e["info"]["truncated"] for e in eps), pole, off  # steps; at the limit; the two failures


def demo_rules():                                       # section 4
    head(f"4. CartPole policies: {N_EP} episodes per stream; rule weights chosen on A, reported on R")  # banner
    rules = {"random": lambda s, rng: rng.randint(2), "always right": lambda s, rng: 1,  # two baselines
             "lean (theta)": linear_rule([0, 0, 1, 0]), "lean + spin (theta, theta')": linear_rule([0, 0, 1, 1])}  # two simple rules
    out = {}                                                                          # name -> lengths on R
    for name, pol in rules.items():                                                   # each policy
        L, cut, pole, off = lengths(pol, R_SEED); out[name] = L                       # on R
        print(f"{name:28s}: mean length on R {L.mean():6.1f} (min {L.min()}, max {L.max()}); reached the {T_MAX}-step limit {cut} times; "
              f"failed: pole fell {pole}, cart left the track {off}")
    t0 = time.time(); grid = [(a, b) for a in (0, 0.1, 0.5, 1) for b in (0, 0.1, 0.5, 1)]  # weights for x and x' to try
    scores = {wb: lengths(linear_rule([wb[0], wb[1], 1, 1]), A_SEED)[0].mean() for wb in grid}  # each on A
    best = max(grid, key=lambda wb: (scores[wb], -sum(wb)))                           # the best on A (ties: the smaller weights)
    print(f"all four numbers, w = (a, b, 1, 1): {len(grid)} pairs (a, b) tried on A in {time.time() - t0:.0f} s; "
          f"{sum(v == T_MAX for v in scores.values())} of them always reached the limit on A")
    L, cut, _, _ = lengths(linear_rule([best[0], best[1], 1, 1]), R_SEED); out["all four (chosen on A)"] = L  # reported on R
    print(f"chosen on A: a = {best[0]}, b = {best[1]} (mean length on A {scores[best]:.1f}); on R: mean {L.mean():.1f}, "
          f"reached the limit {cut} of {N_EP} times")
    return out, scores, best                                                          # for the figure


def demo_noise(out):                                    # section 5
    head("5. How many episodes before an average can be trusted?")                   # banner
    L = out["lean + spin (theta, theta')"]; rng = np.random.RandomState(0)           # one policy's 100 lengths on R
    print(f"lean + spin on R: mean {L.mean():.1f}, spread (standard deviation) {L.std():.1f}")
    for n in (5, 10, 30, 100):                                                        # sample sizes
        means = [rng.choice(L, n).mean() for _ in range(2000)]                        # resampled averages of n episodes
        print(f"  average of {n:3d} episodes: 95% of averages between {np.percentile(means, 2.5):6.1f} and {np.percentile(means, 97.5):6.1f}")
    L2 = lengths(linear_rule([0, 0, 1, 1]), A_SEED)[0]                                # the same policy on stream A
    print(f"the same policy on stream A: mean {L2.mean():.1f}; on R {L.mean():.1f} (same policy, different episodes)")


def plot_results(ep, paths, rets, slip, traj, th0, lam, out, scores, best):  # six panels
    fig = plt.figure(figsize=(17, 9.6)); env = GridWorld()                            # the canvas
    ax = fig.add_subplot(2, 3, 1); img = np.zeros((env.H, env.W, 3)) + 0.95           # 1: the grid and the two routes
    img[env.grid == "C"] = (0.85, 0.35, 0.35); img[env.grid == "S"] = (0.6, 0.8, 0.6); img[env.grid == "G"] = (0.55, 0.7, 0.95)  # colours
    ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])                              # the cells
    for name, col in (("edge", "C0"), ("safe", "C2")):                                # each route
        rc = np.array([divmod(s, env.W) for s in paths[name]["states"]])              # (row, column) of each visited cell
        ax.plot(rc[:, 1], rc[:, 0], "-o", color=col, ms=3, label=f"{name}: return {paths[name]['rewards'].sum():.0f}")  # drawn
    for (r, c), t in np.ndenumerate(env.grid):                                        # letters on the special cells
        if t in "SGC":                                                                # start, goal, cliff
            ax.text(c, r, t, ha="center", va="center", fontsize=8)                    # written
    ax.legend(loc="upper center", fontsize=8, bbox_to_anchor=(0.5, -0.02), ncol=2); ax.set_title("1. The cliff walk and two routes", fontsize=10)  # legend below the grid; title
    ax = fig.add_subplot(2, 3, 2); gs = np.linspace(0.5, 1, 51)                       # 2: the discount
    for name, col in (("edge", "C0"), ("safe", "C2")):                                # each route
        ax.plot(gs, [discounted_returns(paths[name]["rewards"], g)[0] for g in gs], color=col, label=name)  # value from the start
    ax.set_xlabel("discount gamma"); ax.set_ylabel("discounted return from the start"); ax.legend(fontsize=8)  # axes and legend
    ax.set_title(f"2. The discount; slippery grid: edge {np.mean(slip['edge']):.1f}, safe {np.mean(slip['safe']):.1f}", fontsize=10)  # the title, with the slippery-grid result
    ax = fig.add_subplot(2, 3, 3); ax.hist(np.array(rets) / 1000, bins=30, color="C7")  # 3: random agent's returns, in thousands
    ax.set_xlabel("return of one episode, thousands (random policy)"); ax.set_ylabel("episodes")  # axes
    ax.set_title(f"3. A random agent on the grid ({N_EP} episodes)", fontsize=10)  # title
    ax = fig.add_subplot(2, 3, 4); t = np.arange(len(traj)) * DT                      # 4: the physics check
    ax.plot(t, traj[:, 2], "o", ms=3, label="simulated (steps of 0.02 s)"); ax.plot(t, th0 * np.cosh(lam * t), "-", label="theta0 cosh(lambda t)")  # simulated points and the equation's curve
    ax.set_xlabel("time (s)"); ax.set_ylabel("pole angle (rad)"); ax.legend(fontsize=8)  # axes and legend
    ax.set_title("4. CartPole: the simulated pole falls as the equations say", fontsize=10)  # title
    ax = fig.add_subplot(2, 3, 5); names = list(out)                                  # 5: lengths per policy on R
    ax.boxplot([out[n] for n in names], orientation="horizontal"); ax.set_yticks(range(1, len(names) + 1)); ax.set_yticklabels(names, fontsize=8)  # one box per policy
    ax.set_xlabel(f"episode length on R (steps; limit {T_MAX})"); ax.set_title("5. CartPole policies on R", fontsize=10)  # axis and title
    ax = fig.add_subplot(2, 3, 6); ab = sorted({k[0] for k in scores})                # 6: the weights tried on A
    M = np.array([[scores[(a, b)] for b in ab] for a in ab]); im = ax.imshow(M, cmap="viridis", vmin=0, vmax=T_MAX)  # the means as a 4 x 4 picture
    ax.set_xticks(range(len(ab))); ax.set_xticklabels(ab); ax.set_yticks(range(len(ab))); ax.set_yticklabels(ab)  # the weights on both axes
    for (i, j), v in np.ndenumerate(M):                                               # each mean
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="w" if v < 300 else "k")  # written
    ax.set_xlabel("b (weight on x')"); ax.set_ylabel("a (weight on x)"); fig.colorbar(im, ax=ax, fraction=0.046)  # axes; colour scale
    ax.set_title(f"6. Mean length on A for w = (a, b, 1, 1); chosen {best}", fontsize=10)  # title
    fig.suptitle("Day 203: two environments built from scratch, and hand-written policies", fontsize=12)  # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "rl_env_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # the agent-environment loop
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")  # canvas

    def box(x, y, w, h, t, c):                          # a labelled box with its lower-left corner at (x, y)
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=c, ec="k"))  # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=10)      # its label

    def arrow(p, q, t=None, dy=0.0):                    # an arrow from p to q, with an optional label
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="->", lw=1.5))               # the arrow
        if t:                                                                         # a label
            ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, t, ha="center", fontsize=9)  # above it

    box(0.5, 1.6, 3.0, 1.4, "agent\npolicy: state -> action", "#E6F1FB")             # the agent
    box(8.5, 1.6, 3.0, 1.4, "environment\nreset(), step(action)", "#E1F5EE")         # the environment
    arrow((3.6, 2.75), (8.4, 2.75), "action a_t", 0.15)                               # action
    ax.text(6, 3.45, "grid: up, right, down, left   |   CartPole: push left or right", ha="center", fontsize=9, color="#555555")  # the actions
    arrow((8.4, 1.85), (3.6, 1.85), "next state s_(t+1), reward r_(t+1), done?", -0.4)  # answer
    ax.text(6, 4.1, "one step of the loop, repeated until the episode ends", ha="center", fontsize=11)  # title
    ax.text(6, 0.45, "return G_t = r_(t+1) + gamma r_(t+2) + gamma^2 r_(t+3) + ...   the agent's goal: a policy with the largest expected return",  # the goal, under the loop
            ha="center", fontsize=9.5)                                                # the goal
    fig.savefig(os.path.join(HERE, "rl_loop_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    ep = demo_loop()                                                                  # section 1
    paths, rets, slip = demo_paths()                                                  # section 2
    traj, th0, lam = physics_check()                                                  # section 3
    out, scores, best = demo_rules()                                                  # section 4
    demo_noise(out)                                                                   # section 5
    plot_results(ep, paths, rets, slip, traj, th0, lam, out, scores, best); draw_diagram()  # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
