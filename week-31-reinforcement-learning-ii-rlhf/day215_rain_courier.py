"""
Day 215: An Original Game -- The Rain Courier

A game made for this course, small enough to solve exactly, so that
Day 216's learners can be measured against the true optimum.

A courier carries a paper letter from the post office (P) to a house (H).
The town:

    P...=...=...H      the street: '.' open sky, '=' a shelter (a covered doorway)
    =###########=      '#' buildings
    =###########=
    =============      a covered tunnel: always dry, but 8 steps longer

Each step the courier moves up, right, down or left, or waits. The
weather is a two-state chain: when dry, rain starts with chance 0.1 each
step; when raining, it stops with chance 0.5. A step that ends on open
sky while it rains soaks the letter by one level. Every step costs 1.
Delivering pays 20 minus 4 per soaked level; a letter soaked 4 times
falls apart: -10, and the episode ends.

The state is (cell, soaked level 0-3, raining or not): 30 x 4 x 2 = 240
states, plus one end state. Everything about the game is known, so it can
be solved exactly with Day 204's value iteration.

  1. the game: its rules, its model checked against its own simulator
  2. solved exactly: value iteration and policy iteration, the optimal
     policy drawn, and checked by playing it
  3. what the optimal courier does, against four hand-written rules
  4. how the weather changes the game
  5. what Day 216's learners will face: random play and the time limit

Day 204's exercise is imported. Every line of code below carries its own
comment, continuing Day 52's convention.
"""
import os                                              # os: paths
import sys                                             # sys: path, to import Week 30
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.patches import FancyBboxPatch, Rectangle  # rounded boxes for the diagram; cells for the maps

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, os.path.join(HERE, "..", "week-30-reinforcement-learning-i"))  # Week 30's folder
import day204_exercise as d204                          # Day 204: value iteration, policy iteration, exact evaluation

GAMMA, T_LIMIT = 0.99, 200                              # discount; the time limit when playing episodes


# =============================================================================
# THE PARTS (copied unchanged into day215_exercise.py)
# =============================================================================
TOWN = ("P...=...=...H",                                # the street, with two shelters
        "=###########=",                                # buildings between
        "=###########=",                                # (the tunnel's stairs at both ends are covered)
        "=============")                                # the tunnel
MOVES = np.array([[-1, 0], [0, 1], [1, 0], [0, -1], [0, 0]])  # actions 0-4: up, right, down, left, wait
ARROWS = "^>v<o"                                        # how each action is drawn


class RainCourier:                                      # NEW: the game
    def __init__(self, town=TOWN, p_start=0.1, p_stop=0.5, pay=20.0, per_wet=4.0, max_wet=4, ruin=-10.0, seed=0):  # the rules
        self.grid = np.array([list(r) for r in town]); self.H, self.W = self.grid.shape  # the town; its size
        self.cells = [(r, c) for r in range(self.H) for c in range(self.W) if self.grid[r, c] != "#"]  # cells one can stand on
        self.index = {rc: i for i, rc in enumerate(self.cells)}                      # (row, column) -> cell number
        self.p_start, self.p_stop, self.pay, self.per_wet = p_start, p_stop, pay, per_wet  # weather; payment
        self.max_wet, self.ruin = max_wet, ruin                                       # how much soaking ends it; its penalty
        self.n_states = len(self.cells) * max_wet * 2 + 1; self.n_actions = 5         # (cell, soaked, rain) + one end state; 5 actions
        self.end = self.n_states - 1                                                  # the end state's number
        self.start = self.encode(self.index[tuple(np.argwhere(self.grid == "P")[0])], 0, 0)  # at the post office, dry letter, dry weather
        self.rng = np.random.RandomState(seed)                                        # the game's own dice

    def encode(self, cell, wet, rain):                  # (cell, soaked level, raining) -> state number
        return (cell * self.max_wet + wet) * 2 + rain                                 # rain varies fastest

    def decode(self, s):                                # state number -> (cell, soaked level, raining)
        cell, rest = divmod(s, self.max_wet * 2); wet, rain = divmod(rest, 2)         # undo encode
        return cell, wet, rain                                                        # the three parts

    def move(self, cell, a):                            # where action a leads; walls and the town's edge stop the courier
        r, c = self.cells[cell]; r2, c2 = r + MOVES[a, 0], c + MOVES[a, 1]            # the intended cell
        if not (0 <= r2 < self.H and 0 <= c2 < self.W) or self.grid[r2, c2] == "#":  # outside, or a building
            return cell                                                               # stays put
        return self.index[(r2, c2)]                                                   # the new cell

    def outcomes(self, s, a):                           # every (probability, next state, reward) of action a in state s
        cell, wet, rain = self.decode(s); c2 = self.move(cell, a); kind = self.grid[self.cells[c2]]  # where it leads; what is there
        p_rain = 1 - self.p_stop if rain else self.p_start                           # chance it rains during this step
        out = []                                                                      # the outcomes
        for rain2, p in ((1, p_rain), (0, 1 - p_rain)):                              # rain or not
            w2 = wet + (1 if rain2 and kind == "." else 0)                            # soaked once more on open sky in the rain
            if w2 >= self.max_wet:                                                    # the letter falls apart
                out.append((p, self.end, -1.0 + self.ruin))                           # the step's cost and the penalty
            elif kind == "H":                                                         # delivered
                out.append((p, self.end, -1.0 + self.pay - self.per_wet * w2))        # paid, less for a soaked letter
            else:                                                                     # still walking
                out.append((p, self.encode(c2, w2, rain2), -1.0))                     # one step's cost
        return out                                                                    # probabilities add up to 1

    def reset(self):                                    # a new delivery
        self.s = self.start; return self.s                                            # at the post office

    def step(self, a):                                  # one action -> (next state, reward, episode over?, extra facts)
        out = self.outcomes(self.s, a); p, s2, r = out[0] if self.rng.rand() < out[0][0] else out[1]  # rain first, then dry
        self.s = s2; return s2, r, s2 == self.end, {}                                 # the same answer shape as Day 203's GridWorld


def courier_mdp(env):                                   # NEW: the game's full model, as Day 204 wants it: P[s, a, s'], R[s, a], ends
    P, R = np.zeros((env.n_states, env.n_actions, env.n_states)), np.zeros((env.n_states, env.n_actions))  # probabilities; expected rewards
    end = np.zeros(env.n_states, bool); end[env.end] = True                           # only the end state ends
    for s in range(env.n_states - 1):                                                 # every live state
        for a in range(env.n_actions):                                                # every action
            for p, s2, r in env.outcomes(s, a):                                       # every outcome
                P[s, a, s2] += p; R[s, a] += p * r                                    # added in
    return P, R, end                                                                  # the whole game


def policy_map(env, act, wet, rain):                    # NEW: the town drawn with a policy's action on every cell, for one soaked level and weather
    g = env.grid.copy()                                                               # a copy to draw on
    for i, (r, c) in enumerate(env.cells):                                            # every cell
        if g[r, c] != "H":                                                            # the house keeps its letter
            a = act[env.encode(i, wet, rain)]                                         # the action there
            g[r, c] = "o" if env.move(i, a) == i else ARROWS[a]                       # a move that goes nowhere is a wait
    return ["".join(row) for row in g]                                                # one string per row


def play(env, policy, episodes, rng, limit=T_LIMIT):    # NEW: whole episodes; per episode: discounted return, steps, final reward, waits, lowest row
    out = []                                                                          # one row per episode
    for _ in range(episodes):                                                         # each delivery
        s = env.reset(); G, disc, waits, low = 0.0, 1.0, 0, 0                         # start; return so far; discount; waits; lowest row
        for t in range(1, limit + 1):                                                 # at most `limit` steps
            a = policy(s, rng); waits += env.move(env.decode(s)[0], a) == env.decode(s)[0]  # the action; did it stay put?
            s, r, done, _ = env.step(a); G += disc * r; disc *= GAMMA                 # one step
            low = max(low, env.cells[env.decode(s)[0]][0] if not done else 0)         # how far down the town it went (3: the tunnel)
            if done:                                                                  # delivered or fallen apart
                break                                                                 # the episode is over
        out.append((G, t, r if done else np.nan, waits, low))                         # nan: the time ran out
    return np.array(out)                                                              # episodes x 5


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def table_policy(act):                                  # a policy that looks its action up in a table
    return lambda s, rng: int(act[s])                                                 # deterministic


def demo_game():                                        # section 1
    head("1. The game: the town, the rules, and the model checked against the simulator")  # banner
    env = RainCourier(); P, R, end = courier_mdp(env)                                 # the game and its model
    print("\n".join("   " + row for row in TOWN))                                    # the town
    print(f"{len(env.cells)} cells x 4 soaked levels x 2 weathers + 1 end = {env.n_states} states; {env.n_actions} actions; "
          f"every row of P sums to 1 (largest error {np.abs(P[:-1].sum(2) - 1).max():.1e})")
    rng = np.random.RandomState([0, 1]); n = 200_000; cnt = {}                        # random states and actions, simulated
    for _ in range(n):                                                                # many single steps
        s, a = rng.randint(env.n_states - 1), rng.randint(5); env.s = s               # a random live state and action
        s2, r, _, _ = env.step(a); cnt[(s, a, s2, r)] = cnt.get((s, a, s2, r), 0) + 1  # what happened, counted
    sa = {}                                                                           # how often each (state, action) was tried
    for (s, a, _, _), c in cnt.items():                                               # every outcome seen
        sa[(s, a)] = sa.get((s, a), 0) + c                                            # added up
    z = []                                                                            # each outcome's gap from the model, in standard errors
    for (s, a, s2, r), c in cnt.items():                                              # every outcome seen
        p = sum(q for q, x, rr in env.outcomes(s, a) if x == s2 and rr == r); m = sa[(s, a)]  # the model's probability; tries
        z.append(0.0 if p in (0.0, 1.0) else (c / m - p) / np.sqrt(p * (1 - p) / m))  # observed share minus p, over its standard error
    z = np.abs(np.array(z)); bad = sum(c for (s, a, s2, r), c in cnt.items() if sum(q for q, x, rr in env.outcomes(s, a) if x == s2 and rr == r) == 0)  # impossible outcomes seen
    print(f"{n:,} random single steps from the simulator: {len(z):,} outcomes seen, {bad} the model calls impossible; largest gap "
          f"{z.max():.2f} standard errors, {np.mean(z > 1.96):.1%} beyond 1.96 (about 5% expected by chance)")
    env2 = RainCourier(seed=3); env2.reset(); line = []                               # one short random walk, written out
    rng = np.random.RandomState(3)                                                    # its actions
    for t in range(8):                                                                # eight steps
        a = rng.randint(5); s2, r, done, _ = env2.step(a); c, w, rn = env2.decode(s2) if not done else (-1, -1, -1)  # act
        line.append(f"{ARROWS[a]} -> {env2.cells[c] if c >= 0 else 'end'}, soaked {w}, {'rain' if rn == 1 else 'dry'}, reward {r:+.0f}")  # described
        if done:                                                                      # over
            break                                                                     # stop
    print("a random walk: " + "; ".join(line[:4])); print("               " + "; ".join(line[4:]))
    return env, P, R, end                                                             # for the next sections


def demo_solve(env, P, R, end):                         # section 2
    head(f"2. Solved exactly with Day 204's tools (gamma = {GAMMA})")                 # banner
    t0 = time.time(); V, pi, hist = d204.value_iteration(P, R, GAMMA, end); tv = time.time() - t0  # value iteration
    t0 = time.time(); pi2, V2, rounds = d204.policy_iteration(P, R, GAMMA, end); tp = time.time() - t0  # policy iteration
    print(f"value iteration: {len(hist)} sweeps ({tv:.2f} s); policy iteration: {rounds} rounds ({tp:.2f} s); largest "
          f"difference in V* {np.abs(V - V2).max():.1e}; V*(start) = {V[env.start]:.4f}")
    act = pi.argmax(1)                                                                # the optimal action in each state
    for wet in range(4):                                                              # each soaked level
        a, b = policy_map(env, act, wet, 0), policy_map(env, act, wet, 1)             # dry and raining
        print(f"soaked {wet}:      dry{' ' * 13}raining"); print("\n".join(f"   {x}     {y}" for x, y in zip(a, b)))
    res = play(RainCourier(seed=[1, 1]), table_policy(act), 100_000, np.random.RandomState([1, 1]))  # played on stream R
    G = res[:, 0]; print(f"the optimal policy played 100,000 times: mean discounted return {G.mean():.4f} (standard error "  # the returns
                          f"{G.std(ddof=1) / np.sqrt(len(G)):.4f}); V*(start) {V[env.start]:.4f}")
    return V, act, res                                                                # for the next sections


def rules(env, P):                                      # four hand-written policies, as tables
    S = env.n_states; street = np.ones(S, int)                                         # always right along the street
    tunnel = np.zeros(S, int); shelter = np.ones(S, int); rnd = np.full((S, 5), 0.2)  # filled below
    for s in range(S - 1):                                                            # every live state
        cell, wet, rain = env.decode(s); r, c = env.cells[cell]                       # where, how soaked, the weather
        tunnel[s] = 2 if (c == 0 and r < 3) else 1 if r == 3 and c < env.W - 1 else 0  # down the stairs, along, then up
        kind = env.grid[r, c]; shelter[s] = 4 if (rain and kind in "=P" and r == 0) else 1  # street, but wait under cover in rain
    return {"random": rnd, "always the street": street, "always the tunnel": tunnel, "street, shelter in rain": shelter}  # the four rules


def as_table(act, S):                                   # a deterministic action list -> an S x 5 probability table
    pi = np.zeros((S, 5)); pi[np.arange(S), act] = 1; return pi                       # one 1 per row


def outcome_shares(res):                                # shares of episodes: delivered dry, soaked, fallen apart, out of time
    last = res[:, 2]; done = ~np.isnan(last)                                          # the final reward; finished episodes
    return (np.mean(done & (last == 19)), np.mean(done & (last > -11) & (last < 19)), np.mean(done & (last == -11)), np.mean(~done))  # the four


def demo_rules(env, P, R, end, V, act, res):            # section 3
    head("3. The optimal courier against four hand-written rules (exact values; 20,000 plays each on stream R, 100,000 for the optimum)")  # banner
    rows = {}                                                                         # name -> numbers
    for name, pi in list(rules(env, P).items()) + [("optimal", act)]:                 # every policy
        tab = pi if pi.ndim == 2 else as_table(pi, env.n_states)                     # as a probability table
        v = d204.evaluate_exact(P, R, tab, GAMMA, end)[env.start]                     # its exact value from the start
        pol = (lambda s, rng, t=tab: rng.choice(5, p=t[s])) if name == "random" else table_policy(tab.argmax(1))  # how to play it
        r = res if name == "optimal" else play(RainCourier(seed=[1, 2]), pol, 20_000, np.random.RandomState([1, 2]))  # played
        sh = outcome_shares(r); rows[name] = (v, sh, r[:, 1].mean(), r[:, 3].mean())  # kept
        print(f"{name:24s} V(start) {v:8.3f}; delivered dry {sh[0]:5.1%}, soaked {sh[1]:5.1%}, fell apart {sh[2]:5.1%}, "
              f"out of time {sh[3]:5.1%}; steps {r[:, 1].mean():5.1f}; waits {r[:, 3].mean():4.1f}")
    return rows                                                                       # for the figure


def demo_weather(env):                                  # section 4
    head("4. How the weather changes the game: the chance that rain starts, from 0 to 0.4")  # banner
    rows = []                                                                         # one per setting
    for ps in (0.0, 0.05, 0.1, 0.2, 0.4):                                             # chance rain starts each step
        e = RainCourier(p_start=ps); P, R, end = courier_mdp(e); V, pi, _ = d204.value_iteration(P, R, GAMMA, end)  # solved
        act = pi.argmax(1); best_rule = -np.inf                                       # optimal actions; the best hand rule
        for name, rule in rules(e, P).items():                                        # the four rules
            tab = rule if rule.ndim == 2 else as_table(rule, e.n_states)              # as a table
            best_rule = max(best_rule, d204.evaluate_exact(P, R, tab, GAMMA, end)[e.start])  # its exact value
        r = play(RainCourier(p_start=ps, seed=[1, 4]), table_policy(act), 5_000, np.random.RandomState([1, 4]))  # the optimum, played
        sh = outcome_shares(r); waits, tunnel = r[:, 3].mean(), np.mean(r[:, 4] == 3)  # how it ended; waits; tunnel trips
        rows.append((ps, V[e.start], best_rule, waits, tunnel, sh[0]))               # kept
        print(f"rain starts with chance {ps:4.2f}: V*(start) {V[e.start]:7.3f}; best hand rule {best_rule:7.3f}; the optimum, "
              f"5,000 plays: waits {waits:4.2f} a delivery, takes the tunnel {tunnel:5.1%}, delivers dry {sh[0]:5.1%}")
    return rows                                                                       # for the figure


def demo_random(env, V):                                # section 5
    head("5. What learners will face: random play, the time limit, and the target")  # banner
    rng = np.random.RandomState([1, 3]); r = play(RainCourier(seed=[1, 3]), lambda s, rng: rng.randint(5), 20_000, rng)  # random play
    sh = outcome_shares(r)                                                            # how it ended
    print(f"random play, 20,000 episodes, limit {T_LIMIT} steps: delivered {sh[0] + sh[1]:.1%} (dry {sh[0]:.1%}), fell apart "
          f"{sh[2]:.1%}, out of time {sh[3]:.1%}; mean steps {r[:, 1].mean():.1f}; mean discounted return {r[:, 0].mean():.2f}")
    print(f"the target: V*(start) = {V[env.start]:.4f}; a learner's greedy policy will be scored by its exact value, "
          f"so its gap to V* has no noise")
    return r                                                                          # for the figure


def plot_results(env, V, act, rows, weather, rnd):      # six panels
    fig = plt.figure(figsize=(17, 8.4)); gs = fig.add_gridspec(2, 3, height_ratios=(1, 1.7))  # canvas: short maps above, charts below
    colours = {".": "#DCEBFA", "=": "#C9C9C9", "#": "#5A5A5A", "P": "#F6D7A7", "H": "#B9E4C9"}  # cell colours
    for j, (wet, rain) in enumerate(((0, 0), (0, 1), (2, 1))):                        # three situations
        ax = fig.add_subplot(gs[0, j]); m = policy_map(env, act, wet, rain)           # the panel; the policy drawn
        for r in range(env.H):                                                        # each row
            for c in range(env.W):                                                    # each column
                ax.add_patch(Rectangle((c, env.H - 1 - r), 1, 1, fc=colours[TOWN[r][c]], ec="w"))  # the cell
                if TOWN[r][c] != "#":                                                 # a cell one can stand on
                    ax.text(c + 0.5, env.H - 0.5 - r, {"^": "↑", ">": "→", "v": "↓", "<": "←", "o": "●", "H": "H"}[m[r][c]],  # its action, as an arrow
                            ha="center", va="center", fontsize=13)                    # its action
        ax.set_xlim(0, env.W); ax.set_ylim(0, env.H); ax.set_aspect("equal"); ax.axis("off")  # the frame
        ax.set_title(f"{j + 1}. Optimal moves: letter soaked {wet}, {'raining' if rain else 'dry'} (● wait)", fontsize=10)  # title
    ax = fig.add_subplot(gs[1, 0]); names = [k for k in rows if k != "random"]       # 4: the policies' values (random is far off the scale)
    ax.barh(range(len(names)), [rows[k][0] for k in names], color=["C7"] * (len(names) - 1) + ["C2"])  # exact values
    for i, k in enumerate(names):                                                     # each bar
        ax.text(rows[k][0] + 0.02, i, f"{rows[k][0]:.3f}", va="center", fontsize=9)   # its value
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8); ax.set_xlim(0, 1.5)  # labels; room for the numbers
    ax.set_xlabel("exact value from the start (discounted return)")                   # label
    ax.set_title(f"4. The optimum against hand-written rules (random: {rows['random'][0]:.2f})", fontsize=10)  # title
    ax = fig.add_subplot(gs[1, 1]); ps = [w[0] for w in weather]                      # 5: the weather
    ax.bar(range(len(ps)), [w[1] - w[2] for w in weather], color="C2")               # what the optimum adds
    ax.set_xticks(range(len(ps))); ax.set_xticklabels([f"{p:g}" for p in ps])         # one bar per setting
    ax.set_xlabel("chance rain starts each step"); ax.set_ylabel("V*(start) - best hand rule's value")  # labels
    ax.set_title("5. What the optimum adds over the best hand rule", fontsize=10)     # title
    ax = fig.add_subplot(gs[1, 2])                                                    # 6: random play's lengths
    ax.hist(rnd[:, 1], bins=40, color="C0"); ax.set_xlabel(f"steps (limit {T_LIMIT})"); ax.set_ylabel("episodes")  # histogram
    ax.set_title("6. Random play: how long an episode lasts", fontsize=10)            # title
    fig.suptitle("Day 215: The Rain Courier, an original game, solved exactly", fontsize=12)  # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "rain_courier_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # the game's step
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")  # canvas

    def box(x, y, w, h, t, c):                          # a labelled box centred at (x, y)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=c, ec="k"))  # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9.5)                      # its label

    box(1.9, 3.5, 3.2, 1.0, "state: cell, letter soaked 0-3,\nraining or dry", "#E6F1FB")  # the state
    box(6.0, 3.5, 3.4, 1.0, "action: up, right, down, left, wait\n(walls and edges stop the courier)", "#FFF3D6")  # the action
    box(10.1, 3.5, 3.2, 1.0, "weather: dry -> rain 0.1,\nrain -> dry 0.5", "#E1F5EE")  # the weather
    box(9.6, 1.2, 4.2, 1.0, "open sky in the rain: soaked + 1\n(4 soakings: falls apart, -10, end)", "#FDE7E7")  # soaking
    box(3.6, 1.2, 4.4, 1.0, "reward: -1 a step; at the house\n20 - 4 x soaked, and the episode ends", "#F4EEFC")  # the reward
    for a, b in (((3.55, 3.5), (4.25, 3.5)), ((7.75, 3.5), (8.45, 3.5)), ((10.1, 2.95), (10.1, 1.75)), ((7.45, 1.2), (5.85, 1.2)),  # the flows
                 ((1.9, 1.75), (1.9, 2.95))):                                         # back to the state
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->"))                       # an arrow
    ax.text(6, 0.15, "everything is known: 241 states, so Day 204's value iteration finds the true optimum", ha="center", fontsize=10)  # the point
    fig.savefig(os.path.join(HERE, "rain_courier_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    env, P, R, end = demo_game()                                                      # section 1
    V, act, res = demo_solve(env, P, R, end)                                          # section 2
    rows = demo_rules(env, P, R, end, V, act, res)                                    # section 3
    weather = demo_weather(env)                                                       # section 4
    rnd = demo_random(env, V)                                                         # section 5
    plot_results(env, V, act, rows, weather, rnd); draw_diagram()                     # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
