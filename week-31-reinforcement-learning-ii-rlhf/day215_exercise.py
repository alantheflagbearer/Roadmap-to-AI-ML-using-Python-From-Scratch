"""
Day 215 Exercise -- The Rain Courier

Week 31's game, for Day 216's learners: an original environment and its
exact model.

    TOWN, MOVES, ARROWS                   the town; the five actions (up, right, down, left, wait); how they are drawn
    RainCourier(...)                      the game: reset() and step(a) as Day 203's GridWorld; outcomes(s, a) lists
                                          every (probability, next state, reward)
    courier_mdp(env)                      P[s, a, s'], R[s, a] and the end states, as Day 204's tools want them
    policy_map(env, act, wet, rain)       the town drawn with a policy's actions
    play(env, policy, episodes, rng)      whole episodes: discounted return, steps, final reward, waits, lowest row

Day 204's exercise is imported for the exact solution. Checked by hand on
a town of three cells, P.H, where every value can be worked out.
"""
import os                                              # os: paths
import sys                                             # sys: path, to import Week 30

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, os.path.join(HERE, "..", "week-30-reinforcement-learning-i"))  # Week 30's folder
import day204_exercise as d204                          # Day 204: value iteration
GAMMA, T_LIMIT = 0.99, 200                              # the lesson's discount and time limit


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


def hand_check():                                       # small cases worked out by hand
    env = RainCourier(town=("P.H",)); P, R, end = courier_mdp(env)                   # three cells: post office, open sky, house
    print(f"P.H: {len(env.cells)} cells x 4 x 2 + 1 = {env.n_states} states; start = {env.start}; rows of P sum to "
          f"{sorted(float(v) for v in set(np.round(P[:-1].sum(2).ravel(), 12)))}")
    o = env.outcomes(env.start, 1); fmt = lambda o: [(round(p, 2), env.decode(s) if s != env.end else "end", r) for p, s, r in o]  # described
    print(f"start, move right: {fmt(o)} (rain begins 0.1: soaked 1 on open sky; else dry)")
    s = env.encode(1, 0, 0)                                                           # the open cell, dry letter, dry
    print(f"open cell, dry, move right: {fmt(env.outcomes(s, 1))} (the house is covered: paid 20 - 1 either way)")
    s = env.encode(0, 3, 1)                                                           # the post office, soaked 3, raining
    print(f"post office, soaked 3, raining, move right: {fmt(env.outcomes(s, 1))} "
          f"(rain goes on 0.5: falls apart, -1 - 10)")
    V, pi, _ = d204.value_iteration(P, R, GAMMA, end)                                 # solved
    print(f"V*(start) = {V[env.start]:.4f} (-1 + 0.99 x (0.1 x (19 - 4) + 0.9 x 19) = 17.414)")
    print(f"optimal moves, soaked 0, dry: {policy_map(env, pi.argmax(1), 0, 0)}; a wait is drawn o: "
          f"{policy_map(env, np.full(env.n_states, 4), 0, 0)}")
    r = play(RainCourier(town=("P.H",), p_start=0.0), lambda s, rng: 1, 3, np.random.RandomState(0))  # no rain: always 2 steps
    print(f"play with no rain, always right: returns {np.round(r[:, 0], 4).tolist()} (-1 + 0.99 x 19 = 17.81); steps "
          f"{r[:, 1].tolist()}; final rewards {r[:, 2].tolist()}")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
