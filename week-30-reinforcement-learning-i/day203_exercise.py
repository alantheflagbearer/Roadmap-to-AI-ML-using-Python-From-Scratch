"""
Day 203 Exercise -- Two Real Toy Environments

The first of Week 30's parts for Day 209's build: the two environments
the week learns in, written from scratch with the reset/step interface
Gym made standard, and the two helpers every agent needs.

    MOVES, ARROWS, CLIFF            the four grid moves, how they are drawn, and the 4 x 12 cliff walk
    GridWorld(layout, slip, step_r, cliff_r, seed)   reset() -> state; step(a) -> (state, reward, done, info); move(s, a)
    cartpole_deriv(s, force)        CartPole's equations of motion (Barto, Sutton and Anderson 1983)
    CartPole(seed)                  reset() -> 4 numbers; step(a) -> (state, +1, done, info); 500-step limit
    run_episode(env, policy, rng, max_steps)   one episode with policy(state, rng) -> action
    discounted_returns(rewards, gamma)         G_t = r_t + gamma G_(t+1), from the end backwards
    linear_rule(w)                  a CartPole policy: push right when w . state > 0

NumPy only. Checked by hand: moves on the grid (a wall, the cliff, the
goal), discounted returns of three rewards, one CartPole step from rest,
and the small-angle growth rate of the falling pole.
"""
import os                                              # os: BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 29 used

import numpy as np                                     # numpy: every array operation below is built on this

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


def hand_check():                                       # small cases worked out by hand
    env = GridWorld(); s = env.reset()                                                # the cliff walk; at the start
    print(f"cliff walk: start cell {s} (row 3, column 0 = 3 x 12 + 0 = 36); up -> {env.move(s, 0)} (by hand 24); "
          f"left -> {env.move(s, 3)} (by hand 36, the edge)")
    print(f"step right from the start: {env.step(1)} (by hand: back to 36, reward -100, not done)")
    env.s = 35; print(f"from cell 35 (row 2, column 11) step down: {env.step(2)} (by hand: cell 47 = the goal, reward -1, done)")  # placed beside the goal; one step down
    G = discounted_returns(np.array([1.0, 1.0, 1.0]), 0.5)                            # three rewards of 1
    print(f"returns of [1, 1, 1] with gamma 0.5: {G.tolist()} (by hand 1 + 0.5 x 1.5 = 1.75, 1 + 0.5 x 1 = 1.5, 1)")
    m = M_CART + M_POLE; temp = FORCE / m; tha = -temp / (HALF_LEN * (4 / 3 - M_POLE / m)); xa = temp - M_POLE * HALF_LEN * tha / m  # by hand
    env = CartPole(); env.s = np.zeros(4); env.t = 0; s2 = env.step(1)[0]            # one push right from rest
    print(f"CartPole, one push right from rest: {np.round(s2, 5).tolist()}")
    print(f"  by hand: x' = 0.02 x {xa:.4f} = {DT * xa:.5f}, theta' = 0.02 x {tha:.4f} = {DT * tha:.5f} (pushing right tips the pole left)")
    lam = np.sqrt(GRAV / (HALF_LEN * (4 / 3 - M_POLE / m)))                           # small-angle growth rate
    print(f"small-angle growth rate: sqrt(9.8 / (0.5 x (4/3 - 0.1/1.1))) = {lam:.4f} per second")
    L = len(run_episode(CartPole(0), lambda s, rng: 1, np.random.RandomState(0))["rewards"])  # always pushing right
    print(f"always pushing right: the episode lasts {L} steps")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
