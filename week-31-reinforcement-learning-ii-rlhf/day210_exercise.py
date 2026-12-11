"""
Day 210 Exercise -- Reward Shaping

The first of Week 31's parts: a maze with a rare reward, ways to add a
bonus to it, and exact and learned checks of what the bonus does.

    MAZE                                  a 7 x 10 winding corridor: 42 steps from S to G
    goal_distance(env)                    steps to the goal along legal moves (breadth-first search)
    straight_distance(env)                the Manhattan distance, ignoring walls
    task_mdp(env)                         Day 204's model with +1 for stepping onto the goal
    shaped_rewards(P, R, end, gamma, phi=None, dist=None, c=0)   the model's rewards plus a bonus
    potential_bonus(phi, gamma)           F = gamma Phi(s') - Phi(s), Phi = 0 after the end
    closer_bonus(dist, c)                 F = c when the move gets closer by dist
    Shaped(layout, bonus)                 the maze as an environment, +1 at the goal plus F, with counts
    route_length(env, Q, cap)             steps the greedy policy of Q takes to reach the goal

NumPy only, on Days 203-205's parts. Checked by hand: distances on a
3-cell corridor, the bonuses on single moves, and the telescoping sum of
potential-based bonuses along a path.
"""
import os                                              # os: paths
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, os.path.join(HERE, "..", "week-30-reinforcement-learning-i"))  # Week 30's parts
import day205_exercise as d205                          # Day 205: eps_greedy, td_control (and Days 203-204, as it imported them)
d204, d203 = d205.d204, d205.d203                       # Day 204: mdp_from_grid, value_iteration, q_values; Day 203: GridWorld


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


def hand_check():                                       # small cases worked out by hand
    env = d203.GridWorld(("S.G",), step_r=0.0)                                        # a 1 x 3 corridor
    print(f"corridor S.G: true distances {goal_distance(env).tolist()} (by hand 2, 1, 0); "
          f"straight {straight_distance(env).tolist()}")
    env = d203.GridWorld(("S#G", "..."), step_r=0.0)                                  # a wall in the way
    D, M = goal_distance(env), straight_distance(env)                                 # true and straight distances
    print(f"S#G over ...: from S true {D[0]:.0f} (down, right, right, up = 4), straight {M[0]:.0f}")
    phi = np.array([3.0, 5.0, 0.0]); F = potential_bonus(phi, 0.5)                    # a made-up potential
    print(f"Phi = 3, 5, 0; gamma 0.5: F(0 -> 1) = {F(0, 1, False)} (0.5 x 5 - 3 = -0.5); "
          f"F(1 -> 2, the end) = {F(1, 2, True)} (0 - 5 = -5)")
    path = [0, 1, 0, 1, 2]; g = 0.5                                                   # a path that wanders, then ends
    total = sum(g ** k * F(a, b, b == 2) for k, (a, b) in enumerate(zip(path, path[1:])))  # discounted sum of bonuses
    print(f"discounted sum of F along 0, 1, 0, 1, 2: {total} (telescoping: gamma^4 x 0 - Phi(0) = -3)")
    C = closer_bonus(np.array([2.0, 1.0, 0.0]), 0.1)                                  # +0.1 for getting closer
    print(f"closer bonus 0.1: 0 -> 1 gives {C(0, 1, False)}, 1 -> 0 gives {C(1, 0, False)}; "
          f"a 0 -> 1 -> 0 loop gains 0.1 every two steps, forever")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
