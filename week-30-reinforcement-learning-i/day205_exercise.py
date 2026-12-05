"""
Day 205 Exercise -- Q-Learning and SARSA

The third of Week 30's parts for Day 209's build: learning action values
from experience alone, with no model of the environment.

    eps_greedy(q, eps, rng)          a random action with chance eps, else the best (ties at random)
    td_control(env, episodes, alpha, gamma, eps, rng, method, Q, max_steps, probe)
                                     Q-learning (method "q") or SARSA ("sarsa"); returns Q and,
                                     per episode, the return, the length and an optional probe
    greedy_walk(env, Q, cap)         follow argmax Q from the start without slips: (return, steps)
    eps_policy(Q, eps)               the epsilon-greedy policy of Q as an S x A table (for Day 204's
                                     exact evaluation)

NumPy only; the grid comes from day203_exercise.py and the exact answers
from day204_exercise.py. Checked by hand: one Q-learning update on a
three-cell corridor, epsilon-greedy's action frequencies, and the best
route followed from Day 204's exact Q*.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 29 used
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this week's folder
import day203_exercise as d203                         # Day 203: GridWorld and the cliff walk
import day204_exercise as d204                         # Day 204: the MDP and value iteration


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


def hand_check():                                       # small cases worked out by hand
    env = d203.GridWorld(layout=("S.G",))                                             # a corridor: start, one cell, goal
    Q = np.full((3, 4), -5.0); Q[0, 1], Q[1, 1] = -1.5, -1.0                         # 'right' clearly best in both cells
    Q, rets, lens, _ = td_control(env, 1, 0.5, 1.0, 0.0, np.random.RandomState(0), "q", Q=Q)  # one greedy episode, alpha 0.5
    print(f"corridor S . G, one Q-learning episode (alpha 0.5, no exploration): {lens[0]} steps, return {rets[0]:.0f}")
    print(f"  Q(S, right) = {Q[0, 1]:.2f} (by hand -1.5 + 0.5 x (-1 + max Q(.) - (-1.5)) = -1.5 + 0.5 x (-1 - 1 + 1.5) = -1.75)")
    print(f"  Q(., right) = {Q[1, 1]:.2f} (by hand -1 + 0.5 x (-1 + 0 - (-1)) = -1: the goal ends, so no future term)")
    Q, _, _, _ = td_control(env, 200, 1.0, 1.0, 0.1, np.random.RandomState(0), "q")  # learn the corridor from zeros
    print(f"after 200 episodes (alpha 1): Q(S, right) = {Q[0, 1]:.2f}, Q(., right) = {Q[1, 1]:.2f} (by hand -2 and -1)")
    rng = np.random.RandomState(0); q = np.array([0.0, 1.0, 0.0, 0.0])               # action 1 is best
    f = np.bincount([eps_greedy(q, 0.2, rng) for _ in range(100000)], minlength=4) / 100000  # 100,000 choices
    print(f"epsilon 0.2, 100,000 choices: {np.round(f, 3).tolist()} (by hand 0.05, 0.85, 0.05, 0.05: 0.8 + 0.2 / 4 for the best)")
    print(f"eps_policy row with epsilon 0.1: {eps_policy(q[None], 0.1)[0].tolist()} (by hand 0.025, 0.925, 0.025, 0.025)")
    env = d203.GridWorld(); P, R, end = d204.mdp_from_grid(env)                       # the cliff walk
    V, _, _ = d204.value_iteration(P, R, 1.0, end)                                    # Day 204's V*
    print(f"greedy_walk on Day 204's Q*: {greedy_walk(env, d204.q_values(P, R, V, 1.0))} (by hand: the edge route, -13 in 13 steps)")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
