"""
Day 204 Exercise -- The Grid as a Markov Decision Process

The second of Week 30's parts for Day 209's build: the cliff walk's
complete model, and the three ways to use a model, written from scratch.

    mdp_from_grid(env)                       P[s, a, s'], R[s, a] and the states that end, from a GridWorld
    evaluate_exact(P, R, pi, gamma, end)     V of a policy: one linear solve, (I - gamma P_pi) V = R_pi
    evaluate_iter(P, R, pi, gamma, tol)      V of a policy by repeated backups; and the sweeps it took
    q_values(P, R, V, gamma)                 Q[s, a] = R[s, a] + gamma * sum over s' of P[s, a, s'] V[s']
    greedy(Q)                                the best action in each state, as an S x A table
    value_iteration(P, R, gamma, end, tol)   optimal V, a greedy policy, and the change per sweep
    policy_iteration(P, R, gamma, end, pi)   evaluate, improve, repeat; the policy, its V, the rounds

A policy is an S x A table of probabilities (row s: how likely each action
is in state s). NumPy only; the grid itself comes from day203_exercise.py.
Checked by hand: a three-cell corridor, its best values and its random
policy's values, and one row of the slippery grid's model.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 29 used
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this week's folder
import day203_exercise as d203                         # Day 203: GridWorld and the cliff walk


def mdp_from_grid(env):                                 # the grid's full model: P[s, a, s'], R[s, a], and which states end
    S, nA = env.n_states, env.n_actions                                               # 48 states, 4 actions on the cliff walk
    P, R = np.zeros((S, nA, S)), np.zeros((S, nA))                                    # probabilities; expected rewards
    end = np.isin(env.grid.ravel(), ["G", "C"])                                       # the goal ends; cliff cells are never occupied
    for s in range(S):                                                                # every state
        if end[s]:                                                                    # nothing happens after the end
            continue                                                                  # its rows stay 0 (its value is 0)
        for a in range(nA):                                                           # every action
            for b in range(nA):                                                       # the move actually made
                p = (1 - env.slip) * (a == b) + env.slip / nA                         # intended, or a random move (which may be the same)
                s2 = env.move(s, b); fell = env.grid.flat[s2] == "C"                  # where it leads; over the edge?
                s2 = env.start if fell else s2                                        # a fall sends the agent to the start
                P[s, a, s2] += p; R[s, a] += p * (env.cliff_r if fell else env.step_r)  # probability and expected reward
    return P, R, end                                                                  # the whole MDP


def evaluate_exact(P, R, pi, gamma, end):               # V of policy pi (S x A probabilities) by solving the linear equations
    Ppi, Rpi = np.einsum("sa,sat->st", pi, P), (pi * R).sum(1)                        # the chain the policy makes; its expected reward
    k = ~end; V = np.zeros(len(R))                                                    # only states that can still act; ends are worth 0
    V[k] = np.linalg.solve(np.eye(k.sum()) - gamma * Ppi[np.ix_(k, k)], Rpi[k])       # (I - gamma P_pi) V = R_pi
    return V                                                                          # one value per state


def evaluate_iter(P, R, pi, gamma, tol=1e-8, max_sweeps=10 ** 6):  # V of pi by repeated Bellman backups; and how many sweeps
    V = np.zeros(len(R)); Rpi = (pi * R).sum(1); Ppi = np.einsum("sa,sat->st", pi, P)  # start from 0; the policy's chain
    for n in range(1, max_sweeps + 1):                                                # sweep after sweep
        V2 = Rpi + gamma * Ppi @ V; d = np.abs(V2 - V).max(); V = V2                  # one backup of every state at once
        if d < tol:                                                                   # no longer changing
            return V, n                                                               # the value and the sweeps it took
    return V, max_sweeps                                                              # gave up (did not settle)


def q_values(P, R, V, gamma):                           # Q[s, a] = R[s, a] + gamma * sum over s' of P[s, a, s'] V[s']
    return R + gamma * P @ V                                                          # (S, A, S) @ (S,) -> (S, A)


def greedy(Q):                                          # a deterministic policy as an S x A table: the best action gets 1
    pi = np.zeros_like(Q); pi[np.arange(len(Q)), Q.argmax(1)] = 1                     # ties: the first best action
    return pi                                                                         # one row per state


def value_iteration(P, R, gamma, end, tol=1e-8, max_sweeps=10 ** 5):  # Bellman optimality, swept until it settles
    V, hist = np.zeros(len(R)), []                                                    # start from 0; the largest change per sweep
    for _ in range(max_sweeps):                                                       # each sweep
        V2 = q_values(P, R, V, gamma).max(1); V2[end] = 0                             # best action's backup; ends stay 0
        hist.append(np.abs(V2 - V).max()); V = V2                                     # how much it moved
        if hist[-1] < tol:                                                            # settled
            break                                                                     # done
    return V, greedy(q_values(P, R, V, gamma)), hist                                  # optimal values, a greedy policy, the history


def policy_iteration(P, R, gamma, end, pi=None):        # evaluate exactly, act greedily, repeat until the policy stops changing
    pi = np.full(R.shape, 1 / R.shape[1]) if pi is None else pi                       # start from the random policy
    for n in range(1, 1000):                                                          # rounds
        V = evaluate_exact(P, R, pi, gamma, end); new = greedy(q_values(P, R, V, gamma))  # evaluate; improve
        if np.array_equal(new, pi):                                                   # no change: the policy is optimal
            return pi, V, n                                                           # policy, its value, rounds taken
        pi = new                                                                      # the improved policy
    return pi, V, n                                                                   # (not reached on these grids)


def hand_check():                                       # small cases worked out by hand
    env = d203.GridWorld(layout=("S.G",)); P, R, end = mdp_from_grid(env)            # a corridor: start, one open cell, goal
    print(f"corridor S . G: P {P.shape}, cells that end {np.flatnonzero(end).tolist()} (by hand: only the goal, cell 2)")
    V, pi, hist = value_iteration(P, R, 1.0, end)                                     # the best values
    print(f"best values, gamma 1: {V.tolist()} (by hand: two steps -2, one step -1, the goal 0); "
          f"actions {pi.argmax(1)[:2].tolist()} (1 = right); {len(hist)} sweeps")
    V9 = value_iteration(P, R, 0.9, end)[0]                                           # with a discount
    print(f"best values, gamma 0.9: {np.round(V9, 4).tolist()} (by hand: -1 + 0.9 x -1 = -1.9, -1, 0)")
    rnd = np.full(R.shape, 0.25); Vr = evaluate_exact(P, R, rnd, 1.0, end)            # the random policy
    print(f"random policy, gamma 1: {np.round(Vr, 6).tolist()} (by hand: V(S) = -1 + 3/4 V(S) + 1/4 V(.), "
          f"V(.) = -1 + 1/4 V(S) + 1/2 V(.), so V(.) = -8, V(S) = -12)")
    Vi, n = evaluate_iter(P, R, rnd, 1.0)                                             # the same, by sweeps
    print(f"the same by sweeps: {np.round(Vi, 6).tolist()} after {n} sweeps")
    pi2, V2, rounds = policy_iteration(P, R, 1.0, end)                                # evaluate, improve, repeat
    print(f"policy iteration: values {V2.tolist()} in {rounds} rounds")
    env = d203.GridWorld(slip=0.1); Ps, Rs, end = mdp_from_grid(env)                  # the slippery cliff walk
    print(f"slippery grid (slip 0.1), cell 25, action right: P(26) = {Ps[25, 1, 26]:.3f} (by hand 0.9 + 0.1 / 4 = 0.925), "
          f"P(36) = {Ps[25, 1, 36]:.3f} (by hand 0.1 / 4: a slip down falls)")
    print(f"  expected reward {Rs[25, 1]:.3f} (by hand 0.975 x -1 + 0.025 x -100 = -3.475); "
          f"every live row sums to 1: {np.allclose(Ps[~end].sum(2), 1)}")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
