"""
Day 204: Markov Decision Processes -- Solving the Grid Exactly

Day 203's agents only acted. Today the cliff walk is written down
completely, as a MARKOV DECISION PROCESS (MDP): for every state and
action, the probability of each next state and the expected reward.
With the whole model in hand there is nothing to learn by trial: the
value of any policy, and the best policy, can be COMPUTED.

  1. the MDP of the grid: a table P[s, a, s'] and R[s, a] built from the
     environment's own rules, then checked against the simulator
  2. policy evaluation: the value of a policy, by solving linear
     equations and by repeated sweeps; the random agent's exact value
     against Day 203's average of 100 episodes
  3. value iteration: the Bellman optimality equation, swept until it
     stops changing; the best route
  4. policy iteration: evaluate, improve, repeat; how many rounds
  5. the slippery grid: the best policy when 1 move in 10 is random,
     checked by simulation on stream R, and how it changes with the slip

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 29 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import re                                              # re: a number from Day 203's run output
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.patches import FancyBboxPatch          # rounded boxes for the diagram

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # this week's parts
with contextlib.redirect_stdout(io.StringIO()):         # the imported script would print nothing, but stay safe
    import day203_exercise as d203                      # Day 203: GridWorld, CLIFF, run_episode, discounted_returns
A_SEED, R_SEED = 0, 1                                   # the stream of episodes for choices (A) and the one for reports (R)


# =============================================================================
# THE PARTS (copied unchanged into day204_exercise.py)
# =============================================================================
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


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def arrows(env, pi, end):                               # the policy as text: one arrow per open cell
    g = env.grid.copy()                                                               # the layout
    for s in np.flatnonzero(~end):                                                    # every state that acts
        r, c = divmod(s, env.W); g[r, c] = d203.ARROWS[pi[s].argmax()]                # its action
    return ["   " + "".join(row) for row in g]                                        # one string per row


def table_policy(pi):                                   # an S x A table as a policy for run_episode
    return lambda s, rng: int(pi[s].argmax())                                         # deterministic


def demo_model():                                       # section 1
    head("1. The MDP of the cliff walk, built from the environment's rules")         # banner
    env = d203.GridWorld(); P, R, end = mdp_from_grid(env)                            # the deterministic grid
    print(f"P: {P.shape} (state, action, next state); R: {R.shape}; states that end: {int(end.sum())} (the goal and 10 cliff cells)")
    k = ~end; print(f"every row of P sums to 1: {np.allclose(P[k].sum(2), 1)}; largest error {np.abs(P[k].sum(2) - 1).max():.1e}")  # rows of live states must each add to 1
    s = env.start; print(f"from the start, action right: next state {P[s, 1].argmax()} with probability {P[s, 1].max():.2f}, "  # one row of P: the start, pushed right
                         f"expected reward {R[s, 1]:.0f} (over the edge and back)")
    slip = d203.GridWorld(slip=0.1, seed=A_SEED); Ps, Rs, _ = mdp_from_grid(slip)    # the slippery grid
    s = 25; print(f"slippery grid (slip 0.1), cell 25 (row 2, column 1), action right: "  # one row of the slippery P
                  + ", ".join(f"{t} {Ps[s, 1, t]:.3f}" for t in np.flatnonzero(Ps[s, 1])) + f"; expected reward {Rs[s, 1]:.2f}")  # every reachable next cell, its chance
    counts, n = np.zeros(48), 100000                                                  # the simulator, asked the same question
    for _ in range(n):                                                                # 100,000 times
        slip.s = s; counts[slip.step(1)[0]] += 1                                      # one step right from cell 25
    print(f"the simulator, {n:,} steps right from cell 25: " + ", ".join(f"{t} {counts[t] / n:.3f}" for t in np.flatnonzero(counts))
          + f"; largest gap to P {np.abs(counts / n - Ps[s, 1]).max():.4f}")
    return P, R, end, Ps, Rs                                                          # for the next sections


def demo_evaluate(P, R, end):                           # section 2
    head("2. Policy evaluation: the value of a policy")                              # banner
    env = d203.GridWorld(); rnd = np.full(R.shape, 0.25)                              # the random policy: each move 1 in 4
    t0 = time.time(); V = evaluate_exact(P, R, rnd, 1.0, end); t1 = time.time() - t0  # exactly, gamma 1
    d = open(os.path.join(HERE, "day203_run_output.txt"), encoding="utf-8").read()    # Day 203's printed results
    mc = float(re.search(r"random policy, 100 episodes: return mean ([0-9,-]+)", d).group(1).replace(",", ""))  # its average
    print(f"random policy, gamma 1: exact value of the start {V[env.start]:,.1f} ({t1 * 1000:.1f} ms, one linear solve); "
          f"Day 203's average of 100 episodes {mc:,.0f}")
    rng = np.random.RandomState(R_SEED); G = [d203.run_episode(env, lambda s, r: r.randint(4), rng)["rewards"].sum() for _ in range(2000)]  # more episodes
    G = np.array(G); se = G.std() / np.sqrt(len(G))                                   # their mean and its standard error
    print(f"2,000 more random episodes (stream R): mean {G.mean():,.0f}, standard error {se:,.0f}; "
          f"exact value {(G.mean() - V[env.start]) / se:+.2f} standard errors away")
    se100 = G.std() / np.sqrt(100)                                                    # the standard error an average of 100 has
    print(f"an average of 100 episodes has a standard error of about {se100:,.0f}: Day 203's {mc:,.0f} was "
          f"{(mc - V[env.start]) / se100:+.2f} of them from the exact value")
    edge = rnd.copy(); s = env.start                                                  # the edge route as a table (off the route: random)...
    for a in [0] + [1] * 11 + [2]:                                                    # ...then right along row 2, then down
        edge[s] = np.eye(4)[a]; s = env.move(s, a)                                    # each cell of the route
    print(f"edge route, gamma 1: exact value of the start {evaluate_exact(P, R, edge, 1.0, end)[env.start]:.1f} (Day 203: -13)")
    out = {}                                                                          # gamma -> sweeps
    for g in (0.5, 0.9, 0.99):                                                        # three discounts
        Vi, n = evaluate_iter(P, R, rnd, g); Ve = evaluate_exact(P, R, rnd, g, end); out[g] = n  # sweeps against the solve
        print(f"random policy, gamma {g:4}: {n:5,d} sweeps to settle; largest gap to the exact solve {np.abs(Vi - Ve).max():.1e}; "
              f"value of the start {Ve[env.start]:,.2f}")
    return V, G, out                                                                  # for the figure


def demo_vi(P, R, end):                                 # section 3
    head("3. Value iteration on the cliff walk (gamma 1)")                           # banner
    env = d203.GridWorld(); t0 = time.time(); V, pi, hist = value_iteration(P, R, 1.0, end)  # solved
    print(f"{len(hist)} sweeps, {(time.time() - t0) * 1000:.1f} ms; best value of the start {V[env.start]:.1f}")
    print(f"largest change per sweep: {sorted(set(np.round(hist, 6).tolist()), reverse=True)} "  # what the sweeps changed
          f"({int(np.sum(np.array(hist) == 1))} sweeps of exactly 1, then {hist[-1]:.0f}); farthest cell from the goal: {-V.min():.0f} steps")
    for line in arrows(env, pi, end):                                                 # the best policy, drawn
        print(line)                                                                   # one row a line
    Q = q_values(P, R, V, 1.0); res = np.abs(Q.max(1) - V)[~end].max()                # the Bellman optimality equation, checked
    print(f"Bellman check: largest |max_a Q(s, a) - V(s)| = {res:.1e}")
    ep = d203.run_episode(env, table_policy(pi), np.random.RandomState(0))            # the policy walked in the simulator
    print(f"walked in the simulator: {len(ep['rewards'])} steps, return {ep['rewards'].sum():.0f}")
    return V, pi, hist                                                                # for the figure


def demo_pi(P, R, end, V_vi):                           # section 4
    head("4. Policy iteration (gamma 1), starting from the random policy")           # banner
    t0 = time.time(); pi, V, n = policy_iteration(P, R, 1.0, end)                     # solved
    print(f"{n} rounds of evaluate-then-improve ({(time.time() - t0) * 1000:.1f} ms); value of the start {V[36]:.1f}; "
          f"largest gap to value iteration's values {np.abs(V - V_vi).max():.1e}")
    return pi                                                                         # for the figure


def demo_slip(gammas=(1.0, 0.9)):                       # section 5
    head("5. The slippery grid: the best policy when moves go astray")               # banner
    res = {}                                                                          # (slip, gamma) -> (V, pi)
    for slip in (0.0, 0.05, 0.1, 0.2):                                                # four slip levels
        env = d203.GridWorld(slip=slip); P, R, end = mdp_from_grid(env)               # its MDP
        for g in gammas:                                                              # two discounts
            V, pi, hist = value_iteration(P, R, g, end); res[(slip, g)] = (V, pi, end, env)  # solved
            row = min(divmod(s, env.W)[0] for s in _route(env, pi))                   # the highest row the best route climbs to
            print(f"slip {slip:4}, gamma {g}: value of the start {V[env.start]:8.2f}; the route climbs to row {row} "
                  f"({3 - row} above the cliff); {len(hist)} sweeps")
    V, pi, end, env = res[(0.1, 1.0)]                                                 # the slip-0.1 grid
    print("best policy, slip 0.1, gamma 1:")                                          # drawn
    for line in arrows(env, pi, end):                                                 # arrows
        print(line)                                                                   # one row a line
    sim = d203.GridWorld(slip=0.1, seed=R_SEED); rng = np.random.RandomState(R_SEED)  # stream R
    G = np.array([d203.run_episode(sim, table_policy(pi), rng)["rewards"].sum() for _ in range(10000)])  # 10,000 episodes
    print(f"simulated on stream R, 10,000 episodes: mean return {G.mean():.2f} (standard error {G.std() / np.sqrt(len(G)):.2f}); "
          f"computed value {V[env.start]:.2f}")
    d = open(os.path.join(HERE, "day203_run_output.txt"), encoding="utf-8").read()    # Day 203's two routes on this grid
    e, s = (float(re.search(rf"{k} route, 1,000 episodes: mean return ([0-9.-]+)", d).group(1)) for k in ("edge", "safe"))  # Day 203's slippery-route results, read from its output
    print(f"Day 203's hand-written routes on the slippery grid: edge {e}, safe {s}")
    return res, G                                                                     # for the figure


def _route(env, pi):                                    # the cells the greedy policy visits from the start, without slips
    s, seen = env.start, []                                                           # walk from the start
    while env.grid.flat[s] != "G" and s not in seen:                                  # until the goal (or a loop)
        seen.append(s); s2 = env.move(s, int(pi[s].argmax()))                         # one intended move
        s = env.start if env.grid.flat[s2] == "C" else s2                             # a fall goes back to the start
    return seen                                                                       # the route's cells


def plot_results(env, V_vi, pi_vi, hist, V_rnd, G_rnd, sweeps, res, G_slip):  # six panels
    fig = plt.figure(figsize=(17, 9.6))                                               # the canvas

    def value_panel(k, V, pi, end, title):              # a value map with the policy's arrows
        ax = fig.add_subplot(2, 3, k); M = np.where(end, np.nan, V).reshape(env.H, env.W)  # ends blank
        im = ax.imshow(M, cmap="viridis"); fig.colorbar(im, ax=ax, fraction=0.025)   # the values
        for s in np.flatnonzero(~end):                                                # each state that acts
            r, c = divmod(s, env.W); dr, dc = d203.MOVES[pi[s].argmax()] * 0.3        # its action as a short arrow
            ax.arrow(c - dc / 2, r - dr / 2, dc, dr, head_width=0.18, color="w", length_includes_head=True)  # drawn
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10)        # no ticks; title

    value_panel(1, V_vi, pi_vi, res[(0.0, 1.0)][2], f"1. Best values and policy, no slip (start {V_vi[36]:.0f})")  # panel 1
    V, pi, end, _ = res[(0.1, 1.0)]; value_panel(2, V, pi, end, f"2. Slip 0.1: the route moves away (start {V[36]:.1f})")  # panel 2
    ax = fig.add_subplot(2, 3, 3); ax.semilogy(np.maximum(hist, 1e-12), "o-", ms=3)  # 3: value iteration's convergence
    ax.set_xlabel("sweep"); ax.set_ylabel("largest change in V"); ax.set_title("3. Value iteration settles (no slip, gamma 1)", fontsize=10)  # labels for panel 3
    ax.text(len(hist) - 1.5, 1e-12, "a change of 0, drawn at 1e-12", va="center", ha="right", fontsize=8)  # log scale has no 0
    ax = fig.add_subplot(2, 3, 4); m = np.cumsum(G_rnd) / np.arange(1, len(G_rnd) + 1)  # 4: random policy, simulated against exact
    ax.plot(np.arange(1, len(m) + 1), m / 1000, label="running mean of simulated returns"); ax.axhline(V_rnd[36] / 1000, color="C3", label="exact value")  # simulated mean vs exact value
    ax.set_xscale("log"); ax.set_xlabel("episodes"); ax.set_ylabel("return from the start (thousands)"); ax.legend(fontsize=8)  # log scale: early episodes spread out
    ax.set_title("4. The random policy: simulation approaches the exact value", fontsize=10)  # title of panel 4
    ax = fig.add_subplot(2, 3, 5); slips = [0.0, 0.05, 0.1, 0.2]                      # 5: value of the start against the slip
    for g, col in ((1.0, "C0"), (0.9, "C1")):                                         # two discounts
        ax.plot(slips, [res[(s, g)][0][36] for s in slips], "o-", color=col, label=f"gamma {g}")  # values
    ax.errorbar([0.1], [G_slip.mean()], yerr=[2 * G_slip.std() / np.sqrt(len(G_slip))], fmt="s", color="k", label="simulated on R (slip 0.1)")  # simulation, with +-2 standard errors
    ax.set_xlabel("slip (share of random moves)"); ax.set_ylabel("best value of the start"); ax.legend(fontsize=8)  # labels for panel 5
    ax.set_title("5. The slippier, the worse the best you can do", fontsize=10)  # title of panel 5
    ax = fig.add_subplot(2, 3, 6); gs = list(sweeps)                                  # 6: sweeps to evaluate against gamma
    ax.bar([str(g) for g in gs], [sweeps[g] for g in gs], color="C2")                 # bars
    for i, g in enumerate(gs):                                                        # each bar
        ax.text(i, sweeps[g], f"{sweeps[g]:,}", ha="center", va="bottom", fontsize=9)  # its count
    ax.set_yscale("log"); ax.set_xlabel("gamma"); ax.set_ylabel("sweeps to settle (random policy)")  # log scale: 31 to 2,034 sweeps
    ax.set_title("6. Iterative evaluation: the longer the horizon, the more sweeps", fontsize=10)  # title of panel 6
    fig.suptitle("Day 204: the cliff walk as an MDP, solved exactly", fontsize=12)    # title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "mdp_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # one Bellman backup
    fig, ax = plt.subplots(figsize=(12, 5)); ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.axis("off")  # canvas

    def box(x, y, w, h, t, c):                          # a labelled box centred at (x, y)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=c, ec="k"))  # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9.5)                      # its label

    box(1.6, 2.5, 2.4, 1.0, "state s\nV(s) = ?", "#E6F1FB")                           # the state being backed up
    for k, (y, a) in enumerate(((4.0, "action 1"), (2.5, "action 2"), (1.0, "action 3"))):  # three actions
        box(4.9, y, 2.0, 0.7, a, "#FFF3D6"); ax.annotate("", (3.85, y), (2.85, 2.5), arrowprops=dict(arrowstyle="->"))  # s -> a
    for y, t in ((4.4, "s'1: P(s'1|s,a) = 0.925"), (3.6, "s'2: P = 0.025, ..."), (2.5, "..."), (1.0, "...")):  # outcomes
        box(9.0, y, 3.4, 0.55, t, "#E1F5EE"); ax.annotate("", (7.25, y), (5.95, 4.0 if y > 3 else y), arrowprops=dict(arrowstyle="->"))  # a -> s'
    ax.text(6, 0.1, "V(s) = max over a of [ R(s, a) + gamma * sum over s' of P(s'|s, a) V(s') ]   (value iteration)",  # the Bellman optimality equation
            ha="center", fontsize=10)                                                 # the update
    fig.savefig(os.path.join(HERE, "mdp_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    P, R, end, Ps, Rs = demo_model()                                                  # section 1
    V_rnd, G_rnd, sweeps = demo_evaluate(P, R, end)                                   # section 2
    V_vi, pi_vi, hist = demo_vi(P, R, end)                                            # section 3
    demo_pi(P, R, end, V_vi)                                                          # section 4
    res, G_slip = demo_slip()                                                         # section 5
    plot_results(d203.GridWorld(), V_vi, pi_vi, hist, V_rnd, G_rnd, sweeps, res, G_slip); draw_diagram()  # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
