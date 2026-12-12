"""
Day 216: Week 31 Capstone -- Learning the Rain Courier, Scored Against the Optimum

Day 215 built a game and solved it exactly: V*(start) = 1.2260, and the best
hand-written rule is worth 1.187. Today agents learn it from play alone,
never seeing the model, and each one's greedy plan is scored exactly with
Day 204's evaluate_exact. The score therefore has no noise: the only noise
is in the learning itself.

  1. the target, and how a plan is scored
  2. Q-learning with a fixed step size (Day 205's td_control, unchanged)
  3. Q-learning with a step size that shrinks with visits, 1 / n^p
  4. a model-based learner: count what happens, plan on the counts with
     value iteration, and treat untried moves optimistically
  5. the three side by side on stream R, by episodes and by steps
  6. what is still lost, and where: the exact gap to V* split by state

Settings are chosen on stream A (seeds [0, k]) and reported on stream R
(seeds [1, k]). Days 204, 205 and 215's exercises are imported. Every line
of code below carries its own comment, continuing Day 52's convention.
"""
import os                                              # os: paths
import sys                                             # sys: path, to import Week 30
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.ticker import NullFormatter              # hides the small tick labels of a log axis
from matplotlib.patches import FancyBboxPatch, Rectangle  # boxes for the diagram; cells for the map

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, os.path.join(HERE, "..", "week-30-reinforcement-learning-i"))  # Week 30's folder
import day204_exercise as d204                          # Day 204: value iteration, exact evaluation, greedy, q_values
import day205_exercise as d205                          # Day 205: td_control (Q-learning), eps_greedy
import day215_exercise as d215                          # Day 215: the Rain Courier and its model

GAMMA, T_LIMIT = d215.GAMMA, d215.T_LIMIT               # Day 215's discount and 200-step limit
CHECKS = (250, 500, 1000, 2000, 5000, 10_000, 20_000)   # when each learner's greedy plan is scored
N_A, N_R = 3, 10                                        # runs per setting on stream A; runs per chosen setting on stream R


# =============================================================================
# THE LEARNERS
# =============================================================================
def scorer(env):                                        # NEW: the exact value of a Q table's greedy plan from the start
    P, R, end = d215.courier_mdp(env)                                                 # the model: used only to score, never to learn
    return lambda Q: d204.evaluate_exact(P, R, d204.greedy(Q), GAMMA, end)[env.start]  # Day 204's exact evaluation


def q_fixed(env, alpha, eps, rng, score, checks=CHECKS):  # NEW: Day 205's Q-learning, run in pieces so it can be scored on the way
    Q, done, curve, steps = None, 0, [], [0]                                          # the table; episodes so far; scores; steps seen
    for c in checks:                                                                  # up to each check point
        Q, _, lens, _ = d205.td_control(env, c - done, alpha, GAMMA, eps, rng, method="q", Q=Q, max_steps=T_LIMIT)  # continue learning the same table
        done = c; steps.append(steps[-1] + lens.sum()); curve.append(score(Q))                         # how far; how much experience; the plan's value
    return Q, np.array(curve), np.array(steps[1:])                                    # final table; scores and steps at each check


def q_decay(env, power, eps, rng, score, checks=CHECKS):  # NEW: Q-learning whose step for (s, a) is 1 / n(s, a)^power
    Q, N = np.zeros((env.n_states, 5)), np.zeros((env.n_states, 5))                  # the table; visits of each pair
    curve, used, steps, ep = [], [], 0, 0                                             # scores; steps at each check; steps so far; episodes
    for c in checks:                                                                  # up to each check point
        for ep in range(ep, c):                                                       # one episode after another
            s = env.reset()                                                           # at the post office
            for t in range(T_LIMIT):                                                  # until it ends or time runs out
                a = d205.eps_greedy(Q[s], eps, rng); s2, r, over, _ = env.step(a); N[s, a] += 1  # act; count the pair
                target = r if over else r + GAMMA * Q[s2].max()                       # Q-learning's target
                Q[s, a] += (target - Q[s, a]) / N[s, a] ** power; s = s2              # a step that shrinks with visits
                if over:                                                              # delivered or ruined
                    break                                                             # the episode is over
            steps += t + 1                                                            # experience used
        ep = c; curve.append(score(Q)); used.append(steps)                            # the plan's value now
    return Q, np.array(curve), np.array(used)                                         # final table; scores and steps at each check


def model_based(env, eps, rng, score, optimism, m_min, replan=100, checks=CHECKS):  # NEW: count, plan on the counts, act greedily
    S = env.n_states; C, Rsum = np.zeros((S, 5, S)), np.zeros((S, 5))                 # transition counts; reward totals
    end = np.zeros(S, bool); end[env.end] = True                                      # the end state
    Q, curve, used, steps, ep = np.zeros((S, 5)), [], [], 0, 0                        # the plan's Q; scores; steps at each check; steps; episodes
    for c in checks:                                                                  # up to each check point
        for ep in range(ep, c):                                                       # one episode after another
            s = env.reset()                                                           # at the post office
            for t in range(T_LIMIT):                                                  # until it ends or time runs out
                a = d205.eps_greedy(Q[s], eps, rng); s2, r, over, _ = env.step(a)     # act on the current plan
                C[s, a, s2] += 1; Rsum[s, a] += r; s = s2                             # count what happened
                if over:                                                              # delivered or ruined
                    break                                                             # the episode is over
            steps += t + 1                                                            # experience used
            if (ep + 1) % (replan if ep < 2000 else 5 * replan) == 0:                 # every `replan` episodes, less often after 2,000
                Q = plan(C, Rsum, end, env.end, optimism, m_min)                      # a new plan from the counts
        ep = c; Q = plan(C, Rsum, end, env.end, optimism, m_min); curve.append(score(Q)); used.append(steps)  # plan on everything seen; score it
    return Q, np.array(curve), np.array(used)                                         # final plan's Q; scores and steps at each check


def plan(C, Rsum, end, end_state, optimism, m_min):     # NEW: the learned model, solved with Day 204's value iteration
    n = C.sum(2); known = n >= m_min                                                  # how often each pair was tried; trusted?
    Ph = np.where(known[..., None], C / np.maximum(n, 1)[..., None], 0.0)              # estimated chances, for trusted pairs
    Rh = np.where(known, Rsum / np.maximum(n, 1), optimism)                           # estimated rewards; untried: `optimism`
    Ph[~known, end_state] = 1.0                                                       # an untried pair is imagined to end the game
    V, _, _ = d204.value_iteration(Ph, Rh, GAMMA, end)                                # solved
    return d204.q_values(Ph, Rh, V, GAMMA)                                            # its Q values: the plan acts on their argmax


def loss_by_state(P, R, end, act, start):              # NEW: V*(start) - V_pi(start), split exactly over the states pi visits
    V, _, _ = d204.value_iteration(P, R, GAMMA, end); Qs = d204.q_values(P, R, V, GAMMA)  # the optimum's values
    S = len(act); Pp = P[np.arange(S), act]                                           # pi's transition matrix
    Pp[end] = 0                                                                       # nothing follows the end
    d = np.linalg.solve(np.eye(S) - GAMMA * Pp.T, np.eye(S)[start])                   # discounted visits from the start
    gap = V - Qs[np.arange(S), act]                                                   # what pi's action gives up, in each state
    return d * gap, d                                                                 # each state's share of the loss; visits


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def fmt(c):                                             # a curve of scores, printed
    return " ".join(f"{x:7.3f}" for x in c)                                           # one column per check point


def demo_target():                                      # section 1
    head("1. The target: Day 215's optimum, and how a learner's plan is scored")      # banner
    env = d215.RainCourier(); P, R, end = d215.courier_mdp(env); score = scorer(env)  # the game; its model; the scorer
    V, pi, _ = d204.value_iteration(P, R, GAMMA, end); Qs = d204.q_values(P, R, V, GAMMA)  # the optimum
    print(f"V*(start) = {V[env.start]:.4f}; the optimum's own Q table scored: {score(Qs):.4f}; an all-zero table "
          f"(argmax picks 'up' everywhere): {score(np.zeros((env.n_states, 5))):.3f}")
    rule = d204.evaluate_exact(P, R, _shelter_rule(env), GAMMA, end)[env.start]       # Day 215's best rule, valued exactly
    print(f"Day 215's best hand-written rule, 'street, shelter in rain': {rule:.4f}")
    print("scores are checked after " + ", ".join(f"{c:,}" for c in CHECKS) + f" episodes (each cut at {T_LIMIT} steps); the model is used only to score")
    return env, P, R, end, V, rule                                                    # for later sections


def _shelter_rule(env):                                 # Day 215's best rule, as a probability table
    S = env.n_states; pi = np.zeros((S, 5))                                           # one row per state
    for s in range(S - 1):                                                            # every live state
        cell, wet, rain = env.decode(s); r, c = env.cells[cell]                       # where, and the weather
        pi[s, 4 if (rain and env.grid[r, c] in "=P" and r == 0) else 1] = 1           # wait under cover in rain, else right
    pi[S - 1, 0] = 1                                                                  # the end state: any action
    return pi                                                                         # the table


def choose(name, settings, run):                        # run every setting N_A times on stream A; keep the best mean final score
    print(f"{name}: settings tried on stream A ({N_A} runs each; value of the greedy plan after each check point)")
    best = None                                                                       # the best so far
    for st in settings:                                                               # every setting
        t0 = time.time(); fins = []                                                   # timer; final scores
        for k in range(N_A):                                                          # runs on stream A
            env = d215.RainCourier(seed=[0, k]); _, curve, _ = run(env, st, np.random.RandomState([0, k, 1]), scorer(env))  # learn
            fins.append(curve[-1])                                                    # the final plan's value
        m = np.mean(fins); print(f"   {st}: final {' '.join(f'{x:7.3f}' for x in fins)}; mean {m:7.3f} ({time.time() - t0:.0f} s)")  # the mean, printed
        best = (m, st) if best is None or m > best[0] else best                       # the higher mean wins
    print(f"   chosen: {best[1]}")                                                    # the setting to report
    return best[1]                                                                    # its settings


def report(name, st, run):                              # the chosen setting, N_R runs on stream R
    curves, steps = [], []                                                            # scores per run; experience per run
    for k in range(N_R):                                                              # runs on stream R
        env = d215.RainCourier(seed=[1, k]); Q, curve, n = run(env, st, np.random.RandomState([1, k, 1]), scorer(env))  # learn
        curves.append(curve); steps.append(n)                                         # kept
    C, N = np.array(curves), np.array(steps)                                          # runs x check points: scores; steps used
    print(f"{name} {st} on stream R, {N_R} runs: median by check point {fmt(np.median(C, 0))}")
    print(f"   final: mean {C[:, -1].mean():.4f} (standard error {C[:, -1].std(ddof=1) / np.sqrt(N_R):.4f}), worst "
          f"{C[:, -1].min():.3f}, best {C[:, -1].max():.4f}; {N[:, -1].mean():,.0f} steps of experience a run")
    return C, Q, N                                                                    # every curve; the last run's table; steps


def demo_learners(V, rule):                             # sections 2-4
    out = {}                                                                          # name -> (setting, curves, last Q)
    runs = {"Q-learning, fixed step": (lambda env, st, rng, sc: q_fixed(env, st[0], st[1], rng, sc),  # run(env, setting, rng, scorer)
                                       [(a, e) for a in (0.05, 0.1, 0.3) for e in (0.05, 0.1, 0.2)], "(alpha, epsilon)"),  # 9 settings
            "Q-learning, step 1/n^p": (lambda env, st, rng, sc: q_decay(env, st[0], st[1], rng, sc),
                                       [(p, e) for p in (0.6, 0.8, 1.0) for e in (0.1, 0.2)], "(p, epsilon)"),  # 6 settings
            "model-based": (lambda env, st, rng, sc: model_based(env, st[2], rng, sc, st[0], st[1]),
                            [(o, m, e) for o in (0.0, 19.0) for m in (1, 5) for e in (0.0, 0.1)], "(optimism, m_min, epsilon)")}  # 8 settings
    for i, (name, (run, settings, what)) in enumerate(runs.items()):                  # the three learners
        head(f"{i + 2}. {name}: settings {what}")                                     # banner
        st = choose(name, settings, run); C, Q, N = report(name, st, run)               # chosen on A; reported on R
        print(f"   final against the target: {np.mean(C[:, -1] >= rule):.0%} of runs beat the best rule ({rule:.3f}); "
              f"median gap to V* {V - np.median(C[:, -1]):.4f}")
        out[name] = (st, C, Q, N)                                                     # kept
    return out                                                                        # all three


def demo_compare(out, V, rule):                         # section 5
    head("5. Side by side on stream R (medians of 10 runs): by episodes, and by steps of experience")  # banner
    print(f"{'value after episodes:':26s}" + "".join(f"{c:>10,}" for c in CHECKS))      # the column heads
    for name, (st, C, _, _) in out.items():                                           # each learner
        print(f"{name:26s}" + "".join(f"{x:10.3f}" for x in np.median(C, 0)))         # its median curve
    print("steps of experience used by then:")                                        # the same check points, in steps
    for name, (st, _, _, N) in out.items():                                           # each learner
        print(f"{name:26s}" + "".join(f"{x:10,.0f}" for x in np.median(N, 0)))        # its median steps
    for name, (st, C, _, N) in out.items():                                           # first check where the median beats the rule
        med, n = np.median(C, 0), np.median(N, 0); hit = np.flatnonzero(med > rule)   # medians; check points above the rule
        print(f"{name}: " + (f"the median first beats the best rule at the {CHECKS[hit[0]]:,}-episode check ({med[hit[0]]:.4f} against {rule:.4f}), "
                             f"{n[hit[0]]:,.0f} steps" if len(hit) else "the median never beats the best rule"))


def demo_where(out, P, R, end, start, env):             # section 6
    head("6. What is still lost, and where: V*(start) - V(start) split over states, for each learner's last run on R")  # banner
    rows = {}                                                                         # name -> loss per state
    V, _, _ = d204.value_iteration(P, R, GAMMA, end); best = d204.q_values(P, R, V, GAMMA).argmax(1)  # the optimum and its actions
    shown = lambda s, a: "o" if env.move(env.decode(s)[0], a) == env.decode(s)[0] else "^>v<o"[a]  # an action as drawn on Day 215's maps
    for name, (st, C, Q, _) in out.items():                                              # each learner's last table
        act = Q.argmax(1); loss, d = loss_by_state(P, R, end, act, start)             # its plan; the loss, state by state
        v = d204.evaluate_exact(P, R, d204.greedy(Q), GAMMA, end)[start]              # the plan's value
        top = np.argsort(-loss)[:3]                                                   # the three costliest states
        desc = "; ".join(f"cell {env.cells[env.decode(s)[0]]}, soaked {env.decode(s)[1]}, {'rain' if env.decode(s)[2] else 'dry'}: "  # described
                         f"{shown(s, act[s])} not {shown(s, best[s])}, loss {loss[s]:.4f}" for s in top if loss[s] > 1e-9)  # described
        n_wrong = int(np.sum((loss > 1e-9)))                                          # states where it gives something up
        print(f"{name}: gap {V[start] - v:.4f} = sum over states {loss.sum():.4f} (difference {abs(V[start] - v - loss.sum()):.1e}); "
              f"{n_wrong} states cost something; costliest: {desc or 'none'}")
        rows[name] = loss                                                             # kept
    return rows                                                                       # for the figure


def plot_results(out, V, rule, rows, env):              # six panels
    fig = plt.figure(figsize=(17, 8.6)); gs = fig.add_gridspec(2, 3, height_ratios=(1.9, 1))  # canvas: charts above, maps below
    for j, what in enumerate(("episodes", "steps")):                                  # 1-2: learning curves, two clocks
        ax = fig.add_subplot(gs[0, j])                                                # the panel
        for i, (name, (st, C, _, N)) in enumerate(out.items()):                       # each learner
            x = CHECKS if what == "episodes" else np.median(N, 0)                     # episodes, or steps used
            ax.plot(x, np.median(C, 0), "o-", color=f"C{i}", label=name)              # median
            ax.fill_between(x, np.percentile(C, 10, 0), np.percentile(C, 90, 0), color=f"C{i}", alpha=0.15)  # 10th-90th percentile
        ax.axhline(V, color="k", ls="--", lw=1, label=f"V* = {V:.3f}"); ax.axhline(rule, color="grey", ls=":", lw=1.2, label=f"best rule {rule:.3f}")  # targets
        ax.set_xscale("log"); ax.set_xlim(CHECKS[0] if j == 0 else 8_000); ax.set_ylim(0, 1.35); ax.set_xlabel(f"{what} of experience"); ax.set_ylabel("exact value of the greedy plan")  # axes
        ax.xaxis.set_minor_formatter(NullFormatter())                                 # no small labels between the powers of ten
        if j:                                                                         # the second panel has room on its left
            ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(0.0, 0.35))      # one legend for both
        ax.set_title(f"{j + 1}. By {what} (stream R: median, 10th-90th percentile)", fontsize=10)  # title
    ax = fig.add_subplot(gs[0, 2])                                                    # 3: every final score
    for i, (name, (st, C, _, _)) in enumerate(out.items()):                           # each learner
        ax.plot(np.full(len(C), i) + np.linspace(-0.15, 0.15, len(C)), C[:, -1], "o", color=f"C{i}")  # its runs
    ax.axhline(V, color="k", ls="--", lw=1); ax.axhline(rule, color="grey", ls=":", lw=1.2)  # targets
    ax.set_xticks(range(len(out))); ax.set_xticklabels([n.replace(", ", ",\n") for n in out], fontsize=8)  # labels
    ax.set_ylabel(f"value after {CHECKS[-1]:,} episodes"); ax.set_title("3. Every run's final plan (stream R)", fontsize=10)  # labels
    colours = {".": "#DCEBFA", "=": "#C9C9C9", "#": "#5A5A5A", "P": "#F6D7A7", "H": "#B9E4C9"}  # cell colours
    for j, name in enumerate(rows):                                                   # 4-6: where the loss is, for each learner
        ax = fig.add_subplot(gs[1, j]); cell_loss = np.zeros(len(env.cells))                          # the panel; loss summed per cell
        for s in range(env.n_states - 1):                                             # every live state
            cell_loss[env.decode(s)[0]] += rows[name][s]                              # added to its cell
        for r in range(env.H):                                                        # each row
            for c in range(env.W):                                                    # each column
                ax.add_patch(Rectangle((c, env.H - 1 - r), 1, 1, fc=colours[d215.TOWN[r][c]], ec="w"))  # the cell
                if (r, c) in env.index and cell_loss[env.index[(r, c)]] > 5e-5:        # a cell where something is lost
                    ax.text(c + 0.5, env.H - 0.5 - r, f"{cell_loss[env.index[(r, c)]] * 1000:.1f}", ha="center", va="center", fontsize=8)  # in thousandths
        ax.set_xlim(0, env.W); ax.set_ylim(0, env.H); ax.set_aspect("equal"); ax.axis("off")  # the frame
        ax.set_title(f"{j + 4}. {name}: loss by cell x 1000 (last run, total {rows[name].sum():.4f})", fontsize=9)  # title
    fig.suptitle("Day 216: learning the Rain Courier, scored exactly against the optimum", fontsize=12)  # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "courier_agents_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # the three learners
    fig, ax = plt.subplots(figsize=(12, 5)); ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.axis("off")  # canvas

    def box(x, y, w, h, t, c):                          # a labelled box centred at (x, y)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=c, ec="k"))  # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9.5)                      # its label

    box(2.0, 2.6, 3.0, 1.2, "the Rain Courier\n(reset, step: the model\nis hidden from the learner)", "#E1F5EE")  # the game
    box(7.2, 4.1, 4.6, 0.9, "Q-learning, fixed step: Q += alpha (target - Q)", "#E6F1FB")  # learner 1
    box(7.2, 2.6, 4.6, 0.9, "Q-learning, step 1 / n(s, a)^p", "#FFF3D6")              # learner 2
    box(7.2, 1.1, 4.6, 0.9, "model-based: count, then plan with value iteration\n(untried moves imagined to pay `optimism`)", "#F4EEFC")  # learner 3
    box(10.9, 2.6, 1.8, 1.2, "score: exact\nvalue of the\ngreedy plan", "#FDE7E7")    # the score
    for y in (4.1, 2.6, 1.1):                                                         # each learner
        ax.annotate("", (4.85, y), (3.55, 2.6), arrowprops=dict(arrowstyle="<->"))    # experience flows both ways
        ax.annotate("", (9.95, 2.6), (9.55, y), arrowprops=dict(arrowstyle="->"))     # its plan, scored
    ax.text(6, 0.15, "Day 204's evaluate_exact scores each plan with the hidden model: no noise in the score", ha="center", fontsize=10)  # the point
    fig.savefig(os.path.join(HERE, "courier_agents_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    env, P, R, end, V, rule = demo_target()                                           # section 1
    out = demo_learners(V[env.start], rule)                                           # sections 2-4
    demo_compare(out, V[env.start], rule)                                             # section 5
    rows = demo_where(out, P, R, end, env.start, env)                                 # section 6
    plot_results(out, V[env.start], rule, rows, env); draw_diagram()                  # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
