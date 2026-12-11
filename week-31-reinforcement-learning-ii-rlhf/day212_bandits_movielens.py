"""
Day 212: Bandits at Work -- Choosing Which Film to Recommend, on Real Ratings

A site shows each visitor one film from a shortlist and records whether the
visitor liked it. Which film should it show? Showing the film that has done
best so far earns the most today; showing others finds out whether one of
them is better. That is Day 209's bandit problem, with real data.

The shortlist is MovieLens 100K's 50 most-rated films (Week 23's data, on
disk, nothing downloaded). A visitor's reaction to a film is drawn from
that film's real ratings: liked if 4 or 5 stars. So every film's true like
rate is known exactly, and regret can be counted exactly.

  1. the films, their real like rates, and the simulator checked
  2. epsilon-greedy, UCB and THOMPSON SAMPLING (new today): settings chosen
     on stream A, 10 runs of 20,000 visitors reported on stream R
  3. delayed feedback: the counts updated only every 100 or 1,000 visitors,
     as a real system that retrains in batches would
  4. personalisation: does each group of visitors (sex x age) have its own
     best film? Checked on held-out ratings, then one bandit per group
     against one for everybody

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import contextlib                                      # contextlib: redirect_stdout, to keep an imported script quiet
import io                                              # io: StringIO, where that output goes
import os                                              # os: paths
import sys                                             # sys: the import path
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.patches import FancyBboxPatch          # rounded boxes for the diagram

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, os.path.join(HERE, "..", "week-23-recommender-systems"))  # Week 23's parts
with contextlib.redirect_stdout(io.StringIO()):         # Day 154's exercise prints its hand checks when imported
    import day154_exercise as d154                      # Day 154: load_movielens, load_items, DATA (MovieLens 100K on disk)
T_VISITORS = 20_000                                     # visitors per run


# =============================================================================
# THE PARTS (copied unchanged into day212_exercise.py)
# =============================================================================
def load_users(folder=d154.DATA):                       # every user's age and sex, from u.user
    rows = [ln.split("|") for ln in open(os.path.join(folder, "ml-100k", "u.user"), encoding="latin-1").read().strip().split("\n")]  # id|age|sex|job|zip
    return np.array([int(r[1]) for r in rows]), np.array([r[2] for r in rows])        # ages; 'M' or 'F'


def film_arms(k=50):                                    # the k most-rated films: ids, and each rating as (user, liked?)
    u, i, r, _ = d154.load_movielens()                                                # 100,000 ratings
    ids = np.argsort(-np.bincount(i), kind="stable")[:k]                              # most-rated first (ties by id)
    return ids, [(u[i == f], (r[i == f] >= 4).astype(float)) for f in ids]            # per film: who rated it, and liked it or not


def choose(method, param, n, s, rng):                   # one pick from counts n (shown) and s (liked); ties at random
    with np.errstate(divide="ignore", invalid="ignore"):                              # 0 shows: handled on purpose
        if method == "thompson":                                                      # Thompson sampling: a plausible rate per film...
            score = rng.beta(1 + s, 1 + n - s)                                        # ...drawn from its Beta posterior (uniform prior)
        elif method == "ucb":                                                         # the average plus a bonus for few shows
            score = np.where(n == 0, np.inf, s / n + param * np.sqrt(np.log(n.sum() + 1) / n))  # untried films first
        else:                                                                         # epsilon-greedy
            if rng.rand() < param:                                                    # explore
                return rng.randint(len(n))                                            # any film
            score = np.where(n == 0, np.inf, s / n)                                   # the best average so far (untried first)
    top = np.flatnonzero(score == score.max()); return top[rng.randint(len(top))]     # ties broken at random


def recommend(likes, method, param, seed, T=T_VISITORS, batch=1, share=None, personal=False, judge=None):  # one stream of visitors
    G, K = len(likes), len(likes[0]); mu = np.array([[x.mean() for x in g] for g in likes])  # groups; films; the simulator's like rates
    mu = mu if judge is None else judge                                               # regret judged by these rates (held out, if given)
    share = np.full(G, 1 / G) if share is None else share                             # how often each group visits
    ra, rv = np.random.RandomState(list(seed) + [0]), np.random.RandomState(list(seed) + [1])  # the agent's dice; visitors and reactions
    n, s = np.zeros((G if personal else 1, K)), np.zeros((G if personal else 1, K))  # shows and likes: per group, or shared
    pn, ps, regret, best = n.copy(), s.copy(), np.zeros(T), np.zeros(T)               # counts as last updated; records
    for t in range(T):                                                                # one visitor at a time
        if t % batch == 0:                                                            # the system updates its counts
            pn, ps = n.copy(), s.copy()                                               # only now does it see recent reactions
        g = rv.choice(G, p=share); j = rv.rand()                                      # the visitor's group; their reaction's dice
        row = g if personal else 0; a = choose(method, param, pn[row], ps[row], ra)   # which counts it uses; the film shown
        x = likes[g][a][int(j * len(likes[g][a]))]                                    # a real reaction to that film from that group
        n[row, a] += 1; s[row, a] += x                                                # recorded (seen at the next update)
        regret[t], best[t] = mu[g].max() - mu[g, a], a == mu[g].argmax()              # exact regret; was it the group's best film?
    return regret, best                                                               # per visitor


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def demo_data():                                        # section 1
    head("1. The 50 most-rated films of MovieLens 100K: real like rates (4 or 5 stars)")  # banner
    ids, arms = film_arms(); titles = d154.load_items()[0]                            # films; their ratings; titles
    mu = np.array([y.mean() for _, y in arms]); order = np.argsort(-mu)               # like rates; best first
    print(f"ratings per film: {min(len(y) for _, y in arms)} to {max(len(y) for _, y in arms)}; like rates {mu.min():.3f} to {mu.max():.3f}")
    for k in list(order[:5]) + list(order[-2:]):                                      # the top five and the bottom two
        print(f"   {titles[ids[k]][:38]:38s} liked by {mu[k]:.3f} of {len(arms[k][1])} raters")
    gaps = mu.max() - np.sort(mu)[::-1]                                               # how far each film is behind the best
    print(f"gap from the best to the 2nd: {gaps[1]:.3f}, to the 5th: {gaps[4]:.3f}, average over the other 49: {gaps[1:].mean():.3f}")
    rv = np.random.RandomState([0, 99]); b = order[0]; y = arms[b][1]                  # the simulator's dice; the best film
    draws = y[(rv.rand(100_000) * len(y)).astype(int)]                                 # 100,000 simulated reactions to it
    print(f"simulator check: 100,000 reactions to the best film, mean {draws.mean():.4f} (its rate {mu[b]:.4f}, "
          f"standard error {np.sqrt(mu[b] * (1 - mu[b]) / 100_000):.4f})")
    return ids, arms, titles, mu                                                      # for the other sections


def demo_methods(arms):                                 # section 2
    head(f"2. Three methods, {T_VISITORS:,} visitors: settings chosen on A (5 runs), reported on R (10 runs)")  # banner
    likes = [[y for _, y in arms]]                                                    # one group: everybody
    grid = {"epsilon-greedy": ("eps", (0.01, 0.05, 0.1)), "UCB": ("ucb", (0.1, 0.25, 0.5, 1.0)), "Thompson": ("thompson", (None,))}  # settings
    out = {}                                                                          # results
    for name, (m, params) in grid.items():                                            # each method
        t0 = time.time(); sc = {p: np.mean([recommend(likes, m, p, [0, k])[0].sum() for k in range(5)]) for p in params}  # regret on A
        p = min(params, key=sc.get); runs = [recommend(likes, m, p, [1, k]) for k in range(10)]  # chosen; stream R
        reg = np.array([r[0].sum() for r in runs]); last = np.mean([r[1][-1000:].mean() for r in runs])  # total regret; best shown at the end
        if len(params) > 1:                                                           # there was a choice
            print(f"{name:15s} on A, total regret: " + ", ".join(f"{p:g} {sc[p]:.1f}" for p in params) + f"; chosen {p:g}")
        print(f"{name:15s} on R: total regret {reg.mean():7.1f} (standard error {reg.std(ddof=1) / np.sqrt(10):5.1f}; "
              f"runs {reg.min():.0f} to {reg.max():.0f}); best film shown to {last:.0%} of the last 1,000 visitors; {time.time() - t0:.0f} s")
        end = np.array([r[0][-1000:].mean() for r in runs]); on = sum(r[1][-1000:].mean() > 0.5 for r in runs)  # the runs' ends
        print(f"{'':15s} runs mostly showing the best film at the end: {on} of 10; regret per visitor over the last 1,000: {end.mean():.4f}")
        out[name] = dict(m=m, p=p, reg=reg, curves=np.array([np.cumsum(r[0]) for r in runs]), runs=runs)  # kept
    a, b = out["Thompson"]["reg"], out["UCB"]["reg"]                                  # paired: same visitors, same reaction dice
    print(f"UCB minus Thompson, total regret per run: {np.mean(b - a):.1f} (paired standard error {np.std(b - a, ddof=1) / np.sqrt(10):.1f})")
    for name, r in out.items():                                                       # the same settings, a longer stream
        t0 = time.time(); reg = np.array([recommend(likes, r["m"], r["p"], [1, k], T=100_000)[0].sum() for k in range(10)])  # R
        r["long"] = reg; print(f"{name:15s} 100,000 visitors, same setting: total regret {reg.mean():7.1f} (se {reg.std(ddof=1) / np.sqrt(10):5.1f}; "  # kept; printed
                               f"runs {reg.min():.0f} to {reg.max():.0f}); {time.time() - t0:.0f} s")
    mu = np.array([y.mean() for y in likes[0]])                                       # like rates
    print(f"in likes: the best film for everyone would earn {mu.max() * T_VISITORS:,.0f} likes per {T_VISITORS:,} visitors; "
          f"a random film {mu.mean() * T_VISITORS:,.0f}; Thompson's regret is {a.mean():.0f} of those")
    return out                                                                        # for the figure


def demo_delay(arms, methods):                          # section 3
    head("3. Delayed feedback: counts updated every 1, 100 or 1,000 visitors (settings from section 2, R, 10 runs)")  # banner
    likes, out = [[y for _, y in arms]], {}                                           # one group; results
    for name, r in methods.items():                                                   # each method, as chosen
        row = []                                                                      # its regret per batch size
        for b in (1, 100, 1000):                                                      # update every b visitors
            reg = np.array([recommend(likes, r["m"], r["p"], [1, k], batch=b)[0].sum() for k in range(10)])  # R
            row.append(reg); print(f"{name:15s} updates every {b:5,d} visitors: total regret {reg.mean():7.1f} (se {reg.std(ddof=1) / np.sqrt(10):5.1f})")  # kept; printed
        out[name] = row                                                               # kept
    return out                                                                        # for the figure


def halves(arms, gid, rng, G=6):                        # split every film's ratings in two, evenly within each group
    out = []                                                                          # one True/False array per film (True: half 1)
    for (_, y), g_ in zip(arms, gid):                                                 # each film
        h = np.zeros(len(y), bool)                                                    # all half 2 to begin with
        for g in range(G):                                                            # each group
            idx = rng.permutation(np.flatnonzero(g_ == g)); h[idx[:(len(idx) + 1) // 2]] = True  # half of them, at random, to half 1
        out.append(h)                                                                 # this film's split
    return out                                                                        # both halves non-empty for every film and group


def demo_groups(ids, titles):                           # section 4
    head("4. Personalisation: 6 groups (sex x age under 25, 25-39, 40 and over)")    # banner
    age, sex = load_users(); _, arms = film_arms()                                    # users; films
    grp = lambda us: (sex[us] == "F").astype(int) * 3 + np.digitize(age[us], [25, 40])  # group 0-5 of each user
    names = [f"{s} {a}" for s in ("M", "F") for a in ("<25", "25-39", "40+")]          # group names
    gid = [grp(u) for u, _ in arms]                                                   # every rating's group, film by film
    likes = [[y[g_ == g] for (_, y), g_ in zip(arms, gid)] for g in range(6)]         # each group's reactions to each film
    n = np.array([[len(x) for x in g] for g in likes]); share = n.sum(1) / n.sum()    # ratings per group and film; visit shares
    print("ratings of these films per group: " + ", ".join(f"{nm} {k:,}" for nm, k in zip(names, n.sum(1)))
          + f"; fewest for one film in one group {n.min()}")
    mu = np.array([[x.mean() for x in g] for g in likes]); best = np.argmax([y.mean() for _, y in arms])  # rates; everyone's best
    ins = mu.max(1) - mu[:, best]                                                     # each group's best minus everyone's, same data
    print("in-sample (all ratings): group's own best minus everyone's best: " + ", ".join(f"{nm} {x:+.3f}" for nm, x in zip(names, ins))
          + f"; weighted by visits {share @ ins:+.4f}")
    rs, gains = np.random.RandomState([0, 7]), []                                     # split dice; held-out gains
    for _ in range(200):                                                              # 200 random half-splits
        half = halves(arms, gid, rs)                                                  # every rating: half 1 or half 2
        b1 = np.argmax([y[h].mean() for (_, y), h in zip(arms, half)])                # everyone's best, chosen on half 1
        row = []                                                                      # one gain per group
        for g in range(6):                                                            # each group
            m1 = np.array([y[h & (g_ == g)].mean() for (_, y), h, g_ in zip(arms, half, gid)])  # this group's rates on half 1
            m2 = np.array([y[~h & (g_ == g)].mean() for (_, y), h, g_ in zip(arms, half, gid)])  # and on half 2
            row.append(m2[m1.argmax()] - m2[b1])                                      # the group's pick vs everyone's, judged on half 2
        gains.append(row)                                                             # this split
    G_ = np.array(gains); w = G_ @ share                                              # per split and group; weighted per split
    print("held out (both picks made on half 1, judged on half 2, mean of 200 splits): " + ", ".join(f"{nm} {x:+.3f}" for nm, x in zip(names, G_.mean(0)))
          + f"; weighted {w.mean():+.4f} (spread over splits {w.std():.4f}; {np.mean(w > 0):.0%} of splits positive)")
    out = {}                                                                          # bandits: trained on half 1, judged on half 2
    for label, personal in (("one Thompson bandit for everybody", False), ("one Thompson bandit per group", True)):  # the two designs
        sim, held = [], []                                                            # likes per 1,000 in the last 20,000: simulator's, held-out
        for k in range(10):                                                           # 10 runs, each with its own split (R)
            half = halves(arms, gid, np.random.RandomState([1, 8, k]))                # this run's split
            L1 = [[y[h & (g_ == g)] for (_, y), h, g_ in zip(arms, half, gid)] for g in range(6)]  # half 1: the simulator
            m1 = np.array([[x.mean() for x in g] for g in L1])                         # its rates
            m2 = np.array([[y[~h & (g_ == g)].mean() for (_, y), h, g_ in zip(arms, half, gid)] for g in range(6)])  # half 2: the judge
            for judge, lst in ((m1, sim), (m2, held)):                                # same visitors and choices, judged two ways
                reg, _ = recommend(L1, "thompson", None, [1, k], T=100_000, share=share, personal=personal, judge=judge)  # the run
                lst.append(1000 * (np.dot(share, judge.max(1)) - reg[-20_000:].mean()))  # likes per 1,000 visitors at the end
        sim, held = np.array(sim), np.array(held)                                     # arrays
        print(f"{label:34s} 100,000 visitors: likes per 1,000 in the last 20,000, by the simulator's rates {sim.mean():6.1f}; "
              f"by held-out ratings {held.mean():6.1f} (se {held.std(ddof=1) / np.sqrt(10):.1f})")
        out[label] = (sim, held)                                                      # kept
    d = out["one Thompson bandit per group"][1] - out["one Thompson bandit for everybody"][1]  # paired by split and visitors
    print(f"per group minus for everybody, held out: {d.mean():+.1f} likes per 1,000 (paired se {d.std(ddof=1) / np.sqrt(10):.1f})")
    return out, G_.mean(0), names, ins                                                # for the figure


def plot_results(mu, methods, delay, groups):           # six panels
    fig = plt.figure(figsize=(17, 9.6)); bands, gains, names, ins = groups             # canvas; section 4's results
    ax = fig.add_subplot(2, 3, 1); ax.bar(range(50), np.sort(mu)[::-1], color="C0")  # 1: like rates
    ax.set_xlabel("film, best first"); ax.set_ylabel("share of raters who liked it (4-5 stars)"); ax.set_ylim(0, 1)  # labels
    ax.set_title("1. The 50 most-rated films: real like rates", fontsize=10)          # title
    ax = fig.add_subplot(2, 3, 2)                                                     # 2: regret curves
    for (name, r), c in zip(methods.items(), ("C0", "C1", "C2")):                     # each method
        ax.plot(r["curves"].mean(0), color=c, label=f"{name} ({r['p']:g})" if r["p"] is not None else name)  # mean of 10 runs
    ax.set_xlabel("visitor"); ax.set_ylabel("cumulative regret (likes lost, R, mean of 10 runs)"); ax.legend(fontsize=8)  # labels
    ax.set_title("2. Regret on R", fontsize=10)                                       # title
    ax = fig.add_subplot(2, 3, 3)                                                     # 3: best film shown
    for (name, r), c in zip(methods.items(), ("C0", "C1", "C2")):                     # each method
        b = np.array([x[1] for x in r["runs"]]).mean(0); ax.plot(np.convolve(b, np.ones(500) / 500, "valid"), color=c, label=name)  # smoothed
    ax.set_xlabel("visitor"); ax.set_ylabel("share shown the best film (500-visitor average)"); ax.legend(fontsize=8)  # labels
    ax.set_title("3. How often the best film is shown", fontsize=10)                  # title
    ax = fig.add_subplot(2, 3, 4)                                                     # 4: delayed feedback
    for j, (name, rows) in enumerate(delay.items()):                                  # each method
        ax.bar(np.arange(3) + 0.27 * (j - 1), [x.mean() for x in rows], 0.27, label=name, color=f"C{j}")  # three batch sizes
    ax.set_xticks(range(3)); ax.set_xticklabels(["every visitor", "every 100", "every 1,000"]); ax.set_ylabel("total regret (R, 10 runs)")  # labels
    ax.legend(fontsize=8); ax.set_title("4. Delayed feedback", fontsize=10)           # title
    ax = fig.add_subplot(2, 3, 5)                                                     # 5: in-sample vs held-out gains
    ax.bar(np.arange(6) - 0.2, ins, 0.4, color="C7", label="in-sample (all ratings)"); ax.bar(np.arange(6) + 0.2, gains, 0.4, color="C4", label="held out (200 splits)")  # two bars per group
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(6)); ax.set_xticklabels(names, fontsize=8); ax.legend(fontsize=8)  # labels
    ax.set_ylabel("like rate: group's own pick minus everyone's best"); ax.set_title("5. Does each group have its own best film?", fontsize=10)  # title
    ax = fig.add_subplot(2, 3, 6); labs = list(bands)                                  # 6: the two designs, judged two ways
    for j, (which, c) in enumerate((("by the simulator's rates", "C7"), ("by held-out ratings", "C4"))):  # two judges
        ax.bar(np.arange(2) + 0.4 * (j - 0.5), [bands[l][j].mean() for l in labs], 0.4, color=c, label=which)  # mean of 10 runs
    ax.set_xticks([0, 1]); ax.set_xticklabels(["one bandit for everybody", "one bandit per group"]); ax.legend(fontsize=8)  # labels
    lo = min(bands[l][j].mean() for l in labs for j in (0, 1)); ax.set_ylim(lo - 40, None)  # zoom in on the differences
    ax.set_ylabel("likes per 1,000 visitors, last 20,000 (10 runs)"); ax.set_title("6. Per-group bandits: trained on half 1", fontsize=10)  # title
    fig.suptitle("Day 212: bandits choosing films, on MovieLens 100K's real ratings", fontsize=12)  # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "bandit_films_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # Thompson sampling, one visitor
    fig, ax = plt.subplots(figsize=(12, 4.2)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.2); ax.axis("off")  # canvas

    def box(x, y, w, h, t, c):                          # a labelled box centred at (x, y)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=c, ec="k"))  # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9.5)                      # its label

    box(1.8, 3.1, 3.0, 1.1, "each film: shown n times,\nliked s times", "#E6F1FB")    # the counts
    box(6.0, 3.1, 3.6, 1.1, "draw a plausible like rate per film\nfrom Beta(1 + s, 1 + n - s)", "#FFF3D6")  # the draw
    box(10.2, 3.1, 3.0, 1.1, "show the film with\nthe highest draw", "#E1F5EE")       # the pick
    box(6.0, 0.9, 6.6, 1.0, "the visitor likes it (s + 1) or not; n + 1 -- seen at the next update", "#FDE7E7")  # the feedback
    for a, b in (((3.35, 3.1), (4.15, 3.1)), ((7.85, 3.1), (8.65, 3.1)), ((10.2, 2.5), (9.35, 1.45)), ((2.65, 1.45), (1.8, 2.5))):  # the loop
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->"))                       # an arrow
    fig.savefig(os.path.join(HERE, "bandit_films_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    ids, arms, titles, mu = demo_data()                                               # section 1
    methods = demo_methods(arms)                                                      # section 2
    delay = demo_delay(arms, methods)                                                 # section 3
    groups = demo_groups(ids, titles)                                                 # section 4
    plot_results(mu, methods, delay, groups); draw_diagram()                          # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
