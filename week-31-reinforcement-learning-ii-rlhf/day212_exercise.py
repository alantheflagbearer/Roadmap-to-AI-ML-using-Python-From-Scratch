"""
Day 212 Exercise -- Bandits on Real Ratings

Week 31's bandit parts: MovieLens 100K's most-rated films as the levers, a
visitor's reaction drawn from that film's real ratings, and three ways to
choose (epsilon-greedy, UCB and Thompson sampling).

    load_users(folder)                    every user's age and sex
    film_arms(k)                          the k most-rated films; per film, who rated it and liked it (4-5 stars) or not
    choose(method, param, n, s, rng)      one pick from shows n and likes s ("eps", "ucb" or "thompson")
    recommend(likes, method, param, seed, T, batch, share, personal, judge)   a stream of visitors: regret and best-film flags

NumPy only, on Day 154's MovieLens loader (the data on disk, as in Week 23).
Checked by hand on two made-up films, one always liked and one never.
"""
import contextlib                                      # contextlib: redirect_stdout, to keep an imported script quiet
import io                                              # io: StringIO, where that output goes
import os                                              # os: paths
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, os.path.join(HERE, "..", "week-23-recommender-systems"))  # Week 23's parts
with contextlib.redirect_stdout(io.StringIO()):         # Day 154's exercise prints its hand checks when imported
    import day154_exercise as d154                      # Day 154: load_movielens, DATA (MovieLens 100K on disk)
T_VISITORS = 20_000                                     # visitors per run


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


def hand_check():                                       # small cases worked out by hand
    rng = np.random.RandomState(0)                                                    # dice
    print(f"epsilon 0, shows [2, 2, 0]: picks {choose('eps', 0.0, np.array([2., 2., 0.]), np.array([1., 2., 0.]), rng)} "
          f"(an untried film first: 2); shows [2, 2, 1], likes [1, 2, 0]: picks "
          f"{choose('eps', 0.0, np.array([2., 2., 1.]), np.array([1., 2., 0.]), rng)} (best average, 2/2: 1)")
    n, s = np.array([1.0, 4.0]), np.array([1.0, 2.0])                                 # one show liked; four shows, two liked
    print(f"UCB, c 1: picks {choose('ucb', 1.0, n, s, rng)} (1 + sqrt(ln 6 / 1) = {1 + np.sqrt(np.log(6)):.3f} against "
          f"0.5 + sqrt(ln 6 / 4) = {0.5 + np.sqrt(np.log(6) / 4):.3f})")
    d = np.random.RandomState(1).beta(1 + 3, 1 + 4 - 3, 100_000)                     # Beta posterior after 3 likes in 4 shows
    print(f"Thompson's draws after 3 likes in 4 shows: mean {d.mean():.3f} ((1 + 3) / (2 + 4) = 0.667)")
    picks = [choose("thompson", None, np.array([100., 100.]), np.array([90., 10.]), rng) for _ in range(1000)]  # a clear winner
    print(f"Thompson, 90 of 100 against 10 of 100: film 0 picked {1000 - sum(picks)} of 1,000 times")
    likes = [[np.ones(10), np.zeros(10)]]                                             # one group; film 0 always liked, film 1 never
    reg, best = recommend(likes, "eps", 0.0, [0], T=200)                              # greedy
    print(f"greedy on the two films, 200 visitors: total regret {reg.sum():.1f} (each film once, then film 0: 1); "
          f"best film shown {best.sum():.0f} times")
    reg, _ = recommend(likes, "eps", 0.0, [0], T=200, batch=100)                      # counts seen only every 100 visitors
    print(f"the same, counts updated every 100 visitors: total regret {reg.sum():.1f} (the first 100 see no counts and "
          f"pick at random: about 50; then none)")
    age, sex = load_users(); ids, arms = film_arms()                                  # the real data
    print(f"MovieLens: {len(age)} users ({(sex == 'F').sum()} women); most-rated film (index {ids[0]}, Star Wars) with {len(arms[0][1])} ratings, "
          f"liked by {arms[0][1].mean():.3f}")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
