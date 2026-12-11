"""
Day 213 Exercise -- RLHF in Miniature

The second of Week 31's RLHF parts: preferences, a reward model fitted to
them, the KL-limited policy that the reward model asks for (exact, and by
policy gradient), and DPO, which skips the reward model.

    answers()                             60 answers: length 1-10, helpfulness 0-2, polite 0/1
    people_reward(X)                      the hidden reward simulated people judge by
    start_policy(X)                       the starting model's probability of each answer
    sigmoid(z)                            1 / (1 + e^-z), computed without overflow
    compare(pol_a, pol_b, n, rng, reward) n comparisons, people choosing by Bradley-Terry
    rm_loss_grad(w, F, a, b, y)           the Bradley-Terry loss of a linear reward model, and its gradient
    fit_reward_model(F, a, b, y)          gradient descent on that loss
    kl_optimal(ref, r, beta)              argmax E[r] - beta KL(pi || ref) = ref exp(r / beta) / Z
    kl(p, q)                              KL(p || q) in nats
    pg_rlhf(ref, r, beta, rng, ...)       REINFORCE with the KL penalty in the reward
    dpo(ref, a, b, y, beta)               direct preference optimisation

NumPy only. Checked by hand on two answers, where every quantity has a
closed form.
"""
import numpy as np                                     # numpy: every array operation below is built on this


def answers():                                          # the 60 answers' features: length, helpfulness, politeness
    L, H, P = np.meshgrid(np.arange(1, 11), np.arange(3), np.arange(2), indexing="ij")  # every combination
    return np.stack([L.ravel(), H.ravel(), P.ravel()], 1).astype(float)              # one row per answer


def people_reward(X):                                   # the hidden reward the simulated people judge by
    return X[:, 1] + 0.5 * X[:, 2] - 0.05 * (X[:, 0] - 6) ** 2                        # help, manners, about six sentences


def start_policy(X):                                    # the starting model: short, somewhat helpful answers are likely
    z = -0.45 * X[:, 0] + 0.3 * X[:, 1] + 0.2 * X[:, 2]                               # its scores
    p = np.exp(z - z.max()); return p / p.sum()                                       # a probability per answer


def sigmoid(z):                                         # 1 / (1 + e^-z), without overflow
    return 0.5 * (1 + np.tanh(0.5 * z))                                               # the same function, computed safely


def compare(pol_a, pol_b, n, rng, reward):              # n comparisons: one answer from each policy; people pick one
    a, b = rng.choice(len(pol_a), n, p=pol_a), rng.choice(len(pol_b), n, p=pol_b)     # the two answers
    return a, b, rng.rand(n) < sigmoid(reward[a] - reward[b])                         # True: people preferred a (Bradley-Terry)


def rm_loss_grad(w, F, a, b, y, l2=1e-3):               # Bradley-Terry loss of a linear reward model, and its gradient
    m = (F[a] - F[b]) @ w                                                             # score of a minus score of b
    loss = -np.mean(np.where(y, np.log(sigmoid(m)), np.log(sigmoid(-m)))) + 0.5 * l2 * w @ w  # -log P(the choice made)
    return loss, (F[a] - F[b]).T @ (sigmoid(m) - y) / len(y) + l2 * w                 # value; gradient


def fit_reward_model(F, a, b, y, iters=3000, lr=0.3):   # gradient descent on the Bradley-Terry loss
    w = np.zeros(F.shape[1])                                                          # start from no opinion
    for _ in range(iters):                                                            # full-batch steps
        w -= lr * rm_loss_grad(w, F, a, b, y)[1]                                      # downhill
    return w                                                                          # one weight per feature


def kl_optimal(ref, r, beta):                           # argmax E[r] - beta KL(pi || ref): pi = ref exp(r / beta) / Z
    z = np.log(ref) + r / beta; p = np.exp(z - z.max()); return p / p.sum()          # the closed form


def kl(p, q):                                           # KL(p || q) for two distributions over the answers
    return float(np.sum(p * np.log(p / q)))                                           # in nats


def pg_rlhf(ref, r, beta, rng, steps=3000, batch=256, lr=0.5, start=None):  # REINFORCE on the answers' scores, reward r - beta log(pi/ref)
    z = np.log(ref if start is None else start).copy()                                # start at the starting policy (or continue)
    for _ in range(steps):                                                            # one batch of answers per step
        p = np.exp(z - z.max()); p /= p.sum(); y = rng.choice(len(p), batch, p=p)    # the policy; its answers
        g = r[y] - beta * np.log(p[y] / ref[y]); g -= g.mean()                        # rewards with the KL penalty; minus a baseline
        z += lr * (np.bincount(y, g, len(p)) - p * g.sum()) / batch                   # score-function gradient for softmax scores
    p = np.exp(z - z.max()); return p / p.sum()                                       # the tuned policy


def dpo(ref, a, b, y, beta, iters=20000, lr=1.0):       # direct preference optimisation on the answers' scores
    z, n = np.log(ref).copy(), len(y)                                                 # start at the starting policy
    w, l = np.where(y, a, b), np.where(y, b, a)                                       # the preferred and the other answer
    for _ in range(iters):                                                            # full-batch steps
        lp = z - z.max() - np.log(np.exp(z - z.max()).sum())                          # log pi
        m = beta * ((lp[w] - np.log(ref[w])) - (lp[l] - np.log(ref[l])))             # the implicit reward margin
        d = -beta * (1 - sigmoid(m)) / n                                              # d loss / d (log pi(w) - log pi(l))
        G = np.bincount(w, d, len(z)) - np.bincount(l, d, len(z))                     # onto each answer's log-probability
        z -= lr * (G - np.exp(lp) * G.sum())                                          # through the softmax, downhill
    p = np.exp(z - z.max()); return p / p.sum(), float(np.abs(G - np.exp(lp) * G.sum()).max())  # the policy; the last gradient's size


def hand_check():                                       # small cases worked out by hand
    X = answers()                                                                     # the 60 answers
    print(f"answers: {len(X)} (10 lengths x 3 helpfulness x 2 politeness); first two {X[0].tolist()}, {X[1].tolist()}")
    r = people_reward(np.array([[6.0, 2, 1], [1.0, 0, 0]]))                           # the best answer and a poor one
    print(f"people's reward: (6, 2, polite) {r[0]} (2 + 0.5 - 0 = 2.5); (1, 0, not polite) {r[1]} (0 + 0 - 0.05 x 25 = -1.25)")
    print(f"sigmoid(0) = {sigmoid(0.0)}, sigmoid(1000) = {sigmoid(1000.0)}, sigmoid(-1000) = {sigmoid(-1000.0)} (no overflow)")
    F = np.array([[1.0], [0.0]]); a, b, y = np.array([0]), np.array([1]), np.array([True])  # one comparison: answer 0 won
    loss, g = rm_loss_grad(np.zeros(1), F, a, b, y, l2=0.0)                          # at w = 0
    print(f"Bradley-Terry at w = 0: loss {loss:.4f} (log 2 = 0.6931); gradient {g[0]} ((1 - 0) x (0.5 - 1) = -0.5)")
    ref, rr = np.array([0.5, 0.5]), np.array([1.0, 0.0])                              # two answers, rewards 1 and 0
    p = kl_optimal(ref, rr, 1.0)                                                      # beta 1
    print(f"KL-optimal, beta 1: {np.round(p, 4).tolist()} (e / (e + 1) = 0.7311); "
          f"E[r] - KL {p @ rr - kl(p, ref):.4f} (log((e + 1) / 2) = 0.6201)")
    q = pg_rlhf(ref, rr, 1.0, np.random.RandomState(0))                               # the same by policy gradient
    print(f"policy gradient, beta 1: {np.round(q, 3).tolist()}; KL(learned || exact) {kl(q, p):.5f}")
    a, b, y = np.zeros(4, int), np.ones(4, int), np.array([True, True, True, False])  # answer 0 preferred 3 times in 4
    d, _ = dpo(ref, a, b, y, 1.0)                                                     # DPO, beta 1
    print(f"DPO, beta 1, 0 preferred 3 of 4 times: {np.round(d, 4).tolist()} (sigmoid(margin) = 3/4, "
          f"so pi(0) / pi(1) = 3: 0.75, 0.25)")
    a, b, y = compare(np.array([1.0, 0.0]), np.array([0.0, 1.0]), 100_000, np.random.RandomState(1), rr)  # 0 against 1
    print(f"compare: answer 0 (reward 1) against answer 1 (reward 0) preferred {y.mean():.3f} of 100,000 times "
          f"(sigmoid(1) = 0.731)")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
