"""
Day 213: RLHF in Miniature -- Preferences, a Reward Model, and a Leash

Reinforcement learning from human feedback (RLHF; Christiano et al., 2017;
Ouyang et al., 2022) is how chat models are tuned. People compare two
answers and say which is better; a REWARD MODEL learns to score answers
so that it agrees with them; then the language model is trained to earn a
high score while a KL penalty keeps it close to where it started.

Here the "language model" answers one question with one of 60 answers
that differ in length (1-10 sentences), helpfulness (0-2) and politeness
(0/1). Everything is small enough to compute exactly, including the hidden
reward the simulated people use, which no method gets to see:

    people's reward = helpfulness + 0.5 politeness - 0.05 (length - 6)^2

so people like help, manners, and about six sentences. The starting model
prefers short answers (mean 2.6 sentences), so long answers are rare in
the comparisons the reward model learns from.

  1. the answers, the starting policy, and the best possible answer
  2. a reward model fitted to 1,000 comparisons (Bradley-Terry): its
     gradient checked, its agreement with people on new comparisons
  3. the KL-regularised best policy, worked out exactly and reached by
     policy gradient; then the reward model pushed too far
  4. choosing the KL weight beta with new comparisons on stream A,
     reported on stream R
  5. fixes tried: more comparisons, a better-shaped reward model, and
     fresh comparisons from the tuned policy (iterated RLHF)
  6. DPO (Rafailov et al., 2023): the same comparisons, no reward model

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.patches import FancyBboxPatch          # rounded boxes for the diagram

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
BETAS = (3.0, 1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.01)  # KL weights tried, gentle to strong


# =============================================================================
# THE PARTS (copied unchanged into day213_exercise.py)
# =============================================================================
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


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def describe(p, X, r, rm=None):                         # a policy's summary: KL from the start, rewards, mean length
    s = f"KL {kl(p, start_policy(X)):6.3f}; people's reward {p @ r:6.3f}; mean length {p @ X[:, 0]:5.2f}"  # the essentials
    return s + (f"; reward model's score {p @ rm:6.3f}" if rm is not None else "")    # and the proxy, if given


def demo_setup(X, r):                                   # section 1
    head("1. 60 answers; the starting policy; the people's hidden reward")           # banner
    ref = start_policy(X); best = r.argmax()                                          # the start; the best answer
    print(f"starting policy: {describe(ref, X, r)}; P(length >= 6) {ref[X[:, 0] >= 6].sum():.4f}")
    print(f"best answer: length {X[best, 0]:.0f}, helpfulness {X[best, 1]:.0f}, polite {X[best, 2]:.0f}; people's reward {r[best]:.3f}")
    for b in (1.0, 0.1):                                                              # what the hidden reward itself would give
        print(f"if the people's reward were known: KL-optimal policy at beta {b:g}: {describe(kl_optimal(ref, r, b), X, r)}")
    return ref                                                                        # the starting policy


def demo_reward_model(X, r, ref):                       # section 2
    head("2. A reward model from 1,000 comparisons of the starting policy's answers")  # banner
    rng = np.random.RandomState(0); F = X.copy(); a, b, y = compare(ref, ref, 200, rng, r); w = rng.randn(3)  # a check
    G, worst = rm_loss_grad(w, F, a, b, y)[1], 0.0                                    # analytic gradient; largest error
    for j in range(3):                                                                # every weight
        e = np.zeros(3); e[j] = 1e-6                                                  # a nudge
        num = (rm_loss_grad(w + e, F, a, b, y)[0] - rm_loss_grad(w - e, F, a, b, y)[0]) / 2e-6  # numerical slope
        worst = max(worst, abs(num - G[j]) / (abs(num) + abs(G[j])))                  # relative error
    print(f"Bradley-Terry loss: gradient checked by central differences, 3 weights, largest relative error {worst:.1e}")
    a, b, y = compare(ref, ref, 1000, np.random.RandomState([2, 0]), r)               # the comparisons to learn from
    w = fit_reward_model(X, a, b, y); rm = X @ w                                      # the reward model; its score per answer
    print(f"1,000 comparisons: preferred answer's length {np.mean(np.where(y, X[a, 0], X[b, 0])):.2f} vs the other's "
          f"{np.mean(np.where(y, X[b, 0], X[a, 0])):.2f}; longest answer seen {max(X[a, 0].max(), X[b, 0].max()):.0f}; "
          f"comparisons with an answer of length 7 or more: {np.mean((X[a, 0] >= 7) | (X[b, 0] >= 7)):.1%}")
    print(f"reward model: {w[0]:+.3f} per sentence, {w[1]:+.3f} per helpfulness level, {w[2]:+.3f} for politeness")
    a2, b2, y2 = compare(ref, ref, 5000, np.random.RandomState([0, 1]), r)            # new comparisons (stream A)
    agree = np.mean((rm[a2] > rm[b2]) == y2); ceil = np.mean((r[a2] > r[b2]) == y2)   # the model vs the people's own reward
    print(f"5,000 new comparisons of the starting policy's answers: the reward model agrees with people on {agree:.1%}; "
          f"the hidden reward itself on {ceil:.1%} (people are noisy)")
    for L_ in (2, 6, 10):                                                             # what each says about length
        print(f"   length {L_:2d}: people's reward {-0.05 * (L_ - 6) ** 2:+.2f} from length; reward model {w[0] * L_:+.2f}")
    return w, rm, (a, b, y)                                                           # the model; its scores; its data


def demo_optimise(X, r, ref, rm):                       # section 3
    head("3. The KL-regularised best policy for the reward model: exact, by policy gradient, and pushed too far")  # banner
    rng = np.random.RandomState([0, 3]); t0 = time.time(); traj = []                  # dice; timing; the beta = 0.1 run's path
    for b in (1.0, 0.1):                                                              # two strengths of the leash
        p_ex = kl_optimal(ref, rm, b); obj = lambda q: q @ rm - b * kl(q, ref)        # exact; the objective being maximised
        print(f"beta {b:g}: exact {describe(p_ex, X, r, rm)}; objective {obj(p_ex):.4f}")
        p, done = None, 0                                                             # policy gradient, continued in chunks
        for upto in ((3000,) if b == 1.0 else (1000, 3000, 10_000, 30_000, 100_000)):  # checkpoints (batches of 256)
            p = pg_rlhf(ref, rm, b, rng, steps=upto - done, start=p); done = upto     # more steps
            print(f"{'':8s}policy gradient after {upto:7,d} batches: KL(learned || exact) {kl(p, p_ex):.4f}; objective "
                  f"{obj(p):.4f}; people's reward {p @ r:.3f}; mean length {p @ X[:, 0]:.2f}")
            if b == 0.1: traj.append((upto, p @ r, p @ X[:, 0], kl(p, ref)))          # kept for the figure
    print(f"({time.time() - t0:.0f} s)")
    rows = [(b, kl_optimal(ref, rm, b)) for b in BETAS]                               # every beta, exactly
    for b, p in rows:                                                                 # printed
        print(f"   beta {b:5.2f}: {describe(p, X, r, rm)}")
    best = max(rows, key=lambda t: t[1] @ r)                                          # the beta people would have picked
    print(f"people's reward peaks at beta {best[0]:g} ({best[1] @ r:.3f}); at beta {BETAS[-1]:g} the reward model's score is "
          f"{rows[-1][1] @ rm:.3f} but people's reward {rows[-1][1] @ r:.3f}")
    return rows, np.array(traj)                                                       # for the figure


def demo_choose_beta(X, r, ref, rm):                    # section 4
    head("4. Choosing beta: 500 new comparisons per beta, tuned answer vs starting answer (A), reported on R")  # banner
    win = {}                                                                          # beta -> how often people preferred the tuned answer
    for j, b in enumerate(BETAS):                                                     # each beta
        _, _, y = compare(kl_optimal(ref, rm, b), ref, 500, np.random.RandomState([0, 4, j]), r)  # stream A
        win[b] = y.mean()                                                             # the tuned answer's win rate
    print("win rate against the starting policy on A: " + ", ".join(f"beta {b:g} {win[b]:.1%}" for b in BETAS))
    bc = max(BETAS, key=win.get); p = kl_optimal(ref, rm, bc)                         # chosen on A
    _, _, y = compare(p, ref, 2000, np.random.RandomState([1, 4]), r)                 # stream R: 2,000 comparisons
    print(f"chosen beta {bc:g}: on R, preferred to the starting answer {y.mean():.1%} of 2,000 times; exactly: {describe(p, X, r, rm)}")
    ex = {b: kl_optimal(ref, rm, b) @ r for b in BETAS}; bo = max(BETAS, key=ex.get)  # the exact best beta, for comparison
    print(f"the beta with the highest exact people's reward: {bo:g} ({ex[bo]:.3f}); the chosen one gets {ex[bc]:.3f}")
    return win, bc                                                                    # for the figure


def demo_fixes(X, r, ref, data, bc):                    # section 5
    head("5. Fixes tried, at the chosen beta")                                        # banner
    out = {}                                                                          # results
    a, b, y = compare(ref, ref, 10_000, np.random.RandomState([2, 1]), r)             # ten times the comparisons
    w = fit_reward_model(X, a, b, y); p = kl_optimal(ref, X @ w, bc)                  # same model shape, more data
    print(f"10,000 comparisons, same reward model: {w[0]:+.3f} per sentence; tuned policy: {describe(p, X, r)}")
    F2 = np.c_[X, X[:, 0] ** 2 / 10]                                                  # length squared too (scaled)
    w2 = fit_reward_model(F2, *data); p = kl_optimal(ref, F2 @ w2, bc)                # same 1,000 comparisons, a better-shaped model
    print(f"the 1,000 comparisons, reward model with length squared: tuned policy: {describe(p, X, r)}; it scores length "
          f"6 above length 10 by {(F2[X[:, 0] == 6] @ w2).mean() - (F2[X[:, 0] == 10] @ w2).mean():+.3f} (people: +0.80)")
    out["quadratic"] = p @ r                                                          # kept
    A, B, Y = data; rng = np.random.RandomState([2, 2]); hist = []                    # iterated RLHF: start from the 1,000
    for k in range(6):                                                                # six rounds
        w = fit_reward_model(X, A, B, Y); p = kl_optimal(ref, X @ w, bc); hist.append((p @ r, p @ X[:, 0], kl(p, ref)))  # tune
        print(f"   iterated, round {k}: {len(Y):,} comparisons; {w[0]:+.3f} per sentence; {describe(p, X, r)}")
        a, b, y = compare(p, p, 1000, rng, r); A, B, Y = np.r_[A, a], np.r_[B, b], np.r_[Y, y]  # 1,000 new comparisons of its answers
    out["iterated"] = np.array(hist)                                                  # kept
    return out                                                                        # for the figure


def demo_dpo(X, r, ref, rm, data, bc):                  # section 6
    head("6. DPO on the same 1,000 comparisons, no reward model")                     # banner
    out = {}                                                                          # results
    for b in sorted({1.0, 0.3, bc, 0.03}, reverse=True):                              # a few betas, the chosen one included
        p, g = dpo(ref, *data, b)                                                     # DPO
        print(f"beta {b:g}: DPO {describe(p, X, r)}; largest gradient left {g:.1e}")
        print(f"{'':10s}RLHF with the reward model, same beta: {describe(kl_optimal(ref, rm, b), X, r)}")
        out[b] = p                                                                    # kept
    seen = np.zeros(len(X), bool); seen[data[0]] = seen[data[1]] = True               # answers that appear in the comparisons
    print(f"answers that appear in the 1,000 comparisons: {seen.sum()} of 60; DPO at beta {bc:g} gives the other "
          f"{(~seen).sum()} total probability {out[bc][~seen].sum():.4f} (the starting policy: {ref[~seen].sum():.4f})")
    return out                                                                        # for the figure


def plot_results(X, r, ref, rows, traj, win, bc, fixes):  # six panels
    fig = plt.figure(figsize=(17, 9.6)); K = np.array([kl(p, ref) for _, p in rows])  # canvas; KL of each beta
    ax = fig.add_subplot(2, 3, 1)                                                     # 1: the answers
    for h, c in zip(range(3), ("C0", "C1", "C2")):                                    # each helpfulness level
        m = (X[:, 1] == h) & (X[:, 2] == 1); ax.plot(X[m, 0], r[m], "o-", color=c, label=f"helpfulness {h}, polite")  # people's reward
    ax2 = ax.twinx(); ax2.bar(np.arange(1, 11), [ref[X[:, 0] == L_].sum() for L_ in range(1, 11)], alpha=0.25, color="k")  # the start's lengths
    ax2.set_ylabel("starting policy: P(length)"); ax.set_xlabel("length (sentences)"); ax.set_ylabel("people's reward")  # labels
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False); ax.set_ylim(-2.2, 2.8)  # lines over the bars; room below them
    ax.legend(fontsize=7, loc="lower right"); ax.set_title("1. People like about 6 sentences; the start writes 1-3", fontsize=10)  # title
    ax = fig.add_subplot(2, 3, 2)                                                     # 2: over-optimisation
    ax.plot(K, [rows[j][1] @ r for j in range(len(rows))], "o-", color="C2", label="exact optimum for each beta")  # true
    ax.plot(traj[:, 3], traj[:, 1], "s--", color="C1", label="policy gradient at beta 0.1, as it trains")  # the training path
    ax.set_xlabel("KL(policy || start), nats"); ax.set_ylabel("people's reward"); ax.set_title("2. Pushing the reward model further", fontsize=10)  # labels
    for j, (b, _) in enumerate(rows):                                                 # label each beta
        off = {0.05: (-16, 5), 0.03: (-6, -12)}.get(b, (3, 3))                        # the last three sit close: spread their labels
        ax.annotate(f"{b:g}", (K[j], rows[j][1] @ r), fontsize=7, xytext=off, textcoords="offset points")  # beta
    ax.legend(fontsize=8)                                                             # legend
    ax = fig.add_subplot(2, 3, 3)                                                     # 3: mean length
    ax.plot(K, [p @ X[:, 0] for _, p in rows], "o-", color="C3"); ax.axhline(6, color="k", ls=":", lw=1)  # the length people like
    ax.set_xlabel("KL(policy || start), nats"); ax.set_ylabel("mean length of the tuned policy"); ax.set_title("3. ...it learns to write long", fontsize=10)  # labels
    ax = fig.add_subplot(2, 3, 4)                                                     # 4: choosing beta
    ax.plot(range(len(BETAS)), [win[b] for b in BETAS], "o-"); ax.set_xticks(range(len(BETAS))); ax.set_xticklabels([f"{b:g}" for b in BETAS])  # win rates
    ax.axvline(BETAS.index(bc), color="k", ls=":", lw=1); ax.set_xlabel("beta"); ax.set_ylabel("people prefer tuned answer (A, 500 each)")  # labels
    ax.set_title("4. Choosing beta with new comparisons", fontsize=10)                # title
    ax = fig.add_subplot(2, 3, 5); h = fixes["iterated"]                              # 5: iterated RLHF
    ax.plot(range(len(h)), h[:, 0], "o-", label="people's reward"); ax.axhline(r.max(), color="k", ls=":", lw=1)  # true reward per round
    ax.axhline(fixes["quadratic"], color="C2", ls="--", lw=1, label="reward model with length squared")  # the better-shaped model
    ax.set_xlabel("round (each adds 1,000 comparisons of the tuned policy's answers)"); ax.set_ylabel("people's reward"); ax.legend(fontsize=8)  # labels
    ax.set_title("5. Iterated RLHF (dotted: the best answer)", fontsize=10)           # title
    ax = fig.add_subplot(2, 3, 6); ax.plot(range(len(h)), h[:, 1], "o-", color="C3"); ax.axhline(6, color="k", ls=":", lw=1)  # 6: its length
    ax.set_xlabel("round"); ax.set_ylabel("mean length of the tuned policy"); ax.set_title("6. Iterated RLHF: the length swings", fontsize=10)  # labels
    fig.suptitle("Day 213: RLHF on 60 answers, everything exact", fontsize=12)        # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "rlhf_toy_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # the RLHF pipeline
    fig, ax = plt.subplots(figsize=(12, 4.4)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.4); ax.axis("off")  # canvas

    def box(x, y, w, h, t, c):                          # a labelled box centred at (x, y)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=c, ec="k"))  # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9.5)                      # its label

    box(1.6, 3.3, 2.6, 1.1, "starting model\nwrites two answers", "#E6F1FB")          # sampling
    box(5.0, 3.3, 3.0, 1.1, "people pick the better\n(Bradley-Terry: P = s(r_a - r_b))", "#FFF3D6")  # comparisons
    box(8.8, 3.3, 3.4, 1.1, "reward model r_w:\nfit w to the choices", "#E1F5EE")     # the reward model
    box(8.8, 1.0, 3.4, 1.1, "tune: max E[r_w] - beta KL(pi || start)\nexact: pi = start x exp(r_w / beta)", "#FDE7E7")  # the RL step
    box(3.3, 1.0, 4.0, 1.1, "DPO: fit pi to the choices directly\n(no reward model, same optimum in theory)", "#F4EEFC")  # DPO
    for a, b in (((2.95, 3.3), (3.45, 3.3)), ((6.55, 3.3), (7.05, 3.3)), ((8.8, 2.7), (8.8, 1.6)), ((5.0, 2.7), (4.0, 1.6))):  # the flows
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->"))                       # an arrow
    fig.savefig(os.path.join(HERE, "rlhf_toy_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time(); X = answers(); r = people_reward(X)                             # timing; the answers; the hidden reward
    ref = demo_setup(X, r)                                                            # section 1
    w, rm, data = demo_reward_model(X, r, ref)                                        # section 2
    rows, traj = demo_optimise(X, r, ref, rm)                                         # section 3
    win, bc = demo_choose_beta(X, r, ref, rm)                                         # section 4
    fixes = demo_fixes(X, r, ref, data, bc)                                           # section 5
    demo_dpo(X, r, ref, rm, data, bc)                                                 # section 6
    plot_results(X, r, ref, rows, traj, win, bc, fixes); draw_diagram()                     # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
