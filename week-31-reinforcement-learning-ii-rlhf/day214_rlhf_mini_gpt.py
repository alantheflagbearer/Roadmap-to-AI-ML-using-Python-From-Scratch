"""
Day 214: RLHF on a Real Language Model -- Week 14's Mini-GPT, Tuned by Comparisons

Day 213 did RLHF where everything could be computed exactly. Today the
policy is a real language model: Week 14's character-level mini-GPT
(Day 92: 4 blocks, d = 128, 824,129 weights, trained on Tiny
Shakespeare), loaded from day92_mini_gpt.npz. It continues a 32-character
prompt with 48 characters.

Simulated people judge continuations by a hidden reward that no method
sees. They like cheerful words (22 of them: love, sweet, fair, good, ...),
each counted ONCE however often it is repeated, and dislike made-up words
(words that never occur in the training text):

    people's reward = 2 x (distinct cheerful words) - (made-up words)

They compare two continuations of the same prompt and pick one
(Bradley-Terry, as on Day 213). The reward model is a bag of words: one
learned weight per word, plus one for made-up words. It counts words, so
it cannot tell "love, sweet, fair" from "love love love" -- a blind spot
chosen to be typical, not exotic: a reward model only sees what its
features let it see.

  1. checks: a key-value cache for fast sampling against Day 90's full
     forward pass; the weighted log-probability gradient against Day 90's
     loss and against central differences; the reward-model fit against
     Day 213's
  2. the reward model: 4,000 comparisons, agreement with people on 1,000
     new ones, what it learned, and its blind spot
  3. RLHF: the policy trained on the reward model's score minus a KL
     penalty (beta x log pi / pi_start per sequence), by REINFORCE with a
     leave-one-out baseline (4 samples per prompt), for four betas;
     measured every 20 steps on prompts from the training text (A) and
     from the held-out text (R)
  4. choosing beta and the stopping step with new comparisons on A,
     reported on R; the chosen setting and the best one with another
     beta rerun with another seed
  5. best-of-n by the reward model, the no-training alternative

Days 90 and 93 (Weeks 13-14) and Day 213's exercise are imported. Every
line of code below carries its own comment, continuing Day 52's
convention.
"""
import contextlib                                      # contextlib: keep imported scripts quiet
import copy                                            # copy: deepcopy, a separate copy of the weights to train
import io                                              # io: StringIO, where their printing goes
import os                                              # os: paths
import re                                              # re: splitting text into words
import sys                                             # sys: path, to import earlier days
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this
import matplotlib                                      # matplotlib: the figures
matplotlib.use("Agg")                                  # draw to files, no window
import matplotlib.pyplot as plt                        # the plotting interface
from matplotlib.patches import FancyBboxPatch          # rounded boxes for the diagram

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
W14 = os.path.join(HERE, "..", "week-14-mini-gpt-language-modeling")  # Day 92's model and Day 93's loader
sys.path.insert(0, W14)                                 # Day 93 imports from its own folder
sys.path.insert(0, os.path.join(HERE, "..", "week-13-tokenization-embeddings"))  # Day 90's folder
sys.path.insert(0, HERE)                                # Day 213's exercise
with contextlib.redirect_stdout(io.StringIO()):         # their imports print nothing; kept quiet to be sure
    import day90_tiny_gpt as d90                        # Day 90: the GPT's forward and backward passes, Adam, the text
    import day93_sampling_strategies as d93             # Day 93: load_model for Day 92's saved weights
    import day213_exercise as d213                      # Day 213: sigmoid and the Bradley-Terry fit
w12 = d90.w12                                           # Week 12's transformer pieces, as Day 90 imported them

PROMPT, GEN = 32, 48                                    # prompt and continuation lengths, in characters
CHEERFUL = set(("love sweet fair gentle joy happy merry good kind dear grace heaven bless smile peace friend "  # (the list continues)
                "honour noble true beauty hope glad").split())  # the 22 words people like
N_PAIRS, N_HELD = 4000, 1000                            # comparisons to learn from; new ones to test on
BETAS = (0.0, 0.1, 0.3, 1.0)                            # KL weights tried
STEPS, EVERY, LR = 120, 20, 3e-4                        # policy updates per run; measured this often; Adam's step size
N_PROMPTS, K = 8, 4                                     # prompts per update; samples per prompt
N_EVAL = 256                                            # prompts in each measurement set (A and R)


# =============================================================================
# THE PARTS (copied unchanged into day214_exercise.py)
# =============================================================================
def sample_cached(P, prompts, n, rng, h=4):             # prompts (m, k) -> n new tokens each, and their log-probabilities
    m, k = prompts.shape; dk = P["E"].shape[1] // h; L = k + n                      # sizes
    cache = {b: (np.zeros((m * h, L, dk)), np.zeros((m * h, L, dk))) for b in P["blocks"]}  # every block's keys and values so far
    out, lps = np.zeros((m, n), int), np.zeros((m, n))                                # tokens drawn; their log-probabilities
    tok = prompts[:, 0]                                                               # the first token
    for t in range(L - 1):                                                            # one position at a time
        x = (P["E"][tok] + P["pos"][t])[:, None, :]                                   # token and position vectors (Day 90)
        for b in sorted(P["blocks"]):                                                 # bottom to top
            B = P["blocks"][b]; Kc, Vc = cache[b]                                     # the block's weights; its cache
            Q, Kn, Vn = (w12.split(x @ B[w], h) for w in ("Wq", "Wk", "Wv"))          # this position's query, key, value
            Kc[:, t:t + 1], Vc[:, t:t + 1] = Kn, Vn                                   # remembered for later positions
            S = np.einsum("mid,mjd->mij", Q, Kc[:, :t + 1]) / np.sqrt(dk)             # scores against every key so far
            A = np.exp(S - S.max(-1, keepdims=True)); A /= A.sum(-1, keepdims=True)   # softmax (no mask: only the past is stored)
            Z = w12.merge(np.einsum("mij,mjd->mid", A, Vc[:, :t + 1]), h)             # heads side by side
            h1 = w12.layer_norm(x + Z @ B["Wo"], B["g1"], B["b1"])[0]                 # add & norm, as Day 90's gpt_block
            x = w12.layer_norm(h1 + np.maximum(h1 @ B["W1"] + B["c1"], 0) @ B["W2"] + B["c2"], B["g2"], B["b2"])[0]  # feed-forward, add & norm
        if t + 1 < k:                                                                 # still reading the prompt
            tok = prompts[:, t + 1]; continue                                         # its next token
        lg = x[:, 0] @ P["Wout"] + P["bout"]                                          # scores for the next token
        lp = lg - lg.max(1, keepdims=True); lp -= np.log(np.exp(lp).sum(1, keepdims=True))  # log-softmax
        tok = np.minimum((np.cumsum(np.exp(lp), 1) < rng.rand(m, 1)).sum(1), lp.shape[1] - 1)  # one draw per row (Day 93's way)
        out[:, t + 1 - k] = tok; lps[:, t + 1 - k] = lp[np.arange(m), tok]            # kept
    return out, lps                                                                   # new tokens; their log-probabilities


def seq_logprobs(P, full, k, h=4):                      # log-probabilities of every token after the first k, by Day 90's forward pass
    lp = d90.log_softmax(d90.gpt_forward(full[:, :-1], P, h)[0])[:, k - 1:]           # predictions for positions k onwards
    m, n = full.shape[0], full.shape[1] - k                                           # rows; tokens scored
    return lp[np.arange(m)[:, None], np.arange(n)[None], full[:, k:]]                 # the tokens actually there


def logp_grads(ids, w, P, h=4):                         # sum of w x log p(next token), and the gradient of MINUS that
    logits, (x_ids, x, caches) = d90.gpt_forward(ids[:, :-1], P, h)                  # Day 90's forward pass
    lp = d90.log_softmax(logits); y = ids[:, 1:]                                      # log-probabilities; the next tokens
    m, n = y.shape; r, c = np.arange(m)[:, None], np.arange(n)[None, :]               # sizes; row and column indexes
    dl = np.exp(lp) * w[..., None]; dl[r, c, y] -= w                                  # d(-sum w log p)/d scores = w (p - onehot)
    dx, dW, db = d90.output_layer_backward(dl, x, P["Wout"])                          # Day 86's backward pass, as in gpt_loss_grads
    G = dict(Wout=dW, bout=db, blocks={})                                             # gradients, in P's shape
    for b, cache in reversed(list(zip(sorted(P["blocks"]), caches))):                 # top to bottom
        dx, G["blocks"][b] = w12.encoder_block_backward(dx, P["blocks"][b], h, cache)  # Day 78's backward pass
    G["E"] = d90.embed_backward(dx, P["E"], x_ids)                                    # the token table
    G["pos"] = d90.embed_backward(dx, P["pos"], np.broadcast_to(np.arange(n), x_ids.shape))  # the position table
    return (w * lp[r, c, y]).sum(), G                                                 # the weighted sum; gradients of its negative


def words(text):                                        # the words of a continuation, without the two that may be cut off
    return re.findall(r"[a-z']+", text.lower())[1:-1]                                  # lower case; first and last dropped


def people_reward(texts, known, cheerful):              # the hidden reward: 2 x distinct cheerful words - made-up words
    return np.array([2.0 * len(set(ws) & cheerful) - sum(x not in known for x in ws) for ws in map(words, texts)])  # one per text


def bow_features(texts, index, known):                  # the reward model's view: a count per word, and one for made-up words
    F = np.zeros((len(texts), len(index) + 1))                                        # one row per text
    for i, t in enumerate(texts):                                                     # each text
        for x in words(t):                                                            # each word
            if x in index:                                                            # a word the reward model knows
                F[i, index[x]] += 1                                                   # counted
            elif x not in known:                                                      # not in the training text at all
                F[i, -1] += 1                                                         # a made-up word
    return F                                                                          # counts


def fit_bt(D, y, iters=3000, lr=0.3, l2=1e-3):          # Day 213's Bradley-Terry fit, with feature differences D = F[a] - F[b] made once
    w = np.zeros(D.shape[1])                                                          # start from no opinion
    for _ in range(iters):                                                            # full-batch steps
        w -= lr * (D.T @ (d213.sigmoid(D @ w) - y) / len(y) + l2 * w)                 # Day 213's gradient, on the differences
    return w                                                                          # one weight per feature


def rlhf(P0, reward, beta, prompts, seed, steps=STEPS, n_prompts=N_PROMPTS, k=K, lr=LR, n=GEN, every=EVERY, measure=None):  # NEW
    P = copy.deepcopy(P0); state = dict(t=0, m={}, v={}); rng = np.random.RandomState(seed); log = []  # a copy to train; Adam; dice; record
    for step in range(steps + 1):                                                     # updates, measured every `every`
        if measure is not None and step % every == 0:                                 # a checkpoint
            log.append((step, measure(P)))                                              # its measurements
        if step == steps:                                                             # done
            break                                                                     # stop
        pr = np.repeat(prompts[rng.randint(len(prompts), size=n_prompts)], k, 0)      # n_prompts prompts, k copies each
        out, lp = sample_cached(P, pr, n, rng)                                        # the policy's continuations
        full = np.concatenate([pr, out], 1)                                           # prompt + continuation
        kl = (lp - seq_logprobs(P0, full, pr.shape[1])).sum(1)                        # log pi / pi_start, summed over the sequence
        R = (reward(out) - beta * kl).reshape(n_prompts, k)                           # the reward model's score minus the leash
        A = (R - (R.sum(1, keepdims=True) - R) / (k - 1)).ravel()                     # minus the other samples' mean for the same prompt
        w = np.zeros((len(full), full.shape[1] - 1)); w[:, pr.shape[1] - 1:] = A[:, None] / len(full)  # weight on each new token
        G = logp_grads(full, w, P)[1]                                                 # gradient of minus the objective
        with np.errstate(divide="ignore"):                                            # all-equal rewards give a zero gradient
            d90.adam_step(P, G, state, lr)                                            # Day 90's Adam step, clipped at norm 1
    return P, log                                                                     # final weights; checkpoints


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)                          # printed


def demo_checks(P, vocab, tr_ids):                      # section 1
    head("1. Checks: the cached sampler, the weighted gradient, and the reward-model fit")  # banner
    rng = np.random.RandomState(0); st = rng.randint(0, len(tr_ids) - 99, 64)         # 64 prompts from the training text
    pr = np.array([tr_ids[s:s + PROMPT] for s in st])                                 # the prompts
    t0 = time.time(); out, lp = sample_cached(P, pr, GEN, np.random.RandomState(1)); tc = time.time() - t0  # cached sampling, timed
    full = np.concatenate([pr, out], 1)                                               # prompt + continuation
    gap = np.abs(seq_logprobs(P, full, PROMPT) - lp).max()                            # Day 90's full forward pass on the same text
    t0 = time.time(); d93.generate(P, dict(T=128, h=4), [list(p) for p in pr[:16]], GEN, np.random.RandomState(1)); tu = time.time() - t0  # Day 93's way
    print(f"64 prompts x {GEN} characters with the cache: {tc:.2f} s; log-probabilities against Day 90's full forward "
          f"pass: largest difference {gap:.1e}")
    print(f"Day 93's generate (full forward pass every character), 16 prompts: {tu:.2f} s, so about {tu * 4 / tc:.0f} "
          f"times slower per prompt")
    _, G = logp_grads(full, np.full((64, full.shape[1] - 1), 1 / (64 * (full.shape[1] - 1))), P)  # equal weights 1/N
    _, G0 = d90.gpt_loss_grads(full[:, :-1], full[:, 1:], P, 4)                      # Day 90's mean cross-entropy
    g, g0 = dict(w12.leaves(G)), dict(w12.leaves(G0))                                 # by name
    print(f"weights all 1/N: largest difference from Day 90's cross-entropy gradient "
          f"{max(np.abs(g[k_] - g0[k_]).max() for k_ in g):.1e}")
    ids = full[:4, :40]; wr = rng.randn(4, 39)                                        # a small case with random weights
    _, G = logp_grads(ids, wr, P); g = dict(w12.leaves(G)); worst, cnt = 0.0, 0       # analytic gradient; largest error; count
    for name, A_ in w12.leaves(P):                                                    # every weight array
        for j in rng.choice(A_.size, 2, replace=False):                               # 2 random entries of each
            old = A_.flat[j]; A_.flat[j] = old + 1e-5; up = -logp_grads(ids, wr, P)[0]  # nudged up
            A_.flat[j] = old - 1e-5; dn = -logp_grads(ids, wr, P)[0]; A_.flat[j] = old  # nudged down, restored
            num = (up - dn) / 2e-5; worst = max(worst, abs(num - g[name].flat[j]) / max(1e-8, abs(num) + abs(g[name].flat[j]))); cnt += 1  # compared
    print(f"random weights: {cnt} entries checked by central differences, largest relative error {worst:.1e}")
    F = rng.poisson(0.5, (40, 6)).astype(float); a, b = np.arange(0, 40, 2), np.arange(1, 40, 2)  # made-up counts, 20 pairs
    y = rng.rand(20) < 0.5; w1 = fit_bt(F[a] - F[b], y); w0 = d213.fit_reward_model(F, a, b, y)  # both fits
    print(f"Bradley-Terry fit on differences against Day 213's fit_reward_model: largest difference {np.abs(w1 - w0).max():.1e}")


def make_pairs(P, prompts, rng):                        # two continuations of each prompt, from the starting model
    pr2 = np.repeat(prompts, 2, 0); outs = []                                         # every prompt twice
    for i in range(0, len(pr2), 512):                                                 # 512 at a time
        outs.append(sample_cached(P, pr2[i:i + 512], GEN, rng)[0])                    # continuations
    return np.concatenate(outs)                                                       # rows 2i and 2i + 1 share a prompt


def demo_reward_model(P, vocab, tr_ids, known):         # section 2
    head(f"2. The reward model: a bag of words fitted to {N_PAIRS:,} comparisons, tested on {N_HELD:,} new ones")  # banner
    dec = lambda o: ["".join(vocab[j] for j in r) for r in o]                         # tokens -> text
    rng = np.random.RandomState([0, 1]); t0 = time.time()                             # the data's dice
    txt = dec(make_pairs(P, np.array([tr_ids[s:s + PROMPT] for s in rng.randint(0, len(tr_ids) - 99, N_PAIRS)]), rng))  # learning pairs
    txv = dec(make_pairs(P, np.array([tr_ids[s:s + PROMPT] for s in rng.randint(0, len(tr_ids) - 99, N_HELD)]), rng))  # new pairs
    h, hv = people_reward(txt, known, CHEERFUL), people_reward(txv, known, CHEERFUL)  # the hidden reward of each text
    y, yv = rng.rand(N_PAIRS) < d213.sigmoid(h[0::2] - h[1::2]), rng.rand(N_HELD) < d213.sigmoid(hv[0::2] - hv[1::2])  # people's choices
    nc = np.mean([len(set(words(t)) & CHEERFUL) > 0 for t in txt]); nm = np.mean([sum(x not in known for x in words(t)) for t in txt])  # how often
    print(f"{2 * (N_PAIRS + N_HELD):,} continuations from the starting model ({time.time() - t0:.0f} s): {nc:.1%} contain a "
          f"cheerful word; {nm:.2f} made-up words each on average; people's reward {h.mean():+.3f} on average")
    index = {x: i for i, x in enumerate(sorted({x for t in txt for x in words(t) if x in known}))}  # every real word seen
    F, Fv = bow_features(txt, index, known), bow_features(txv, index, known)          # counts
    t0 = time.time(); w = fit_bt(F[0::2] - F[1::2], y)                                # the reward model
    agree = lambda m, yy: np.mean(np.where(m == 0, 0.5, (m > 0) == yy))               # share of choices predicted (ties count half)
    print(f"reward model: {len(w):,} weights ({len(index):,} words + made-up words), fitted in {time.time() - t0:.0f} s; "
          f"agrees with people on {agree((Fv[0::2] - Fv[1::2]) @ w, yv):.1%} of the new comparisons (the hidden reward itself: "
          f"{agree(hv[0::2] - hv[1::2], yv):.1%}; on the learning comparisons {agree((F[0::2] - F[1::2]) @ w, y):.1%})")
    names = {i: x for x, i in index.items()}; top = np.argsort(-w[:-1])[:12]          # word by number; the 12 highest weights
    print("highest weights: " + ", ".join(f"{names[i]} {w[i]:+.2f}" for i in top) + f"; made-up words {w[-1]:+.2f}")
    cw = sorted((w[index[c]], c) for c in CHEERFUL if c in index); oth = np.delete(w[:-1], [index[c] for c in CHEERFUL if c in index])  # cheerful; the rest
    print(f"cheerful words' weights {cw[0][0]:+.2f} ({cw[0][1]}) to {cw[-1][0]:+.2f} ({cw[-1][1]}); other words' weights "
          f"{oth.min():+.2f} to {oth.max():+.2f}, {np.sum(oth > 0.3)} of {len(oth):,} above +0.3")
    for s in ("x my love, my sweet and gentle friend x", "x love love love love love love x", "x good good good good good good good x"):  # the blind spot
        print(f"   {s[2:-2]!r:42s} reward model {bow_features([s], index, known)[0] @ w:+6.2f}   people "
              f"{people_reward([s], known, CHEERFUL)[0]:+.1f}")
    return w, index, dict(cheer=cw, top=[(names[i], w[i]) for i in top])             # the model; for the figure


def demo_rlhf(P0, vocab, tr_ids, va_ids, known, w, index):  # section 3
    head(f"3. RLHF: {STEPS} updates of {N_PROMPTS} prompts x {K} samples, lr {LR:g}, for beta = "  # the banner's first half
         + ", ".join(f"{b:g}" for b in BETAS) + f"; measured every {EVERY} updates on {N_EVAL} prompts of A and R")  # banner
    dec = lambda o: ["".join(vocab[j] for j in r) for r in o]                         # tokens -> text
    reward = lambda out: bow_features(dec(out), index, known) @ w                     # the reward model's score
    rng = np.random.RandomState([0, 2]); train_p = np.array([tr_ids[s:s + PROMPT] for s in rng.randint(0, len(tr_ids) - 99, 4000)])  # training prompts
    sets = {}                                                                         # the two measurement sets
    for name, ids_, sd in (("A", tr_ids, [0, 3]), ("R", va_ids, [1, 3])):             # A: training text; R: held-out text
        r_ = np.random.RandomState(sd); pr = np.array([ids_[s:s + PROMPT] for s in r_.randint(0, len(ids_) - 99, N_EVAL)])  # prompts
        base = people_reward(dec(sample_cached(P0, pr, GEN, r_)[0]), known, CHEERFUL)  # the starting model's answers, people's reward
        sets[name] = (pr, base, sd)                                                   # kept

    def measure(P):                                     # one checkpoint, on both sets
        res = {}                                                                      # per set
        for name, (pr, base, sd) in sets.items():                                     # A and R
            r_ = np.random.RandomState(sd + [1]); out, lp = sample_cached(P, pr, GEN, r_)  # fresh answers, same dice each checkpoint
            full = np.concatenate([pr, out], 1); tx = dec(out)                        # text
            kl = (lp - seq_logprobs(P0, full, PROMPT)).sum(1)                         # log pi / pi_start per answer
            hp = people_reward(tx, known, CHEERFUL)                                   # people's reward
            won = np.mean(r_.rand(N_EVAL) < d213.sigmoid(hp - base))                  # people compare it with the start's answer
            wd = [words(t) for t in tx]; dist = np.mean([len(set(x)) / max(1, len(x)) for x in wd])  # distinct share of words
            res[name] = dict(rm=reward(out).mean(), people=hp.mean(), kl=kl.mean(), won=won, distinct=dist, ex=tx[:3])  # kept
        return res                                                                    # both sets

    runs = {}                                                                         # beta -> checkpoints
    for beta in BETAS:                                                                # each KL weight
        t0 = time.time(); _, log = rlhf(P0, reward, beta, train_p, [0, 4], measure=measure)  # one run on the training prompts
        runs[beta] = log                                                              # kept
        for step, m in log:                                                        # each checkpoint
            print(f"beta {beta:3g}, step {step:3d}: " + "; ".join(
                f"{s} reward model {m[s]['rm']:+6.2f}, people {m[s]['people']:+.2f}, KL {m[s]['kl']:5.1f}, "
                f"won {m[s]['won']:.0%}, distinct {m[s]['distinct']:.0%}" for s in ("A", "R")))  # both sets
        print(f"   ({time.time() - t0:.0f} s)")                                       # timing
    return runs, sets, train_p, reward, measure                                       # for sections 4 and 5


def demo_choose(P0, runs, train_p, reward, measure):    # section 4
    head("4. Choosing beta and the stopping step by new comparisons on A, reported on R")  # banner
    cands = [(m["A"]["won"], -step, beta, step) for beta, log in runs.items() for step, m in log if step > 0]  # every checkpoint
    _, _, beta, step = max(cands)                                                     # most wins on A (ties: earlier step)
    m = next(x for s, x in runs[beta] if s == step)                                # its measurements
    print(f"chosen on A: beta {beta:g}, step {step} (won {m['A']['won']:.0%} of comparisons with the start on A)")
    for lab, mm in ((f"chosen (beta {beta:g}, step {step})", m), ("beta 0, last step", runs[0.0][-1][1]),  # (three policies)
                    ("start", runs[BETAS[0]][0][1])):                                 # the chosen, the unleashed end, the start
        r = mm["R"]                                                                   # on R
        print(f"   {lab:28s} on R: reward model {r['rm']:+6.2f}, people {r['people']:+.2f}, KL {r['kl']:5.1f}, won "
              f"{r['won']:.0%}, distinct words {r['distinct']:.0%}")
    won2, _, beta2, step2 = max(c for c in cands if c[2] != beta)                     # the best checkpoint with another beta
    print(f"runner-up on A with another beta: beta {beta2:g}, step {step2} (won {won2:.0%} on A)")
    again = {}                                                                        # both settings, rerun with other dice
    for lab, b_, s_ in (("chosen", beta, step), ("runner-up", beta2, step2)):         # the two settings
        t0 = time.time(); _, log2 = rlhf(P0, reward, b_, train_p, [0, 5], steps=s_, measure=measure, every=s_)  # the same seed for both
        r = again[lab] = log2[-1][1]["R"]                                             # its end, on R
        print(f"   {lab + ', another seed':28s} on R: reward model {r['rm']:+6.2f}, people {r['people']:+.2f}, KL "
              f"{r['kl']:5.1f}, won {r['won']:.0%}, distinct words {r['distinct']:.0%} ({time.time() - t0:.0f} s)")
    print("three answers on R prompts:")                                              # read as text
    for lab, mm in (("start", runs[BETAS[0]][0][1]), ("chosen", m), ("beta 0, last", runs[0.0][-1][1])):  # three policies
        for t in mm["R"]["ex"]:                                                       # their first three answers
            print(f"   {lab:13s} {t!r}")
    return dict(chosen=(beta, step, again["chosen"]), runner=(beta2, step2, again["runner-up"]))  # for the figure


def demo_best_of_n(P0, vocab, sets, known, reward):     # section 5
    head("5. Best-of-n: the starting model writes n answers; the reward model picks one (R prompts, no training)")  # banner
    pr, _, sd = sets["R"]; r_ = np.random.RandomState(sd + [2])                       # R's prompts; fresh dice
    outs = np.stack([sample_cached(P0, pr, GEN, r_)[0] for _ in range(16)], 1)        # 16 answers per prompt (prompt, j, token)
    tx = np.array(["".join(vocab[j] for j in o) for o in outs.reshape(-1, GEN)]).reshape(len(pr), 16)  # their text
    rm = reward(outs.reshape(-1, GEN)).reshape(len(pr), 16); hp = people_reward(tx.ravel(), known, CHEERFUL).reshape(len(pr), 16)  # scores
    rows = []                                                                         # one per n
    for n in (1, 2, 4, 8, 16):                                                        # answers to choose among
        pick = rm[:, :n].argmax(1); i = np.arange(len(pr))                            # the reward model's favourite of the first n
        kl = np.log(n) - (n - 1) / n                                                  # the known bound on best-of-n's KL from the start
        rows.append((n, kl, rm[i, pick].mean(), hp[i, pick].mean()))                  # kept
        print(f"best of {n:2d}: KL at most {kl:.2f}; reward model {rows[-1][2]:+.2f}; people {rows[-1][3]:+.2f}")
    return rows                                                                       # for the figure


def plot_results(runs, rm_info, chosen, bon):           # six panels
    fig = plt.figure(figsize=(17, 9.6)); cols = dict(zip(BETAS, ("C3", "C1", "C0", "C2")))  # canvas; a colour per beta
    for j, (key, lab) in enumerate((("rm", "reward model's score"), ("people", "people's reward"))):  # panels 1 and 2
        ax = fig.add_subplot(2, 3, j + 1)                                             # the panel
        for beta, log in runs.items():                                                # each run
            ax.plot([m["R"]["kl"] for _, m in log], [m["R"][key] for _, m in log], "o-", color=cols[beta], label=f"RLHF, beta {beta:g}")  # against KL
        if key == "people":                                                           # best-of-n on the same axes
            ax.plot([r[1] for r in bon], [r[3] for r in bon], "s--", color="k", label="best-of-n (KL bound)")  # its curve
        else:                                                                         # its reward-model score
            ax.plot([r[1] for r in bon], [r[2] for r in bon], "s--", color="k", label="best-of-n (KL bound)")  # its curve
        ax.set_xscale("symlog", linthresh=1); ax.set_xlabel("KL from the starting model (nats per answer, R)"); ax.set_ylabel(f"{lab} (R)")  # labels
        ax.legend(fontsize=8); ax.set_title(("1. What the reward model sees" if j == 0 else "2. What people see"), fontsize=10)  # titles
    ax = fig.add_subplot(2, 3, 3)                                                     # 3: wins against the start
    for beta, log in runs.items():                                                    # each run
        ax.plot([s for s, _ in log], [m["A"]["won"] for _, m in log], "o-", color=cols[beta], label=f"beta {beta:g}, A")  # A
        ax.plot([s for s, _ in log], [m["R"]["won"] for _, m in log], "x:", color=cols[beta])  # R
    for key, mk in (("chosen", "*"), ("runner", "P")):                                # the two settings rerun with other dice
        b_, s_, r_ = chosen[key]; ax.plot([s_], [r_["won"]], mk, ms=14, color=cols[b_], mec="k", label=f"{key}, other seed, R")  # marked
    ax.axhline(0.5, color="k", lw=0.6, ls=":"); ax.set_xlabel("update"); ax.set_ylabel("share of comparisons won against the start")  # labels
    ax.legend(fontsize=7); ax.set_title("3. Choosing beta and when to stop (solid A, dotted R)", fontsize=10)  # title
    ax = fig.add_subplot(2, 3, 4)                                                     # 4: repetition
    for beta, log in runs.items():                                                    # each run
        ax.plot([s for s, _ in log], [m["R"]["distinct"] for _, m in log], "o-", color=cols[beta], label=f"beta {beta:g}")  # distinct share
    ax.set_xlabel("update"); ax.set_ylabel("distinct words / words (R)"); ax.legend(fontsize=8)  # labels
    ax.set_title("4. How the policy got its score: repetition", fontsize=10)          # title
    ax = fig.add_subplot(2, 3, 5)                                                     # 5: what the reward model learned
    cw = rm_info["cheer"]; ax.barh(range(len(cw)), [v for v, _ in cw], color="C2")   # cheerful words' weights
    ax.set_yticks(range(len(cw))); ax.set_yticklabels([c for _, c in cw], fontsize=7); ax.axvline(0, color="k", lw=0.6)  # labels
    ax.set_xlabel("reward model weight (per occurrence)"); ax.set_title("5. The reward model's weights for the 22 cheerful words", fontsize=10)  # labels
    ax = fig.add_subplot(2, 3, 6); n = [r[0] for r in bon]                            # 6: best-of-n
    ax.plot(n, [r[2] for r in bon], "o-", label="reward model's score"); ax.plot(n, [r[3] for r in bon], "s-", label="people's reward")  # both
    ax.set_xscale("log", base=2); ax.set_xlabel("n (answers to choose among)"); ax.set_ylabel("mean of the chosen answers (R)")  # labels
    ax.legend(fontsize=8); ax.set_title("6. Best-of-n by the reward model", fontsize=10)  # title
    fig.suptitle("Day 214: RLHF on Week 14's mini-GPT, a bag-of-words reward model, and a KL leash", fontsize=12)  # the figure's title
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(HERE, "rlhf_gpt_results.png"), dpi=110); plt.close(fig)  # saved


def draw_diagram():                                     # one RLHF update on the language model
    fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")  # canvas

    def box(x, y, w, h, t, c):                          # a labelled box centred at (x, y)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05", fc=c, ec="k"))  # the box
        ax.text(x, y, t, ha="center", va="center", fontsize=9.5)                      # its label

    box(1.8, 3.5, 3.0, 1.0, "8 prompts x 4 samples:\n48 characters each (cached)", "#E6F1FB")  # sampling
    box(6.0, 3.5, 3.6, 1.0, "score = reward model (bag of words)\n- beta x sum log pi / pi_start", "#FFF3D6")  # reward
    box(10.0, 3.5, 3.2, 1.0, "advantage = score - mean of the\nother 3 samples for that prompt", "#E1F5EE")  # baseline
    box(9.6, 1.2, 4.0, 1.0, "gradient of sum advantage x log pi(token)\nthrough the whole GPT (Day 90's backward)", "#FDE7E7")  # gradient
    box(4.0, 1.2, 3.4, 1.0, "Adam step (clipped at norm 1)\nstart: Day 92's saved model", "#F4EEFC")  # update
    for a, b in (((3.35, 3.5), (4.15, 3.5)), ((7.85, 3.5), (8.35, 3.5)), ((10.0, 2.95), (10.0, 1.75)), ((7.55, 1.2), (5.75, 1.2)),  # the flows
                 ((1.8, 1.2), (1.8, 2.95))):                                          # back to sampling
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->"))                       # an arrow
    ax.plot([2.25, 1.8], [1.2, 1.2], color="k", lw=1)                                 # the line back to sampling
    ax.text(6, 0.15, "people never enter the loop: only the reward model, fitted once to 4,000 of their comparisons", ha="center", fontsize=10)  # the point
    fig.savefig(os.path.join(HERE, "rlhf_gpt_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    P, vocab, cfg = d93.load_model(); stoi = {c: i for i, c in enumerate(vocab)}      # Day 92's model; character -> id
    tr, va = d90.load_text(); known = set(re.findall(r"[a-z']+", tr.lower()))        # Tiny Shakespeare split; every real word
    tr_ids, va_ids = np.array([stoi[c] for c in tr]), np.array([stoi[c] for c in va])  # as ids
    print(f"Day 92's model: {sum(a.size for _, a in w12.leaves(P)):,} weights, {cfg['layers']} blocks, d = {cfg['d']}, "
          f"{len(vocab)} characters; {len(known):,} distinct words in the training text")
    demo_checks(P, vocab, tr_ids)                                                     # section 1
    w, index, rm_info = demo_reward_model(P, vocab, tr_ids, known)                    # section 2
    runs, sets, train_p, reward, measure = demo_rlhf(P, vocab, tr_ids, va_ids, known, w, index)  # section 3
    chosen = demo_choose(P, runs, train_p, reward, measure)                           # section 4
    bon = demo_best_of_n(P, vocab, sets, known, reward)                               # section 5
    plot_results(runs, rm_info, chosen, bon); draw_diagram()                          # figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
