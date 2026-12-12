"""
Day 214 Exercise -- RLHF on a Real Language Model

The third of Week 31's RLHF parts: what it takes to run Day 213's loop on
Week 14's mini-GPT.

    sample_cached(P, prompts, n, rng)     sampling with a key-value cache; also returns each token's log-probability
    seq_logprobs(P, full, k)              log-probabilities of the tokens after the first k (Day 90's forward pass)
    logp_grads(ids, w, P)                 sum of w x log p(next token), and the gradient of minus that
    words(text)                           a continuation's words, without the two that may be cut off
    people_reward(texts, known, cheerful) the hidden reward: 2 x distinct cheerful words - made-up words
    bow_features(texts, index, known)     the reward model's view: word counts, and a count of made-up words
    fit_bt(D, y)                          Day 213's Bradley-Terry fit, on feature differences
    rlhf(P0, reward, beta, prompts, seed) REINFORCE with a leave-one-out baseline and a KL penalty

Days 90 (Week 13) and 213 are imported. Checked by hand on a tiny made-up
GPT whose next-token probabilities are fixed, so every answer is known.
"""
import contextlib                                      # contextlib: keep imported scripts quiet
import copy                                            # copy: deepcopy, a separate copy of the weights to train
import io                                              # io: StringIO, where their printing goes
import os                                              # os: paths
import re                                              # re: splitting text into words
import sys                                             # sys: path, to import earlier days

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, os.path.join(HERE, "..", "week-13-tokenization-embeddings"))  # Day 90's folder
sys.path.insert(0, HERE)                                # Day 213's exercise
with contextlib.redirect_stdout(io.StringIO()):         # their imports print nothing; kept quiet to be sure
    import day90_tiny_gpt as d90                        # Day 90: the GPT's forward and backward passes, Adam
    import day213_exercise as d213                      # Day 213: sigmoid
w12 = d90.w12                                           # Week 12's transformer pieces, as Day 90 imported them
GEN, STEPS, EVERY, LR, N_PROMPTS, K = 48, 120, 20, 3e-4, 8, 4  # the lesson's settings, the defaults of rlhf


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


def tiny_model(p):                                      # a 1-block GPT over 3 tokens whose next-token probabilities are always p
    P = d90.init_gpt(np.random.RandomState(0), 3, d=4, ff=8, layers=1, t=8)          # Day 90's initialisation, small
    P["Wout"][:] = 0.0; P["bout"][:] = np.log(p)                                      # the output ignores the context
    return P                                                                          # the model


def hand_check():                                       # small cases worked out by hand
    print(f"words: {words('xx my love, my love and gentle friend yy')} (first and last dropped)")
    known, cheer = {"my", "love", "and", "gentle", "friend", "good"}, {"love", "gentle", "friend", "good"}  # a small world
    t = ["xx my love, my love and gentle friend yy", "xx love love love love yy", "xx zorbly love yy"]  # three texts
    print(f"people's reward: {people_reward(t, known, cheer).tolist()} (2 x 3 distinct; 2 x 1 however often; 2 x 1 - 1 made-up)")
    print(f"bag of words, index love 0, good 1: {bow_features(['xx love love good zorbly yy'], {'love': 0, 'good': 1}, known)[0].tolist()} "
          f"(love twice, good once, one made-up word)")
    D, y = np.ones((4, 1)), np.array([True, True, True, False])                       # one feature; a won 3 of 4 times
    print(f"Bradley-Terry, won 3 of 4, no penalty: w = {fit_bt(D, y, iters=20000, l2=0.0)[0]:.4f} (sigmoid(w) = 3/4: log 3 = 1.0986)")
    p = np.array([0.5, 0.25, 0.25]); P = tiny_model(p)                                # the tiny model
    out, lp = sample_cached(P, np.zeros((20000, 2), int), 1, np.random.RandomState(1), h=2)  # 20,000 one-token answers
    print(f"tiny model, 20,000 draws: shares {np.round(np.bincount(out[:, 0], minlength=3) / 20000, 3).tolist()} "
          f"(p = [0.5, 0.25, 0.25]); log-probabilities {sorted(float(v) for v in set(np.round(lp[:, 0], 4)))} (log 0.5 = -0.6931, log 0.25 = -1.3863)")
    full = np.array([[0, 1, 0, 2]])                                                   # a 4-token sequence
    print(f"seq_logprobs after 1 token of [0, 1, 0, 2]: {np.round(seq_logprobs(P, full, 1, h=2), 4).tolist()} "
          f"(log 0.25, log 0.5, log 0.25)")
    s, G = logp_grads(np.array([[1, 0]]), np.array([[1.0]]), P, h=2)                  # one token, 0, weight 1
    print(f"logp_grads, one token 0 with weight 1: sum {s:.4f} (log 0.5); gradient for the output bias "
          f"{np.round(G['bout'], 4).tolist()} (p - onehot(0) = [-0.5, 0.25, 0.25])")
    reward = lambda o: (o == 2).sum(1).astype(float)                                  # one point per token 2
    meas = lambda Q: float(np.exp(seq_logprobs(Q, np.array([[0, 2]]), 1, h=2))[0, 0])  # the probability of token 2
    for beta in (0.0, 3.0):                                                           # no leash, a strong one
        _, log = rlhf(P, reward, beta, np.zeros((4, 2), int), [0, 0], steps=60, lr=0.05, n=1, every=20,  # 60 updates,
                      measure=lambda Q: round(meas(Q), 3))                            # one token per answer
        print(f"rlhf, reward 1 for token 2, beta {beta:g}: p(2) at updates 0, 20, 40, 60: {[m for _, m in log]}")
    print("   (beta 0: p(2) should head for 1; beta 3: the exact optimum is 0.25 e^(1/3) / (0.75 + 0.25 e^(1/3)) = 0.317)")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
