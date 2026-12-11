"""
Day 211 Exercise -- PPO

Week 31's PPO parts, on Day 207's policy network and Day 203's CartPole.

    gae(R, V, V2, fell, done, gamma, lam)   generalised advantage estimates, worked backwards over a batch
    clipped_weights(rho, adv, clip)          d(clipped objective)/d(log pi) per step; 0 once moved far enough the helpful way
    surrogate(rho, adv, clip)                the clipped objective, mean of min(rho A, clip(rho) A)
    collect(env, pol, rng, N, s, ep)         N steps of play across episode ends
    ppo(seed, steps, N, epochs, mb, clip, lr, vlr, lam, gamma)   PPO training: actor, critic, lengths, clipped shares

NumPy only, on Days 203, 207 and 208's parts (and Days 136 and 126 through
them). Checked by hand: GAE on a 3-step episode, the clipping rule on five
made-up steps, and a short run of collect and ppo.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread: these small matrices are fastest that way
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
W30 = os.path.join(HERE, "..", "week-30-reinforcement-learning-i")  # Week 30's folder
sys.path.insert(0, W30)                                 # Week 30's parts
import day208_exercise as d208                          # Day 208's parts (and Day 207's, as it imported them)
d207 = d208.d207; d203 = d207.d203                      # Day 207: policy_net, probs, score_grads; Day 203: CartPole
Dense, Net, Adam = d207.Dense, d207.Net, d207.Adam      # Day 136's layers and Day 126's Adam, unchanged
SCALE, GAMMA = d207.SCALE, 0.99                         # state scale; discount


def gae(R, V, V2, fell, done, gamma=GAMMA, lam=0.95):  # generalised advantage estimates for a batch, worked backwards
    A, nxt = np.zeros(len(R)), 0.0                                                    # one per step; the running estimate
    for t in range(len(R) - 1, -1, -1):                                               # last step first
        delta = R[t] + gamma * (0.0 if fell[t] else V2[t]) - V[t]                     # one-step TD error (0 future after a fall)
        cut = done[t] or t == len(R) - 1                                              # the episode or the batch ends here
        nxt = delta + (0.0 if cut else gamma * lam * nxt); A[t] = nxt                 # delta_t + gamma lambda A_t+1
    return A                                                                          # one advantage per step


def clipped_weights(rho, adv, clip=0.2):                # d(clipped objective)/d(log pi), per step (clip 0: no clipping)
    if not clip:                                                                      # plain importance-weighted objective
        return rho * adv                                                              # every step counts
    off = ((rho > 1 + clip) & (adv > 0)) | ((rho < 1 - clip) & (adv < 0))             # moved far enough the helpful way
    return np.where(off, 0.0, rho * adv)                                              # those steps give no gradient


def surrogate(rho, adv, clip=0.2):                      # the clipped objective: mean of min(rho A, clip(rho) A)
    if not clip:                                                                      # no clipping
        return np.mean(rho * adv)                                                     # plain
    return np.mean(np.minimum(rho * adv, np.clip(rho, 1 - clip, 1 + clip) * adv))    # PPO's objective


def collect(env, pol, rng, N, s, ep=0):                 # N steps with the current policy, from state s, across episode ends
    B = {k: [] for k in ("S", "A", "R", "S2", "F", "D", "P0")}; lens = []           # the batch; finished episodes' lengths
    for _ in range(N):                                                                # N steps
        p = d207.probs(pol, [s])[0]; a = int(rng.rand() < p[1]); s2, r, done, info = env.step(a)  # act
        for k, v in zip(B, (s, a, r, s2, info["fell"], done, p[a])):                  # keep the step...
            B[k].append(v)                                                            # ...field by field
        ep += 1                                                                       # this episode's length so far
        if done:                                                                      # the episode ended
            lens.append(ep); ep, s = 0, env.reset()                                   # its length; a new one
        else:                                                                         # it goes on
            s = s2                                                                    # next state
    return {k: np.array(v) for k, v in B.items()}, lens, s, ep                        # arrays; lengths; where play stopped; its length so far


def ppo(seed, steps=100_000, N=1024, epochs=4, mb=64, clip=0.2, lr=3e-3, vlr=1e-2, lam=0.95, gamma=GAMMA):  # train
    rng = np.random.RandomState(list(seed) + [0]); env = d203.CartPole(list(seed) + [1])  # actions' dice; starting states (as Day 207)
    pol = d207.policy_net(seed); opt = Adam(pol.net, lr)                              # the actor (Day 207's network) and its optimiser
    vnet = d207.policy_net(list(seed) + [2], out=1); vopt = Adam(vnet.net, vlr)       # the critic and its optimiser
    lens, t, s, ep, frac = [], 0, env.reset(), 0, []                                  # finished lengths; steps; state; its length; clipped share
    while t < steps:                                                                  # one batch at a time
        B, done_lens, s, ep = collect(env, pol, rng, N, s, ep); lens += done_lens; t += N  # play N steps
        X, X2 = ((B[k] / SCALE).astype(np.float32) for k in ("S", "S2"))              # scaled states
        V, V2 = vnet.forward(X)[:, 0], vnet.forward(X2)[:, 0]                         # the critic, before this batch's updates
        adv = gae(B["R"], V, V2, B["F"], B["D"], gamma, lam); ret = adv + V           # advantages; the critic's targets
        an = (adv - adv.mean()) / (adv.std() + 1e-8); off = 0                         # advantages normalised per batch; clipped count
        for _ in range(epochs):                                                       # several passes over the batch
            for b in np.split(rng.permutation(N), N // mb):                           # minibatches in random order
                rho = d207.probs(pol, B["S"][b])[np.arange(len(b)), B["A"][b]] / B["P0"][b]  # pi_new / pi_old
                w = clipped_weights(rho, an[b], clip); off += np.sum((w == 0) & (an[b] != 0))  # PPO's weights; how many clipped
                opt.step(pol.net, d207.score_grads(pol, B["S"][b], B["A"][b], w / len(b)))  # ascend the clipped objective
                Vb = vnet.forward(X[b])[:, 0]                                         # the critic on this minibatch
                gv, _ = vnet.backward(((Vb - ret[b]) / len(b))[:, None].astype(np.float32)); vopt.step(vnet.net, gv)  # squared error
        frac.append(off / (epochs * N))                                               # share of updates clipped, this batch
    return pol, vnet, np.array(lens), np.array(frac)                                  # actor, critic, lengths, clipped shares


def hand_check():                                       # small cases worked out by hand
    R, Z = np.ones(3), np.zeros(3); fell = done = np.array([False, False, True])      # a 3-step episode ending in a fall
    print(f"GAE, rewards 1, 1, 1, V = 0, gamma 0.5: lambda 1 {gae(R, Z, Z, fell, done, 0.5, 1.0).tolist()} "
          f"(returns 1.75, 1.5, 1); lambda 0 {gae(R, Z, Z, fell, done, 0.5, 0.0).tolist()} (one-step: 1, 1, 1)")
    V = np.ones(3)                                                                    # a critic that says 1 everywhere
    print(f"GAE with V = 1, lambda 1: {gae(R, V, V, fell, done, 0.5, 1.0).tolist()} (return minus V: 0.75, 0.5, 0)")
    nd = np.zeros(3, bool)                                                            # no end: the batch is cut after step 3
    print(f"cut by the batch, V = V' = 1, lambda 1: {gae(R, V, V, nd, nd, 0.5, 1.0).tolist()} "
          f"(last: 1 + 0.5 x 1 - 1 = 0.5; then 0.5 + 0.5 x 0.5 = 0.75; 0.5 + 0.5 x 0.75 = 0.875)")
    rho, adv = np.array([1.3, 1.3, 0.7, 0.7, 1.0]), np.array([1.0, -1.0, 1.0, -1.0, 1.0])  # five made-up steps
    print(f"clipped weights, clip 0.2: {clipped_weights(rho, adv).tolist()} "
          f"(1.3 with A > 0 and 0.7 with A < 0 have moved far enough: 0)")
    print(f"surrogate: {surrogate(rho, adv):.4f} ((1.2 - 1.3 + 0.7 - 0.8 + 1.0) / 5 = 0.16); "
          f"no clip {surrogate(rho, adv, 0):.4f} ((1.3 - 1.3 + 0.7 - 0.7 + 1.0) / 5 = 0.2)")
    env, pol = d203.CartPole([5, 1]), d207.policy_net([5])                            # a fresh policy on CartPole
    B, lens, s, ep = collect(env, pol, np.random.RandomState(5), 50, env.reset())     # 50 steps
    print(f"collect 50 steps: finished episodes {lens} + {ep} steps of the current one = {sum(lens) + ep}; "
          f"fields {list(B)}, each {len(B['R'])} long")
    pol, vnet, lens, frac = ppo([5], steps=2048)                                      # two batches of 1,024
    print(f"ppo, 2,048 steps: {len(frac)} batches; {len(lens)} episodes finished; share clipped per batch "
          f"{np.round(frac, 3).tolist()} (each batch's first minibatch has every ratio exactly 1 and clips nothing; after the policy moves, later ones may)")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
