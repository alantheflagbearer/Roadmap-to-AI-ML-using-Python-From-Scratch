"""
Day 208 Exercise -- Actor-Critic in NumPy

The sixth of Week 30's parts for Day 209's build: an actor-critic for
CartPole that updates every K steps, built on Day 207's policy network.

    critic_grads(vnet, S, y)              gradients of 1/2 mean (V(s) - y)^2, targets held fixed
    kstep_targets(R, fell, done, V2, gamma)   rewards to the chunk's end, then the critic's guess (0 after a fall)
    actor_critic(seed, episodes, K, lr, vlr, gamma)   train; returns the actor and every episode's length
    nstep_advantage(R, V, n, gamma)       n rewards + gamma^n V(s_t+n) - V(s_t), for a whole episode

NumPy only. Checked by hand: the targets of 3-step chunks (cut mid-episode,
and with a fall inside), n-step advantages for n = 1 and n = all, and the
critic's gradient on a network that outputs 0.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread: these small matrices are fastest that way
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # this week's parts
import day207_exercise as d207                          # Day 207: policy_net, probs, score_grads, evaluate (and Day 136's layers, Adam)
d203 = d207.d203                                        # Day 203: CartPole, run_episode, discounted_returns
Dense, Net, Adam = d207.Dense, d207.Net, d207.Adam      # the layers and the optimiser, unchanged
SCALE, GAMMA = d207.SCALE, 0.99                         # state scale; discount


def critic_grads(vnet, S, y):                           # gradients of 1/2 mean (V(s) - y)^2, targets y held fixed
    V = vnet.forward((np.asarray(S) / SCALE).astype(np.float32))[:, 0]               # the critic's guesses
    grads, _ = vnet.backward(((V - y) / len(y))[:, None].astype(V.dtype))            # back through the network
    return grads, V                                                                   # gradients, and the guesses


def kstep_targets(R, fell, done, V2, gamma=GAMMA):      # targets for a chunk of K steps, worked backwards
    y, G = np.zeros(len(R)), 0.0                                                      # one target per step; the running return
    for i in range(len(R) - 1, -1, -1):                                               # last step first
        if fell[i]:                                                                   # the pole fell: nothing follows
            nxt = 0.0                                                                 # no future
        elif done[i] or i == len(R) - 1:                                              # cut at 500 steps, or the chunk's last step
            nxt = V2[i]                                                               # the critic's guess for the next state
        else:                                                                         # the episode goes on inside the chunk
            nxt = G                                                                   # the target already worked out for step i + 1
        G = R[i] + gamma * nxt; y[i] = G                                              # this reward plus the discounted rest
    return y                                                                          # one target per step


def actor_critic(seed, episodes=300, K=32, lr=3e-3, vlr=1e-2, gamma=GAMMA):  # train; one update per K steps
    rng = np.random.RandomState(list(seed) + [0]); env = d203.CartPole(list(seed) + [1])  # actions' dice; starting states (as Day 207)
    pol = d207.policy_net(seed); opt = Adam(pol.net, lr)                              # the actor and its optimiser (Day 207's)
    vnet = d207.policy_net(list(seed) + [2], out=1); vopt = Adam(vnet.net, vlr)       # the critic and its optimiser
    lens, t, s = [], 0, env.reset()                                                   # finished lengths; steps so far; the state
    while len(lens) < episodes:                                                       # until enough episodes have ended
        S, A, R, S2, F, D = [], [], [], [], [], []                                    # one chunk of K steps
        for _ in range(K):                                                            # K steps, across episode ends
            a = int(rng.rand() < d207.probs(pol, [s])[0, 1]); s2, r, done, info = env.step(a); t += 1  # act
            S.append(s); A.append(a); R.append(r); S2.append(s2); F.append(info["fell"]); D.append(done)  # keep the step
            s = s2                                                                    # move on
            if done:                                                                  # an episode ended
                lens.append(t); t = 0; s = env.reset()                                # record it; start the next
        V2 = vnet.forward((np.array(S2) / SCALE).astype(np.float32))[:, 0]           # the critic's guesses for the next states
        y = kstep_targets(np.array(R), F, D, V2, gamma)                               # targets
        gv, V = critic_grads(vnet, S, y); vopt.step(vnet.net, gv)                     # the critic moves towards them
        opt.step(pol.net, d207.score_grads(pol, np.array(S), np.array(A), (y - V) / len(y)))  # the actor: advantage y - V
    return pol, np.array(lens[:episodes])                                             # the final actor; the lengths


def nstep_advantage(R, V, n, gamma=GAMMA):              # n rewards, then the critic, minus the critic now (a whole episode)
    T = len(R); G = d203.discounted_returns(R, gamma)                                 # G_t for every step
    Gp, Vp = np.append(G, np.zeros(n)), np.append(V, np.zeros(n))                     # nothing after the episode's end
    return G - gamma ** n * Gp[n:n + T] + gamma ** n * Vp[n:n + T] - V                # sum of n rewards + gamma^n V(s_t+n) - V(s_t)


def hand_check():                                       # small cases worked out by hand
    F3 = [False] * 3                                                                  # no falls, no ends
    y = kstep_targets(np.ones(3), F3, F3, np.array([7.0, 8.0, 10.0]), 0.5)            # cut mid-episode, critic guesses 10 at the end
    print(f"3 steps, gamma 0.5, cut mid-episode, V(next) = 10 after the last: {y.tolist()} "
          f"(by hand: 1 + 0.5 x 10 = 6, 1 + 0.5 x 6 = 4, 1 + 0.5 x 4 = 3)")
    y = kstep_targets(np.ones(3), [False, True, False], [False, True, False], np.full(3, 5.0), 0.5)  # a fall at the 2nd step
    print(f"3 steps, a fall at the second, V(next) = 5: {y.tolist()} (by hand: 1 + 0.5 x 5 = 3.5; 1 (fell); 1 + 0.5 x 1 = 1.5)")
    y = kstep_targets(np.ones(2), [False, False], [False, True], np.array([5.0, 9.0]), 0.5)  # cut by the time limit at the end
    print(f"2 steps, the time limit at the second, V(next) = 9: {y.tolist()} (by hand: 1 + 0.5 x 9 = 5.5; 1 + 0.5 x 5.5 = 3.75)")
    A1 = nstep_advantage(np.ones(3), np.full(3, 2.0), 1, 0.5)                         # one-step advantages
    Aall = nstep_advantage(np.ones(3), np.full(3, 2.0), 10, 0.5)                      # longer than the episode
    print(f"rewards 1, 1, 1; V = 2 everywhere; gamma 0.5: n = 1 {A1.tolist()} (by hand 1 + 1 - 2 = 0, 0, 1 + 0 - 2 = -1); "
          f"n = 10 {Aall.tolist()} (G - V: 1.75 - 2, 1.5 - 2, 1 - 2)")
    vnet = d207.policy_net([0], out=1); vnet.layers[-1].W[...] = 0; vnet.layers[-1].b[...] = 0  # a critic that outputs 0
    g, V = critic_grads(vnet, np.zeros((2, 4)), np.array([2.0, 4.0]))                 # targets 2 and 4
    print(f"critic outputting 0, targets 2 and 4: last bias gradient {g[-1][1].tolist()} (by hand mean(0 - y) = -3)")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
