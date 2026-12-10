"""
Day 207 Exercise -- REINFORCE in NumPy

The fifth of Week 30's parts for Day 209's build: a policy network for
CartPole, trained by REINFORCE, with or without a learned baseline.

    SCALE                       rough size of CartPole's four numbers (Day 206's)
    policy_net(seed, h, out)    4 -> h -> out network of Day 136's layers, last layer started tiny
    softmax(z), probs(net, S)   scores -> action probabilities
    sampler(net)                the stochastic policy as Day 203's policy(state, rng)
    play(env, net, rng)         one episode: states, actions, rewards
    weights(R, kind, V)         each step's weight: "whole" G_0, "textbook" gamma^t G_t, "plain" G_t, "baseline" G_t - V
    score_grads(net, S, A, w)   gradients of -sum_t w_t log pi(a_t | s_t)
    reinforce(seed, episodes, kind, lr, ...)   train; returns the policy and every episode's length
    evaluate(net, seed, n, greedy)             n episodes' lengths

NumPy only. Checked by hand: softmax, the four weightings on a 3-step
episode, one gradient on a 50/50 policy, and the sampler's frequency.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # one thread: these small matrices are fastest that way
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import sys                                             # sys: the import path

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # this week's parts
for w in ("week-20-generative-models-gans", "week-19-unsupervised-learning-ii"):  # the earlier weeks used here
    sys.path.insert(0, os.path.join(HERE, "..", w))     # put each on the import path
with contextlib.redirect_stdout(io.StringIO()):         # imported scripts may print
    import day136_exercise as d136                      # Day 136: Dense, Act, Net
    import day126_autoencoders as d126                  # Day 126: Adam
import day203_exercise as d203                          # Day 203: CartPole, run_episode, discounted_returns
Dense, Act, Net, Adam = d136.Dense, d136.Act, d136.Net, d126.Adam  # the layers and the optimiser, unchanged
GAMMA = 0.99                                            # the discount, as on Day 206


SCALE = np.array([2.4, 3.0, 0.21, 3.0], np.float32)    # rough size of each state number (Day 206's)


def policy_net(seed, h=32, out=2):                      # 4 state numbers -> 32 -> one score per action (or 1 value)
    rng = np.random.RandomState(seed)                                                 # the initial weights' dice
    net = Net([Dense(4, h, rng), Act("relu"), Dense(h, out, rng)])                    # Day 136's layers
    net.layers[-1].W *= 0.01                                                          # tiny last layer: start near 50/50 (or V near 0)
    return net                                                                        # ready


def softmax(z):                                         # scores -> probabilities, row by row
    e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)       # shifted first, so exp cannot overflow


def probs(net, S):                                      # action probabilities for a batch of raw states
    return softmax(net.forward((np.asarray(S) / SCALE).astype(np.float32)))          # scaled, as on Day 206


def sampler(net):                                       # the stochastic policy as Day 203's policy(state, rng)
    return lambda s, rng: int(rng.rand() < probs(net, [s])[0, 1])                     # push right with probability p(right)


def play(env, net, rng):                                # one episode: states, actions, rewards
    e = d203.run_episode(env, sampler(net), rng)                                      # Day 203's episode loop
    return np.array(e["states"][:-1]), np.array(e["actions"]), e["rewards"]          # the last state is never acted in


def weights(R, kind, V=None, gamma=GAMMA):              # how much each step's log-probability gradient counts
    G = d203.discounted_returns(R, gamma)                                             # G_t: discounted reward from step t on
    if kind == "whole":                                                               # the episode's whole return, at every step
        return np.full(len(R), G[0])                                                  # G_0
    if kind == "textbook":                                                            # Sutton and Barto: discounted from the start
        return gamma ** np.arange(len(R)) * G                                         # gamma^t G_t
    if kind == "plain":                                                               # what most code does: gamma^t dropped
        return G                                                                      # G_t
    return G - V                                                                      # "baseline": G_t minus a guess of it


def score_grads(net, S, A, w):                          # gradients of -sum_t w_t log pi(a_t | s_t) (a loss to descend)
    P = probs(net, S); d = P.copy(); d[np.arange(len(A)), A] -= 1                     # d(-log pi)/d scores = p - onehot(a)
    grads, _ = net.backward((d * w[:, None]).astype(P.dtype))                         # back through the network
    return grads                                                                      # one (dW, db) per layer


def reinforce(seed, episodes=300, kind="plain", lr=1e-2, vlr=1e-2, gamma=GAMMA, batch=1):  # train; one update per `batch` episodes
    rng = np.random.RandomState(list(seed) + [0]); env = d203.CartPole(list(seed) + [1])  # actions' dice; starting states
    pol = policy_net(seed); opt = Adam(pol.net, lr)                                   # the policy and its optimiser
    if kind == "baseline":                                                            # a second network guesses G_t from s_t
        vnet = policy_net(list(seed) + [2], out=1); vopt = Adam(vnet.net, vlr)        # the value network, V near 0 at first
    lens = []                                                                         # every training episode's length
    for _ in range(episodes // batch):                                                # one update per batch of episodes
        eps = [play(env, pol, rng) for _ in range(batch)]; lens += [len(e[2]) for e in eps]  # play
        S = np.concatenate([e[0] for e in eps]); A = np.concatenate([e[1] for e in eps])  # all states and actions
        if kind == "baseline":                                                        # value network first
            X = (S / SCALE).astype(np.float32); V = vnet.forward(X)[:, 0]             # its guesses, before it learns from this batch
            w = np.concatenate([weights(e[2], kind, V[k:k + len(e[2])]) for e, k in  # each episode with its own slice of V
                                zip(eps, np.cumsum([0] + [len(e[2]) for e in eps[:-1]]))])  # each episode's slice of V
            G = np.concatenate([d203.discounted_returns(e[2], gamma) for e in eps])    # targets for the value network
            gv, _ = vnet.backward(((V - G) / len(G))[:, None].astype(np.float32)); vopt.step(vnet.net, gv)  # squared error
        else:                                                                         # no value network
            w = np.concatenate([weights(e[2], kind) for e in eps])                    # the weights alone
        opt.step(pol.net, score_grads(pol, S, A, w / batch))                          # one Adam step for the policy
    return pol, np.array(lens)                                                        # the final policy, the lengths


def evaluate(net, seed, n, greedy=True):                # n episodes: always the likelier action, or sampled
    env = d203.CartPole(seed); rng = np.random.RandomState(list(seed) + [0])         # the episodes; dice if sampling
    pick = (lambda s, rng: int(probs(net, [s])[0].argmax())) if greedy else sampler(net)  # which policy
    return np.array([len(d203.run_episode(env, pick, rng)["rewards"]) for _ in range(n)])  # the lengths


def hand_check():                                       # small cases worked out by hand
    print(f"softmax of scores [0, ln 3]: {softmax(np.array([[0.0, np.log(3.0)]]))[0].round(4).tolist()} (by hand 1/4, 3/4)")
    R = np.ones(3)                                                                    # three steps, +1 each
    for k in ("whole", "textbook", "plain"):                                          # gamma 0.5: G = 1.75, 1.5, 1
        print(f"rewards 1, 1, 1 at gamma 0.5, {k:8s}: {weights(R, k, gamma=0.5).tolist()}")
    print(f"  by hand: whole [1.75, 1.75, 1.75]; textbook [1.75, 0.5 x 1.5, 0.25 x 1] = [1.75, 0.75, 0.25]; plain [1.75, 1.5, 1.0]")
    print(f"baseline V = 1 at every step: {weights(R, 'baseline', np.ones(3), gamma=0.5).tolist()} (by hand 0.75, 0.5, 0)")
    net = policy_net([0, 0]); net.layers[-1].W[...] = 0; net.layers[-1].b[...] = 0  # a policy that is exactly 50/50
    g = score_grads(net, np.zeros((1, 4)), np.array([1]), np.array([2.0]))           # one step: pushed right, weight 2
    print(f"50/50 policy, action right, weight 2: last-layer bias gradient {g[-1][1].tolist()} "
          f"(by hand 2 x (p - onehot) = 2 x [0.5, -0.5] = [1, -1]; descending it raises p(right))")
    net.layers[-1].b[...] = [0, np.log(3.0)]                                          # now p(right) = 3/4
    pick, rng = sampler(net), np.random.RandomState(0)                                # the stochastic policy
    print(f"p(right) = 0.75: chose right in {np.mean([pick(np.zeros(4), rng) for _ in range(20000)]):.4f} of 20,000 draws")
    S, A, R = play(d203.CartPole(0), net, np.random.RandomState(1))                   # one episode
    print(f"play returns one state, one action and one reward per step: {len(S)}, {len(A)}, {len(R)}")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
