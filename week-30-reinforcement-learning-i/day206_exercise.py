"""
Day 206 Exercise -- A Deep Q-Network in NumPy

The fourth of Week 30's parts for Day 209's build: Q-learning with a
neural network for CartPole, on Day 136's layers and Day 126's Adam.

    SCALE                       rough size of CartPole's four numbers (inputs are divided by it)
    qnet(seed, h)               4 -> h -> h -> 2 network of Day 136's Dense and Act layers
    copy_params(dst, src)       copy weights in place (the target network)
    Replay(cap, rng)            ring buffer: add(s, a, r, s2, done) -> slot; sample(m) -> m random slots
    dqn_loss_grad(net, tgt, S, A, R, S2, D, gamma)   Huber loss on the actions taken, and d loss / d Q
    train_dqn(seed, steps, replay, target, ...)      DQN; returns the network, what watch(net) measured, and snapshots
    evaluate(net, seed, n)      n greedy episodes: lengths, pole and cart failures, start Q
    load(net, snapshot)         put a snapshot back into a network

NumPy only. Checked by hand: the ring buffer, the targets and Huber loss
on a network whose output is fixed, and the value of lasting 500 steps.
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
import day203_exercise as d203                          # Day 203: CartPole
Dense, Act, Net, Adam = d136.Dense, d136.Act, d136.Net, d126.Adam  # the layers and the optimiser, unchanged


SCALE = np.array([2.4, 3.0, 0.21, 3.0], np.float32)    # rough size of each state number: inputs near -1..1


def qnet(seed, h=64):                                   # 4 state numbers -> 64 -> 64 -> one Q value per action
    rng = np.random.RandomState(seed)                                                 # the initial weights' dice
    return Net([Dense(4, h, rng), Act("relu"), Dense(h, h, rng), Act("relu"), Dense(h, 2, rng)])  # Day 136's layers


def copy_params(dst, src):                              # make dst's weights equal src's, in place
    for (W1, b1), (W2, b2) in zip(dst.net, src.net):                                  # layer by layer
        W1[...] = W2; b1[...] = b2                                                    # [...] writes into the same arrays


class Replay:                                           # a ring buffer of past steps, sampled at random
    def __init__(self, cap, rng):                       # cap steps; rng for sampling
        self.S, self.S2 = np.zeros((cap, 4), np.float32), np.zeros((cap, 4), np.float32)  # states and next states
        self.A, self.R, self.D = np.zeros(cap, int), np.zeros(cap, np.float32), np.zeros(cap, np.float32)  # actions, rewards, ended
        self.cap, self.n, self.rng = cap, 0, rng                                      # size, steps stored so far, dice

    def add(self, s, a, r, s2, d):                      # store one step (oldest overwritten once full)
        i = self.n % self.cap; self.S[i], self.A[i], self.R[i], self.S2[i], self.D[i] = s, a, r, s2, d  # into slot i
        self.n += 1; return i                                                         # count it; where it went

    def sample(self, m):                                # m random slots among those filled
        return self.rng.randint(min(self.n, self.cap), size=m)                        # with replacement


def dqn_loss_grad(net, tgt, S, A, R, S2, D, gamma):     # Huber loss on the chosen actions, and d loss / d Q
    y = R + gamma * (1 - D) * tgt.forward(S2).max(1)                                  # targets: reward + discounted best next Q
    Q = net.forward(S); m = len(A); d = Q[np.arange(m), A] - y                        # Q of the actions taken; the errors
    loss = np.where(np.abs(d) <= 1, 0.5 * d * d, np.abs(d) - 0.5).mean()              # Huber: square near 0, straight beyond 1
    dQ = np.zeros_like(Q); dQ[np.arange(m), A] = np.clip(d, -1, 1) / m                # gradient only where an action was taken
    return loss, dQ                                                                   # for backward


def train_dqn(seed, steps=40000, replay=True, target=True, lr=1e-3, batch=64, cap=20000, sync=500, gamma=0.99,  # every setting, fixed in advance
              eps_end=0.05, eps_steps=10000, start=1000, every=2000, watch=None):  # DQN on CartPole; watch(net) every `every` steps
    rng = np.random.RandomState(seed); env = d203.CartPole(seed)                      # the agent's dice; the training episodes
    net = qnet(seed); tgt = qnet(seed); copy_params(tgt, net); opt = Adam(net.net, lr)  # network, its frozen copy, Adam
    mem = Replay(cap, rng); s = env.reset() / SCALE; hist, snaps = [], []             # memory; first state (scaled); records
    for t in range(steps):                                                            # one environment step at a time
        eps = max(eps_end, 1 - (1 - eps_end) * t / eps_steps)                         # exploration: 1 falling to 0.05
        a = rng.randint(2) if rng.rand() < eps else int(net.forward(s[None])[0].argmax())  # epsilon-greedy
        s2, r, done, info = env.step(a); s2 = s2 / SCALE                              # act
        i = mem.add(s, a, r, s2, float(done and info["fell"]))                       # a time-limit cut is not an end: keep the future
        s = env.reset() / SCALE if done else s2                                       # next episode, or carry on
        if mem.n >= start:                                                            # learn once there is some memory
            idx = mem.sample(batch) if replay else np.array([i])                      # random past steps, or just this one
            _, dQ = dqn_loss_grad(net, tgt if target else net, mem.S[idx], mem.A[idx], mem.R[idx], mem.S2[idx], mem.D[idx], gamma)  # targets from the frozen copy (or the network itself)
            grads, _ = net.backward(dQ); opt.step(net.net, grads)                     # one Adam step (backward follows the last forward)
            if target and t % sync == 0:                                              # every `sync` steps...
                copy_params(tgt, net)                                                 # ...the target catches up
        if watch is not None and (t + 1) % every == 0:                                # measured during training
            hist.append(watch(net)); snaps.append([p.copy() for pr in net.net for p in pr])  # the measurement; a snapshot
    return net, hist, snaps                                                           # final network, history, snapshots


def evaluate(net, seed, n):                             # n greedy episodes: lengths, and how each failed
    env = d203.CartPole(seed); L, pole, cart, q0 = [], 0, 0, []                       # episodes from this seed
    for _ in range(n):                                                                # each episode
        s = env.reset(); q0.append(net.forward((s / SCALE)[None])[0].max())           # best Q at the start state
        for t in range(1, 10 ** 6):                                                   # until it ends
            s, r, done, info = env.step(int(net.forward((s / SCALE)[None])[0].argmax()))  # greedy action
            if done:                                                                  # over
                break                                                                 # stop
        L.append(t); f = info["fell"]                                                 # length; a failure (not the time limit)?
        pole += bool(f and abs(s[2]) > d203.TH_MAX); cart += bool(f and abs(s[0]) > d203.X_MAX)  # which limit was crossed
    return np.array(L), pole, cart, float(np.mean(q0))                                # lengths, causes, start Q


def load(net, snap):                                    # put a snapshot's weights into net
    for p, v in zip([p for pr in net.net for p in pr], snap):                          # each array
        p[...] = v                                                                    # in place
    return net                                                                        # for chaining


def hand_check():                                       # small cases worked out by hand
    mem = Replay(3, np.random.RandomState(0))                                         # room for 3 steps
    slots = [mem.add(np.full(4, k), k % 2, 1.0, np.zeros(4), 0.0) for k in range(5)]  # store 5
    print(f"ring buffer of 3, five steps stored in slots {slots} (by hand 0, 1, 2, 0, 1); first state now {mem.S[0].tolist()} "
          f"(the 4th step's); samples {sorted(set(mem.sample(100).tolist()))} (only slots 0 to 2)")
    net, tgt = qnet(0), qnet(1)                                                       # two different networks
    for n in (net, tgt):                                                              # make both output exactly [1, 2]
        n.layers[-1].W[...] = 0; n.layers[-1].b[...] = [1, 2]                         # last layer: weights 0, biases 1 and 2
    S = np.zeros((2, 4), np.float32); A = np.array([0, 1])                            # two steps: actions 0 and 1
    loss, dQ = dqn_loss_grad(net, tgt, S, A, np.ones(2), S, np.zeros(2), 0.5)         # reward 1, gamma 0.5, not ended
    print(f"Q = [1, 2] everywhere, reward 1, gamma 0.5: target 1 + 0.5 x 2 = 2; errors -1 (action 0) and 0 (action 1); "
          f"Huber 0.5 x 1 = 0.5 and 0, mean {loss:.2f} (by hand 0.25); dQ {dQ.tolist()} (by hand -1 / 2 on action 0)")
    loss, dQ = dqn_loss_grad(net, tgt, S, A, np.ones(2), S, np.ones(2), 0.5)          # the same steps, but both ended
    print(f"both ended: target 1; errors 0 and 1; loss {loss:.2f} (by hand 0.25); dQ {dQ.tolist()}")
    loss, dQ = dqn_loss_grad(net, tgt, S[:1], A[:1], np.array([-2.0]), S[:1], np.ones(1), 0.5)  # error 1 - (-2) = 3
    print(f"an error of 3: Huber loss {loss:.2f} (by hand 3 - 0.5 = 2.5); gradient {dQ[0, 0]:.0f} (capped at 1, not 3)")
    copy_params(tgt, qnet(5)); copy_params(net, tgt)                                  # copy weights across
    print(f"after copy_params the two networks agree: {all(np.array_equal(a[0], b[0]) for a, b in zip(net.net, tgt.net))}")
    print(f"value of lasting 500 steps at gamma 0.99: {(1 - 0.99 ** 500) / 0.01:.2f} (a geometric sum: (1 - 0.99^500) / 0.01)")


if __name__ == "__main__":  # run as a script
    hand_check()            # the checks
