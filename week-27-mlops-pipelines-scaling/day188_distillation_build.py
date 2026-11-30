"""
Day 188: Knowledge Distillation, and Week 27's Build -- a Small Student Taught by a Large Teacher, Then Compressed

Distillation trains a small network (the student) on a larger model's answers
(the teacher's) instead of, or as well as, the true labels. The teacher's
answers are probabilities, not just 0 or 1: they say how sure it was, and the
student can learn that too (Hinton, Vinyals and Dean, 2015).

Today's teacher is five of Day 184's networks (87 -> 64 -> 32 -> 1), each
trained data-parallel on 4 simulated workers, with their probabilities
averaged. The students are far smaller. The day is also Week 27's build: the
data comes through Day 182's pipeline and Day 183's feature store, and the
chosen student is trained in bfloat16 (Day 185), pruned (Day 187) and run in
int8 (Day 186).

  1. the data: Day 182's pipeline loads both Adult files; Day 183's store serves the 87 columns
  2. the teacher: five networks trained data-parallel (Day 184), averaged
  3. distillation: students of three sizes, from the labels or from the teacher, learning rate tuned for each
  4. the temperature, and what it was confounded with
  5. few labels: the teacher labels rows that have none
  6. the build: the student trained in bfloat16, pruned, and run in int8
  7. the test file, once

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 to 27 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import io                                              # io: StringIO, where imported output goes
import shutil                                          # shutil: removing the temporary folder
import sys                                             # sys: the import path
import tempfile                                        # tempfile: a folder for the two SQLite files
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Days 182 to 187 live here
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "week-17-classical-ml-kernels-ensembles"))  # Day 117: AUC
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day182_exercise as d182                      # Day 182: the pipeline; it imports Day 161
    import day183_exercise as d183                      # Day 183: the feature store
    import day187_exercise as d187                      # Day 187: pruning; it imports Days 186, 185, 184, 170 and 126
    import day117_exercise as d117                      # Day 117: roc_auc
d186 = d187.d186; d185 = d186.d185; d184 = d185.d184    # Days 186 (quantization), 185 (mixed precision), 184 (data parallel)
d161, d170, d126 = d182.d161, d187.d170, d187.d126      # Adult; SGD; the network

SIZES, ACTS, BATCH = d187.SIZES, d187.ACTS, d187.BATCH  # the teacher's networks: Day 184's; batch 128
SEEDS = (0, 1, 2)                                       # three students per setting
TEACHERS, WORKERS, PER = 5, 4, 32                       # networks in the teacher; simulated workers; rows per worker per step
T_LRS, T_EPOCHS = (0.1, 0.3, 1.0), (10, 20)             # the teacher's networks: rates and passes tried (0.1, 10: Day 185's)
STUDENTS = ([87, 4, 1], [87, 8, 4, 1], [87, 16, 8, 1])  # three student sizes
METHODS = (("labels", 1, 0.0), ("T=1, a=0.5", 1, 0.5), ("T=1, a=1", 1, 1.0),  # (name, temperature, teacher's weight a):
           ("T=4, a=0.5", 4, 0.5), ("T=4, a=1", 4, 1.0))                     # a = 0 is training on the labels alone
LRS, EPOCHS = (0.03, 0.1, 0.3, 1.0), 10                 # learning rates tried for every method; passes over the rows
FEW, FEW_EPOCHS = (500, 2000), (20, 60)                 # section 5: labelled rows kept; epochs tried on them (rates 0.1, 0.3)
STUDENT = [87, 16, 8, 1]                                # the build's student
SPARSITIES, STEPS, FT_LR, TOL = (0.5, 0.7, 0.8, 0.9), 4, 0.1, 0.002  # pruning: tried; steps; fine-tuning rate; allowed loss
CAL_ROWS = 2048                                         # fitting rows used to calibrate the int8 activations


# =============================================================================
# THE PARTS (Day 188's own; the week's parts are imported above)
# =============================================================================
def acts_of(sizes):                                     # ReLU hidden layers, a linear output
    return ["relu"] * (len(sizes) - 2) + ["linear"]                                   # one per layer


def predict(net, X):                                    # a network's logits (float32 forward)
    return d126.forward(net, X, acts_of([W.shape[0] for W, _ in net] + [1]))[-1][:, 0]  # one per row


def teacher_logits(nets, X):                            # the ensemble: the mean of the networks' probabilities, as a logit
    p = np.mean([d126.sigmoid(predict(n, X)) for n in nets], 0)                       # averaged probabilities
    p = np.clip(p, 1e-7, 1 - 1e-7)                                                    # away from 0 and 1
    return (np.log(p) - np.log1p(-p)).astype(np.float32)                              # log(p / (1 - p))


def distill_loss(z, zt, y, T, alpha):                   # (1 - a) log loss on the labels + a T^2 log loss against the teacher at T
    hard = np.mean(np.logaddexp(0, z) - y * z)                                        # the labels' log loss
    pt = d126.sigmoid(zt / T)                                                         # the teacher's softened probabilities
    soft = np.mean(np.logaddexp(0, z / T) - pt * z / T)                               # log loss against them, both at temperature T
    return float((1 - alpha) * hard + alpha * T * T * soft)                           # T^2 keeps the soft part's gradient in scale


def distill_grad(z, zt, y, T, alpha):                   # each row's gradient of distill_loss (times the row count)
    return (1 - alpha) * (d126.sigmoid(z) - y) + alpha * T * (d126.sigmoid(z / T) - d126.sigmoid(zt / T))  # by the chain rule


def blended(zt, y, alpha):                              # at T = 1 the same gradient comes from plain log loss against this label
    return (alpha * d126.sigmoid(zt) + (1 - alpha) * y).astype(np.float32)           # a mix of the teacher's probability and the label


def train_student(X, y, zt, sizes, T, alpha, lr, epochs, seed, fmt="fp32", batch=BATCH):  # SGD on distill_loss; fmt: Day 185's formats
    acts = acts_of(sizes); net = d126.init_net(sizes, seed); rng = np.random.RandomState(seed + 7)  # shape; start; batch order
    zt = np.zeros(len(y), np.float32) if zt is None else zt                           # no teacher: only used when alpha is 0
    for _ in range(epochs):                                                           # passes over the rows
        o = rng.permutation(len(y))                                                   # a new order each pass
        for s in range(0, len(o), batch):                                             # each batch
            i = o[s:s + batch]; A = d185.forward_lp(net, X[i], acts, fmt)             # its rows; forward in fmt
            d = (distill_grad(A[-1][:, 0], zt[i], y[i], T, alpha) / len(i))[:, None].astype(np.float32)  # the loss's gradient
            for (W, b), (gW, gb) in zip(net, d185.backward_lp(net, A, acts, d185.round_to(d, fmt), fmt)):  # backward in fmt
                W -= lr * gW; b -= lr * gb                                            # float32 master weights
    return net                                                                        # the student


def scores(z, y):                                       # log loss, AUC and accuracy of logits z
    return (float(np.mean(np.logaddexp(0, z) - y * z)), d117.roc_auc(y, z), float(((z > 0) == y).mean()))  # three numbers


# =============================================================================
# THE EXPERIMENTS
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 70 + "\n" + title + "\n" + "=" * 70)                          # printed


def ll(z, y):                                           # log loss alone
    return float(np.mean(np.logaddexp(0, z) - y * z))                                 # without the AUC's cost


def mean_ll(make, X, y):                                # validation log loss of make(seed), mean over the seeds
    return float(np.mean([ll(predict(make(s), X), y) for s in SEEDS]))                # one number


def adult_view_fn(cols, ref):                           # Day 183's view function: Day 161's 87 columns, scaled with the fitting rows
    X = d161.onehot_matrix(cols, ref)                                                 # numbers standardised, categories one-hot
    for e in range(len(X)):                                                           # each row
        yield e, 0.0, X[e]                                                            # entity = row number; time 0 (no timestamps)


def demo_data(tmp):                                     # section 1
    head("1. THE DATA: DAY 182'S PIPELINE, DAY 183'S FEATURE STORE")                  # banner
    db = os.path.join(tmp, "adult.db"); pipe = d182.Pipeline(db)                      # one SQLite file, Day 182's contract
    for name in ("adult.data", "adult.test"):                                         # both files
        r = pipe.run(os.path.join(d161.DATA, name))                                   # extract, check, load
        print(f"{name}: {r['status']}, {r['accepted']:,} rows accepted, {r['quarantined']:,} quarantined "
              f"({', '.join(f'{k}: {v:,}' for k, v in r['why'].items())})")
    tr, te = d182.read_table(db, ["adult.data"]), d182.read_table(db, ["adult.test"])  # each file's rows
    fit, val = d161.split_rows(len(tr["y"])); ref = {c: tr[c][fit] for c in tr}       # Week 24's split; fitting-row statistics
    st = d183.FeatureStore(os.path.join(tmp, "features.db")); X = []                  # a store; the two matrices
    for name, cols in (("adult_onehot", tr), ("adult_onehot_test", te)):              # one view per file
        v = d183.FeatureView(name, 1, [f"x{j}" for j in range(87)], adult_view_fn, {}, np.zeros(87))  # 87 columns
        st.register(v); n = st.materialize(v, cols, ref)                              # registered; written to both stores
        X.append(st.online(v, np.arange(len(cols["y"]))).astype(np.float32))         # read back for every row
        same = np.array_equal(X[-1], d161.onehot_matrix(cols, ref).astype(np.float32))  # against computing it directly
        print(f"{v.key}: {n:,} rows x {X[-1].shape[1]} columns; equal to Day 161's columns computed directly: {same}")
    D = dict(Xf=X[0][fit], yf=tr["y"][fit].astype(np.float32), Xv=X[0][val], yv=tr["y"][val].astype(np.float32))  # fit, validate
    test = dict(X=X[1], y=te["y"].astype(np.float32))                                 # set aside
    print(f"{len(fit):,} fitting rows, {len(val):,} validation rows; the {len(te['y']):,} test rows are not used until section 7")
    return D, test                                                                    # the data


def train_teacher(X, y, lr, epochs):                    # 5 networks, each trained data-parallel on 4 simulated workers
    out = []                                                                          # the networks
    for k in range(TEACHERS):                                                         # each network
        dp = d184.DataParallel(SIZES, ACTS, WORKERS, d170.SGD, lr, seed=100 + k)      # 4 replicas of one start
        out.append(d184.train_dp(dp, X, y, epochs, PER, 100 + k))                     # trained; replicas identical at the end
    return out, dp                                                                    # the networks; the last run's bookkeeping


def demo_teacher(D):                                    # section 2
    head("2. THE TEACHER: FIVE NETWORKS TRAINED DATA-PARALLEL (DAY 184)")             # banner
    nw = sum(W.size for W, _ in d126.init_net(SIZES, 0))                              # weights per network
    print(f"each network {SIZES} ({nw:,} weights): {WORKERS} simulated workers x {PER} rows = batches of {WORKERS * PER}, "
          f"SGD; gradients summed by Day 184's ring all-reduce; the teacher = the mean of the 5 networks' probabilities")
    res, t0 = {}, time.perf_counter()                                                 # results by (lr, epochs); a clock
    for lr in T_LRS:                                                                  # each learning rate
        for ep in T_EPOCHS:                                                           # each length
            nets, dp = train_teacher(D["Xf"], D["yf"], lr, ep)                        # trained
            P = np.array([d126.sigmoid(predict(n, D["Xv"])) for n in nets])           # each network's probabilities
            one = np.mean([ll(predict(n, D["Xv"]), D["yv"]) for n in nets])           # one network, on average
            res[(lr, ep)] = (nets, ll(teacher_logits(nets, D["Xv"]), D["yv"]), one, P.std(0).mean())  # kept
            print(f"  lr {lr}, {ep} epochs: teacher log loss {res[(lr, ep)][1]:.4f}; one network {one:.4f}; "
                  f"spread between the networks (mean std of their probabilities) {res[(lr, ep)][3]:.4f}")
    k = min(res, key=lambda c: res[c][1]); nets = res[k][0]                           # chosen on the validation rows
    s = scores(teacher_logits(nets, D["Xv"]), D["yv"])                                # its scores
    print(f"chosen: lr {k[0]}, {k[1]} epochs: log loss {s[0]:.4f}, AUC {s[1]:.4f}, accuracy {s[2]:.4f}; {TEACHERS * nw:,} weights; "
          f"replicas differ by {dp.spread()} after training; all {len(res) * TEACHERS} networks in {time.perf_counter() - t0:.0f} s")
    return nets, s, res                                                               # the teacher, its scores, the grid


def demo_sizes(D, zf):                                  # section 3
    head("3. DISTILLATION: STUDENTS OF THREE SIZES, LEARNING RATE TUNED FOR EACH")   # banner
    rng = np.random.RandomState(0); z, zt = rng.randn(6) * 2, rng.randn(6) * 2; y = (rng.rand(6) > 0.5).astype(float)  # six rows
    e = np.eye(6) * 1e-6                                                              # a small step for each row's logit
    for T, a in ((1, 0.5), (4, 0.7)):                                                 # two settings
        num = np.array([(distill_loss(z + e[j], zt, y, T, a) - distill_loss(z - e[j], zt, y, T, a)) / 2e-6 for j in range(6)])  # numeric
        print(f"gradient check, T={T}, a={a}: largest difference from finite differences "
              f"{np.abs(num - distill_grad(z, zt, y, T, a) / 6).max():.1e}")
    print(f"at T=1 the distillation gradient equals plain log loss against the blended label a p_teacher + (1 - a) y: "
          f"largest difference {np.abs(distill_grad(z, zt, y, 1, 0.5) - (d126.sigmoid(z) - blended(zt, y, 0.5))).max():.1e}")
    print(f"validation log loss, mean of 3 seeds, {EPOCHS} epochs; every method at each learning rate; "
          "a = the teacher's weight in the loss (a = 1: the labels are not used)")
    out = {}                                                                          # results by (size, method, lr)
    for sizes in STUDENTS:                                                            # each student size
        print(f"student {sizes} ({sum(a * b for a, b in zip(sizes[:-1], sizes[1:])):,} weights):")  # its size
        for name, T, a in METHODS:                                                    # each method
            for lr in LRS:                                                            # each learning rate
                out[(str(sizes), name, lr)] = mean_ll(lambda s: train_student(D["Xf"], D["yf"], zf, sizes, T, a, lr, EPOCHS, s),  # trained,
                                                      D["Xv"], D["yv"])               # scored
            best = min(LRS, key=lambda r: out[(str(sizes), name, r)])                 # chosen on the validation rows
            print(f"  {name:<11} " + "  ".join(f"lr {r}: {out[(str(sizes), name, r)]:.4f}" for r in LRS)
                  + f"   best {out[(str(sizes), name, best)]:.4f} (lr {best})")
    return out                                                                        # for sections 4 and 6 and the figure


def demo_temperature(D, zf, sz):                        # section 4
    head("4. THE TEMPERATURE, AND WHAT IT WAS CONFOUNDED WITH")                       # banner
    for T in (1, 2, 4):                                                               # what T does to the targets
        p = d126.sigmoid(zf / T)                                                      # the teacher's probabilities at T
        print(f"T={T}: teacher's probabilities on the fitting rows below 0.05 or above 0.95: {((p < 0.05) | (p > 0.95)).mean():.3f}; "
              f"mean distance from 0.5: {np.abs(p - 0.5).mean():.3f}")
    net = train_student(D["Xf"], D["yf"], None, STUDENTS[1], 1, 0.0, 0.1, EPOCHS, 0)  # a student trained on the labels
    z = predict(net, D["Xf"])                                                         # its logits
    g = {T: np.abs(distill_grad(z, zf, D["yf"], T, 1.0)).mean() for T in (1, 4)}      # the soft part's gradient size at T
    print(f"gradient size for that student [87, 8, 4, 1], a=1: mean |gradient| at T=1 {g[1]:.4f}, at T=4 {g[4]:.4f} "
          f"({g[4] / g[1]:.2f}x): at the same learning rate, T=4 takes larger steps")
    s = str(STUDENTS[1])                                                              # the middle student
    for name in ("labels", "T=1, a=1", "T=4, a=1"):                                   # three methods
        best = min(LRS, key=lambda r: sz[(s, name, r)])                               # its best rate
        print(f"  {name:<9}: at lr 0.1 {sz[(s, name, 0.1)]:.4f}; at its best rate ({best}) {sz[(s, name, best)]:.4f}")
    return g                                                                          # for the guide


def demo_few(D):                                        # section 5
    head("5. FEW LABELS: THE TEACHER LABELS ROWS THAT HAVE NONE")                     # banner
    perm = np.random.RandomState(42).permutation(len(D["yf"])); out = {}             # which rows keep their labels; results
    print(f"student {STUDENT}; mean of 3 seeds; every setting chosen by validation log loss; the teacher is 5 networks "
          f"trained data-parallel on the labelled rows only")
    for n in FEW:                                                                     # each number of labelled rows
        L = perm[:n]; XL, yL = D["Xf"][L], D["yf"][L]                                 # the labelled rows
        tg = {(lr, ep): train_teacher(XL, yL, lr, ep)[0] for lr in (0.1, 0.3) for ep in FEW_EPOCHS}  # teachers on the n rows
        tk = min(tg, key=lambda c: ll(teacher_logits(tg[c], D["Xv"]), D["yv"])); nets = tg[tk]  # the best, on validation
        zt = teacher_logits(nets, D["Xf"]); tv = scores(teacher_logits(nets, D["Xv"]), D["yv"])  # its answers for every row
        print(f"{n:,} labelled rows: teacher (lr {tk[0]}, {tk[1]} epochs) log loss {tv[0]:.4f}, AUC {tv[1]:.4f}, accuracy {tv[2]:.4f}")
        zero = np.zeros(len(D["yf"]), np.float32)                                     # no labels for the other rows
        ways = (("labels, the n rows", lambda lr, ep, s: train_student(XL, yL, None, STUDENT, 1, 0.0, lr, ep, s), FEW_EPOCHS),  # labels only
                ("teacher + labels, the n rows (a=0.5)", lambda lr, ep, s: train_student(XL, yL, zt[L], STUDENT, 1, 0.5, lr, ep, s),  # the teacher's answers
                 FEW_EPOCHS),                                                         # distilled on the same rows
                ("teacher's probabilities, all rows (a=1)", lambda lr, ep, s: train_student(D["Xf"], zero, zt, STUDENT, 1, 1.0,  # its probabilities
                                                                                            lr, ep, s), (EPOCHS,)),  # every row, no labels
                ("teacher's 0/1 answers, all rows", lambda lr, ep, s: train_student(D["Xf"], (zt > 0).astype(np.float32), None,  # its answers rounded
                                                                                    STUDENT, 1, 0.0, lr, ep, s), (EPOCHS,)))  # the control
        for name, make, eps in ways:                                                  # each way of teaching
            R = {(lr, ep): np.mean([scores(predict(make(lr, ep, s), D["Xv"]), D["yv"]) for s in SEEDS], 0)  # mean scores
                 for lr in (0.1, 0.3) for ep in eps}                                  # over a small grid
            k = min(R, key=lambda c: R[c][0]); out[(n, name)] = R[k]                  # the best by log loss
            print(f"  {name:<40} log loss {R[k][0]:.4f}, AUC {R[k][1]:.4f}, accuracy {R[k][2]:.4f} (lr {k[0]}, {k[1]} epochs); "
                  + "all settings: " + ", ".join(f"{c[0]}/{c[1]} {R[c][0]:.4f}" for c in sorted(R)))
        out[(n, "teacher")] = tv                                                      # for the figure
    return out                                                                        # for the figure


def bench(fns, reps):                                   # median ms of each function, timed in interleaved rounds
    for f in fns.values():                                                            # one warm-up each
        f()                                                                           # run
    ts = {k: [] for k in fns}                                                         # times per function
    for _ in range(reps):                                                             # rounds: this CPU's speed drifts
        for k, f in fns.items():                                                      # each function once per round
            t0 = time.perf_counter(); f(); ts[k].append(time.perf_counter() - t0)     # timed
    return {k: float(np.median(v)) * 1e3 for k, v in ts.items()}                      # medians in ms


def demo_build(D, nets, zf, sz):                        # section 6
    head("6. THE BUILD: THE STUDENT IN BFLOAT16 (DAY 185), PRUNED (DAY 187), IN INT8 (DAY 186)")  # banner
    s = str(STUDENT); cand = [(m, lr) for m in METHODS if m[1] == 1 and m[2] > 0 for lr in LRS]  # T = 1 settings
    (name, _, a), lr = min(cand, key=lambda c: sz[(s, c[0][0], c[1])])                # the best on the validation rows
    print(f"student {STUDENT}: the best T=1 setting in section 3 was {name}, lr {lr} ({sz[(s, name, lr)]:.4f}); at T=1 "
          "the teacher's part is a blended label, so Days 185-187's trainers take it unchanged")
    Ds = dict(D, yf=blended(zf, D["yf"], a)); ev = lambda n: ll(predict(n, D["Xv"]), D["yv"])  # blended labels; validation log loss
    f32 = train_student(D["Xf"], D["yf"], zf, STUDENT, 1, a, lr, EPOCHS, 0)          # seed 0, float32
    b16 = train_student(D["Xf"], D["yf"], zf, STUDENT, 1, a, lr, EPOCHS, 0, fmt="bf16")  # seed 0, bfloat16, float32 master weights
    zb = d185.forward_lp(b16, D["Xv"], ACTS, "bf16")[-1][:, 0]                         # its bfloat16 inference
    print(f"seed 0: float32 training {ev(f32):.4f}; bfloat16 training with float32 master weights {ev(b16):.4f} "
          f"(run in bfloat16: {ll(zb, D['yv']):.4f}, decisions changed {int(((zb > 0) != (predict(b16, D['Xv']) > 0)).sum())})")
    m = {f: mean_ll(lambda sd: train_student(D["Xf"], D["yf"], zf, STUDENT, 1, a, lr, EPOCHS, sd, fmt=f), D["Xv"], D["yv"])  # 3 seeds
         for f in ("fp32", "bf16")}                                                   # in each format
    print(f"mean of 3 seeds: float32 {m['fp32']:.4f}, bfloat16 {m['bf16']:.4f}; the seed-0 bfloat16 student goes on")
    ones = [np.ones(W.shape, bool) for W, _ in b16]                                   # a mask that keeps everything
    cnet = d187.train_masked(Ds, b16, ones, FT_LR, STEPS, 0); ctl = ev(cnet)          # the same extra epochs, unpruned
    print(f"pruning the bfloat16-trained student; reference: unpruned, {STEPS} more epochs on the blended labels at lr {FT_LR}: {ctl:.4f}")
    pr = {}                                                                           # pruned networks by sparsity
    for sp in SPARSITIES:                                                             # each target
        pn, _ = d187.prune_gradual(Ds, b16, sp, STEPS, FT_LR, 1, 0)                   # Day 187: 4 steps of (prune more, 1 epoch)
        pr[sp] = pn; print(f"  {sp:.0%} pruned gradually: {ev(pn):.4f} (sparsity {d187.sparsity_of(pn):.3f})")  # kept; printed
    ok = [sp for sp in SPARSITIES if ev(pr[sp]) <= ctl + TOL]                         # within the allowed loss
    keep = max(ok) if ok else SPARSITIES[0]                                           # the largest such sparsity
    pn = pr[keep]; print(f"kept {keep:.0%}: the largest sparsity within {TOL} of the reference" + ("" if ok else " (none was)"))  # the one kept
    qn = d186.quantize_net(pn, 8, True); rg = d186.calibrate(pn, D["Xf"][:CAL_ROWS], ACTS)  # Day 186: int8 per column; ranges
    zi = d186.forward_int(qn, D["Xv"], ACTS, rg)[0][:, 0]                              # integer inference
    print(f"int8 weights (one scale per column), uint8 activations, int32 sums: log loss {ll(zi, D['yv']):.4f}; "
          f"decisions changed against the float pruned student {int(((zi > 0) != (predict(pn, D['Xv']) > 0)).sum())}; "
          f"weights still 0: {d187.sparsity_of(d186.dq_net(qn)):.3f}")
    st = {"teacher, 5 networks, float32": (TEACHERS * d187.storage_bytes(nets[0], "dense"), ll(teacher_logits(nets, D["Xv"]), D["yv"])),  # bytes,
          "student, float32": (d187.storage_bytes(f32, "dense"), ev(f32)),            # log loss
          "student, bfloat16-trained, 2-byte values": (d187.storage_bytes(b16, "dense", 2), ll(zb, D["yv"])),
          f"pruned {keep:.0%}, bitmask, float32": (d187.storage_bytes(pn, "bitmask"), ev(pn)),
          f"pruned {keep:.0%}, bitmask, int8": (d187.storage_bytes(pn, "bitmask", 1), ll(zi, D["yv"]))}
    print("bytes to store the weights and biases, and validation log loss:")         # the size table
    for k, (b, v) in st.items():                                                      # each stage
        print(f"  {k:<42} {b:>8,} bytes ({b / st['teacher, 5 networks, float32'][0]:6.1%} of the teacher)  log loss {v:.4f}")
    X1, X256 = D["Xv"][:1], D["Xv"][:256]                                             # one row; 256 rows
    for X, reps in ((X256, 41), (X1, 201)):                                           # two batch sizes
        t = bench({"teacher (5 networks)": lambda: teacher_logits(nets, X), "student, float32": lambda: predict(f32, X),  # numpy
                   "pruned student, int8 path": lambda: d186.forward_int(qn, X, ACTS, rg)}, reps)  # numpy integer sums
        print(f"{len(X)} row{'s' if len(X) > 1 else ''}, median ms: " + "; ".join(f"{k} {v:.3f}" for k, v in t.items())
              + f"; student {t['teacher (5 networks)'] / t['student, float32']:.1f}x faster than the teacher")
    return dict(f32=f32, ctl=cnet, qn=qn, rg=rg, stages=st)                           # for section 7 and the figure


def demo_test(test, nets, D, sz, build):                # section 7
    head("7. THE TEST FILE, ONCE")                                                     # banner
    s = str(STUDENT); lr = min(LRS, key=lambda r: sz[(s, "labels", r)])               # the labels-only student's best rate
    lab = train_student(D["Xf"], D["yf"], None, STUDENT, 1, 0.0, lr, EPOCHS, 0)       # seed 0, as the build's student
    print(f"{len(test['y']):,} rows; every choice was made on the validation rows")   # the rule
    out = {}                                                                          # scores by name
    for name, z in (("teacher (5 networks)", teacher_logits(nets, test["X"])),        # the teacher,
                    (f"student from the labels (lr {lr})", predict(lab, test["X"])),  # the student without a teacher,
                    ("student distilled, float32", predict(build["f32"], test["X"])),  # with one,
                    (f"control: bfloat16 student, {STEPS} more epochs", predict(build["ctl"], test["X"])),  # extra epochs, no pruning
                    ("final: bfloat16-trained, pruned, int8", d186.forward_int(build["qn"], test["X"], ACTS, build["rg"])[0][:, 0])):  # compressed
        r = out[name.split(" (")[0].replace("final: ", "final, ")] = scores(z, test["y"])  # its scores
        print(f"  {name:<40} log loss {r[0]:.4f}, AUC {r[1]:.4f}, accuracy {r[2]:.4f}")
    return out                                                                        # for the figure


def plot_results(sz, tsc, few, stages, tgrid, tres):   # six panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 3, figsize=(18, 9.6))                                   # 2 x 3 panels
    a = ax[0, 0]; ks = list(tgrid); x = np.arange(len(ks))                            # panel 1: the teacher's grid
    a.bar(x - 0.2, [tgrid[k][2] for k in ks], 0.4, color="#dd8452", label="one network (mean of 5)")  # single networks
    a.bar(x + 0.2, [tgrid[k][1] for k in ks], 0.4, color="#55a868", label="the 5 averaged (the teacher)")  # the ensemble
    a.set_xticks(x); a.set_xticklabels([f"lr {k[0]}\n{k[1]} ep" for k in ks], fontsize=8.5)  # settings
    a.set_ylim(0.31, 0.34); a.set_ylabel("validation log loss"); a.legend(fontsize=8.5, loc="upper right")  # axes
    a.set_title("1. The teacher: learning rate and epochs", fontsize=10)              # title
    a = ax[0, 1]; w = [sum(p * q for p, q in zip(z[:-1], z[1:])) for z in STUDENTS]   # panel 2: sizes; weights per student
    best = lambda z, names: min(sz[(str(z), m, r)] for m in names for r in LRS)       # the best over methods and rates
    a.plot(w, [best(z, ["labels"]) for z in STUDENTS], "o-", color="#dd8452", label="from the labels (best lr)")  # no teacher
    a.plot(w, [best(z, [m[0] for m in METHODS[1:]]) for z in STUDENTS], "s-", color="#4a7bb7",  # with one
           label="distilled (best T, a and lr)")                                      # its label
    a.axhline(tsc[0], color="#55a868", ls=":", lw=1.4, label=f"teacher ({tsc[0]:.4f})")  # the teacher
    a.set_xscale("log"); a.set_xticks(w); a.set_xticklabels([f"{v:,}" for v in w]); a.minorticks_off()  # weight counts
    a.set_ylim(tsc[0] - 0.008, None); a.legend(fontsize=8.5, loc="lower left")       # the legend below the teacher's line
    a.set_xlabel("student weights"); a.set_ylabel("validation log loss (mean of 3)")  # axes
    a.set_title("2. Students of three sizes", fontsize=10)                            # title
    a = ax[0, 2]; s = str(STUDENTS[1])                                                # panel 3: temperature
    for name, c, mk in (("labels", "#dd8452", "o"), ("T=1, a=1", "#4a7bb7", "s"), ("T=4, a=1", "#c44e52", "^")):  # three methods
        a.plot(LRS, [sz[(s, name, r)] for r in LRS], mk + "-", color=c, label=name)  # by learning rate
    a.set_xscale("log"); a.set_xticks(LRS); a.set_xticklabels([str(r) for r in LRS]); a.minorticks_off()  # rates
    a.set_xlabel("learning rate"); a.set_ylabel("validation log loss (mean of 3)"); a.legend(fontsize=8.5)  # axes
    a.set_title(f"3. {STUDENTS[1]}: temperature and learning rate", fontsize=10)    # title
    a = ax[1, 0]; names = ["labels, the n rows", "teacher + labels, the n rows (a=0.5)", "teacher's probabilities, all rows (a=1)"]  # panel 4
    labs = ["labels only", "teacher + labels", "teacher's probabilities, all rows", "teacher"]  # short labels
    xs = np.arange(len(FEW)); wd = 0.2                                                # groups and bar width
    for j, (k, c) in enumerate(zip(names + ["teacher"], ("#dd8452", "#8172b2", "#4a7bb7", "#55a868"))):  # each way
        a.bar(xs + (j - 1.5) * wd, [few[(n, k)][0] for n in FEW], wd, color=c, label=labs[j])  # its bars
    a.set_xticks(xs); a.set_xticklabels([f"{n:,} labelled rows" for n in FEW]); a.set_ylim(0.32, 0.40)  # axes
    a.set_ylabel("validation log loss (mean of 3)"); a.legend(fontsize=8.5, loc="upper right")  # labels
    a.set_title("4. Few labels (the 0/1-answer control is off the scale)", fontsize=10)  # title
    a = ax[1, 1]; cols = ["#55a868", "#4a7bb7", "#8172b2", "#dd8452", "#c44e52"]      # panel 5: the build
    for (k, (b, v)), c in zip(stages.items(), cols):                                  # each stage
        a.scatter(b, v, s=60, color=c, label=k, zorder=3)                             # bytes against log loss
    a.set_xscale("log"); a.set_xlabel("bytes (log scale)"); a.set_ylabel("validation log loss")  # axes
    lo = min(v for _, v in stages.values()); hi = max(v for _, v in stages.values())  # the range of scores
    a.set_ylim(lo - 0.003, hi + 0.012); a.legend(fontsize=8, loc="upper center")      # room for the legend
    a.set_title("5. The build: size against log loss", fontsize=10)                   # title
    a = ax[1, 2]; nm = list(tres); y = np.arange(len(nm))                             # panel 6: the test file
    a.barh(y, [tres[k][0] for k in nm], color=["#55a868", "#dd8452", "#4a7bb7", "#999999", "#c44e52"][:len(nm)])  # log loss
    for j, k in enumerate(nm):                                                        # each model
        a.text(tres[k][0] + 0.0003, j, f"{tres[k][0]:.4f}", va="center", fontsize=8.5)  # its value
    a.set_yticks(y); a.set_yticklabels([k.replace(", ", ",\n", 1) for k in nm], fontsize=8.5); a.invert_yaxis()  # names, first at the top
    a.set_xlim(min(v[0] for v in tres.values()) - 0.004, max(v[0] for v in tres.values()) + 0.003)  # a close-up
    a.set_xlabel("test log loss (one run each)"); a.set_title("6. The test file, once", fontsize=10)  # labels
    fig.suptitle("Day 188: knowledge distillation and Week 27's build", fontsize=12); fig.tight_layout()  # title
    fig.savefig(os.path.join(HERE, "distillation_results.png"), dpi=130); plt.close(fig)  # saved


def draw_diagram():                                     # the week's build
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 4.8)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.8); ax.axis("off")  # a blank canvas
    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label
    def arrow(x0, y0, x1, y1):                          # an arrow
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3))  # drawn
    box(0.2, 3.0, 2.1, 1.3, "Adult files\n(train, test)", "#eeeeee")                  # the raw files
    box(2.9, 3.0, 2.3, 1.3, "Day 182: pipeline\ncontract, quarantine,\nledger", "#dbe8f5")  # ETL
    box(5.8, 3.0, 2.3, 1.3, "Day 183: feature\nstore, view\nadult_onehot:v1", "#dbe8f5")  # features
    box(8.7, 3.0, 2.3, 1.3, "Day 184: teacher\n5 networks, each on\n4 workers (all-reduce)", "#fff1cc")  # teacher
    box(11.6, 3.0, 2.2, 1.3, "Day 188: distil\nstudent 87-16-8-1\non blended labels", "#e3f1dc")  # student
    box(11.6, 0.5, 2.2, 1.3, "Day 185: train in\nbfloat16, float32\nmaster weights", "#f5dbdb")  # mixed precision
    box(8.7, 0.5, 2.3, 1.3, "Day 187: prune\ngradually, keep the\nlargest safe sparsity", "#f5dbdb")  # pruning
    box(5.8, 0.5, 2.3, 1.3, "Day 186: int8\nweights, uint8\nactivations, int32 sums", "#f5dbdb")  # quantization
    box(2.9, 0.5, 2.3, 1.3, "the test file,\nscored once", "#eeeeee")                # the test
    for x0, x1 in ((2.3, 2.9), (5.2, 5.8), (8.1, 8.7), (11.0, 11.6)):                 # top row
        arrow(x0, 3.65, x1, 3.65)                                                     # left to right
    arrow(12.7, 3.0, 12.7, 1.8)                                                       # down
    for x0, x1 in ((11.6, 11.0), (8.7, 8.1), (5.8, 5.2)):                             # bottom row
        arrow(x0, 1.15, x1, 1.15)                                                     # right to left
    ax.set_title("Day 188: Week 27's build -- every day's part in one model", fontsize=11)  # title
    fig.savefig(os.path.join(HERE, "distillation_diagram.png"), dpi=130, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time(); tmp = tempfile.mkdtemp()                                        # total time; a folder for SQLite
    try:                                                                              # the folder is always removed
        D, test = demo_data(tmp)                                                      # section 1
        nets, tsc, tgrid = demo_teacher(D)                                            # section 2
        zf = teacher_logits(nets, D["Xf"])                                            # the teacher's answers on the fitting rows
        sz = demo_sizes(D, zf)                                                        # section 3
        demo_temperature(D, zf, sz)                                                   # section 4
        few = demo_few(D)                                                             # section 5
        build = demo_build(D, nets, zf, sz)                                           # section 6
        tres = demo_test(test, nets, D, sz, build)                                    # section 7
        plot_results(sz, tsc, few, build["stages"], tgrid, tres); draw_diagram()      # figures
    finally:                                                                          # in every case
        shutil.rmtree(tmp, ignore_errors=True)                                        # the SQLite files go
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # how long it all took


if __name__ == "__main__":  # run as a script
    main()                  # everything
