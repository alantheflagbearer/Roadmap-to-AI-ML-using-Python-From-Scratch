"""
Day 180: A/B Testing Models in Production

Day 179 chose v2 over v1 on validation rows. An A/B test checks the choice on
live traffic: each user is assigned to one version (an arm), the server logs
who saw what, and once the true outcomes arrive the two arms are compared.
The 15,060 rows of the test file play the live users; every row has a known
label, so each simulated result can be checked against the truth.

  1. assigning users to arms: a hash of the user's id, sticky and balanced
  2. a real A/B test through the server: 15,060 users, one request each,
     an exposure log joined with the labels afterwards
  3. how many users a test needs: the formula, checked by simulation, and
     A/A tests (both arms the same version) for the false alarm rate
  4. peeking: checking the result as users arrive and stopping at the first
     "significant" look
  5. sample ratio mismatch: a simulated logging bug that loses part of one arm

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # Day 174's pinned thread count
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import hashlib                                         # hashlib: assignment by hash
import http.server                                     # http.server: ThreadingHTTPServer
import io                                              # io: StringIO, where imported output goes
import json                                            # json: the exposure log, the requests
import math                                            # math: erfc, sqrt, ceil
import shutil                                          # shutil: removing the temporary folder
import signal                                          # signal: SIGTERM
import socket                                          # socket: a free port
import statistics                                      # statistics: NormalDist, for quantiles
import subprocess                                      # subprocess: the server in its own process
import sys                                             # sys: the import path and this Python
import tempfile                                        # tempfile: a folder for the registry and the log
import threading                                       # threading: a lock around the exposure log
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Days 175 to 179 live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day179_exercise as d179                      # Day 179: Registry, Live, make_versioned_handler
    import day179_model_versioning as d179l             # Day 179's lesson: build_version and REC2, to rebuild v2
d176, d161 = d179.d176, d179.d161                       # Day 176: validate, BadRequest, MAX_BODY; Day 161: data
d178, d174 = d179l.d178, d179l.d174                     # Day 178: load_test; Day 174: load_data
SIMS = 2000                                             # simulated experiments per setting


# =============================================================================
# THE PARTS (copied unchanged into day180_exercise.py)
# =============================================================================
def assign(user, experiment, share_b=0.5):              # sticky: the same user in the same experiment always gets the same arm
    h = int(hashlib.sha256(f"{experiment}:{user}".encode()).hexdigest()[:15], 16) / 16 ** 15  # a number in [0, 1) from the hash
    return "B" if h < share_b else "A"                                                # B for the first share_b of that range


def srm_p(n_a, n_b, share_b=0.5):                       # sample ratio mismatch: a chi-square test of the arm counts (1 degree of freedom)
    n = n_a + n_b; ea, eb = n * (1 - share_b), n * share_b                            # the counts expected
    x = (n_a - ea) ** 2 / ea + (n_b - eb) ** 2 / eb                                   # the chi-square statistic
    return math.erfc(math.sqrt(x / 2))                                                # its p-value, for 1 degree of freedom


def compare(a, b):                                      # two arms' per-user outcomes: B minus A, a 95% interval, a p-value
    a, b = np.asarray(a, float), np.asarray(b, float)                                 # as float arrays
    d = b.mean() - a.mean(); se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))  # difference; its standard error (Welch)
    z = d / se                                                                        # in standard errors
    return dict(diff=d, lo=d - 1.96 * se, hi=d + 1.96 * se, z=z, p=math.erfc(abs(z) / math.sqrt(2)), se=se)  # two-sided


def users_needed(sd, delta, alpha=0.05, power=0.8):     # users per arm to find a true difference delta, with this chance
    N = statistics.NormalDist()                                                       # the standard normal
    return math.ceil(2 * (N.inv_cdf(1 - alpha / 2) + N.inv_cdf(power)) ** 2 * sd ** 2 / delta ** 2)  # the usual formula


def make_ab_handler(live, exp, log_path, timeout=10):   # Day 179's endpoint, with a request's "user" deciding its arm
    lock = threading.Lock(); log = open(log_path, "a", encoding="utf-8")              # one exposure log, written by every thread

    class Handler(d179.make_versioned_handler(live, timeout)):  # GET /health, /versions and POST /admin/reload as on Day 179
        def do_POST(self):                              # POST /predict with an optional "user"
            if self.path != "/predict":                                               # anything else
                return super().do_POST()                                              # Day 179's handler
            try:                                                                      # every failure becomes a JSON reply
                n = int(self.headers.get("Content-Length", -1))                       # the body's length
                if n < 0 or n > d176.MAX_BODY:                                        # absent or too large
                    self.close_connection = True                                      # the unread body would corrupt the next request
                    raise d176.BadRequest(f"a Content-Length up to {d176.MAX_BODY} is required", 411 if n < 0 else 413)  # refused
                try:                                                                  # parsing
                    obj = json.loads(self.rfile.read(n), parse_constant=d176.reject_constant)  # NaN and Infinity refused
                except (ValueError, UnicodeDecodeError) as e:                         # broken JSON
                    raise d176.BadRequest(f"the body is not valid JSON: {e}")         # refused
                aliases, models = live.snap                                           # one snapshot for the whole request
                user = obj.get("user") if isinstance(obj, dict) else None             # who is asking, if the client says
                arm = None if user is None else assign(str(user), exp["name"], exp["share_b"])  # the user's arm
                v = aliases.get("production") if arm is None else aliases.get(exp[arm], exp[arm])  # its version
                if v not in models:                                                   # not in the registry
                    raise d176.BadRequest(f"no such version: {v}", 404)               # 404
                cols, warnings = d176.validate(obj, models[v].state)                  # Day 176's checks
                p = models[v].predict(cols)                                           # that version's answers
                if arm is not None:                                                   # part of the experiment
                    with lock:                                                        # one writer at a time
                        log.write(json.dumps(dict(user=str(user), arm=arm, version=v)) + "\n"); log.flush()  # exposure recorded
                self.reply(200, dict(version=v, arm=arm, probabilities=p.tolist(), warnings=warnings))  # the answer names its arm
            except d176.BadRequest as e:                                              # the client's mistake
                self.reply(e.status, dict(error=str(e)))                              # 4xx
            except Exception:                                                         # the server's mistake
                self.reply(500, dict(error="internal error"))                         # nothing internal leaks
    return Handler                                                                    # the class


def serve_ab(root, exp, log_path, host, port, backlog=128):  # a server process for an experiment, until SIGTERM
    live = d179.Live(d179.Registry(root))                                             # every version loaded
    cls = type("Server", (http.server.ThreadingHTTPServer,), {"request_queue_size": backlog})  # Day 178's backlog
    srv = cls((host, port), make_ab_handler(live, exp, log_path))                     # a thread per connection
    signal.signal(signal.SIGTERM, lambda s, f: threading.Thread(target=srv.shutdown).start())  # stops cleanly
    print(f"experiment {exp['name']}: A {exp['A']}, B {exp['B']}, share of B {exp['share_b']}", flush=True)  # one log line
    srv.serve_forever(); srv.server_close()                                           # until SIGTERM


# =============================================================================
# THE EXPERIMENTS
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 70); print(title); print("=" * 70)  # three lines


def free_port():                                        # a port nothing is using now
    with socket.socket() as s:                                                        # a socket
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]                           # the system picks one


def clean_env():                                        # almost nothing, as in a container, and the home folder (Day 179)
    keep = ("PATH", "SYSTEMROOT", "USERPROFILE", "HOME")                              # what Windows and Day 161 need
    return dict({k: os.environ[k] for k in keep if k in os.environ}, OPENBLAS_NUM_THREADS="4")  # and the BLAS threads


def outcomes(p, y):                                     # per user: a correct decision (1 or 0) and the log loss
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)                               # kept off 0 and 1
    return ((p > 0.5) == (y > 0.5)).astype(float), -(y * np.log(p) + (1 - y) * np.log(1 - p))  # both


def setup(tmp):                                         # v1 and v2 in a registry, and both versions' answers for every test row
    D = d174.load_data(); reg = d179.Registry(os.path.join(tmp, "registry"), d179l.val_rows())  # Day 179's registry
    f2 = os.path.join(tmp, "v2.safetensors"); d179l.build_version(d179l.REC2, f2, D)  # v2, rebuilt from Day 179's record
    v1, _ = reg.register(d179.BUNDLE); v2, _ = reg.register(f2, parent=v1); reg.promote(v1)  # v1 serves; v2 waits
    _, te = d161.load_adult()                                                         # the test rows: the live users
    cols = {c: (te[c].astype(float) if c in d161.NUM else te[c]) for c in d176.FIELDS}; y = te["y"].astype(float)  # as served
    P = {v: d176.Model(reg.bundle(v)).predict(cols) for v in (v1, v2)}                # every row, both versions (batch answers)
    return reg, v1, v2, te, y, P                                                      # everything later sections need


def demo_assign(te):                                    # section 1
    head("1. ASSIGNING USERS TO ARMS: A HASH OF THE USER'S ID")                       # section 1
    n = len(te["y"]); users = [f"u{i}" for i in range(n)]                             # one id per test row
    arm = np.array([assign(u, "income-v2") for u in users])                           # each user's arm
    nb = int((arm == "B").sum())                                                      # users in B
    print(f"  {n} users: A {n - nb}, B {nb}; sample ratio p-value {srm_p(n - nb, nb):.3f}")
    again = all(assign(u, "income-v2") == a for u, a in zip(users[:1000], arm[:1000]))  # asked again
    other = np.array([assign(u, "another-test") for u in users])                      # a different experiment name
    print(f"  the same user asked again gets the same arm: {again}; under another experiment's name, "
          f"{(other == arm).mean():.3f} of users keep their arm (independent assignment would give 0.5)")
    for c in ("age", "hours-per-week"):                                               # numbers
        x = te[c].astype(float); r = compare(x[arm == "A"], x[arm == "B"])           # the raw values are text; B minus A
        print(f"  {c:15s} mean A {x[arm == 'A'].mean():6.2f}  B {x[arm == 'B'].mean():6.2f}   p {r['p']:.3f}")
    for name, m in (("female", te["sex"] == "Female"), ("label >50K", te["y"] == 1)):  # shares
        r = compare(m[arm == "A"], m[arm == "B"])                                     # B minus A
        print(f"  {name:15s} share A {m[arm == 'A'].mean():6.3f}  B {m[arm == 'B'].mean():6.3f}   p {r['p']:.3f}")
    g = np.random.RandomState(1); seq = g.permutation(np.repeat(np.arange(n), 3))     # each user sends 3 requests, in random order
    rr = np.arange(len(seq)) % 2                                                      # round robin: requests alternate A, B, A, ...
    both = np.zeros(n, bool); first = np.full(n, -1)                                  # who saw both versions
    for u, a in zip(seq, rr):                                                         # every request in order
        if first[u] < 0:                                                              # the user's first request
            first[u] = a                                                              # its arm
        elif first[u] != a:                                                           # a later request in the other arm
            both[u] = True                                                            # saw both
    hb = np.zeros(n, bool); hf = {}                                                   # the same requests, routed by hash
    for u in seq:                                                                     # every request in order
        a = assign(users[u], "income-v2"); hb[u] |= hf.setdefault(u, a) != a          # a different arm from the user's first
    print(f"  routing each request in turn instead (3 requests per user): {both.mean():.3f} of users see both versions; "
          f"by hash: {hb.mean():.3f}")
    print("Actual output from this lesson's run.")
    return arm                                                                        # for section 2's check


def run_ab(reg, exp, tmp, te, rate=2000):               # every test row's user sends one request to the experiment's server
    port, log = free_port(), os.path.join(tmp, "exposures.jsonl")                    # where; the exposure log
    p = subprocess.Popen([sys.executable, "-I", os.path.join(HERE, "day180_exercise.py"), "--serve", "--registry", reg.root,  # the server
                          "--experiment", json.dumps(exp), "--log", log, "--port", str(port)], env=clean_env(),  # its settings
                         stdout=subprocess.DEVNULL)                                   # in its own process
    try:                                                                              # always stop it
        d178.d177.wait_healthy(f"http://127.0.0.1:{port}")                            # until it answers
        bodies = [dict(user=f"u{i}", rows=[{c: (int(te[c][i]) if c in d161.NUM else str(te[c][i])) for c in d176.FIELDS}])  # one user, one row
                  for i in range(len(te["y"]))]                                       # every test row
        out, done = d178.load_test(port, bodies, rate, len(bodies) / rate, seed=3)    # Day 178's open-loop load
    finally:                                                                          # stop the server
        p.terminate(); p.wait()                                                       # stopped
    return out, [json.loads(x) for x in open(log, encoding="utf-8")], done            # answers, exposures, rate


def demo_ab(reg, v1, v2, te, y, P, arm, tmp):           # section 2
    head("2. A REAL A/B TEST THROUGH THE SERVER: 15,060 USERS, ONE REQUEST EACH")     # section 2
    exp = dict(name="income-v2", A="production", B=v2, share_b=0.5)                   # A: whatever serves; B: v2
    out, ex, done = run_ab(reg, exp, tmp, te)                                         # the experiment
    n = len(te["y"]); ok = sum(o[2] == 200 for o in out)                              # answered
    seen = {e["user"]: e for e in ex}                                                 # exposures by user
    arm_of = np.array([seen[f"u{i}"]["arm"] if f"u{i}" in seen else "-" for i in range(n)])  # each user's logged arm
    served = np.array([o[3] for o in out])                                            # each user's answer from the server
    M = {v: d176.Model(reg.bundle(v)) for v in (v1, v2)}                             # both versions in this process
    cols = {c: (te[c].astype(float) if c in d161.NUM else te[c]) for c in d176.FIELDS}  # every row as the server sees it
    alone = {v: np.array([M[v].predict({c: cols[c][i:i + 1] for c in cols})[0] for i in range(n)]) for v in M}  # each row scored alone (Day 176: batches change last bits)
    match = np.array([served[i] == alone[v2 if arm_of[i] == "B" else v1][i] for i in range(n)])  # bit for bit the arm's version
    print(f"  answered {ok} of {n} at {done:,.0f} a second; exposures logged {len(ex)}; logged arm the same as section 1's "
          f"hash for {(arm_of == arm).sum()} users; every answer the logged arm's version, bit for bit: {bool(match.all())}")
    acc, ll = outcomes(served, y)                                                     # outcomes, once the labels are known
    A, B = arm_of == "A", arm_of == "B"                                               # the arms
    print(f"  users A {int(A.sum())}, B {int(B.sum())}; sample ratio p-value {srm_p(int(A.sum()), int(B.sum())):.3f}")
    R = {}                                                                            # results for the figure
    for name, m in (("accuracy", acc), ("log loss", ll)):                             # two metrics
        r = compare(m[A], m[B]); R[name] = r                                          # B minus A
        print(f"  {name:9s} A {m[A].mean():.4f}  B {m[B].mean():.4f}  B - A {r['diff']:+.4f}  95% interval "
              f"[{r['lo']:+.4f}, {r['hi']:+.4f}]  p {r['p']:.3f}")
    a1, l1 = outcomes(P[v1], y); a2, l2 = outcomes(P[v2], y)                          # both versions on every user
    for name, d in (("accuracy", a2 - a1), ("log loss", l2 - l1)):                    # paired differences, row by row
        se = d.std(ddof=1) / math.sqrt(n); z = d.mean() / se                          # the paired standard error
        R[name + " paired"] = dict(diff=d.mean(), lo=d.mean() - 1.96 * se, hi=d.mean() + 1.96 * se)  # for the figure
        print(f"  offline replay, both versions on all {n} users ({name}): B - A {d.mean():+.4f}  95% interval "
              f"[{d.mean() - 1.96 * se:+.4f}, {d.mean() + 1.96 * se:+.4f}]  p {math.erfc(abs(z) / math.sqrt(2)):.2g}")
    print(f"  decisions that differ between the versions: {int(((P[v1] > 0.5) != (P[v2] > 0.5)).sum())} of {n}")
    print("Actual output from this lesson's run.")
    return out, ex, arm_of, served, R                                                 # for sections 5 and the figure


def sim_means(x, n, sims, g):                           # mean of n users drawn with replacement, sims times
    out = np.empty(sims)                                                              # one mean per experiment
    for k in range(0, sims, 50):                                                      # 50 experiments at a time, to bound memory
        m = min(50, sims - k); idx = g.randint(0, len(x), size=(m, n))                # their users
        out[k:k + m] = x[idx].mean(1)                                                 # their means
    return out                                                                        # all of them


def demo_power(y, P, v1, v2):                           # section 3
    head("3. HOW MANY USERS A TEST NEEDS: THE FORMULA AND SIMULATION")                # section 3
    a1, l1 = outcomes(P[v1], y); a2, l2 = outcomes(P[v2], y)                          # every user's outcome under each version
    delta = a2.mean() - a1.mean(); sd = math.sqrt((a1.var() + a2.var()) / 2)          # the true difference here; the spread
    print(f"  true difference in accuracy (all users, both versions): {delta:+.4f}; spread per user {sd:.3f}")
    print(f"  users per arm for 80% power at 5%: {users_needed(sd, delta):,} (accuracy); for log loss "
          f"{users_needed(math.sqrt((l1.var() + l2.var()) / 2), l1.mean() - l2.mean()):,}")
    N = statistics.NormalDist(); g = np.random.RandomState(0); rows = []              # the normal; one seed for the whole section
    print("  users per arm   power: formula  simulated   A/A false alarms (both arms v1)")
    for n in (1000, 2500, 5000, 10000, 20000, 40000, 80000):                          # experiment sizes
        mA, mB = sim_means(a1, n, SIMS, g), sim_means(a2, n, SIMS, g)                  # SIMS experiments: A on v1, B on v2
        sA = np.sqrt(a1.var(ddof=1) / n + a2.var(ddof=1) / n)                          # standard error of B - A
        sim = float(np.mean(np.abs(mB - mA) / sA > 1.96))                             # share of experiments that find a difference
        f = N.cdf(abs(delta) / sA - 1.96)                                             # the formula's power
        aa = float(np.mean(np.abs(sim_means(a1, n, SIMS, g) - sim_means(a1, n, SIMS, g)) / (np.sqrt(2 / n) * a1.std(ddof=1)) > 1.96))  # A/A
        rows.append((n, f, sim, aa))                                                  # for the figure
        print(f"  {n:>14,d}   {f:>13.3f}  {sim:>9.3f}   {aa:>8.3f}")
    print(f"  ({SIMS} simulated experiments per size; users drawn with replacement from the 15,060 test rows)")
    print("Actual output from this lesson's run.")
    return rows, delta                                                                # for the figure


def peek(xa, xb, looks, sims, g, every):                # checks after every `every` users per arm; first look with p < 0.05 stops
    stop = np.zeros(sims, bool); final = np.zeros(sims, bool); first = np.full(sims, -1); sign = np.zeros(sims)  # stopped; at the end; when; which way
    for k in range(0, sims, 50):                                                      # 50 experiments at a time
        m = min(50, sims - k); n = looks * every                                      # experiments; users per arm at the end
        A = xa[g.randint(0, len(xa), size=(m, n))]; B = xb[g.randint(0, len(xb), size=(m, n))]  # every user's outcome
        cA, cB = A.cumsum(1)[:, every - 1::every], B.cumsum(1)[:, every - 1::every]   # running totals at each look
        qA, qB = (A ** 2).cumsum(1)[:, every - 1::every], (B ** 2).cumsum(1)[:, every - 1::every]  # running sums of squares
        k_ = np.arange(1, looks + 1) * every                                          # users per arm at each look
        vA, vB = qA / k_ - (cA / k_) ** 2, qB / k_ - (cB / k_) ** 2                   # running variances
        z = (cB / k_ - cA / k_) / np.sqrt((vA + vB) / k_ + 1e-12)                     # the test at each look
        hit = np.abs(z) > 1.96                                                        # significant at that look
        stop[k:k + m] = hit.any(1); final[k:k + m] = hit[:, -1]                       # ever; at the planned end
        first[k:k + m] = np.where(hit.any(1), hit.argmax(1), -1)                      # the first significant look
        sign[k:k + m] = np.sign(z[np.arange(m), hit.argmax(1)]) * hit.any(1)          # B better (+1) or worse (-1) at that look
    return stop, final, first, sign                                                   # per experiment


def demo_peek(y, P, v1, v2):                            # section 4
    head("4. PEEKING: CHECKING AS USERS ARRIVE AND STOPPING AT THE FIRST 'SIGNIFICANT' LOOK")  # section 4
    a1, _ = outcomes(P[v1], y); a2, _ = outcomes(P[v2], y); g = np.random.RandomState(4)  # outcomes; a seed
    curve = []                                                                        # false alarm rate by number of looks
    for looks in (1, 2, 5, 10, 20, 40):                                               # how often the result is checked
        stop, final, _, _ = peek(a1, a1, looks, SIMS, g, 20000 // looks)                 # A/A: no true difference, 20,000 users per arm at the end
        curve.append((looks, float(stop.mean()), float(final.mean())))                # for the figure
        print(f"  A/A, checked {looks:>2d} times up to 20,000 users per arm: declared a difference in {stop.mean():.3f} "
              f"of experiments (checking only at the end: {final.mean():.3f})")
    stop, final, first, sign = peek(a1, a2, 40, SIMS, g, 500)                         # A/B, checked every 500 users
    early = first[stop]                                                               # the looks where they stopped
    print(f"  A/B (v1 against v2), checked every 500 users up to 20,000: stopped on a difference in {stop.mean():.3f}; "
          f"at the planned end alone {final.mean():.3f}")
    print(f"  of the early stops, median at {int(np.median(early) + 1) * 500:,} users per arm; stops declaring v1 better "
          f"(the wrong way) {int((sign < 0).sum())} of {int(stop.sum())}")
    print(f"  ({SIMS} simulated experiments each; the true difference is section 3's)")
    print("Actual output from this lesson's run.")
    return curve                                                                      # for the figure


def demo_srm(ex, arm_of, served, y, te):                # section 5
    head("5. SAMPLE RATIO MISMATCH: A SIMULATED LOGGING BUG IN ONE ARM")              # section 5
    acc, _ = outcomes(served, y)                                                      # section 2's outcomes
    A, B = arm_of == "A", arm_of == "B"                                               # the arms as logged
    g = np.random.RandomState(5); lost = B & (te["capital-gain"].astype(float) > 0) & (g.rand(len(y)) < 0.5)  # B loses half its capital-gain users' log lines
    Bk = B & ~lost                                                                    # B as the broken log shows it
    print(f"  simulated bug: arm B's log loses half of the lines for users with any capital gain ({int(lost.sum())} lines)")
    for name, b in (("intact log", B), ("broken log", Bk)):                           # both logs
        r = compare(acc[A], acc[b])                                                   # B minus A
        print(f"  {name}: users A {int(A.sum())}, B {int(b.sum())}; sample ratio p-value {srm_p(int(A.sum()), int(b.sum())):.2g}; "
              f"accuracy B - A {r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] p {r['p']:.3f}")
    cg = te["capital-gain"].astype(float) > 0                                         # the users the bug touches
    print(f"  accuracy of users with capital gain {acc[cg].mean():.4f}, without {acc[~cg].mean():.4f}")
    print("Actual output from this lesson's run.")


# =============================================================================
# FIGURES
# =============================================================================
def plot(R, rows, delta, curve):                        # four panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files, no window
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 2, figsize=(14, 9.5)); ax = ax.ravel()                  # two rows of two
    keys = ["accuracy", "accuracy paired", "log loss", "log loss paired"]             # four intervals
    labels = ["accuracy\nA/B test", "accuracy\nboth on all users", "log loss\nA/B test", "log loss\nboth on all users"]  # their names
    for i, k in enumerate(keys):                                                      # each interval
        r = R[k]; ax[0].errorbar(i, r["diff"], yerr=[[r["diff"] - r["lo"]], [r["hi"] - r["diff"]]], fmt="o", capsize=6,  # point and interval
                                 color="tab:blue" if "paired" not in k else "tab:green")  # A/B blue, paired green
    ax[0].axhline(0, color="black", lw=0.8); ax[0].set_xticks(range(4)); ax[0].set_xticklabels(labels, fontsize=8)  # zero line; labels
    ax[0].set_ylabel("v2 minus v1 (95% interval)"); ax[0].set_title("2. the A/B test against both versions on every user")  # title
    n = [r[0] for r in rows]                                                          # sizes
    ax[1].plot(n, [r[1] for r in rows], "o--", color="gray", label="formula"); ax[1].plot(n, [r[2] for r in rows], "o-", label="simulated")  # power
    ax[1].plot(n, [r[3] for r in rows], "s-", color="tab:red", label="A/A false alarms"); ax[1].axhline(0.8, ls=":", color="black")  # A/A; 80%
    ax[1].axhline(0.05, ls=":", color="tab:red"); ax[1].set_xscale("log"); ax[1].set_xlabel("users per arm")  # 5%; axis
    ax[1].set_ylabel("share of experiments finding a difference"); ax[1].legend(fontsize=8)  # labels
    ax[1].set_title(f"3. power for a true accuracy difference of {delta:+.4f}")       # title
    L = [c[0] for c in curve]                                                         # looks
    ax[2].plot(L, [c[1] for c in curve], "o-", color="tab:red", label="stop at the first significant look")  # peeking
    ax[2].plot(L, [c[2] for c in curve], "o--", color="gray", label="decide only at the planned end")  # fixed horizon
    ax[2].axhline(0.05, ls=":", color="black"); ax[2].set_xscale("log"); ax[2].set_xlabel("times the result is checked")  # 5%
    ax[2].set_ylabel("A/A experiments declaring a difference"); ax[2].legend(fontsize=8); ax[2].set_title("4. peeking")  # labels
    ax[3].axis("off")                                                                 # the last panel: a note
    ax[3].text(0, 0.9, "How to read panel 2:\n\nBlue: the A/B test, each user seeing one version.\n"  # a note on panel 2
               "Green: both versions scored on every user\n(possible offline, where outcomes are known).\n\n"
               "Pairing removes the difference between users,\nso the same users give a much narrower interval.",
               va="top", fontsize=10)                                                 # drawn
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "ab_testing_results.png"), dpi=110); plt.close(fig)  # saved
    print("saved ab_testing_results.png")


def draw_diagram():                                     # the experiment's path
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 4.4)); ax.set_xlim(0, 14); ax.set_ylim(0, 4.4); ax.axis("off")  # a blank canvas

    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label

    def arrow(x0, y0, x1, y1):                          # an arrow
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3))  # drawn
    box(0.2, 2.6, 2.2, 1.2, "request\n{\"user\": \"u42\",\n \"rows\": [...]}", "#dbe8f5")  # the request
    box(3.2, 2.6, 2.4, 1.2, "hash(experiment:user)\n< share of B ?", "#fff1cc")       # the hash
    box(6.4, 3.3, 2.2, 0.9, "arm A: v1", "#e3f1dc"); box(6.4, 2.0, 2.2, 0.9, "arm B: v2", "#e3f1dc")  # the arms
    box(9.4, 2.6, 2.0, 1.2, "answer\n(names arm\nand version)", "#dbe8f5")            # the answer
    box(6.4, 0.2, 2.2, 1.1, "exposure log\nuser, arm, version", "#fff1cc")            # the log
    box(9.4, 0.2, 2.0, 1.1, "labels arrive\nlater: join\nby user", "#fff1cc")         # the outcomes
    box(12.0, 0.2, 1.8, 1.1, "compare arms:\ninterval, p,\nratio check", "#f5dbdb")   # the analysis
    arrow(2.4, 3.2, 3.2, 3.2); arrow(5.6, 3.3, 6.4, 3.75); arrow(5.6, 3.0, 6.4, 2.45)  # request -> hash -> arms
    arrow(8.6, 3.75, 9.4, 3.4); arrow(8.6, 2.45, 9.4, 2.9); arrow(7.5, 2.0, 7.5, 1.3)  # arms -> answer; arms -> log
    arrow(8.6, 0.75, 9.4, 0.75); arrow(11.4, 0.75, 12.0, 0.75)                         # log -> join -> compare
    ax.text(7.65, 1.62, "both arms log", fontsize=8, va="center")                     # every exposure, A and B
    ax.set_title("Day 180: an A/B test of two model versions", fontsize=12)          # title
    fig.savefig(os.path.join(HERE, "ab_testing_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved
    print("saved ab_testing_diagram.png")


def main():                                             # every section in order
    t0 = time.time(); tmp = tempfile.mkdtemp(prefix="day180_")                        # total time; a scratch folder
    try:                                                                              # always remove it
        reg, v1, v2, te, y, P = setup(tmp)                                            # the registry and both versions' answers
        print(f"v1 {v1} (production), v2 {v2}, rebuilt from Day 179's record")
        arm = demo_assign(te)                                                         # 1
        out, ex, arm_of, served, R = demo_ab(reg, v1, v2, te, y, P, arm, tmp)        # 2
        rows, delta = demo_power(y, P, v1, v2)                                        # 3
        curve = demo_peek(y, P, v1, v2)                                               # 4
        demo_srm(ex, arm_of, served, y, te)                                           # 5
        plot(R, rows, delta, curve); draw_diagram()                                   # figures
    finally:                                                                          # even after an error
        shutil.rmtree(tmp, ignore_errors=True)                                        # the registry and the log were temporary
    print(f"total time {time.time() - t0:.0f} s")
    head("WHAT COMES NEXT")                                                           # the preview
    print("Day 181: monitoring. Drift in the inputs and the answers, alarms and false alarms, and the")
    print("week's parts wired into one served model.")


if __name__ == "__main__":                              # run directly, not imported
    main()                                                                            # everything
