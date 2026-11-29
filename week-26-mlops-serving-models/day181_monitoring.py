"""
Day 181: Monitoring Models in Production, and the Week's Build

A served model meets data it was never measured on. Its labels often arrive
late (whether a person earns more than $50K is known a year later), so a
monitor first watches what it can see at once: the inputs and the answers.
Today measures drift with the population stability index (PSI) and the
Kolmogorov-Smirnov test, and asks how often an alarm is false before asking
what it catches.

  1. no-drift windows: how often a drift alarm is false, and thresholds set
     from no-drift windows of the fitting rows
  2. drift on real rows: younger users, more high earners, and three upstream
     bugs; what alarms, what happens to accuracy, how many labels it takes
  3. the week's build: Day 175's bundles in Day 179's registry, served by Day
     180's A/B endpoint (Day 176's checks inside), under Day 178's load test,
     with this day's monitor reading the server's request log and acting

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # Day 174's pinned thread count
import argparse                                        # argparse: --serve and its options
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import http.client                                     # http.client: the monitor's connection for reloads
import http.server                                     # http.server: ThreadingHTTPServer
import io                                              # io: StringIO for imports, BytesIO for a request body read twice
import json                                            # json: the logs, the requests
import math                                            # math: sqrt, exp, ceil
import shutil                                          # shutil: removing the temporary folder
import signal                                          # signal: SIGTERM
import socket                                          # socket: a free port
import statistics                                      # statistics: NormalDist, for the labels needed
import subprocess                                      # subprocess: the server in its own process
import sys                                             # sys: the import path and this Python
import tempfile                                        # tempfile: a folder for the registry and the logs
import threading                                       # threading: a lock around the request log
import time                                            # time: timings

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # Days 175 to 180 live here
with contextlib.redirect_stdout(io.StringIO()):         # the imported scripts print their checks
    import day180_exercise as d180                      # Day 180: assign, srm_p, compare, make_ab_handler
    import day179_model_versioning as d179l             # Day 179's lesson: build_version, with_skew, REC2, val_rows
d179, d176, d161 = d180.d179, d180.d176, d180.d161      # Day 179: Registry, Live; Day 176: validate, Model, call; Day 161: data
d178, d174 = d179l.d178, d179l.d174                     # Day 178: load_test (and Day 177 inside it); Day 174: load_data
NUMS = d161.NUM + ["prediction"]                        # checks with numbers: 5 inputs and the model's answer
CHECKS = d176.FIELDS + ["prediction"]                   # every check: 12 inputs and the model's answer
BINS = 10                                               # bins per number: deciles of the reference
EPS = 1e-4                                              # a share never taken as smaller than this, so the logs stay finite
SIMS = 4000                                             # simulated windows per setting
SIZES = (250, 1000, 4000)                               # rows per window in sections 1 and 2
LIVE, RATE, SHARE_B = 2000, 1000, 0.2                   # section 3: users per window, requests a second, canary share


# =============================================================================
# THE MONITOR
# =============================================================================
class Reference:                                        # the bins and shares a monitor compares live data with
    def __init__(self, cols, p):                        # reference rows (as served) and the model's answers on them
        self.values = {c: np.asarray(p if c == "prediction" else cols[c], float) for c in NUMS}  # kept for the KS test
        self.edges = {c: np.unique(np.quantile(self.values[c], np.arange(1, BINS) / BINS)) for c in NUMS}  # up to 9 edges, repeats merged
        self.cats = {c: sorted(set(cols[c].tolist())) for c in d161.CAT}              # the categories seen; one more bin for unseen
        self.share = {c: self.counts(c, p if c == "prediction" else cols[c]) / len(p) for c in CHECKS}  # reference shares
        self.n = len(p)                                                               # reference rows

    def nbins(self, c):                                 # how many bins a check has
        return len(self.cats[c]) + 1 if c in self.cats else len(self.edges[c]) + 1    # categories and unseen; or edges and one

    def bins(self, c, x):                               # each value's bin number
        if c in self.cats:                                                            # a category
            pos = {v: i for i, v in enumerate(self.cats[c])}                          # each category's bin
            return np.array([pos.get(v, len(pos)) for v in np.asarray(x).tolist()], int)  # unseen -> the last bin
        return np.searchsorted(self.edges[c], np.asarray(x, float), side="left")      # bin i holds edges[i-1] < x <= edges[i]

    def counts(self, c, x):                             # values per bin
        return np.bincount(self.bins(c, x), minlength=self.nbins(c)).astype(float)    # as floats


def psi(ref, counts):                                   # population stability index of counts against reference shares
    live = counts / counts.sum(-1, keepdims=True)                                     # shares (one window, or one per row)
    r, l = np.maximum(ref, EPS), np.maximum(live, EPS)                                # an empty bin counts as a tiny share
    return ((l - r) * np.log(l / r)).sum(-1)                                          # summed over bins


def ks_p(a, b):                                         # two-sample Kolmogorov-Smirnov: the largest gap between two CDFs, and a p-value
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float)); x = np.concatenate([a, b])  # every point where a CDF steps
    d = np.abs(np.searchsorted(a, x, side="right") / len(a) - np.searchsorted(b, x, side="right") / len(b)).max()  # the gap
    en = math.sqrt(len(a) * len(b) / (len(a) + len(b))); lam = (en + 0.12 + 0.11 / en) * d  # scaled (Numerical Recipes)
    p = 2 * sum((-1) ** (j - 1) * math.exp(-2 * j * j * lam * lam) for j in range(1, 101))  # the Kolmogorov distribution's tail
    return d, min(1.0, max(0.0, p))                                                   # kept in [0, 1]


def window_psi(ref, B, idx, checks=CHECKS):             # PSI of many windows at once: idx holds each window's rows
    m = len(idx); out = np.empty((m, len(checks)))                                    # one row per window, one column per check
    for j, c in enumerate(checks):                                                    # each check
        nb = ref.nbins(c); b = B[c][idx] + nb * np.arange(m)[:, None]                 # bin numbers, offset per window
        out[:, j] = psi(ref.share[c], np.bincount(b.ravel(), minlength=m * nb).reshape(m, nb).astype(float))  # counted at once
    return out                                                                        # all of them


def null_psi(ref, B, n, sims, g, checks=CHECKS):        # PSI of no-drift windows: n rows drawn from a pool, sims times
    N = len(B[checks[0]])                                                             # rows in the pool
    return np.vstack([window_psi(ref, B, g.randint(0, N, size=(min(250, sims - k), n)), checks)  # 250 windows at a time
                      for k in range(0, sims, 250)])                                  # to bound memory


def calibrate(null, q=0.99):                            # per-check thresholds: every check equally strict, any check alarming in 1% of windows
    u = (np.argsort(np.argsort(null, 0, kind="stable"), 0) + 1) / len(null)          # each window's rank within each check, as a share
    return np.quantile(null, np.quantile(u.max(1), q), axis=0)                        # one high quantile, the same for every check


def labels_needed(sd, delta, alpha=0.05, power=0.8):    # labelled rows to see an accuracy change delta against a known baseline
    N = statistics.NormalDist()                                                       # the standard normal
    return math.ceil((N.inv_cdf(1 - alpha / 2) + N.inv_cdf(power)) ** 2 * sd ** 2 / delta ** 2)  # one sample, not two arms


# =============================================================================
# THE SERVER: Day 180's endpoint, logging every request for the monitor
# =============================================================================
def make_monitored_handler(live, exp, exposures, requests):  # Day 180's handler, unchanged, with a request log around it
    lock = threading.Lock(); log = open(requests, "a", encoding="utf-8")              # one request log, written by every thread

    class Handler(d180.make_ab_handler(live, exp, exposures)):  # assignment, versions, Day 176's checks: all Day 180's
        def do_POST(self):                              # read the body first, so the log can hold it, then let Day 180 answer
            self.body = None                                                          # nothing to log yet
            n = int(self.headers.get("Content-Length", -1)) if self.path == "/predict" else -1  # the body's length
            if 0 <= n <= d176.MAX_BODY:                                               # a body Day 180 will read
                self.body = self.rfile.read(n); keep = self.rfile; self.rfile = io.BytesIO(self.body)  # read once, offered again
                try:                                                                  # always give the connection back its stream
                    return super().do_POST()                                          # Day 180 answers
                finally:                                                              # the next request on this connection
                    self.rfile = keep                                                 # reads from the socket again
            return super().do_POST()                                                  # refused, or another path: as Day 180 does

        def reply(self, status, obj):                   # send the answer, then log the request with it
            super().reply(status, obj)                                                # the client is not kept waiting
            if getattr(self, "body", None) is not None:                               # a /predict request
                try:                                                                  # the body may not be JSON
                    req = json.loads(self.body)                                       # what the client sent
                except ValueError:                                                    # broken JSON
                    req = None                                                        # nothing to keep
                req = req if isinstance(req, dict) else {}                            # only an object has fields
                rec = dict(user=req.get("user"), status=status, arm=obj.get("arm"), version=obj.get("version"),  # who; how; which
                           rows=req.get("rows") if status == 200 else None, p=obj.get("probabilities"),  # the inputs; the answers
                           warnings=len(obj.get("warnings", [])))                     # Day 176's warnings
                with lock:                                                            # one writer at a time
                    log.write(json.dumps(rec) + "\n"); log.flush()                    # one line per request
    return Handler                                                                    # the class


def serve_monitored(root, exp, exposures, requests, host, port, backlog=128):  # a server process, until SIGTERM
    live = d179.Live(d179.Registry(root))                                             # every registered version loaded
    cls = type("Server", (http.server.ThreadingHTTPServer,), {"request_queue_size": backlog})  # Day 178's backlog
    srv = cls((host, port), make_monitored_handler(live, exp, exposures, requests))   # a thread per connection
    signal.signal(signal.SIGTERM, lambda s, f: threading.Thread(target=srv.shutdown).start())  # stops cleanly (Day 177)
    print(f"experiment {exp['name']}: A {exp['A']}, B {exp['B']} ({exp['share_b']:.0%})", flush=True)  # one log line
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


def as_served(d, rows=None):                            # Day 161's raw columns as the server receives them
    rows = np.arange(len(d["y"])) if rows is None else rows                           # all rows, or some
    return {c: (d[c][rows].astype(float) if c in d161.NUM else d[c][rows]) for c in d176.FIELDS}  # numbers as floats


def outcomes(p, y):                                     # per row: a correct decision (1 or 0) and the log loss
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)                               # kept off 0 and 1
    return ((p > 0.5) == (y > 0.5)).astype(float), -(y * np.log(p) + (1 - y) * np.log(1 - p))  # both


def bins_of(ref, cols, p):                              # every row's bin number for every check
    return {c: ref.bins(c, p if c == "prediction" else cols[c]) for c in CHECKS}      # one array per check


def setup():                                            # the reference, the pools of rows, v1
    tr, te = d161.load_adult(); fi, va = d161.split_rows(len(tr["y"]))                # Week 24's split; the test file
    m1 = d176.Model(d179.BUNDLE)                                                      # v1, Day 175's bundle
    val = as_served(tr, va); ref = Reference(val, m1.predict(val))                    # the reference: the validation rows
    fit = as_served(tr, fi); pf = m1.predict(fit)                                     # the fitting rows: where thresholds come from
    tc, yt = as_served(te), te["y"].astype(float)                                     # the test rows: where they are checked
    return ref, m1, fit, pf, te, tc, yt                                               # everything sections 1 and 2 need


def demo_null(ref, m1, fit, pf, tc, yt):                # section 1
    head("1. NO-DRIFT WINDOWS: HOW OFTEN A DRIFT ALARM IS FALSE")                     # section 1
    pt = m1.predict(tc); Bf, Bt = bins_of(ref, fit, pf), bins_of(ref, tc, pt)         # v1's answers; bin numbers of both pools
    print(f"  reference: {ref.n} validation rows; thresholds from {SIMS} windows of the {len(pf)} fitting rows; "
          f"checked on {SIMS} windows of the {len(yt)} test rows")
    print(f"  {len(CHECKS)} checks per window (12 inputs and v1's answers); an alarm: any check above its threshold")
    print("  rows per    median PSI    native-   answers   windows with an alarm, by threshold:")
    print("  window          age       country             PSI > 0.2  PSI > 0.1  each check's 99%  calibrated")
    g = np.random.RandomState(0); T, rows = {}, []                                    # one seed; thresholds by size; for the figure
    j = [CHECKS.index(c) for c in ("age", "native-country", "prediction")]            # columns to show
    for n in SIZES:                                                                   # rows per window
        nf = null_psi(ref, Bf, n, SIMS, g); nt = null_psi(ref, Bt, n, SIMS, g)        # no-drift PSI: fitting and test windows
        T[n] = calibrate(nf); each = np.quantile(nf, 0.99, axis=0)                    # calibrated; each check at its own 99%
        r = [float(np.mean((nt > t).any(1))) for t in (0.2, 0.1, each, T[n])]         # share of test windows with any alarm
        rows.append((n, *r))                                                          # for the figure
        md = np.median(nt[:, j], 0)                                                   # typical no-drift PSI of the three
        print(f"  {n:>6,d}       {md[0]:.4f}     {md[1]:.4f}    {md[2]:.4f}    {r[0]:>8.3f}  {r[1]:>9.3f}  {r[2]:>15.3f}  {r[3]:>10.3f}")
    print("  calibrated thresholds at 1,000 rows: " + ", ".join(f"{c} {t:.3f}" for c, t in zip(CHECKS, T[1000])))
    pv = {c: (pt if c == "prediction" else tc[c]) for c in NUMS}                      # the number checks' test values
    ks = np.array([[ks_p(pv[c][idx], ref.values[c])[1] for c in NUMS] for idx in g.randint(0, len(yt), size=(500, 1000))])  # 500 windows
    print("  KS test at p < 0.05, 500 windows of 1,000 test rows: " + ", ".join(f"{c} {r:.3f}" for c, r in zip(NUMS, (ks < 0.05).mean(0)))
          + f"; any of the {len(NUMS)}: {(ks < 0.05).any(1).mean():.3f}")
    print("Actual output from this lesson's run.")
    return T, rows                                                                    # thresholds; the figure's rows


SCENARIOS = [                                           # (name, how the rows are drawn or changed); chosen before any run
    ("no drift", None),                                                               # the control
    ("younger users", "age < 30 drawn 4 times as often"),                             # a real shift in who uses the service
    ("more high earners", "rows above $50K drawn twice as often"),                    # the labels shift; the inputs follow
    ("capital-gain sent as 0", "an upstream join fails"),                             # a bug: one field is always 0
    ("country renamed USA", "'United-States' arrives as 'USA'"),                      # a bug: a category renamed upstream
    ("hours sent per day", "hours-per-week divided by 5"),                            # a bug: a unit changed upstream
]


def scenario(name, tc, yt):                             # the test rows' columns as this scenario sends them, and each row's weight
    cols = {c: v.copy() for c, v in tc.items()}; w = np.ones(len(yt))                 # unchanged; equal weights
    if name == "younger users":                                                       # more young users
        w[tc["age"] < 30] = 4.0                                                       # drawn 4 times as often
    elif name == "more high earners":                                                 # more rows above $50K
        w[yt == 1] = 2.0                                                              # drawn twice as often
    elif name == "capital-gain sent as 0":                                            # a failed join
        cols["capital-gain"][:] = 0.0                                                 # every value 0
    elif name == "country renamed USA":                                               # a renamed category
        cols["native-country"] = np.where(tc["native-country"] == "United-States", "USA", tc["native-country"])  # renamed
    elif name == "hours sent per day":                                                # a unit change
        cols["hours-per-week"] = tc["hours-per-week"] / 5                             # per day of a five-day week
    return cols, w / w.sum()                                                          # columns; weights as probabilities


def demo_drift(ref, m1, tc, yt, T):                     # section 2
    head("2. DRIFT ON REAL ROWS: WHAT ALARMS, AND WHAT IT DOES TO ACCURACY")          # section 2
    n = 1000; g = np.random.RandomState(1); res = []                                  # rows per window; a seed; results
    print(f"  {SIMS} windows of {n:,} test rows per scenario, calibrated thresholds; accuracy and log loss over all test rows "
          "as the scenario weights them (labels known here)")
    print("  scenario                 alarm   checks alarming most (share of windows)          answers  accuracy  log loss  labels")
    print("                           rate                                                     PSI      (change)            needed")
    base = None                                                                       # the no-drift accuracy
    for name, _ in SCENARIOS:                                                         # each scenario
        cols, w = scenario(name, tc, yt); p = m1.predict(cols)                        # its rows; v1's answers to them
        acc, ll = outcomes(p, yt); a, L = float(acc @ w), float(ll @ w)               # accuracy and log loss, weighted
        B = bins_of(ref, cols, p); idx = g.choice(len(yt), size=(SIMS, n), p=w)        # bin numbers; the windows' rows
        P = np.vstack([window_psi(ref, B, idx[k:k + 250]) for k in range(0, SIMS, 250)])  # PSI of every window and check
        hit = P > T[n]; rate = float(hit.any(1).mean())                               # alarms
        top = np.argsort(-hit.mean(0), kind="stable")[:2]                             # the two checks alarming most
        tops = ", ".join(f"{CHECKS[t]} {hit[:, t].mean():.2f}" for t in top if hit[:, t].mean() > 0) or "none"  # named
        if base is None:                                                              # the control
            base = (a, float(np.sqrt(np.sum(w * (acc - a) ** 2))))                    # its accuracy and spread per row
            need = "-"                                                                # nothing to find
        else:                                                                         # a drift
            need = f"{labels_needed(base[1], a - base[0]):,}" if abs(a - base[0]) > 1e-9 else "-"  # labels to see the change
        res.append((name, rate, a - base[0]))                                         # for the figure
        print(f"  {name:24s} {rate:.3f}   {tops:48s} {np.median(P[:, -1]):.4f}   {a:.4f}   {L:.4f}  {need:>7s}")
        print(f"  {'':24s}         (accuracy change {a - base[0]:+.4f}; share predicted above $50K {float((p > 0.5) @ w):.3f}, "
              f"actual {float(yt @ w):.3f})")
    print("  a small shift (users 40 and over drawn 1.25 times as often), age only:")
    w = np.where(tc["age"] >= 40, 1.25, 1.0); w = w / w.sum(); Ba = {"age": ref.bins("age", tc["age"])}  # weights; age bins
    ja = CHECKS.index("age")                                                          # age's column
    for n in SIZES:                                                                   # rows per window
        idx = g.choice(len(yt), size=(500, n), p=w)                                   # 500 windows
        kp = np.array([ks_p(tc["age"][i], ref.values["age"])[1] for i in idx])        # KS p-values
        pa = window_psi(ref, Ba, idx, ["age"])[:, 0]                                  # PSI of age
        print(f"    {n:>5,d} rows: KS p < 0.05 in {np.mean(kp < 0.05):.3f} of windows; median PSI {np.median(pa):.4f}, "
              f"above its calibrated threshold ({T[n][ja]:.3f}) in {np.mean(pa > T[n][ja]):.3f}")
    print("Actual output from this lesson's run.")
    return res                                                                        # for the figure


# -----------------------------------------------------------------------------
# Section 3: the week's build, live
# -----------------------------------------------------------------------------
def build_registry(tmp):                                # v1, v2 and v3 in Day 179's registry; v1 serves, v3 is the candidate
    D = d174.load_data(); reg = d179.Registry(os.path.join(tmp, "registry"), d179l.val_rows())  # Day 179's registry
    f2, f3 = os.path.join(tmp, "v2.safetensors"), os.path.join(tmp, "v3.safetensors")  # two new bundles
    d179l.build_version(d179l.REC2, f2, D); d179l.with_skew(f2, f3)                   # v2 rebuilt from its record; v3, v2 with the skew bug
    v1, _ = reg.register(d179.BUNDLE); v2, _ = reg.register(f2, parent=v1); v3, _ = reg.register(f3, parent=v2)  # registered
    reg.promote(v1); reg.promote(v3, alias="candidate")                               # v1 serves; v3 waits as the canary
    return reg, v1, v2, v3                                                            # the registry and the names


def read_new(path, pos):                                # the log lines written since the last read
    with open(path, "rb") as f:                                                       # bytes, so positions are exact
        f.seek(pos); data = f.read()                                                  # from where the last read stopped
    return [json.loads(x) for x in data.decode("utf-8").splitlines() if x], pos + len(data)  # records; the new position


def body(tc, i, bug):                                   # user i's request, as the client sends it
    row = {c: (float(tc[c][i]) if c in d161.NUM else str(tc[c][i])) for c in d176.FIELDS}  # the test row
    if bug == "capital-gain sent as 0":                                               # the upstream bug, while it lasts
        row["capital-gain"] = 0.0                                                     # always 0
    return dict(user=f"u{i}", rows=[row])                                             # one user, one row


def answer_refs(reg, val):                              # each version's answers on the reference rows: what it does when nothing is wrong
    return {v: Reference(val, d176.Model(reg.bundle(v)).predict(val)) for v in reg.index()["versions"]}  # one Reference per version


def check_live(ref, refs, recs, out, yt, thr):          # the monitor's view of one window
    ok = [r for r in recs if r["status"] == 200]                                      # answered requests
    cols = {c: np.array([r["rows"][0][c] for r in ok], float if c in d161.NUM else object) for c in d176.FIELDS}  # inputs as logged
    pin = np.array([psi(ref.share[c], ref.counts(c, cols[c])) for c in d176.FIELDS])  # input drift against the reference
    arm = np.array([r["arm"] for r in ok]); p = np.array([r["p"][0] for r in ok])     # each request's arm and answer
    y = yt[[int(r["user"][1:]) for r in ok]]; acc, _ = outcomes(p, y)                 # labels joined by user, once they arrive
    A, B = arm == "A", arm == "B"                                                     # the arms
    ver = {a: sorted({r["version"] for r in ok if r["arm"] == a}) for a in ("A", "B")}  # versions per arm
    ra, rb = refs[ver["A"][0]], refs[ver["B"][0]]                                     # each arm's version's own reference answers
    own = {a: float(psi(r.share["prediction"], r.counts("prediction", p[m]))) for a, r, m in (("A", ra, A), ("B", rb, B))}  # live against own
    live_ab = float(psi(ra.counts("prediction", p[A]) / A.sum(), ra.counts("prediction", p[B])))  # arm B's answers against arm A's, live
    off_ab = float(psi(ra.share["prediction"], ra.counts("prediction", rb.values["prediction"])))  # the same two versions on the reference rows
    lat = np.array([o[0] for o in out]) * 1000                                        # latency from each request's due time, ms
    return dict(n=len(recs), ok=len(ok), errors=sum(o[2] != 200 for o in out),  # requests, answered, failed
                p50=np.median(lat), p99=np.quantile(lat, 0.99), warn=sum(r["warnings"] > 0 for r in ok),  # latency; Day 176's warnings
                nA=int(A.sum()), nB=int(B.sum()), srm=d180.srm_p(int(A.sum()), int(B.sum()), SHARE_B), pin=pin,  # arms (Day 180); input PSI
                alarms=[c for c, v, t in zip(d176.FIELDS, pin, thr["in"]) if v > t],  # inputs above their thresholds
                own=own, live_ab=live_ab, off_ab=off_ab, accA=acc[A].mean(), accB=acc[B].mean(), ver=ver)  # answers; accuracy; versions


def reload(port):                                       # Day 179's POST /admin/reload, on a new connection
    c = http.client.HTTPConnection("127.0.0.1", port)                                 # a connection of its own
    s, r, _ = d176.call(c, "POST", "/admin/reload"); c.close()                         # the server reads the registry again
    return r["ms"]                                                                    # how long the switch took


def act(reg, port, m, thr):                             # the monitor's rules, fixed before the run
    acts = []                                                                         # what it did
    if m["alarms"]:                                                                   # the inputs moved: a data problem
        acts.append(f"data alarm on {', '.join(m['alarms'])}: the data owner is paged; no model is changed")  # people fix data
    if m["own"]["A"] > thr["A"] and not m["alarms"]:                                  # production answers unlike itself, on normal inputs
        acts.append("answer alarm on production: on-call is paged")                   # a model or serving problem
    if m["ver"]["A"] != m["ver"]["B"] and not m["alarms"]:                            # a canary ran this window, on normal inputs
        cand, prod = m["ver"]["B"][0], m["ver"]["A"][0]                               # its version; production's
        try:                                                                          # the monitor or the registry may refuse
            if m["own"]["B"] > thr["B"]:                                              # the candidate answers live traffic unlike its reference
                raise d179.RegistryError(f"{cand} answers live traffic unlike its reference rows")  # stop it
            reg.promote(cand); acts.append(f"canary checks passed: {cand} promoted to production through the gate")  # Day 179's gate
        except d179.RegistryError as e:                                               # stopped by the monitor or by the gate
            reg.promote(prod, alias="candidate"); acts.append(f"canary stopped ({e}); candidate set back to {prod}")  # production's version
        acts[-1] += f"; server reloaded in {reload(port)} ms"                         # Day 179's reload
    return acts or ["none"]                                                           # nothing to do


def demo_build(tmp, ref, fit, pf, tc, yt):              # section 3
    head("3. THE WEEK'S BUILD: ONE SERVED MODEL UNDER TRAFFIC, MONITORED")            # section 3
    reg, v1, v2, v3 = build_registry(tmp); g = np.random.RandomState(2)               # the registry; a seed
    name = {v1: "v1", v2: "v2", v3: "v3"}                                             # short names
    print(f"  registry: v1 {v1} (production), v2 {v2}, v3 {v3} (v2 with Day 179's skew bug; candidate)")
    refs = answer_refs(reg, d179l.val_rows()[0]); Bf = bins_of(ref, fit, pf)          # each version's reference answers; fitting bins
    nA, nB = int(LIVE * (1 - SHARE_B)), int(LIVE * SHARE_B)                           # arm sizes the split promises
    thr = {a: float(np.quantile(null_psi(ref, Bf, n, SIMS, g, ["prediction"])[:, 0], 0.99)) for a, n in (("A", nA), ("B", nB))}  # answers' 99%
    thr["in"] = calibrate(null_psi(ref, Bf, LIVE, SIMS, g, d176.FIELDS))              # input thresholds for windows of 2,000
    print(f"  thresholds, set before the run from fitting rows: inputs at {LIVE:,} rows (largest {thr['in'].max():.3f}, "
          f"{d176.FIELDS[int(np.argmax(thr['in']))]}); answers against the version's own reference answers: "
          f"arm A ({nA:,} rows) {thr['A']:.4f}, arm B ({nB} rows) {thr['B']:.4f}")
    exp = dict(name="canary", A="production", B="candidate", share_b=SHARE_B)         # Day 180's experiment: 20% to the candidate
    port = free_port(); ex, rq = os.path.join(tmp, "exposures.jsonl"), os.path.join(tmp, "requests.jsonl")  # where; the logs
    proc = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), "--serve", "--registry", reg.root,  # this file as a server
                             "--experiment", json.dumps(exp), "--exposures", ex, "--requests", rq, "--port", str(port)],  # its settings
                            env=clean_env(), stdout=subprocess.DEVNULL)               # in its own process
    plan = [(None, None), (None, "v2 made the candidate"), (None, None),               # (upstream bug, operator step after the window)
            ("capital-gain sent as 0", None), (None, None)]                           # five windows
    rows, pos = [], 0                                                                 # per window, for the figure; log position
    try:                                                                              # always stop the server
        d178.d177.wait_healthy(f"http://127.0.0.1:{port}")                            # until it answers
        for k, (bug, step) in enumerate(plan):                                        # each window
            users = range(k * LIVE, (k + 1) * LIVE)                                   # new users each window
            out, _ = d178.load_test(port, [body(tc, i, bug) for i in users], RATE, LIVE / RATE, seed=k)  # Day 178's open-loop load
            recs, pos = read_new(rq, pos); m = check_live(ref, refs, recs, out, yt, thr)  # the monitor reads the new lines
            print(f"  window {k + 1}: users u{users[0]}-u{users[-1]}" + (f"; upstream bug: {bug}" if bug else "")
                  + f"; arm A {'/'.join(name[v] for v in m['ver']['A'])}, arm B {'/'.join(name[v] for v in m['ver']['B'])}")
            print(f"    answered {m['ok']} of {m['n']}, errors {m['errors']}, latency p50 {m['p50']:.1f} ms, p99 {m['p99']:.1f} ms; "
                  f"rows with warnings {m['warn']}; arms {m['nA']}/{m['nB']}, sample ratio p {m['srm']:.2f}")
            i = int(np.argmax(m["pin"] / thr["in"]))                                  # the input nearest its threshold
            print(f"    inputs: nearest its threshold {d176.FIELDS[i]} {m['pin'][i]:.4f} ({thr['in'][i]:.4f}); answers against "
                  f"own reference: A {m['own']['A']:.4f} ({thr['A']:.4f}), B {m['own']['B']:.4f} ({thr['B']:.4f})")
            print(f"    B against A: live {m['live_ab']:.4f}, on the reference rows {m['off_ab']:.4f}; "
                  f"accuracy once labels arrive: A {m['accA']:.3f}, B {m['accB']:.3f}")
            acts = act(reg, port, m, thr)                                             # the monitor's rules
            if step:                                                                  # the operator's planned step
                reg.promote(v2, alias="candidate"); ms = reload(port)                  # v2 becomes the canary
                acts = [a for a in acts if a != "none"] + [f"operator: {step} (gate against v1); server reloaded in {ms} ms"]  # recorded
            text = "; ".join(acts)                                                    # one line
            for v, s in name.items():                                                 # version names shortened
                text = text.replace(v, s)                                             # v1, v2, v3
            print("    action: " + text)
            rows.append((float((m["pin"] / thr["in"]).max()), m["own"]["A"] / thr["A"], m["own"]["B"] / thr["B"], m["accA"], m["accB"]))  # for the figure
    finally:                                                                          # stop the server
        proc.terminate(); proc.wait()                                                 # stopped
    ev = [e for e in reg.events() if e["action"] != "register"]                       # what the registry recorded
    print("  registry events: " + "; ".join(f"{e['action']} {e['alias']} -> {name[e['version']]}" for e in ev))
    print("Actual output from this lesson's run.")
    return rows                                                                       # for the figure


# =============================================================================
# FIGURES
# =============================================================================
def plot(null_rows, drift, live):                       # four panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files, no window
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 2, figsize=(14, 9.5)); ax = ax.ravel()                  # two rows of two
    names = ["PSI > 0.2", "PSI > 0.1", "each check's 99%", "calibrated"]              # the four rules
    for k, nm in enumerate(names):                                                    # each rule
        ax[0].bar(np.arange(len(null_rows)) + (k - 1.5) * 0.2, [r[k + 1] for r in null_rows], 0.2, label=nm)  # grouped bars
    ax[0].set_xticks(range(len(null_rows))); ax[0].set_xticklabels([f"{r[0]:,} rows" for r in null_rows])  # window sizes
    ax[0].axhline(0.01, ls=":", color="black"); ax[0].set_ylabel("no-drift windows with an alarm")  # the 1% aim
    ax[0].set_title("1. false alarms: 13 checks, no drift"); ax[0].legend(fontsize=8)  # title
    y = np.arange(len(drift))                                                         # one bar per scenario
    ax[1].barh(y, [d[1] for d in drift], color="tab:blue"); ax[1].set_yticks(y); ax[1].set_yticklabels([d[0] for d in drift])  # alarm rates
    for i, d in enumerate(drift):                                                     # each scenario's accuracy change
        ax[1].text(min(d[1], 0.75) + 0.02, i, f"accuracy {d[2]:+.4f}", va="center", fontsize=8)  # beside its bar
    ax[1].invert_yaxis(); ax[1].set_xlim(0, 1.15); ax[1].set_xlabel("windows of 1,000 rows with an alarm")  # axis
    ax[1].set_title("2. drift on real rows: alarm rate and accuracy change")         # title
    w = np.arange(1, len(live) + 1)                                                   # windows
    ax[2].plot(w, [r[0] for r in live], "o-", label="largest input PSI / its threshold")  # inputs
    ax[2].plot(w, [r[1] for r in live], "s-", label="arm A answers against its reference / threshold")  # production
    ax[2].plot(w, [r[2] for r in live], "^-", label="arm B answers against its reference / threshold")  # canary
    ax[2].axhline(1, ls=":", color="black"); ax[2].set_yscale("log"); ax[2].set_xticks(w); ax[2].set_xlabel("window")  # the line
    ax[2].legend(fontsize=8); ax[2].set_title("3. the live run: each check against its threshold")  # title
    ax[3].plot(w, [r[3] for r in live], "o-", label="arm A"); ax[3].plot(w, [r[4] for r in live], "s-", label="arm B")  # accuracy
    ax[3].set_xticks(w); ax[3].set_xlabel("window"); ax[3].set_ylabel("accuracy, once labels arrive")  # axis
    ax[3].legend(fontsize=8); ax[3].set_title("3. the live run: accuracy by arm")     # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "monitoring_results.png"), dpi=110); plt.close(fig)  # saved
    print("saved monitoring_results.png")


def draw_diagram():                                     # the week's build
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 5.2)); ax.set_xlim(0, 14); ax.set_ylim(0, 5.2); ax.axis("off")  # a blank canvas

    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label

    def arrow(x0, y0, x1, y1):                          # an arrow
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3))  # drawn
    box(0.2, 3.3, 2.2, 1.3, "clients\n(Day 178's\nload test)", "#dbe8f5")             # traffic
    srv = "server process (Day 177: one process,\nas in a container)\nDay 180: arm by hash   Day 176: checks\nDay 179: versions, reload"  # its label
    box(3.2, 3.1, 4.4, 1.7, srv, "#e3f1dc")                                           # the server
    box(8.4, 3.3, 2.4, 1.3, "logs: requests\n(inputs, answers)\nand exposures", "#fff1cc")  # logs
    box(11.4, 3.3, 2.4, 1.3, "Day 181 monitor:\ninput PSI, answer\nPSI, accuracy", "#f5dbdb")  # monitor
    box(3.2, 0.3, 4.4, 1.5, "Day 179 registry: Day 175 bundles\nby hash, index, event log,\ngate, promote, rollback", "#fff1cc")  # registry
    box(8.4, 0.3, 2.4, 1.5, "rules: data alarm\n-> page a person;\ncanary -> promote\nor stop; reload", "#f5dbdb")  # actions
    box(11.4, 0.3, 2.4, 1.5, "labels arrive\nlater, joined\nby user", "#dbe8f5")    # labels
    arrow(2.4, 3.95, 3.2, 3.95); arrow(7.6, 3.95, 8.4, 3.95); arrow(10.8, 3.95, 11.4, 3.95)  # clients -> server -> logs -> monitor
    arrow(5.4, 1.8, 5.4, 3.1); arrow(12.6, 1.8, 12.6, 3.3); arrow(11.4, 3.4, 10.2, 1.8)  # registry -> server; labels -> monitor; monitor -> rules
    arrow(8.4, 1.05, 7.6, 1.05)                                                       # rules -> registry
    ax.set_title("Day 181: the week's parts as one served model", fontsize=12)       # title
    fig.savefig(os.path.join(HERE, "monitoring_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved
    print("saved monitoring_diagram.png")


def main():                                             # every section in order
    t0 = time.time(); tmp = tempfile.mkdtemp(prefix="day181_")                        # total time; a scratch folder
    try:                                                                              # always remove it
        ref, m1, fit, pf, te, tc, yt = setup()                                        # the reference and the pools
        T, null_rows = demo_null(ref, m1, fit, pf, tc, yt)                            # 1
        drift = demo_drift(ref, m1, tc, yt, T)                                        # 2
        live = demo_build(tmp, ref, fit, pf, tc, yt)                                  # 3
        plot(null_rows, drift, live); draw_diagram()                                  # figures
    finally:                                                                          # even after an error
        shutil.rmtree(tmp, ignore_errors=True)                                        # the registry and the logs were temporary
    print(f"total time {time.time() - t0:.0f} s")
    head("WHAT COMES NEXT")                                                           # the preview
    print("Week 27 (Day 182): MLOps II, pipelines and scaling, starting with a data pipeline:")
    print("extract, transform and load, step by step.")


if __name__ == "__main__":                              # run directly, or as section 3's server
    if "--serve" in sys.argv:                                                         # the server process
        ap = argparse.ArgumentParser(description="Day 181: Day 180's server with a request log")  # the options
        ap.add_argument("--serve", action="store_true"); ap.add_argument("--registry")  # a server, for which registry
        ap.add_argument("--experiment"); ap.add_argument("--exposures"); ap.add_argument("--requests")  # the experiment; both logs
        ap.add_argument("--port", type=int, default=8000); ap.add_argument("--host", default="127.0.0.1")  # where
        a = ap.parse_args()                                                           # read them
        serve_monitored(a.registry, json.loads(a.experiment), a.exposures, a.requests, a.host, a.port)  # until SIGTERM
    else:                                                                             # the lesson
        main()                                                                        # everything
