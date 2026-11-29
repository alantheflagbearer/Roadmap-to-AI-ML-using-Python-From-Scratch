"""
Day 180 Exercise -- A/B Testing Models in Production

The sixth of Week 26's parts for Day 181's served model.

    assign(user, experiment, share_b)   a user's arm from a hash of "experiment:user": sticky and balanced
    srm_p(n_a, n_b, share_b)            sample ratio mismatch: are the arm counts what the split promised?
    compare(a, b)                       B minus A, a 95% interval and a p-value (Welch's test)
    users_needed(sd, delta, ...)        users per arm to find a difference delta with 80% power at 5%
    make_ab_handler(live, exp, log)     Day 179's endpoint, where a request's "user" picks the arm, logged
    serve_ab(root, exp, log, ...)       a server process for an experiment

    python day180_exercise.py --serve --registry DIR --experiment JSON --log FILE [--port P]

Checked by hand: the arm counts and a sample ratio p-value worked out on
paper; Welch's test on two arms of four users; the users-needed formula for
a spread of 0.5 and a difference of 0.1; and a server in this process that
logs the arm of a request that names its user and nothing for one that does
not.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Days 174 to 179 used
import argparse                                        # argparse: --serve and its options
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import hashlib                                         # hashlib: assignment by hash
import http.client                                     # http.client: the hand check's client
import http.server                                     # http.server: ThreadingHTTPServer
import io                                              # io: StringIO, where imported output goes
import json                                            # json: the exposure log, the requests
import math                                            # math: erfc, sqrt, ceil
import shutil                                          # shutil: removing the hand check's folder
import signal                                          # signal: SIGTERM
import statistics                                      # statistics: NormalDist, for quantiles
import sys                                             # sys: the import path
import tempfile                                        # tempfile: the hand check's folder
import threading                                       # threading: a lock around the exposure log

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, HERE)                                # needed when run with python -I
with contextlib.redirect_stdout(io.StringIO()):         # the imported exercise prints its checks
    import day179_exercise as d179                      # Day 179: Registry, Live, make_versioned_handler (and Day 176)
d176, d161 = d179.d176, d179.d161                       # Day 176: validate, BadRequest, MAX_BODY, serve, call; Day 161: data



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


def hand_check():                                       # the four checks
    arms = [assign(f"u{i}", "check") for i in range(10000)]                           # 10,000 users
    print(f"assign: B {arms.count('B')} of 10000, all A with share 0: {all(assign(f'u{i}', 'check', 0.0) == 'A' for i in range(100))}, "
          f"all B with share 1: {all(assign(f'u{i}', 'check', 1.0) == 'B' for i in range(100))} (by hand about 5000, True, True)")
    print(f"srm_p: 5000/5000 {srm_p(5000, 5000):.4f}, 5100/4900 {srm_p(5100, 4900):.4f} "
          f"(by hand 1.0000; chi-square 100^2/5000 * 2 = 4, p = erfc(sqrt(2)) = 0.0455)")
    r = compare([0, 1, 0, 1], [1, 1, 1, 0])                                           # two arms of four users
    print(f"compare: B - A {r['diff']:.4f}, standard error {r['se']:.4f}, p {r['p']:.4f} "
          f"(by hand 0.25, sqrt(1/3/4 + 1/4/4) = 0.3819, z 0.6547, p 0.5127)")
    print(f"users_needed(0.5, 0.1): {users_needed(0.5, 0.1)} (by hand 2 * (1.95996 + 0.84162)^2 * 0.25 / 0.01 = 392.5, rounded up 393)")
    tr, _ = d161.load_adult(); _, va = d161.split_rows(len(tr["y"])); va = va[:200]   # 200 validation rows for the registry
    val = ({c: (tr[c][va].astype(float) if c in d161.NUM else tr[c][va]) for c in d176.FIELDS}, tr["y"][va].astype(float))  # columns, labels
    tmp = tempfile.mkdtemp(); reg = d179.Registry(os.path.join(tmp, "reg"), val)      # an empty registry
    try:                                                                              # always remove the folder
        v1, _ = reg.register(d179.BUNDLE); reg.promote(v1)                            # v1 serves
        log = os.path.join(tmp, "exposures.jsonl"); exp = dict(name="check", A="production", B=v1, share_b=0.5)  # both arms v1
        srv = d176.serve(make_ab_handler(d179.Live(reg), exp, log)); c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1])  # in this process
        row = {c_: (float(val[0][c_][0]) if c_ in d161.NUM else str(val[0][c_][0])) for c_ in d176.FIELDS}  # one row
        s1, r1, _ = d176.call(c, "POST", "/predict", dict(user="u7", rows=[row]))      # a user
        s2, r2, _ = d176.call(c, "POST", "/predict", dict(rows=[row]))                # no user
        c.close(); srv.shutdown(); srv.server_close()                                 # stopped
        lines = [json.loads(x) for x in open(log, encoding="utf-8")]                  # the exposure log
        print(f"server: with a user arm {r1['arm']} (assign says {assign('u7', 'check')}); without one arm {r2['arm']}; "
              f"log lines {len(lines)}, for u7 {lines[0]['user'] == 'u7'} (by hand the same arm, None, 1, True)")
    finally:                                                                          # tidy up
        shutil.rmtree(tmp, ignore_errors=True)                                        # removed


if __name__ == "__main__":  # with --serve, a server; with no arguments, the hand checks
    ap = argparse.ArgumentParser(description="Day 180: an A/B test between model versions")  # the options
    ap.add_argument("--serve", action="store_true"); ap.add_argument("--registry")    # a server, for which registry
    ap.add_argument("--experiment"); ap.add_argument("--log")                         # the experiment (JSON) and its exposure log
    ap.add_argument("--port", type=int, default=8000); ap.add_argument("--host", default="127.0.0.1")  # where
    a = ap.parse_args()                                                               # read them
    if a.serve:                                                                       # a server process
        serve_ab(a.registry, json.loads(a.experiment), a.log, a.host, a.port)          # until SIGTERM
    else:                                                                             # by hand
        hand_check()                                                                  # the checks
