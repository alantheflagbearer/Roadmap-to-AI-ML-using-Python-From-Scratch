"""
Day 177: the checks GitHub Actions runs against the running container.

Standard library only, so it runs on the runner's own Python with nothing installed.

    python day177_ci_check.py URL GOLDEN START   wait for /health, then compare the
                                                 container's answers with day177_golden.json
    python day177_ci_check.py URL --wait         wait for /health only
    python day177_ci_check.py --annotate FILE    print FILE as one GitHub notice, so the
                                                 run's output can be read without signing in

Exits with 1 if a label or the model's version differs from the golden file.
"""
import http.client                                     # http.client: requests to the container
import json                                            # json: request and reply bodies
import sys                                             # sys: arguments and the exit code
import time                                            # time: seconds until healthy
import urllib.parse                                    # urllib.parse: host and port from the URL
import urllib.request                                  # urllib.request: polling /health


def wait(url, start, limit=60):                         # poll /health; seconds since start until it answers 200
    while time.time() - start < limit:                                                # until the limit
        try:                                                                          # one try
            with urllib.request.urlopen(url + "/health", timeout=1) as r:             # GET /health
                if r.status == 200:                                                   # up
                    return time.time() - start                                        # how long it took
        except OSError:                                                               # not listening yet
            time.sleep(0.05)                                                          # try again shortly
    sys.exit(f"{url} not healthy after {limit} s")                                    # failed


def post(conn, body):                                   # one POST /predict -> (status, parsed reply, headers)
    raw = json.dumps(body).encode() if not isinstance(body, bytes) else body          # the body
    conn.request("POST", "/predict", raw, {"Content-Type": "application/json"})       # sent
    r = conn.getresponse(); return r.status, json.loads(r.read()), dict(r.getheaders())  # read


def check(url, golden, start):                          # every comparison with the golden file
    print(f"healthy {wait(url, float(start)):.2f} s after docker run")                # time to healthy
    G = json.load(open(golden, encoding="utf-8"))                                     # this machine's answers
    u = urllib.parse.urlparse(url); c = http.client.HTTPConnection(u.hostname, u.port)  # one kept-alive connection
    s, r, h = post(c, G["batch"])                                                     # 300 rows in one request
    got, exp = r["probabilities"], G["batch_expected"]                                # container, golden
    diff = max(abs(a - b) for a, b in zip(got, exp))                                  # the largest difference
    lab = sum((a > 0.5) == (b > 0.5) for a, b in zip(got, exp))                       # same decisions
    print(f"server header: {h.get('Server')}")                                        # names the container's Python
    print(f"inside: model version {r['version']}; golden file made with {G['made_with']}")
    print(f"one request of 300 rows: status {s}, identical to the bit {sum(a == b for a, b in zip(got, exp))} of 300, "
          f"largest difference {diff:.2e}, same label {lab} of 300")
    single = [post(c, q)[1]["probabilities"][0] for q in G["singles"]]                # 20 one-row requests
    d1 = max(abs(a - b) for a, b in zip(single, G["singles_expected"]))               # their largest difference
    lab1 = sum((a > 0.5) == (b > 0.5) for a, b in zip(single, G["singles_expected"]))  # same decisions
    print(f"20 single-row requests: identical to the bit {sum(a == b for a, b in zip(single, G['singles_expected']))} "
          f"of 20, largest difference {d1:.2e}, same label {lab1} of 20")
    bad = post(c, {"rows": [dict(G["batch"]["rows"][0], age=True)]})                  # a boolean age
    print(f"a bad request (age true): status {bad[0]}, {bad[1].get('error')!r}"); c.close()
    ok = r["version"] == G["version"] and lab == 300 and lab1 == 20 and bad[0] == 400  # what must hold
    print(f"checks passed: {ok}")
    sys.exit(0 if ok else 1)                                                          # CI fails otherwise


def annotate(path, limit=3500):                         # print a file as ::notice lines so it shows on the run's page
    parts, cur = [], ""                                                               # GitHub cuts a notice at 4096 characters
    for ln in open(path, encoding="utf-8", errors="replace").read().splitlines(keepends=True):  # line by line
        if len(cur) + len(ln) > limit:                                                # this part is full
            parts.append(cur); cur = ""                                               # start the next
        cur += ln[:limit]                                                             # one line, cut if absurdly long
    parts.append(cur)                                                                 # the last part
    for i, t in enumerate(parts, 1):                                                  # one notice each (no comma in a title: it ends the title)
        t = t.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")          # GitHub's escapes for one line
        print(f"::notice title=Day 177 container output part {i} of {len(parts)}::{t}")  # in order


if __name__ == "__main__":                              # run by day177_ci.sh and the workflow
    a = sys.argv[1:]                                                                  # the arguments
    if a[0] == "--annotate":                                                          # publish the output
        annotate(a[1])                                                                # as a notice
    elif a[1:] == ["--wait"]:                                                         # health only
        print(f"healthy {wait(a[0], time.time()):.2f} s after this check started")    # how long
    else:                                                                             # the full check
        check(*a)                                                                     # URL GOLDEN START
