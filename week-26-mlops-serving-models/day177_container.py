"""
Day 177: A Container for the Model Server

Day 176's server runs on this machine because this machine has the right
Python, numpy, files and folders. A container image packs all of that into one
file that runs the same way anywhere Docker runs. This PC has no Docker, so the
image is built, run and checked by GitHub Actions on every push
(.github/workflows/serve-container.yml, which runs day177_ci.sh), and that run's
output is kept as day177_ci_output.txt. This script does the part that runs here:

  1. what the server really imports, traced, against the list of files the
     image will hold
  2. the build folder: only those files, against the whole repository
  3. the golden requests: 300 test rows in one request and 20 alone, with the
     answers this machine gives, for the container to be compared against
  4. the staged copy run exactly as the container runs it: a new isolated
     Python, a clean environment, from the build folder only
  5. the same files on the same CPU with other OpenBLAS kernels forced
  6. the same with one file left out
  7. figures from the container run on GitHub, when its output is present

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Days 174 to 176 used
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import hashlib                                         # hashlib: short file hashes
import http.client                                     # http.client: requests to the staged server
import http.server                                     # http.server: the server classes
import io                                              # io: StringIO, where imported output goes
import json                                            # json: the golden file
import re                                              # re: reading numbers out of the container run's output
import shutil                                          # shutil: copying files, removing folders
import signal                                          # signal: SIGTERM, which docker stop sends
import socket                                          # socket: finding a free port
import subprocess                                      # subprocess: git, and the server in a new process
import sys                                             # sys: the import path and this Python
import tempfile                                        # tempfile: the build folders
import threading                                       # threading: shutdown must run beside serve_forever
import time                                            # time: start-up times
import urllib.request                                  # urllib: polling /health

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
ROOT = os.path.dirname(HERE)                            # the repository
sys.path.insert(0, HERE)                                # Day 176's exercise lives here
with contextlib.redirect_stdout(io.StringIO()):         # the imported exercise prints its checks
    import day176_exercise as d176                      # Day 176: Model, make_handler, call
d161 = d176.d161                                        # Day 161: load_adult

WEEK = os.path.basename(HERE)                           # week-26-mlops-serving-models
NEEDED = ["week-19-unsupervised-learning-ii/day126_exercise.py",      # forward, sigmoid
          "week-24-model-evaluation-statistics/day161_exercise.py",   # NUM, CAT
          "week-25-hyperparameter-tuning-experimentation/day173_exercise.py",  # fingerprint, for the checksum
          f"{WEEK}/day175_exercise.py",                                # load_bundle, apply_preproc
          f"{WEEK}/day176_exercise.py",                                # Model, make_handler
          f"{WEEK}/day177_exercise.py",                                # stage, serve_forever: the image's entry point
          f"{WEEK}/adult_model_v1.safetensors"]                        # the model
GOLDEN = os.path.join(HERE, "day177_golden.json")       # requests and this machine's answers
CI_OUT = os.path.join(HERE, "day177_ci_output.txt")     # the container run's output, fetched from GitHub


# =============================================================================
# THE PARTS (copied unchanged into day177_exercise.py)
# =============================================================================
def stage(dest, files=NEEDED):                          # fill a build folder: Dockerfile, requirements, app/<same paths>
    pairs = [(f"{WEEK}/Dockerfile", "Dockerfile"), (f"{WEEK}/requirements-serve.txt", "requirements-serve.txt")]  # the recipe
    pairs += [(f, "app/" + f) for f in files]                                         # and what goes into the image
    out = []                                                                          # (path in the folder, bytes, short hash)
    for src, dst in pairs:                                                            # each file
        to = os.path.join(dest, dst); os.makedirs(os.path.dirname(to), exist_ok=True)  # its folder
        shutil.copyfile(os.path.join(ROOT, src), to)                                  # copied byte for byte
        out.append((dst, os.path.getsize(to), hashlib.sha256(open(to, "rb").read()).hexdigest()[:12]))  # recorded
    return out                                                                        # the list


def serve_forever(bundle, host, port, handle_sigterm=True):  # the image's server: run until stopped
    model = d176.Model(bundle)                                                        # loaded once, checksum checked
    srv = http.server.ThreadingHTTPServer((host, port), d176.make_handler(model))     # a thread per connection
    if handle_sigterm:                                                                # docker stop sends SIGTERM, then SIGKILL 10 s later
        signal.signal(signal.SIGTERM, lambda signum, frame: threading.Thread(target=srv.shutdown).start())  # shutdown() waits for serve_forever, so not in its thread
    print(f"serving model {model.version} on {host}:{port}", flush=True)              # one line for the logs
    try:                                                                              # serve
        srv.serve_forever()                                                           # returns after shutdown()
    except KeyboardInterrupt:                                                         # Ctrl+C when run by hand
        pass                                                                          # stop the same way
    srv.server_close(); print("stopped cleanly", flush=True)                          # the socket closed; the process exits with 0


def wait_healthy(url, start=None, limit=60):            # poll /health; seconds from start until it answers 200
    start = time.time() if start is None else start                                   # when the clock starts
    while time.time() - start < limit:                                                # until the limit
        try:                                                                          # a request
            with urllib.request.urlopen(url + "/health", timeout=1) as r:             # GET /health
                if r.status == 200:                                                   # up
                    return time.time() - start                                        # how long it took
        except OSError:                                                               # not listening yet (URLError is an OSError)
            time.sleep(0.05)                                                          # try again shortly
    raise TimeoutError(f"{url} not healthy after {limit} s")                          # gave up


def blas_core():                                        # the CPU, and the kernel family OpenBLAS chose for it
    import ctypes, glob, platform                                                     # only needed here
    cpu = platform.processor()                                                        # Windows: family and model numbers
    if os.path.exists("/proc/cpuinfo"):                                               # Linux: the CPU's own name
        cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), cpu)  # first core
    libs = glob.glob(os.path.join(os.path.dirname(os.path.dirname(np.__file__)), "numpy.libs", "*openblas*"))  # numpy's own OpenBLAS
    core = "unknown"                                                                  # if it cannot be asked
    for name in ("scipy_openblas_get_corename64_", "openblas_get_corename"):          # the name in numpy's wheels, and the usual one
        try:                                                                          # ask the library
            f = getattr(ctypes.CDLL(libs[0]), name); f.restype = ctypes.c_char_p; core = f().decode(); break  # e.g. Haswell
        except (AttributeError, IndexError, OSError):                                 # not this name, or no library found
            pass                                                                      # try the next
    return f"cpu {cpu}; OpenBLAS kernels {core}; numpy {np.__version__}"              # one line


# =============================================================================
# THE EXPERIMENTS
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 70); print(title); print("=" * 70)  # three lines


def free_port():                                        # a port nothing is using now
    with socket.socket() as s:                                                        # a socket
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]                           # the system picks one


def clean_env():                                        # an environment with almost nothing in it, like a container's
    keep = ("PATH", "SYSTEMROOT")                                                     # Windows needs these to start Python at all
    return dict({k: os.environ[k] for k in keep if k in os.environ}, OPENBLAS_NUM_THREADS="4")  # plus the thread count


def blas_line():                                        # blas_core() asked in a new process, as the CI job asks the image
    return subprocess.run([sys.executable, "-I", os.path.join(HERE, "day177_exercise.py"), "--blas"], capture_output=True,  # the exercise's --blas mode
                          text=True, env=clean_env()).stdout.strip()                  # one line


def demo_trace():                                       # section 1
    head("1. WHAT THE SERVER REALLY IMPORTS, AGAINST WHAT THE IMAGE WILL HOLD")         # section 1
    p = subprocess.run([sys.executable, "-I", os.path.join(HERE, "day177_exercise.py"), "--trace"],  # a new isolated Python builds the server and lists its files
                       capture_output=True, text=True, env=clean_env())               # a new isolated Python builds the server and lists its files
    traced = p.stdout.split()                                                         # repository files it loaded
    code = [f for f in NEEDED if f.endswith(".py")]                                   # the code the image will hold
    print(f"  traced in a new isolated process: {len(traced)} repository files loaded by the server")
    for f in traced:                                                                  # each one
        print(f"    {f}")
    print(f"  the image's code list matches the trace exactly: {sorted(traced) == sorted(code)}; plus the model file, "
          f"which is read, not imported")
    print("Actual output from this lesson's run.")


def demo_context():                                     # section 2
    head("2. THE BUILD FOLDER: ONLY THOSE FILES, AGAINST THE WHOLE REPOSITORY")         # section 2
    dest = tempfile.mkdtemp(); files = stage(dest)                                    # staged
    for name, size, h in files:                                                       # one line each
        print(f"  {name:72s} {size:>7d} bytes  {h}")
    total = sum(s for _, s, _ in files)                                               # the build folder
    tracked = subprocess.run(["git", "-C", ROOT, "ls-files", "-z"], capture_output=True, text=True).stdout.split("\0")  # every tracked file
    repo = sum(os.path.getsize(os.path.join(ROOT, f)) for f in tracked if f and os.path.exists(os.path.join(ROOT, f)))  # their size
    print(f"  build folder: {len(files)} files, {total:,} bytes; the repository's {len(tracked) - 1:,} tracked files: "
          f"{repo / 1e6:,.1f} MB, {repo / total:,.0f} times as much")
    crlf = [n for n, _, _ in files if n.endswith(".py") and b"\r\n" in open(os.path.join(dest, n), "rb").read()]  # Windows line endings
    print(f"  code files staged with Windows line endings: {len(crlf)} of {sum(n.endswith('.py') for n, _, _ in files)} "
          f"(with any, these hashes would differ from the ones GitHub's Linux checkout stages)")
    print("  Dockerfile:")
    for ln in open(os.path.join(dest, "Dockerfile"), encoding="utf-8").read().split("\n"):  # the recipe, its instructions only
        if ln and not ln.startswith("#"):                                             # comments are left out here
            print(f"    {ln}")                                                        # in full
    shutil.rmtree(dest)                                                               # tidy up
    print("Actual output from this lesson's run.")


def demo_golden(model, te):                             # section 3
    head("3. THE GOLDEN REQUESTS: WHAT THE CONTAINER'S ANSWERS ARE COMPARED WITH")       # section 3
    rows = lambda idx: [{c: (int(te[c][i]) if c in d161.NUM else str(te[c][i])) for c in d176.FIELDS} for i in idx]  # as a client sends them
    col = lambda idx: {c: te[c][list(idx)] for c in d176.FIELDS}                       # the same rows as columns
    G = dict(version=model.version, made_with=f"Python {sys.version.split()[0]} on {sys.platform}; {blas_line()}",  # requests and the answers this machine gives
             batch={"rows": rows(range(300))}, batch_expected=model.predict(col(range(300))).tolist(),  # 300 rows in one request, scored together
             singles=[{"rows": rows([i])} for i in range(300, 320)],                      # 20 requests of one row each
             singles_expected=[float(model.predict(col([i]))[0]) for i in range(300, 320)])  # requests and answers
    raw = json.dumps(G, sort_keys=True).encode()                                      # the same bytes every run
    open(GOLDEN, "wb").write(raw)                                                     # saved next to this script
    print(f"  {os.path.basename(GOLDEN)}: {len(raw):,} bytes, sha256 {hashlib.sha256(raw).hexdigest()[:12]}; "
          f"made with {G['made_with']}")
    print(f"  one request of 300 rows (test rows 0 to 299) and 20 requests of one row (300 to 319); first answers "
          f"{G['batch_expected'][0]!r} and {G['singles_expected'][0]!r}")
    print("Actual output from this lesson's run.")
    return G                                                                          # for section 4


def run_staged(dest, port, extra=None):                 # start the staged server the way the image's CMD does
    cmd = [sys.executable, "-I", f"{WEEK}/day177_exercise.py", "--serve", "--host", "127.0.0.1", "--port", str(port)]  # the image's CMD, with this machine's Python
    return subprocess.Popen(cmd, cwd=os.path.join(dest, "app"), env=dict(clean_env(), **(extra or {})),  # a clean environment, plus any extra
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)  # started from the build folder only


def ask_golden(port, G):                                # send the golden requests; compare with the golden answers
    c = http.client.HTTPConnection("127.0.0.1", port)                                 # a client
    s, r, _ = d176.call(c, "POST", "/predict", G["batch"])                            # the 300-row request
    single = [d176.call(c, "POST", "/predict", q)[1]["probabilities"][0] for q in G["singles"]]  # the 20 one-row requests
    c.close()                                                                         # done
    out = [s]                                                                         # the status, then per group: same, largest difference, same labels
    for got, exp in ((r["probabilities"], G["batch_expected"]), (single, G["singles_expected"])):  # batch, then singles
        out += [sum(a == b for a, b in zip(got, exp)), max(abs(a - b) for a, b in zip(got, exp)),  # identical, largest difference,
                sum((a > 0.5) == (b > 0.5) for a, b in zip(got, exp))]                # the three numbers
    return out                                                                        # [status, same, diff, labels, same, diff, labels]


def demo_staged(G):                                     # section 4
    head("4. THE STAGED COPY, RUN EXACTLY AS THE CONTAINER RUNS IT")                   # section 4
    dest = tempfile.mkdtemp(); stage(dest); port = free_port(); url = f"http://127.0.0.1:{port}"  # a fresh build folder
    t0 = time.time(); proc = run_staged(dest, port)                                   # started
    up = wait_healthy(url, t0)                                                        # until /health answers
    s, sb, db, lb, ss, ds, ls = ask_golden(port, G)                                   # the golden requests
    proc.terminate(); out, err = proc.communicate(timeout=10)                         # stopped
    print(f"  healthy {up:.2f} s after start; first log line: {out.splitlines()[0]!r}")
    print(f"  300-row request: status {s}, identical to the golden answers {sb} of 300; single rows {ss} of 20")
    print(f"  stopped with terminate(): exit code {proc.returncode} (on Windows this kills at once; SIGTERM cannot be "
          f"caught here, so the graceful stop is tested on GitHub's Linux runner)")
    shutil.rmtree(dest)                                                               # tidy up
    print("Actual output from this lesson's run.")


def demo_kernels(G):                                    # section 5
    head("5. THE SAME FILES AND THE SAME CPU, WITH OTHER OPENBLAS KERNELS")            # section 5
    dest = tempfile.mkdtemp(); stage(dest)                                            # one build folder for all
    print(f"  this machine: {blas_line()}")
    res = {}                                                                          # kernels -> rows identical of 300 (None: never answered)
    for core in (None, "Haswell", "Sandybridge", "Nehalem", "SkylakeX"):              # the choice OpenBLAS makes, then forced ones
        extra = {"OPENBLAS_CORETYPE": core} if core else {}                           # OpenBLAS reads this when it loads
        port = free_port(); t0 = time.time(); proc = run_staged(dest, port, extra)    # started
        try:                                                                          # it may not start at all
            wait_healthy(f"http://127.0.0.1:{port}", t0, limit=15)                    # until /health answers
            s, sb, db, lb, ss, ds, ls = ask_golden(port, G)                           # the golden requests
            print(f"  {core or 'its own choice':15s}: 300 rows identical {sb:3d} of 300 (largest difference {db:.2e}, "
                  f"same label {lb}); single rows identical {ss:2d} of 20 ({ds:.2e}, same label {ls})")
            proc.terminate(); proc.communicate(timeout=10); res[core] = sb            # stopped; recorded
        except TimeoutError:                                                          # never answered
            proc.kill(); out, err = proc.communicate(timeout=10); res[core] = None    # make sure it is gone; recorded
            print(f"  {core:15s}: never answered; the process ended with exit code {proc.returncode} "
                  f"(0x{proc.returncode & 0xFFFFFFFF:X}, Windows' code for an illegal instruction: this CPU "
                  f"lacks the AVX-512 instructions these kernels use)")
    shutil.rmtree(dest)                                                               # tidy up
    print("Actual output from this lesson's run.")
    return res                                                                        # for the figure


def demo_missing():                                     # section 6
    head("6. THE SAME WITH ONE FILE LEFT OUT")                                         # section 6
    dest = tempfile.mkdtemp(); left = NEEDED[1]                                       # Day 161's exercise
    stage(dest, [f for f in NEEDED if f != left]); port = free_port()                 # staged without it
    t0 = time.time(); proc = run_staged(dest, port); out, err = proc.communicate(timeout=30)  # it stops by itself
    print(f"  left out: {left}")
    print(f"  the server process ended after {time.time() - t0:.2f} s with exit code {proc.returncode}; its last line:")
    print(f"    {err.strip().splitlines()[-1]}")
    print("  the import trace in section 1 is what keeps this from happening inside the image, where the same "
          "process is the container's process 1 (this crash was run here, not on GitHub)")
    shutil.rmtree(dest)                                                               # tidy up
    print("Actual output from this lesson's run.")


# =============================================================================
# FIGURES
# =============================================================================
def plot_ci(kern):                                      # four panels from the container run on GitHub, and section 5's counts
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files, no window
    import matplotlib.pyplot as plt                                                   # the plotting API
    T = open(CI_OUT, encoding="utf-8").read()                                         # the container run's output
    num = lambda pat: float(re.search(pat, T).group(1))                               # one number found by a pattern
    fig, ax = plt.subplots(2, 2, figsize=(15, 10)); ax = ax.ravel()                   # two rows of two
    hist = [(int(m.group(1)), m.group(2)) for m in re.finditer(r"^layer (\d+)\|(.*)$", T, re.M)]  # (bytes, instruction), newest first
    cut = next(k for k, (_, t) in enumerate(hist) if t.startswith('CMD ["python3"]'))  # where the base image's layers begin
    layers = [(b, t, k < cut) for k, (b, t) in enumerate(hist) if b > 0][::-1]        # layers with content, oldest first; ours?
    names = [t.replace("/bin/sh -c ", "").replace(" # buildkit", "")[:46] for _, t, _ in layers]  # short labels
    ax[0].barh(range(len(layers)), [b / 1e6 for b, _, _ in layers], color=["tab:blue" if o else "tab:gray" for _, _, o in layers])  # bar lengths in MB
    ax[0].set_yticks(range(len(layers))); ax[0].set_yticklabels(names, fontsize=7); ax[0].set_xscale("log")  # one label per layer
    ax[0].set_xlabel("MB (log scale); gray: the base image, blue: this Dockerfile's layers")  # what the colours mean
    size, base = num(r"image size: (\d+)"), num(r"base image (\d+)")                 # bytes: the image, and its base
    ax[0].set_title(f"the image's layers with content: {size / 1e6:.1f} MB, of which the base {base / 1e6:.1f} MB")  # title
    b = [num(r"cold build: ([\d.]+) s"), num(r"rebuild with cache: ([\d.]+) s")]    # build times
    ax[1].bar(["cold build\n(nothing cached)", "rebuild after a\none-line code change"], b, color=["tab:gray", "tab:green"])  # the two build times
    ax[1].set_ylabel("seconds"); ax[1].set_title("build time on GitHub's runner")      # labels
    for k, v in enumerate(b):                                                         # values on the bars
        ax[1].text(k, v, f"{v:.2f} s", ha="center", va="bottom")                      # written above
    st = [float(x) for x in re.findall(r"stop took ([\d.]+) s", T)]                  # with and without the handler
    ax[2].bar(["SIGTERM handled\n(exit code 0)", "SIGTERM left unhandled\n(Python as process 1: killed, 137)"], st,  # stop times
              color=["tab:green", "tab:red"])                                         # stop times
    ax[2].set_ylabel("seconds"); ax[2].set_title("docker stop")                        # labels
    for k, v in enumerate(st):                                                        # values on the bars
        ax[2].text(k, v, f"{v:.2f} s", ha="center", va="bottom")                      # written above
    same = lambda pre: int(re.search(pre + r"one request of 300 rows: status 200, identical to the bit (\d+)", T, re.M).group(1))  # a count
    cpu = re.search(r"inside the image: cpu (\S+ \S+)", T).group(1)                   # the runner's CPU maker and family, e.g. AMD EPYC
    bars = [("this PC\n" + (k or "own choice"), v, "tab:blue") for k, v in kern.items() if v is not None]  # section 5
    bars += [(cpu + "\nown choice", same(r"^"), "tab:orange"), (cpu + "\nHaswell", same(r"Haswell: "), "tab:orange"),  # the container on GitHub
             (cpu + "\nSkylakeX", same(r"SkylakeX: "), "tab:orange")]                # the container on GitHub
    ax[3].bar(range(len(bars)), [v for _, v, _ in bars], color=[c for _, _, c in bars])  # one bar each
    ax[3].set_xticks(range(len(bars))); ax[3].set_xticklabels([t for t, _, _ in bars], fontsize=8)  # labels
    ax[3].set_xlabel("blue: this PC (Python 3.14, numpy 2.5.0); orange: the container on GitHub (3.11, 2.2.6)\n"  # what the bars are
                     "a kernel name means OpenBLAS was told to use it; 'own choice' means it chose", fontsize=8)  # what the labels mean
    for k, (_, v, _) in enumerate(bars):                                              # values on the bars
        ax[3].text(k, v, str(v), ha="center", va="bottom")                            # written above
    ax[3].set_ylim(0, 330); ax[3].set_ylabel("of 300 golden answers, identical to the bit")  # the scale
    ax[3].set_title("the same 300 rows, by OpenBLAS kernels (every label the same)")  # title
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "container_results.png"), dpi=110); plt.close(fig)  # saved
    print("saved container_results.png")


def draw_diagram():                                     # from repository to running container
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 5.6)); ax.set_xlim(0, 14); ax.set_ylim(0, 5.6); ax.axis("off")  # a blank canvas
    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label
    def arrow(x0, x1, y):                               # a left-to-right arrow
        ax.annotate("", (x1, y), (x0, y), arrowprops=dict(arrowstyle="->", lw=1.3))   # drawn between boxes
    box(0.2, 2.9, 2.4, 1.8, "the whole repository\nday177_exercise.py\n--stage copies\nonly what is needed", "#f2f2f2")  # the source
    box(3.2, 2.9, 2.6, 1.8, "build folder\nDockerfile\nrequirements-serve.txt\napp/: 7 files", "#dbe9f6")  # the context
    box(6.4, 2.6, 3.0, 2.4, "image layers\npython:3.11.17-slim (pinned)\npip install numpy==2.2.6\n"  # the image
        "useradd app\nCOPY app/ (code + model)", "#e2f0d9")                           # the image
    box(10.0, 2.9, 3.8, 1.8, "container\nPython is process 1\n/health checked every 1 s\nwhile starting, then 2 s\nSIGTERM -> clean stop", "#fff2cc")  # running
    for a, b_ in ((2.6, 3.2), (5.8, 6.4), (9.4, 10.0)):                               # arrows between them
        arrow(a, b_, 3.8)                                                             # drawn
    box(3.2, 0.4, 10.6, 1.5, "GitHub Actions on every push: stage, docker build, docker run, wait for /health, send the golden "  # the CI job
        "requests,\ncompare with this machine's answers (also with OpenBLAS kernels forced), docker stop with and without\n"
        "a SIGTERM handler, rebuild after a code change, publish the output as notices on the run's page", "#ede7f6")  # the CI job
    ax.set_title("Day 177: from the repository to a running container", fontsize=12)  # title
    fig.savefig(os.path.join(HERE, "container_diagram.png"), dpi=110, bbox_inches="tight"); plt.close(fig)  # saved
    print("saved container_diagram.png")


def main():                                             # every section in order
    t0 = time.time()                                                                  # total time
    model = d176.Model(os.path.join(HERE, "adult_model_v1.safetensors"))              # Day 175's bundle
    _, te = d161.load_adult()                                                         # the raw test file
    demo_trace()                                                                      # 1
    demo_context()                                                                    # 2
    G = demo_golden(model, te)                                                        # 3
    demo_staged(G)                                                                    # 4
    kern = demo_kernels(G)                                                            # 5
    demo_missing()                                                                    # 6
    head("7. THE CONTAINER RUN ON GITHUB")                                            # 7
    if os.path.exists(CI_OUT):                                                        # fetched after the push
        print(f"  {os.path.basename(CI_OUT)} present: {len(open(CI_OUT, encoding='utf-8').read().splitlines())} lines; figures drawn from it")
        plot_ci(kern)                                                                 # its figure
    else:                                                                             # before the first push
        print(f"  {os.path.basename(CI_OUT)} not present yet: push, let GitHub Actions run, fetch it, run this again")
    draw_diagram()                                                                    # the diagram
    print(f"total time {time.time() - t0:.0f} s")
    head("WHAT COMES NEXT")                                                           # the preview
    print("Day 178: batch against real-time inference. The same model scoring a whole file at once")
    print("and answering one request at a time: throughput, latency, and where each one fits.")


if __name__ == "__main__":                              # run directly, not imported
    main()                                                                            # everything
