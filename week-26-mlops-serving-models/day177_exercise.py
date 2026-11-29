"""
Day 177 Exercise -- A Container for the Model Server

The third of Week 26's parts for Day 181's served model, and the image's entry
point: the Dockerfile's CMD runs this file with --serve.

    NEEDED                                  the seven repository files the image holds
    stage(dest, files)                      fills a build folder: Dockerfile, requirements, app/<same paths>
    serve_forever(bundle, host, port, ...)  Day 176's handler on a threaded server until SIGTERM
    wait_healthy(url, start, limit)         polls /health; seconds until it answers 200
    blas_core()                             the CPU, and the kernel family OpenBLAS chose for it

    python day177_exercise.py --serve [--host H --port P --bundle B --no-sigterm]
    python day177_exercise.py --stage FOLDER      fill a build folder and list it
    python day177_exercise.py --trace             the repository files the server imports
    python day177_exercise.py --blas              the CPU and OpenBLAS kernels this Python uses

Checked by hand with no arguments: a staged folder holds 9 files at the right
paths; the staged copy, started in a new isolated Python with a clean
environment, answers /health and gives one row's probability identical to the
bit to the same row scored in this process.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Days 174 to 176 used
import argparse                                        # argparse: --serve, --stage, --trace
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import hashlib                                         # hashlib: short file hashes
import http.client                                     # http.client: the hand check's request
import http.server                                     # http.server: ThreadingHTTPServer
import io                                              # io: StringIO, where imported output goes
import shutil                                          # shutil: copying files, removing folders
import signal                                          # signal: SIGTERM, which docker stop sends
import socket                                          # socket: a free port for the hand check
import subprocess                                      # subprocess: the staged copy in a new process
import sys                                             # sys: the import path and this Python
import tempfile                                        # tempfile: the build folder for the hand check
import threading                                       # threading: shutdown must run beside serve_forever
import time                                            # time: start-up time
import urllib.request                                  # urllib: polling /health

import numpy as np                                     # numpy: its version, and where its OpenBLAS is

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder (in the image: /app/week-26-mlops-serving-models)
ROOT = os.path.dirname(HERE)                            # the repository (in the image: /app)
sys.path.insert(0, HERE)                                # needed: python -I leaves the script's own folder off the path
with contextlib.redirect_stdout(io.StringIO()):         # the imported exercise prints its checks
    import day176_exercise as d176                      # Day 176: Model, make_handler, call
WEEK = os.path.basename(HERE)                           # week-26-mlops-serving-models

NEEDED = ["week-19-unsupervised-learning-ii/day126_exercise.py",      # forward, sigmoid
          "week-24-model-evaluation-statistics/day161_exercise.py",   # NUM, CAT
          "week-25-hyperparameter-tuning-experimentation/day173_exercise.py",  # fingerprint, for the checksum
          f"{WEEK}/day175_exercise.py",                                # load_bundle, apply_preproc
          f"{WEEK}/day176_exercise.py",                                # Model, make_handler
          f"{WEEK}/day177_exercise.py",                                # stage, serve_forever: the image's entry point
          f"{WEEK}/adult_model_v1.safetensors"]                        # the model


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


def traced():                                           # the repository files the server has loaded, as relative paths
    d176.make_handler(d176.Model(os.path.join(HERE, "adult_model_v1.safetensors")))  # build what --serve builds
    files = {os.path.abspath(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}  # every loaded file
    return sorted(os.path.relpath(f, ROOT).replace(os.sep, "/") for f in files            # relative, with forward slashes
                  if f.startswith(ROOT + os.sep) and "site-packages" not in f)        # those inside the repository


def hand_check():                                       # stage, start the staged copy, ask it one row
    dest = tempfile.mkdtemp(); files = stage(dest)                                    # a build folder
    print(f"staged {len(files)} files (by hand 9: Dockerfile, requirements-serve.txt and the 7 in NEEDED):")
    for name, size, h in files:                                                       # each one
        print(f"  {name}  {size} bytes  {h}")
    with socket.socket() as s:                                                        # a free port
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]                           # the system picks one
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ}        # almost nothing, as in a container
    t0 = time.time()                                                                  # the clock starts
    proc = subprocess.Popen([sys.executable, "-I", f"{WEEK}/day177_exercise.py", "--serve", "--host", "127.0.0.1",  # the CMD's command
                             "--port", str(port)], cwd=os.path.join(dest, "app"), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)  # the staged copy, as the CMD runs it
    try:                                                                              # always stop it
        print(f"healthy after {wait_healthy(f'http://127.0.0.1:{port}', t0):.2f} s (by hand: it answers at all)")
        row = {"age": 39, "education-num": 13, "capital-gain": 2174, "capital-loss": 0, "hours-per-week": 40,  # adult.data's first row
               "workclass": "State-gov", "marital-status": "Never-married", "occupation": "Adm-clerical",
               "relationship": "Not-in-family", "race": "White", "sex": "Male", "native-country": "United-States"}  # adult.data's first row
        c = http.client.HTTPConnection("127.0.0.1", port)                             # a client
        s, r, _ = d176.call(c, "POST", "/predict", {"rows": [row]}); c.close()        # one row over HTTP
        model = d176.Model(os.path.join(HERE, "adult_model_v1.safetensors"))          # the same bundle, in this process
        here = float(model.predict(d176.validate({"rows": [row]}, model.state)[0])[0])  # the same row, alone
        print(f"one row: status {s}, {r['probabilities'][0]!r}; in this process {here!r}; identical: "
              f"{r['probabilities'][0] == here} (by hand 200, True)")
        print(f"version {r['version']} (by hand 9083714234a4a755)")
    finally:                                                                          # stop and tidy up
        proc.terminate(); proc.communicate(timeout=10); shutil.rmtree(dest)           # stopped, folder removed


if __name__ == "__main__":  # the image runs this with --serve; with no arguments, the hand checks
    ap = argparse.ArgumentParser(description="Day 177: the model server's container entry point")  # the options
    ap.add_argument("--serve", action="store_true", help="run the server until SIGTERM")  # the image's mode
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8000)  # where to listen
    ap.add_argument("--bundle", default=os.path.join(HERE, "adult_model_v1.safetensors"))  # which model
    ap.add_argument("--no-sigterm", action="store_true", help="leave SIGTERM unhandled, to show what docker stop does then")  # for the second container
    ap.add_argument("--stage", metavar="FOLDER", help="fill a build folder for docker build")  # CI's first step
    ap.add_argument("--trace", action="store_true", help="list the repository files the server imports")  # the import trace
    ap.add_argument("--blas", action="store_true", help="the CPU and OpenBLAS kernels in use")  # which kernels
    a = ap.parse_args()                                                               # read them
    if a.serve:                                                                       # the container
        serve_forever(a.bundle, a.host, a.port, handle_sigterm=not a.no_sigterm)      # until stopped
    elif a.stage:                                                                     # a build folder
        for name, size, h in stage(a.stage):                                          # filled
            print(f"{name}  {size} bytes  {h}")                                       # listed
    elif a.trace:                                                                     # the import trace
        print("\n".join(traced()))                                                    # this file is among them, as __main__
    elif a.blas:                                                                      # the CPU and kernels
        print(blas_core())                                                            # one line
    else:                                                                             # by hand
        hand_check()                                                                  # the checks
