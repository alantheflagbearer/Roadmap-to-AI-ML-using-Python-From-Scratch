"""
Day 182: Data Pipelines -- an ETL Pipeline for the Adult Files

Every model in Weeks 24 to 26 read the two raw Adult files with Day 161's
loader: a few lines that split, strip and drop. Today that step becomes a
pipeline, in the three stages data teams call ETL:

  extract    read a raw file in chunks of lines, never all of it at once
  transform  check every row against a written contract; set a row that
             fails aside with its reason (the quarantine); turn text into
             numbers and labels into 0 and 1
  load       write the accepted rows into a database (SQLite) in one
             transaction per file, with a ledger of the files already loaded

  1. what is in the raw files, and a silent label bug a naive loader makes
  2. the contract and the quarantine: every rejected row, with its reason
  3. loading twice: the ledger keeps the table the same
  4. files arriving one by one: a resent file, a crash in the middle of a
     load, a unit change and a missing column
  5. chunks against the whole file: peak memory and time

Every line of code below carries its own comment, continuing Day 52's
convention.
"""
import os                                              # os: paths, and BLAS threads before numpy loads
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")     # the thread count Weeks 25 and 26 used
import collections                                     # collections: Counter
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import hashlib                                         # hashlib: file and table fingerprints
import io                                              # io: StringIO, where imported output goes
import json                                            # json: one row as text, for the table fingerprint
import shutil                                          # shutil: removing the temporary folder
import sqlite3                                         # sqlite3: the database the pipeline loads into (standard library)
import subprocess                                      # subprocess: a pipeline process that dies in the middle of a load
import sys                                             # sys: the import path and this Python
import tempfile                                        # tempfile: a folder for the databases and the arriving files
import time                                            # time: timings
import tracemalloc                                     # tracemalloc: peak memory of Python's allocations

import numpy as np                                     # numpy: every array operation below is built on this

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
ROOT = os.path.dirname(HERE)                            # the repository
sys.path.insert(0, os.path.join(ROOT, "week-24-model-evaluation-statistics"))  # Day 161 lives there
with contextlib.redirect_stdout(io.StringIO()):         # the imported script prints its checks
    import day161_exercise as d161                      # Day 161: the column names, the loader, logistic regression
RAW = {n: os.path.join(d161.DATA, n) for n in ("adult.data", "adult.test")}  # the two raw files, kept outside the repository


# =============================================================================
# THE PARTS (copied unchanged into day182_exercise.py)
# =============================================================================
COLS = d161.COLS                                        # the files' 15 columns, the last one the income label
NUMS = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]  # the six columns of whole numbers
CONTRACT = {"age": (0, 120), "fnlwgt": (1, 10 ** 7), "education-num": (1, 16),  # the range each number must lie in, set from
            "capital-gain": (0, 10 ** 6), "capital-loss": (0, 10 ** 6), "hours-per-week": (1, 168)}  # what it means, not from the rows
LABELS = {"<=50K": 0, ">50K": 1}                        # the two labels, after any final full stop is removed
MISSING = "?"                                           # how the files mark a missing value
CHUNK = 2000                                            # lines read and loaded at a time
MAX_BAD = 0.10                                          # a file with more of its rows quarantined than this is rejected whole
EPS = 1e-4                                              # Day 181's smallest share in the PSI
SQL = [c.replace("-", "_") for c in COLS]               # the column names in SQL, which does not allow hyphens


def file_hash(path):                                    # sha256 of a file's bytes: a file sent twice has the same hash
    h = hashlib.sha256()                                                              # an empty hash
    with open(path, "rb") as f:                                                       # the raw bytes
        for block in iter(lambda: f.read(1 << 20), b""):                              # 1 MB at a time
            h.update(block)                                                           # into the hash
    return h.hexdigest()                                                              # 64 hex characters


CODE = file_hash(os.path.abspath(__file__))[:12]        # which code loaded a file: the hash of this script, kept in the ledger


def extract(path, chunk=CHUNK):                         # a file's lines in chunks of (line number, text)
    with open(path, encoding="utf-8", newline="") as f:                               # read as text, line endings kept
        buf = []                                                                      # the chunk being filled
        for i, line in enumerate(f, 1):                                               # one line at a time, numbered from 1
            buf.append((i, line.rstrip("\r\n")))                                      # without its line ending
            if len(buf) == chunk:                                                     # a full chunk
                yield buf; buf = []                                                   # handed on; start the next
        if buf:                                                                       # the last, shorter chunk
            yield buf                                                                 # handed on too


def check_row(text):                                    # (row, None) if a line meets the contract, else (None, reason)
    f = [x.strip() for x in text.split(",")]                                          # fields, spaces removed
    if not text.strip():                                                              # nothing on the line
        return None, "blank line"                                                     # set aside
    if len(f) != len(COLS):                                                           # a header, a note, a missing column
        return None, f"{len(f)} fields, not {len(COLS)}"                              # set aside
    if MISSING in f:                                                                  # a missing value
        return None, "missing: " + COLS[f.index(MISSING)]                             # named by its first missing column
    row = dict(zip(COLS, f))                                                          # column -> text
    for c, (lo, hi) in CONTRACT.items():                                              # each number column
        if not row[c].isdigit():                                                      # a sign, a decimal point, a letter
            return None, "not a whole number: " + c                                   # set aside
        row[c] = int(row[c])                                                          # text -> number
        if not lo <= row[c] <= hi:                                                    # outside what the column can mean
            return None, "out of range: " + c                                         # set aside
    lab = row["income"].rstrip(".")                                                   # the test file ends each label with "."
    if lab not in LABELS:                                                             # neither label
        return None, "unknown label"                                                  # set aside
    row["income"] = LABELS[lab]                                                       # 0 or 1
    return row, None                                                                  # accepted


class DriftCheck:                                       # a file-level check: each number column's PSI against trusted rows
    def __init__(self, ref, limit=0.1):                 # ref: {column: values} of rows already loaded; limit: Day 181's rule
        self.limit = limit                                                            # PSI above this rejects the file
        self.edges = {c: np.unique(np.quantile(np.asarray(ref[c], float), np.arange(1, 10) / 10)) for c in NUMS}  # deciles (Day 181)
        self.ref = {c: self.bins(c, ref[c]) / len(ref[c]) for c in NUMS}              # the reference shares per bin

    def bins(self, c, x):                               # values per bin, for column c
        k = np.searchsorted(self.edges[c], np.asarray(x, float), side="left")         # each value's bin
        return np.bincount(k, minlength=len(self.edges[c]) + 1).astype(float)         # counted

    def start(self):                                    # a new file: no counts yet
        self.counts = {c: 0.0 for c in NUMS}                                          # zero per column

    def add(self, good):                                # one chunk of accepted rows, as the pipeline inserts them
        for c in NUMS:                                                                # each number column
            k = 2 + COLS.index(c)                                                     # its place in an inserted row (after source, line)
            self.counts[c] = self.counts[c] + self.bins(c, [r[k] for r in good])      # counts so far

    def psi(self):                                      # the whole file's PSI per column (Day 181's formula)
        out = {}                                                                      # column -> PSI
        for c in NUMS:                                                                # each number column
            live = self.counts[c] / self.counts[c].sum()                              # this file's shares
            r, l = np.maximum(self.ref[c], EPS), np.maximum(live, EPS)                # empty bins as tiny shares
            out[c] = float(((l - r) * np.log(l / r)).sum())                           # summed over bins
        return out                                                                    # per column

    def verdict(self):                                  # problems found, as text; none means the file passes
        if not np.sum(self.counts[NUMS[0]]):                                          # no accepted rows: the quarantine rule decides
            return []                                                                 # nothing to compare
        return [f"{c} PSI {v:.3f}" for c, v in self.psi().items() if v > self.limit]  # every column over the limit


class Pipeline:                                         # extract -> check -> load, one file at a time, into one SQLite file
    def __init__(self, db, checks=(), max_bad=MAX_BAD, chunk=CHUNK):  # db: a file path; checks: file-level checks
        self.db, self.checks, self.max_bad, self.chunk = db, list(checks), max_bad, chunk  # kept
        cols = ", ".join(f"{q} {'INTEGER' if c in NUMS + ['income'] else 'TEXT'}" for c, q in zip(COLS, SQL))  # typed columns
        con = sqlite3.connect(db)                                                     # opened (created if new)
        with con:                                                                     # one transaction
            con.execute(f"CREATE TABLE IF NOT EXISTS adult (source TEXT, line INTEGER, {cols}, batch TEXT, "  # the accepted rows;
                        "PRIMARY KEY (source, line))")                                # a row's key is where it came from
            con.execute("CREATE TABLE IF NOT EXISTS quarantine (source TEXT, line INTEGER, reason TEXT, raw TEXT, batch TEXT)")  # set aside
            con.execute("CREATE TABLE IF NOT EXISTS ledger (hash TEXT PRIMARY KEY, source TEXT, accepted INTEGER, "  # files loaded,
                        "quarantined INTEGER, code TEXT)")                            # and by which code
            con.execute("CREATE TABLE IF NOT EXISTS rejected (hash TEXT, source TEXT, reason TEXT)")  # files refused, and why
        con.close()                                                                   # closed

    def insert(self, con, good):                        # one chunk of accepted rows (a method, so a test can break it)
        con.executemany(f"INSERT INTO adult VALUES ({', '.join('?' * (len(COLS) + 3))})", good)  # source, line, 15 columns, batch

    def run(self, path, source=None):                   # one file through every stage; returns what happened
        source = source or os.path.basename(path); h = file_hash(path)                # its name; its fingerprint
        con = sqlite3.connect(self.db, isolation_level=None)                          # transactions by hand: BEGIN ... COMMIT
        try:                                                                          # always close
            if con.execute("SELECT 1 FROM ledger WHERE hash = ?", (h,)).fetchone():   # these exact bytes were loaded before
                return dict(source=source, status="skipped", reason="already loaded", accepted=0, quarantined=0,  # nothing done
                            why={})                                                   # no reasons
            con.execute("BEGIN")                                                      # nothing below is visible until COMMIT
            n_ok = n_bad = 0; why = collections.Counter()                             # rows accepted, set aside; reasons
            for c in self.checks:                                                     # each file-level check
                c.start()                                                             # starts empty
            for chunk in extract(path, self.chunk):                                   # E: a chunk of lines
                good, bad = [], []                                                    # this chunk's rows
                for i, text in chunk:                                                 # each line
                    row, reason = check_row(text)                                     # T: checked and converted
                    if row is None:                                                   # failed the contract
                        bad.append((source, i, reason, text, h[:12])); why[reason] += 1  # quarantined, with its reason
                    else:                                                             # passed
                        good.append((source, i, *[row[c] for c in COLS], h[:12]))     # ready to insert
                self.insert(con, good)                                                # L: into the open transaction
                con.executemany("INSERT INTO quarantine VALUES (?, ?, ?, ?, ?)", bad)  # the rejected lines, kept whole
                for c in self.checks:                                                 # each file-level check
                    c.add(good)                                                       # sees the chunk
                n_ok += len(good); n_bad += len(bad)                                  # running totals
            share = n_bad / max(n_ok + n_bad, 1)                                      # the share of the file's rows set aside
            problems = [f"{share:.1%} of rows quarantined"] if share > self.max_bad else []  # too many: the file is broken
            problems += [p for c in self.checks for p in c.verdict()]                 # what the file-level checks found
            if problems:                                                              # the whole file is refused
                con.execute("ROLLBACK")                                               # its rows and quarantine lines are undone
                con.execute("INSERT INTO rejected VALUES (?, ?, ?)", (h, source, "; ".join(problems)))  # recorded (its own commit)
                return dict(source=source, status="rejected", reason="; ".join(problems), accepted=n_ok,  # refused,
                            quarantined=n_bad, why=why)                               # with its counts
            con.execute("INSERT INTO ledger VALUES (?, ?, ?, ?, ?)", (h, source, n_ok, n_bad, CODE))  # this file is done
            con.execute("COMMIT")                                                     # rows, quarantine and ledger appear together
            return dict(source=source, status="loaded", reason="", accepted=n_ok, quarantined=n_bad, why=why)  # done
        except BaseException:                                                         # anything else went wrong
            if con.in_transaction:                                                    # half a file in the transaction
                con.execute("ROLLBACK")                                               # undone
            raise                                                                     # and reported
        finally:                                                                      # in every case
            con.close()                                                               # closed


def read_table(db, sources=None):                       # the loaded rows as Day 161's dict of columns (text) and labels y
    con = sqlite3.connect(db)                                                         # opened
    q = f"SELECT {', '.join(SQL)} FROM adult"                                         # every data column
    if sources:                                                                       # only some files
        q += f" WHERE source IN ({', '.join('?' * len(sources))})"                    # by name
    rows = con.execute(q + " ORDER BY source, line", list(sources or [])).fetchall(); con.close()  # in file order
    d = {c: np.array([str(r[k]) for r in rows]) for k, c in enumerate(COLS[:-1])}     # text, as Day 161 keeps it
    d["y"] = np.array([r[-1] for r in rows], int)                                     # labels 0 and 1
    return d                                                                          # columns and labels


def table_hash(db):                                     # a fingerprint of the table's data, in file order (not of where rows came from)
    con = sqlite3.connect(db); h = hashlib.sha256()                                   # opened; an empty hash
    for r in con.execute(f"SELECT {', '.join(SQL)} FROM adult ORDER BY source, line"):  # every row, in order
        h.update(json.dumps(r).encode())                                              # into the hash
    con.close(); return h.hexdigest()[:16]                                            # 16 hex characters


# =============================================================================
# THE LESSON
# =============================================================================
def head(title):                                        # a section banner
    print("\n" + "=" * 70); print(title); print("=" * 70)  # three lines


def count(db, table="adult"):                           # rows in a table
    con = sqlite3.connect(db); n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]; con.close()  # counted
    return n                                                                          # the number


def demo_raw():                                         # section 1
    head("1. WHAT IS IN THE RAW FILES, AND A SILENT LABEL BUG")                       # banner
    for name, path in RAW.items():                                                    # each raw file
        lines = [t for chunk in extract(path) for _, t in chunk]                      # every line
        rows = [[x.strip() for x in t.split(",")] for t in lines]                     # split
        full = [r for r in rows if len(r) == 15]                                      # lines with all 15 fields
        miss = collections.Counter(COLS[k] for r in full for k, v in enumerate(r) if v == MISSING)  # "?" per column
        dup = len(full) - len({tuple(r) for r in full})                               # exact repeats
        labs = collections.Counter(r[-1] for r in full)                               # how the labels are spelled
        print(f"{name}: {os.path.getsize(path):,} bytes, {len(lines):,} lines, {len(full):,} with 15 fields; "
              f"first line {lines[0][:24]!r}")
        print(f"  label spellings {dict(labs)}; rows with a '?' {sum(MISSING in r for r in full):,}; repeated rows {dup}")
        print(f"  '?' by column: {dict(miss)}")
    tr, te = d161.load_adult()                                                        # Day 161's loader: strips the full stop
    naive = np.array([[x.strip() for x in ln.split(",")][14] == ">50K"                # the same loader without .rstrip(".")
                      for ln in open(RAW["adult.test"], encoding="utf-8")             # every test line
                      if ln.count(",") == 14 and MISSING not in ln], int)             # the same rows Day 161 keeps
    w, _ = d161.fit_logistic(d161.onehot_matrix(tr, tr), tr["y"])                     # Day 161's logistic regression on the training file
    pred = d161.predict_logistic(w, d161.onehot_matrix(te, tr)) > 0.5                 # its decisions on the test file
    print(f"test rows {len(te['y']):,}; share above $50K: true labels {te['y'].mean():.4f}, naive labels {naive.mean():.4f}")
    print(f"accuracy against the true labels {(pred == te['y']).mean():.4f}; against the naive labels {(pred == naive).mean():.4f} "
          f"(= 1 - the share predicted above $50K, {1 - pred.mean():.4f})")
    return dict(true_pos=te["y"].mean(), naive_pos=naive.mean(), acc=(pred == te["y"]).mean(),  # for the figure
                acc_naive=(pred == naive).mean())                                     # both accuracies


def demo_contract():                                    # section 2
    head("2. THE CONTRACT AND THE QUARANTINE")                                        # banner
    out = {}                                                                          # file -> reasons
    for name, path in RAW.items():                                                    # each raw file
        why = collections.Counter(r for chunk in extract(path) for _, t in chunk for r in [check_row(t)[1]])  # None = accepted
        ok = why.pop(None)                                                            # the accepted count
        print(f"{name}: accepted {ok:,}, quarantined {sum(why.values()):,} ({sum(why.values()) / (ok + sum(why.values())):.2%})")
        for r, n in why.most_common():                                                # each reason, commonest first
            print(f"  {n:>6,}  {r}")                                                  # its count
        out[name] = (ok, why)                                                         # kept for the figure
    first = "39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White, Male, 2174, 0, "  # line 1's start
    for end in ("40, United-States, >50K", "8.0, United-States, >50K", "400, United-States, >50K", "40, United-States, >50k"):  # by hand
        print(f"  check_row(... {end!r}) -> {check_row(first + end)[1] or 'accepted'}")  # rows the files do not contain
    return out                                                                        # for the figure


def demo_load(tmp):                                     # section 3
    head("3. LOADING TWICE: THE LEDGER KEEPS THE TABLE THE SAME")                     # banner
    db = os.path.join(tmp, "adult.db"); p = Pipeline(db)                              # a new database
    for rnd in (1, 2):                                                                # the same two files, twice
        for name, path in RAW.items():                                                # each file
            t0 = time.perf_counter(); r = p.run(path); dt = time.perf_counter() - t0  # through the pipeline
            print(f"run {rnd} {name}: {r['status']} {r['reason']}, accepted {r['accepted']:,}, quarantined {r['quarantined']:,}, "
                  f"{dt:.2f} s")
        print(f"  after run {rnd}: rows {count(db):,}, quarantined {count(db, 'quarantine'):,}, table fingerprint {table_hash(db)}")
    tr, te = d161.load_adult()                                                        # Day 161's loader
    for name, d in (("adult.data", tr), ("adult.test", te)):                          # each file
        got = read_table(db, [name])                                                  # the same file from the database
        same = all(np.array_equal(got[c], d[c]) for c in COLS[:-1]) and np.array_equal(got["y"], d["y"])  # every column
        print(f"{name}: the pipeline's {len(got['y']):,} rows equal Day 161's {len(d['y']):,} rows, column by column: {same}")
    con = sqlite3.connect(db)                                                         # a look inside
    with con:                                                                         # one transaction
        con.execute("DELETE FROM ledger WHERE source = 'adult.test'")                 # someone clears a ledger line by mistake
    con.close()                                                                       # closed
    try:                                                                              # the pipeline tries the file again
        p.run(RAW["adult.test"])                                                      # its rows are already in the table
    except sqlite3.IntegrityError as e:                                               # the table's key refuses them
        print(f"ledger line deleted, file run again: refused by the table's key ({e}); rows still {count(db):,}")
    con = sqlite3.connect(db)                                                         # a look inside
    q = (f"SELECT COUNT(*) - (SELECT COUNT(*) FROM (SELECT DISTINCT {', '.join(SQL)} FROM adult WHERE source LIKE ?)) "  # rows minus
         "FROM adult WHERE source LIKE ?")                                            # distinct rows, for the files matched
    rep = {s: con.execute(q, (s, s)).fetchone()[0] for s in ("adult.data", "adult.test", "%")}; con.close()  # repeats: per file, all
    print(f"rows that repeat an earlier row exactly: {rep['%']} (within adult.data {rep['adult.data']}, within adult.test "
          f"{rep['adult.test']}, the rest across the two files) -- a key made from a row's content would have merged them")
    return db                                                                         # the loaded database


CRASH = ("import os, sys\n"                           # the child's code: os._exit is a crash with no clean-up at all
         "sys.path.insert(0, sys.argv[1])\n"          # the lesson's folder
         "import day182_data_pipeline as dp\n"        # the lesson's parts
         "class Crashy(dp.Pipeline):\n"               # the real pipeline, with a power cut
         "    calls = 0\n"                            # chunks inserted so far
         "    def insert(self, con, good):\n"         # one chunk
         "        super().insert(con, good)\n"        # inserted, into the open transaction
         "        Crashy.calls += 1\n"                # counted
         "        if Crashy.calls == 2:\n"            # after the second chunk
         "            os._exit(3)\n"                  # the process dies here
         "Crashy(sys.argv[2]).run(sys.argv[3])\n")    # one file


def demo_drops(tmp):                                    # section 4
    head("4. FILES ARRIVING ONE BY ONE")                                              # banner
    land = os.path.join(tmp, "landing"); os.makedirs(land)                            # where new files arrive
    lines = [t for chunk in extract(RAW["adult.data"]) for _, t in chunk]             # the training file's lines
    parts = np.array_split(np.arange(len(lines)), 8)                                  # 8 deliveries of about 4,070 lines

    def write(name, rows):                              # a delivered file
        with open(os.path.join(land, name), "w", encoding="utf-8", newline="") as f:  # written
            f.write("\n".join(rows) + "\n")                                           # one line each
        return os.path.join(land, name)                                               # its path

    def fields(t, k, fn):                               # a line with field k changed by fn (lines without 15 fields unchanged)
        f = t.split(",")                                                              # its fields
        return t if len(f) != 15 else ",".join(f[:k] + [fn(f[k])] + f[k + 1:])        # changed
    drop = {k + 1: [lines[i] for i in idx] for k, idx in enumerate(parts)}            # delivery number -> its lines
    per_day = [fields(t, 12, lambda v: f" {round(int(v) / 5)}") for t in drop[4]]     # hours per day, not per week
    no_fnl = [t if len(t.split(",")) != 15 else ",".join(t.split(",")[:2] + t.split(",")[3:]) for t in drop[5]]  # fnlwgt left out
    db = os.path.join(tmp, "drops.db"); p = Pipeline(db); log = []                    # a new database; the timeline

    def event(what, r):                                 # one step of the timeline, printed and kept
        n = count(db); log.append((what, r["status"] if r else "crashed", n))         # rows in the table after it
        print(f"{what:<34} {r['status'] if r else 'crashed':<9} accepted {r['accepted'] if r else '-':>5}, "
              f"quarantined {r['quarantined'] if r else '-':>5}; table {n:>6,}  {r['reason'] if r else ''}")
    event("drop_01", p.run(write("drop_01.csv", drop[1])))                            # the first delivery
    ref = read_table(db); p.checks = [DriftCheck({c: ref[c].astype(int) for c in NUMS})]  # it becomes the reference
    event("drop_02", p.run(write("drop_02.csv", drop[2])))                            # the second
    event("drop_02 sent again, new name", p.run(write("drop_02_copy.csv", drop[2])))  # the same bytes, renamed
    path3 = write("drop_03.csv", drop[3])                                             # the third
    rc = subprocess.run([sys.executable, "-c", CRASH, HERE, db, path3]).returncode    # loaded by a process that dies mid-load
    journal = os.path.exists(db + "-journal")                                         # SQLite's undo file, left behind
    event(f"drop_03, process killed (exit {rc})", None)                               # what the table holds now
    con = sqlite3.connect(db); led = con.execute("SELECT COUNT(*) FROM ledger").fetchone()[0]; con.close()  # files marked done
    print(f"  after the crash: undo journal left on disk {journal}; ledger lines {led}; drop_03 rows in the table "
          f"{len(read_table(db, ['drop_03.csv'])['y'])}")
    event("drop_03 run again", p.run(path3))                                          # the same file, by a healthy process
    r4 = p.run(write("drop_04.csv", per_day)); event("drop_04, hours sent per day", r4)  # a unit change upstream
    r5 = p.run(write("drop_05.csv", no_fnl)); event("drop_05, fnlwgt column missing", r5)  # a column left out upstream
    print(f"  drop_05 reasons: {dict(r5['why'])}")                                    # why its rows were quarantined
    for k in (6, 7, 8):                                                               # the rest arrive clean
        event(f"drop_0{k}", p.run(write(f"drop_0{k}.csv", drop[k])))                  # loaded
    event("drop_04 sent again, fixed", p.run(write("drop_04_resent.csv", drop[4])))   # upstream fixed the unit
    event("drop_05 sent again, fixed", p.run(write("drop_05_resent.csv", drop[5])))   # upstream fixed the column
    clean = p.checks[0]                                                               # the drift check, used on its own below
    con = sqlite3.connect(db); psis = {}                                              # each loaded file's PSI against drop_01
    for (src,) in con.execute("SELECT source FROM ledger WHERE source != 'drop_01.csv'"):  # every loaded file but the reference
        d = read_table(db, [src]); clean.start()                                      # its rows; counts from zero
        clean.add([(0, 0, *[int(d[c][i]) if c in NUMS else 0 for c in COLS]) for i in range(len(d["y"]))])  # shaped as inserted rows
        psis[src] = max(clean.psi().values())                                         # its largest column PSI
    con.close()                                                                       # closed
    print(f"largest PSI of any column in a loaded file: {max(psis.values()):.4f} (limit 0.1); drop_04 as sent: {r4['reason']}")
    old = [fields(t, 0, lambda v: f" {int(v) + 1}") for t in drop[6]]                 # a subtler bug: every age one year too high
    clean.start(); clean.add([(0, 0, *[r[c] for c in COLS], 0) for r in (check_row(t)[0] for t in old) if r])  # checked alone
    print(f"drop_06 with every age +1: age PSI {clean.psi()['age']:.4f} -> {clean.verdict() or 'passes the check'}")
    a6 = np.array([r["age"] for r in (check_row(t)[0] for t in drop[6]) if r], float); ra = ref["age"].astype(float)  # ages
    z = lambda x: (x.mean() - ra.mean()) / np.sqrt(x.var(ddof=1) / len(x) + ra.var(ddof=1) / len(ra))  # Welch's z for a mean
    print(f"  mean age: drop_01 {ra.mean():.2f}; drop_06 {a6.mean():.2f} (z {z(a6):.2f}); drop_06 +1 {a6.mean() + 1:.2f} "
          f"(z {z(a6 + 1):.2f})")
    one = os.path.join(tmp, "oneshot.db"); Pipeline(one).run(RAW["adult.data"])       # the whole training file in one go
    print(f"after the fixes: rows {count(db):,} against {count(one):,} from one load of adult.data; "
          f"table fingerprints {table_hash(db)} and {table_hash(one)}: equal {table_hash(db) == table_hash(one)}")
    return log, psis                                                                  # for the figure


def demo_memory(tmp):                                   # section 5
    head("5. CHUNKS AGAINST THE WHOLE FILE: PEAK MEMORY AND TIME")                    # banner
    out = []                                                                          # (label, peak MB, seconds)
    for chunk in (100, 2000, 50000):                                                  # 50,000 lines: both files in one chunk
        peaks, secs = [], []                                                          # three runs each
        for rep in range(3):                                                          # repeats
            db = os.path.join(tmp, f"mem_{chunk}_{rep}.db"); p = Pipeline(db, chunk=chunk)  # a new database
            tracemalloc.start(); [p.run(f) for f in RAW.values()]                     # both files, traced
            peaks.append(tracemalloc.get_traced_memory()[1] / 2 ** 20); tracemalloc.stop()  # peak of Python's allocations, in MB
            db2 = db + "2"; p2 = Pipeline(db2, chunk=chunk)                           # again, untraced, for the time
            t0 = time.perf_counter(); [p2.run(f) for f in RAW.values()]; secs.append(time.perf_counter() - t0)  # timed
        out.append((f"chunk {chunk:,}", np.median(peaks), np.median(secs)))           # medians
    peaks, secs = [], []                                                              # Day 161's loader: everything in lists
    for rep in range(3):                                                              # repeats
        tracemalloc.start(); d161.load_adult()                                        # both files, traced
        peaks.append(tracemalloc.get_traced_memory()[1] / 2 ** 20); tracemalloc.stop()  # peak in MB
        t0 = time.perf_counter(); d161.load_adult(); secs.append(time.perf_counter() - t0)  # timed
    out.append(("Day 161 loader", np.median(peaks), np.median(secs)))                 # medians
    for lab, mb, s in out:                                                            # each way
        print(f"{lab:<15} peak Python memory {mb:6.1f} MB   time {s:.2f} s   (medians of 3)")
    return out                                                                        # for the figure


def plot_results(raw, contract, log, mem):              # four panels
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.6))                                   # 2 x 2 panels
    a = ax[0, 0]; keys = ["true labels", "naive labels"]                              # panel 1: the label bug
    a.bar([0, 1], [raw["true_pos"], raw["naive_pos"]], color=["#4a7bb7", "#c44e52"], width=0.6)  # share above $50K
    a.bar([2.5, 3.5], [raw["acc"], raw["acc_naive"]], color=["#4a7bb7", "#c44e52"], width=0.6, alpha=0.6)  # accuracy
    for x, v in zip([0, 1, 2.5, 3.5], [raw["true_pos"], raw["naive_pos"], raw["acc"], raw["acc_naive"]]):  # each bar
        a.text(x, v + 0.02, f"{v:.4f}", ha="center", fontsize=9)                      # its value
    ticks = ["share >$50K\n" + k for k in keys] + ["accuracy vs\n" + k for k in keys]  # four bar names
    a.set_xticks([0, 1, 2.5, 3.5]); a.set_xticklabels(ticks, fontsize=8.5)            # under the bars
    a.set_ylim(0, 1.05); a.set_title("1. Test labels with and without the full stop removed", fontsize=10)  # title
    a = ax[0, 1]; names = list(contract)                                              # panel 2: quarantine reasons
    reasons = sorted({r for n in names for r in contract[n][1]}, key=lambda r: -sum(contract[n][1][r] for n in names))  # all reasons
    for j, n in enumerate(names):                                                     # each file
        a.barh(np.arange(len(reasons)) + 0.2 - 0.4 * j, [contract[n][1].get(r, 0) for r in reasons], height=0.4, label=n)  # bars
    a.set_yticks(np.arange(len(reasons))); a.set_yticklabels(reasons, fontsize=8.5); a.invert_yaxis()  # one row per reason
    for j, n in enumerate(names):                                                     # each file's counts, written on the bars
        for k, r in enumerate(reasons):                                               # each reason
            v = contract[n][1].get(r, 0)                                              # its count
            if v:                                                                     # only bars that exist
                a.text(v * 1.08, k + 0.2 - 0.4 * j, f"{v:,}", va="center", fontsize=8)  # the number
    a.set_xscale("log"); a.set_xlim(0.7, 6000)                                        # a log scale, so 1 and 1,836 both show
    a.set_xlabel("rows quarantined (log scale)"); a.legend(fontsize=8.5); a.set_title("2. Why rows were set aside", fontsize=10)  # labels
    a = ax[1, 0]; col = {"loaded": "#4a7bb7", "skipped": "#999999", "crashed": "#c44e52", "rejected": "#dd8452"}  # panel 3
    a.step(range(len(log)), [n for _, _, n in log], where="post", color="#555555", lw=1)  # rows in the table
    for i, (w, s, n) in enumerate(log):                                               # each event
        a.scatter(i, n, color=col[s], s=50, zorder=3)                                 # coloured by what happened
    names = [w.split(",")[0].replace(" sent again", " resent").replace(" run again", " rerun") for w, _, _ in log]  # short names
    a.set_xticks(range(len(log))); a.set_xticklabels(names, rotation=60, fontsize=7.5, ha="right")  # under the points
    for s, c in col.items():                                                          # a legend by colour
        a.scatter([], [], color=c, label=s)                                           # an empty marker
    a.legend(fontsize=8.5); a.set_ylabel("rows in the table"); a.set_title("4. The table after each delivery", fontsize=10)  # labels
    a = ax[1, 1]; lab = [m[0] for m in mem]                                           # panel 4: memory and time
    a.bar(range(len(mem)), [m[1] for m in mem], color="#4a7bb7")                      # peak memory
    for i, m in enumerate(mem):                                                       # each bar
        a.text(i, m[1] + 1, f"{m[1]:.1f} MB\n{m[2]:.2f} s", ha="center", fontsize=8.5)  # memory and time
    a.set_xticks(range(len(mem))); a.set_xticklabels(lab, fontsize=8.5); a.set_ylabel("peak Python memory (MB)")  # labels
    a.set_ylim(0, max(m[1] for m in mem) * 1.25); a.set_title("5. Peak memory and time, both files", fontsize=10)  # title
    fig.suptitle("Day 182: an ETL pipeline for the Adult files", fontsize=12); fig.tight_layout()  # title
    fig.savefig(os.path.join(HERE, "data_pipeline_results.png"), dpi=130); plt.close(fig)  # saved


def draw_diagram():                                     # the pipeline's stages and tables
    import matplotlib                                                                 # only for figures
    matplotlib.use("Agg")                                                             # draw to files
    import matplotlib.pyplot as plt                                                   # the plotting API
    fig, ax = plt.subplots(figsize=(14, 5.4)); ax.set_xlim(0, 14); ax.set_ylim(0, 5.4); ax.axis("off")  # a blank canvas

    def box(x, y, w, h, t, c):                          # a labelled box
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="black"))                   # the box
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9)        # its label

    def arrow(x0, y0, x1, y1):                          # an arrow
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3))  # drawn
    box(0.2, 3.4, 2.0, 1.4, "raw files\n(adult.data,\nadult.test, drops)", "#dbe8f5")  # input
    box(2.8, 3.4, 2.2, 1.4, "ledger: file hash\nseen before?\nyes -> skip", "#fff1cc")  # idempotency
    box(5.6, 3.4, 2.2, 1.4, "EXTRACT\nchunks of\n2,000 lines", "#e3f1dc")             # E
    box(8.4, 3.4, 2.4, 1.4, "TRANSFORM\ncontract per row:\nfields, '?', ranges,\nlabel; text -> int", "#e3f1dc")  # T
    box(11.4, 3.4, 2.4, 1.4, "LOAD\ninsert chunk into\nan open transaction", "#e3f1dc")  # L
    box(8.4, 1.1, 2.4, 1.2, "quarantine table:\nline, reason, raw text", "#f5dbdb")   # bad rows, above the arrow below
    box(11.4, 0.4, 2.4, 1.5, "file checks:\n> 10% quarantined?\nPSI > 0.1?", "#f5dbdb")  # file-level checks
    box(5.6, 0.4, 2.2, 1.5, "pass: COMMIT rows,\nquarantine, ledger\nfail: ROLLBACK,\nlog in 'rejected'", "#fff1cc")  # outcome
    box(2.8, 0.4, 2.2, 1.5, "adult table\nkey (source, line)\nlineage: file hash", "#dbe8f5")  # the output
    arrow(2.2, 4.1, 2.8, 4.1); arrow(5.0, 4.1, 5.6, 4.1); arrow(7.8, 4.1, 8.4, 4.1); arrow(10.8, 4.1, 11.4, 4.1)  # along the top
    arrow(9.6, 3.4, 9.6, 2.3); arrow(12.6, 3.4, 12.6, 1.9); arrow(11.4, 0.7, 7.8, 0.7); arrow(5.6, 1.15, 5.0, 1.15)  # down and back
    ax.set_title("Day 182: extract, transform, load -- one transaction per file, a ledger, a quarantine", fontsize=11)  # title
    fig.savefig(os.path.join(HERE, "data_pipeline_diagram.png"), dpi=130, bbox_inches="tight"); plt.close(fig)  # saved


def main():                                             # every section in order
    t0 = time.time()                                                                  # the whole run's clock
    tmp = tempfile.mkdtemp()                                                          # databases and deliveries, removed at the end
    try:                                                                              # always tidy up
        raw = demo_raw()                                                              # section 1
        contract = demo_contract()                                                    # section 2
        demo_load(tmp)                                                                # section 3
        log, _ = demo_drops(tmp)                                                      # section 4
        mem = demo_memory(tmp)                                                        # section 5
    finally:                                                                          # in every case
        shutil.rmtree(tmp, ignore_errors=True)                                        # removed
    plot_results(raw, contract, log, mem); draw_diagram()                             # the figures
    print(f"\ntotal time {time.time() - t0:.0f} s")                                   # the whole run


if __name__ == "__main__":  # run every section
    main()                  # in order
