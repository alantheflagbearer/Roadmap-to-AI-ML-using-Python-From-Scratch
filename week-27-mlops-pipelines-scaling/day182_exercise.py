"""
Day 182 Exercise -- Data Pipelines

The first of Week 27's parts for Day 188's build: the raw Adult files,
extracted, checked and loaded into a SQLite table that later days read.

    file_hash(path)                 sha256 of a file's bytes: the same file sent twice has the same hash
    extract(path, chunk)            the lines of a file in chunks, never the whole file at once
    check_row(text)                 (row, None) if a line meets the contract, else (None, reason)
    DriftCheck(ref, limit)          a file-level check: PSI of each number column against trusted rows
    Pipeline(db, checks, ...)       .run(path): skip if loaded, else load in one transaction, or reject whole
    read_table(db, sources)         the loaded rows as Day 161's dict of columns and labels y
    table_hash(db)                  a fingerprint of the table's data, in file order

Checked by hand: four lines against the contract; a ten-line file loaded,
loaded again (skipped), and refused under the default 10% quarantine limit;
the PSI of a file identical to its reference, and of one with every value in
a single bin, worked out on paper.
"""
import os                                              # os: paths
import collections                                     # collections: Counter
import contextlib                                      # contextlib: redirect_stdout, to keep imported checks quiet
import hashlib                                         # hashlib: file and table fingerprints
import io                                              # io: StringIO, where imported output goes
import json                                            # json: one row as text, for the table fingerprint
import shutil                                          # shutil: removing the temporary folder
import sqlite3                                         # sqlite3: the database the pipeline loads into
import sys                                             # sys: the import path
import tempfile                                        # tempfile: a folder for the hand checks

import numpy as np                                     # numpy: the drift check's counts

HERE = os.path.dirname(os.path.abspath(__file__))       # this week's folder
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "week-24-model-evaluation-statistics"))  # Day 161 lives there
with contextlib.redirect_stdout(io.StringIO()):         # the imported script prints its checks
    import day161_exercise as d161                      # Day 161: the column names and where the raw files are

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


CODE = file_hash(os.path.abspath(__file__))[:12]        # which code loaded a file: the hash of this script, kept in the ledger


def hand_check():                                       # small cases worked out on paper
    first = "39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, Not-in-family, White, Male, 2174, 0, "  # line 1's start
    for end, want in (("40, United-States, >50K.", "accepted"), ("40, ?, <=50K", "missing: native-country"),  # four endings
                      ("-1, United-States, >50K", "not a whole number: hours-per-week"), ("40, United-States", "14 fields, not 15")):  # and what each should give
        got = check_row(first + end)[1] or "accepted"                                 # what the contract says
        print(f"check_row(... {end!r}): {got} (by hand {want})")
    tmp = tempfile.mkdtemp()                                                          # a folder for the databases
    try:                                                                              # always tidy up
        path = os.path.join(tmp, "ten.csv")                                           # a ten-line file
        good = [first + f"{h}, United-States, <=50K" for h in range(30, 38)]          # 8 good lines, 8 different hours
        with open(path, "w", encoding="utf-8", newline="") as f:                      # written
            f.write("\n".join(good + [first + "40, ?, <=50K", "|a note"]) + "\n")    # and 2 bad ones
        p = Pipeline(os.path.join(tmp, "a.db"), max_bad=0.25)                         # a 25% limit
        r1, r2 = p.run(path), p.run(path)                                             # twice
        print(f"max_bad 0.25: first run {r1['status']} ({r1['accepted']} accepted, {r1['quarantined']} quarantined), "
              f"second run {r2['status']}; table rows {len(read_table(p.db)['y'])} (by hand loaded 8 and 2, skipped, 8)")
        r3 = Pipeline(os.path.join(tmp, "b.db")).run(path)                            # the default 10% limit
        print(f"max_bad 0.10: {r3['status']}, {r3['reason']} (by hand 2 of 10 = 20.0%, over 10%: rejected)")
        ref = {c: np.arange(1, 101) for c in NUMS}                                    # 1..100 in every column: 10 rows per decile
        dc = DriftCheck(ref); dc.start()                                              # the check, with no file seen yet
        dc.add([(0, 0, *[ref[c][i] if c in NUMS else 0 for c in COLS], 0) for i in range(100)])  # the reference rows, as inserted
        same = max(dc.psi().values())                                                 # the reference against itself
        dc.start(); dc.add([(0, 0, *[1 if c in NUMS else 0 for c in COLS], 0)] * 50)  # 50 rows, every value 1: all in the first bin
        one = dc.psi()["age"]                                                         # the PSI
        print(f"PSI: identical {same:.4f} (by hand 0); all in one bin {one:.4f} "
              f"(by hand 0.9 ln(1/0.1) + 9 (0.0001 - 0.1) ln(0.0001/0.1) = 2.0723 + 6.2108 = 8.2831)")
    finally:                                                                          # in every case
        shutil.rmtree(tmp, ignore_errors=True)                                        # removed


if __name__ == "__main__":  # the hand checks
    hand_check()            # run them
