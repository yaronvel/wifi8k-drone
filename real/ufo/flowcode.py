"""Flowchart of a run option read from its SOURCE CODE only (nothing is run, no recording).

    python flowcode.py <program>        program = a console option: wall / ref / refa / orb / …

Same form for every code: the flight function is walked statement by statement and only what touches the remote
is kept: the remote's basic blocks (takeoff flag, land flag, motors off, sticks thr/pitch/roll/yaw and the formula
each one is set to), the conditions and loops that lead to them, where the reference picture is locked, and how the
flight ends (reason = ..., break). Helpers it calls that decide sticks or the end (the controller's step, fence,
ARM gesture) get their own box. Parameters = the code's constants and its controller's defaults.
Lines are the code's own text, so the author recognizes them, and two versions can be compared line by line.
"""
import ast, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
STICKS = {"roll", "pitch", "thr", "yaw"}
FLAG = {"TAKEOFF": "takeoff flag", "LAND": "land flag", "EMERG": "motors off", "CALIB": "calibrate"}

# what each console option runs: file, flight function, how the console calls it, what comes after it
OURS = {
    "wall": ("wall_hover.py", "run_loop", "run_loop(...) as in its main()", "main"),
    "ref": ("ref_hover.py", "fly", "fly(..., takeoff=\"program\")", None),
    "refa": ("ref_hover.py", "fly", "fly(..., takeoff=\"arm\")", None),
    "orb": ("rise10.py", "hover_flight", "hover_flight(...)", None),
}
YARON = ("wall_hover.py", "run_loop", "run_loop(...) as in its main()", "main")


def src_of(program):
    if program in OURS:
        return open(os.path.join(HERE, OURS[program][0]), encoding="utf-8").read()
    # Legacy: historical wall_hover SHA (console no longer flies these; kept for old run logs / flow).
    r = subprocess.run(["git", "show", f"{program}:real/ufo/wall_hover.py"], cwd=REPO, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError("cannot read wall_hover.py at " + program)
    return r.stdout


def U(n):
    s = ast.unparse(n)
    return s if len(s) <= 150 else s[:147] + "..."


def call_name(c):
    f = c.func
    return f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")


def call_owner(c):
    f = c.func
    return U(f.value) if isinstance(f, ast.Attribute) else ""


def remote_text(c):
    """A call that is a remote command -> words, else None."""
    n, owner = call_name(c), call_owner(c)
    if n == "press" and c.args:
        flag = U(c.args[0]).split(".")[-1]
        secs = U(c.args[1]) if len(c.args) > 1 else ""
        return f"remote: {FLAG.get(flag, flag)} ({secs} s)"
    if n == "emergency":
        return "remote: motors off"
    if n == "land_and_stop":
        return "remote: land (land flag 1 s, throttle 0 for 2.5 s, motors off)"
    if n == "update" and owner.endswith("sticks"):
        return "remote: " + ", ".join(f"{k.arg} = {U(k.value)}" for k in c.keywords)
    return None


class Flow:
    def __init__(self, tree, src):
        self.tree, self.src = tree, src
        self.funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        self.helpers = []                                   # helper functions to show in their own box

    def wants(self, node):
        """Keep a statement if it, or anything inside it, touches the remote or the flight's decisions."""
        for n in ast.walk(node):
            if isinstance(n, ast.Call):
                if remote_text(n) or call_name(n) in ("lock", "arm_motors", "fence", "step", "die") or self.helper(n):
                    return True
            if isinstance(n, (ast.Break, ast.Return)):
                return True
            if isinstance(n, (ast.Assign, ast.AugAssign)):
                tg = n.targets if isinstance(n, ast.Assign) else [n.target]
                for t in tg:
                    names = {x.id for x in ast.walk(t) if isinstance(x, ast.Name)}
                    if names & (STICKS | {"reason", "alt_locked", "lifted", "locked", "phase", "end", "ramp", "hover_thr"}):
                        return True
        return False

    def helper(self, c):
        """A call to a function of this code that decides sticks or the end."""
        n = call_name(c)
        if n in self.funcs and n not in ("note", "log", "die", "wait_frame", "save_flow_frame", "save_reference_frame") \
                and n not in [h.name for h in self.helpers] and n != self.cur:
            f = self.funcs[n]
            sticks = any(isinstance(x, ast.Assign) and {y.id for y in ast.walk(x.targets[0]) if isinstance(y, ast.Name)} & STICKS
                         for x in ast.walk(f))
            remote = any(isinstance(x, ast.Call) and remote_text(x) for x in ast.walk(f))
            ends = any(isinstance(x, ast.Return) and (isinstance(x.value, ast.JoinedStr) or
                       (isinstance(x.value, ast.Constant) and isinstance(x.value.value, str))) for x in ast.walk(f))
            if any(w in n for w in ("git", "push", "save", "share", "upload")):
                return None
            if sticks or remote or ends:
                return f
        return None

    def stmt(self, s):
        """-> list of {t, kids} for one statement (empty if it does not matter)."""
        if not self.wants(s):
            return []
        if isinstance(s, ast.If):
            node = dict(t="if " + U(s.test) + ":", kids=self.block(s.body))
            out = [node]
            if s.orelse:
                if len(s.orelse) == 1 and isinstance(s.orelse[0], ast.If) and self.wants(s.orelse[0]):
                    nxt = self.stmt(s.orelse[0])
                    if nxt:
                        nxt[0]["t"] = "el" + nxt[0]["t"]
                    out += nxt
                else:
                    els = self.block(s.orelse)
                    if els:
                        out.append(dict(t="else:", kids=els))
            return out
        if isinstance(s, ast.While):
            return [dict(t="while " + U(s.test) + ":", kids=self.block(s.body), loop=True)]
        if isinstance(s, ast.For):
            return [dict(t="for " + U(s.target) + " in " + U(s.iter) + ":", kids=self.block(s.body), loop=True)]
        if isinstance(s, (ast.With, ast.Try)):
            body = s.body + (sum((h.body for h in s.handlers), []) if isinstance(s, ast.Try) else []) + \
                (s.finalbody if isinstance(s, ast.Try) else [])
            return self.block(body)
        if isinstance(s, ast.Break):
            return [dict(t="break (leave the loop)", kids=[])]
        if isinstance(s, ast.Return):
            return [dict(t="return " + U(s.value) if s.value is not None else "return", kids=[])]
        out = []
        for c in [n for n in ast.walk(s) if isinstance(n, ast.Call)]:
            r = remote_text(c)
            if r:
                out.append(dict(t=r, kids=[], remote=True))
            elif call_name(c) == "lock":
                out.append(dict(t="lock reference: " + U(c), kids=[]))
            elif call_name(c) == "arm_motors":
                out.append(dict(t="ARM: " + U(c), kids=[], remote=True))
            else:
                h = self.helper(c)
                if h is not None:
                    self.helpers.append(h)
        if isinstance(s, (ast.Assign, ast.AugAssign)) and not any(o.get("remote") or o["t"].startswith("lock reference") for o in out):
            out.insert(0, dict(t=U(s), kids=[]))
        return out

    def block(self, body):
        out = []
        for s in body:
            out += self.stmt(s)
        return out

    def func(self, name):
        self.cur = name
        f = self.funcs[name]
        return self.block(f.body)


def params(tree, src):
    """Module constants (NAME = number / tuple) and the controller's default arguments."""
    out = []
    for n in tree.body:
        if isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in n.targets):
            try:
                v = ast.literal_eval(n.value)
            except Exception:
                continue
            if isinstance(v, (int, float, tuple)) and not isinstance(v, bool):
                out.append(f"{', '.join(t.id for t in n.targets)} = {U(n.value)}")
    for c in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        init = next((f for f in c.body if isinstance(f, ast.FunctionDef) and f.name == "__init__"), None)
        if init and any(isinstance(f, ast.FunctionDef) and f.name == "step" for f in c.body):
            a = init.args
            for arg, d in zip(a.args[len(a.args) - len(a.defaults):], a.defaults):
                out.append(f"{c.name}.{arg.arg} = {U(d)}")
    for c in [n for n in ast.walk(tree) if isinstance(n, ast.Call) and call_name(n) == "arg" and len(n.args) >= 2]:
        if isinstance(c.args[0], ast.Constant) and str(c.args[0].value).startswith("--"):
            out.append(f"{c.args[0].value} (default) = {U(c.args[1])}")
    return out


def helper_box(fl, f):
    """A helper: its decisions and the stick formulas / returns, same walk."""
    fl.cur = f.name
    lines = fl.block(f.body)
    if not lines:                                           # e.g. a controller step: show its formulas
        for s in ast.walk(f):
            if isinstance(s, ast.Assign) and {x.id for x in ast.walk(s.targets[0]) if isinstance(x, ast.Name)} & STICKS:
                lines.append(dict(t=U(s), kids=[]))
    return dict(kind="helper", title=f.name, time="function", tree=lines)


SLOTS = [
    ("Input", "what the code gets: camera frame, time, keys (the drone sends nothing else)"),
    ("Measurement", "frame to numbers: sideways, height, size/distance, quality"),
    ("Reference", "when the reference picture is locked and when it is replaced"),
    ("Stages", "the flight states and what moves between them"),
    ("Takeoff", "how it leaves the floor"),
    ("Controller per stick", "each stick: what drives it, gains, limits, bias, trim"),
    ("Special behaviors", "rules on top of the controller"),
    ("Safety and ending", "when it stops: fences, time, keys"),
    ("Landing", "how it comes down"),
    ("Output to the remote", "what is sent to the drone"),
    ("Recording and learning", "what is saved for next time"),
]
MEASURE_CALLS = ("update", "measure", "match", "track", "locate", "detect", "estimate")
RECORD_CALLS = ("writerow", "write", "imwrite", "VideoWriter", "save_trim", "load_trim", "save_reference_frame",
                "save_flow_frame", "save", "dump")
TAKEOFF_WORDS = ("ramp", "lift", "climb", "takeoff", "arm")


class Slots:
    """Walks the flight function (and the helpers it calls) with the conditions on the way, and puts every fact
    into one of the 11 blocks. A fact's text = its conditions + the code line, so versions compare line by line."""

    def __init__(self, tree):
        self.tree = tree
        self.funcs = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.FunctionDef):
                self.funcs.setdefault(n.name, n)
        self.out = {i: [] for i in range(len(SLOTS))}
        self.inputs, self.expanded = [], set()
        self.main_loop = None

    def add(self, slot, conds, text):
        line = (" › ".join(f"if {c}" for c in conds) + " → " if conds else "") + text
        if line not in self.out[slot]:
            self.out[slot].append(line)

    def walk(self, body, conds, where):
        for st in body:
            self.stmt(st, conds, where)

    def stmt(self, st, conds, where):
        if isinstance(st, ast.If):
            t = U(st.test)
            self.walk(st.body, conds + [t], where)
            if st.orelse:
                neg = t[4:] if t.startswith("not ") and " and " not in t and " or " not in t else f"not ({t})"
                self.walk(st.orelse, conds + [neg], where)
            self.facts_in(st.test, conds, where)
            return
        if isinstance(st, ast.While):
            if self.main_loop is None and where == "flight":
                self.main_loop = U(st.test)
                self.add(3, [], "every frame, while " + self.main_loop)
                self.add(7, [], "the loop ends when (" + self.main_loop + ") is false")
                self.walk(st.body, conds, where)
            else:
                self.walk(st.body, conds + ["while " + U(st.test)], where)
            return
        if isinstance(st, ast.For):
            self.walk(st.body, conds + [f"for {U(st.target)} in {U(st.iter)}"], where)
            return
        if isinstance(st, ast.With):
            self.walk(st.body, conds, where); return
        if isinstance(st, ast.Try):
            self.walk(st.body, conds, where)
            for h in st.handlers:
                self.walk(h.body, conds + ["error"], where)
            self.walk(st.finalbody, conds, where); return
        if isinstance(st, ast.Break):
            self.add(7, conds, "break (leave the loop)"); return
        if isinstance(st, ast.Return):
            if where != "flight" and st.value is not None and (isinstance(st.value, ast.JoinedStr) or (
                    isinstance(st.value, ast.Constant) and isinstance(st.value.value, str))):
                self.add(7, conds, f"{where}() returns end reason: {U(st.value)}")
            return
        if isinstance(st, (ast.Assign, ast.AugAssign)):
            self.assign(st, conds, where)
        self.facts_in(st, conds, where)

    def assign(self, st, conds, where):
        tg = st.targets if isinstance(st, ast.Assign) else [st.target]
        names = {x.id for t in tg for x in ast.walk(t) if isinstance(x, ast.Name)}
        if not conds and isinstance(st.value, ast.Constant) and not (names & STICKS):
            return                                            # a plain start value (x = 0 / None / False)
        rhs = U(st.value)
        line = U(st)
        calls = [call_name(c) for c in ast.walk(st.value) if isinstance(c, ast.Call)]
        if "lock" in calls:
            return                                            # the lock itself is a fact (block 3)
        if "reason" in names:
            if rhs != "None":
                self.add(7, conds, line)
            return
        if names & {"phase", "alt_locked", "locked", "state", "mode", "lifted"}:
            self.add(3, conds, line)
            if "lifted" in names:
                self.add(4, conds, line)
            return
        if names & STICKS:
            ctx = " ".join(conds) + " " + rhs
            if where == "step" or "step(" in rhs:
                self.add(5, conds, line if where == "flight" else f"{where}(): {line}")
            elif any(w in ctx.lower() for w in TAKEOFF_WORDS) and "alt_locked" not in " ".join(conds[-1:]):
                self.add(4, conds, line)
            elif not conds:
                self.add(5, conds, line + "   (default every frame)")
            else:
                self.add(6, conds, line)
            return
        if names & {"ramp", "hover_thr", "lift_t", "lift_ref"}:
            self.add(4, conds, line); return
        if names & {"end"}:
            self.add(7, conds, line); return
        if any(c in MEASURE_CALLS for c in calls) and where == "flight":
            self.add(1, conds, line)

    def facts_in(self, node, conds, where):
        for c in [n for n in ast.walk(node) if isinstance(n, ast.Call)]:
            n, owner = call_name(c), call_owner(c)
            r = remote_text(c)
            if r:
                if n == "press" and c.args and "TAKEOFF" in U(c.args[0]):
                    self.add(4, conds, r)
                elif n == "press" and c.args and "LAND" in U(c.args[0]) or n == "land_and_stop":
                    self.add(8, conds, r)
                elif n == "emergency":
                    self.add(7, conds, r)
                elif n == "update":
                    self.add(9, conds, r)
                continue
            if n == "lock":
                self.add(2, conds, "lock reference: " + U(c))
            elif n == "arm_motors":
                self.add(4, conds, "ARM: " + U(c))
            elif n in ("kbhit", "getch"):
                self.inputs.append(f"key: {owner}.{n}()")
            elif n in RECORD_CALLS or n.startswith("save_") or n.startswith("load_"):
                self.add(10, [], U(c))
            elif n in self.funcs and n not in self.expanded and n not in ("note", "log", "die", "wait_frame") \
                    and not any(w in n for w in ("git", "push", "share", "upload")):
                self.expanded.add(n)                          # a helper of this code: walk it too
                self.walk(self.funcs[n].body, conds, n)
        for a in [x for x in ast.walk(node) if isinstance(x, ast.Attribute)]:
            if a.attr == "frame":
                self.inputs.append(f"frame: {U(a)}")
        if any(isinstance(x, ast.Call) and U(x.func) == "time.time" for x in ast.walk(node)):
            self.inputs.append("time: time.time()")


def param_slot(name):
    u = name.upper()
    if any(w in u for w in ("CLIMB", "LIFT", "HOVER_BELOW", "TAKEOFF", "ARM")):
        return 4
    if "CLOSE" in u:
        return 6
    if any(w in u for w in ("RELOCK", "REKEY", "MIN_OK", "LOCK", "FIND", "REF")):
        return 2
    if any(w in u for w in ("--SETTLE", "--DRY")):
        return 3
    if any(w in u for w in ("FENCE", "--FLY", "GIVE_UP", "MAX_S", "TIMEOUT")):
        return 7
    if "TRIM" in u and "--" not in u and "." not in u:
        return 10
    return 5


def build(program):
    src = src_of(program)
    tree = ast.parse(src)
    fname, func, how, after = OURS.get(program, YARON)
    sl = Slots(tree)
    sl.walk(sl.funcs[func].body, [], "flight")
    out = sl.out
    out[0] = sorted(set(sl.inputs)) + (["(console) before: films 1 s with motors off, then calls " + how])
    if after == "main":
        out[8].append("(console, as its main()) drone.land_and_stop(): land flag 1 s, throttle 0 for 2.5 s, motors off")
    # which sticks are used at all: a stick sent as a constant is "not used"
    for c in [n for n in ast.walk(sl.funcs[func]) if isinstance(n, ast.Call) and remote_text(n) and call_name(n) == "update"]:
        for k in c.keywords:
            if isinstance(k.value, ast.Constant):
                out[5].insert(0, f"{k.arg}: not used (always sent {k.value.value})")
    for p in params(tree, src):
        out[param_slot(p.split(" ")[0])].append("param: " + p)
    blocks = []
    for i, (title, what) in enumerate(SLOTS):
        lines = out[i] or ["not in this code"]
        blocks.append(dict(kind="slot" if out[i] else "empty", title=f"{i + 1}. {title}", time=what,
                           tree=[dict(t=l, kids=[], remote=l.startswith("remote") or "→ remote" in l) for l in lines]))
    return dict(program=program, file=fname, func=func, blocks=blocks, source="code-11")


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1]), ensure_ascii=False, indent=1))
