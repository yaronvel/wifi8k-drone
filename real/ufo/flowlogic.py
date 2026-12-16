"""Logical card of a run option: the 11 building blocks as FIXED FIELDS, filled from the source code by recognizing
patterns (not by comparing text), so two codes that do the same thing in different words come out the same.

    python flowlogic.py <program>           program = ref / refa / orb / <sha of wall_hover.py>

Examples of the patterns: in a stick formula, a gain multiplied by the sideways error (x / ex / m["x"]) is that
stick's P on "sideways", multiplied by its speed (vx / vel[0]) is its D; abs(m["x"]) > 100 in a function that returns
an end reason is a sideways fence of 100; a lock() only before the loop means a reference fixed for the flight.
What is not recognized says so ("not recognized") and keeps the code line, nothing is guessed. Nothing is run.
"""
import ast, json, re, sys

import flowcode
from flowcode import U, call_name, remote_text, STICKS

AXES = {  # how each picture measurement is written in the codes we have seen
    "sideways": {"err": {"x", "ex", "x_cmd", "m['x']", "dx"}, "vel": {"vx", "self.vel[0]", "vel[0]"}},
    "height": {"err": {"y", "ey", "y_cmd", "m['y']", "dy"}, "vel": {"vy", "self.vel[1]", "vel[1]"}},
    "size": {"err": {"s", "es", "s_cmd", "m['s']", "m['s'] - 1.0", "s - 1.0", "ds"}, "vel": {"vs", "self.vel[2]", "vel[2]"}},
}


def norm(n):
    return U(n).replace('"', "'")


class Card:
    def __init__(self, program):
        self.program = program
        self.src = flowcode.src_of(program)
        self.tree = ast.parse(self.src)
        fname, func, self.how, self.after = flowcode.OURS.get(program, flowcode.YARON)
        self.funcs = {}
        for n in ast.walk(self.tree):
            if isinstance(n, ast.FunctionDef):
                self.funcs.setdefault(n.name, n)
        self.flight = self.funcs[func]
        self.consts = {}
        for n in self.tree.body:
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    names = [t] if isinstance(t, ast.Name) else (t.elts if isinstance(t, ast.Tuple) else [])
                    vals = [n.value] if isinstance(t, ast.Name) else (n.value.elts if isinstance(n.value, ast.Tuple) else [])
                    for a, v in zip(names, vals):
                        try:
                            self.consts[a.id] = ast.literal_eval(v)
                        except Exception:
                            pass
        self.ctrl, self.ctrl_args = None, {}
        for c in [n for n in ast.walk(self.tree) if isinstance(n, ast.ClassDef)]:
            if any(isinstance(f, ast.FunctionDef) and f.name == "step" for f in c.body):
                self.ctrl = c
                init = next((f for f in c.body if isinstance(f, ast.FunctionDef) and f.name == "__init__"), None)
                if init:
                    a = init.args
                    for arg, d in zip(a.args[len(a.args) - len(a.defaults):], a.defaults):
                        try:
                            self.ctrl_args[arg.arg] = ast.literal_eval(d)
                        except Exception:
                            self.ctrl_args[arg.arg] = U(d)
        self.cli = {}
        for c in [n for n in ast.walk(self.tree) if isinstance(n, ast.Call) and call_name(n) == "arg" and len(n.args) >= 2]:
            if isinstance(c.args[0], ast.Constant):
                try:
                    self.cli[c.args[0].value] = ast.literal_eval(c.args[1])
                except Exception:
                    pass
        self.blocks = {i: [] for i in range(11)}

    # ---- helpers ----
    def val(self, node):
        """A gain / limit as a number: self.kp -> controller default, NAME -> module constant, literal -> itself."""
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            v = self.val(node.operand)
            return -v if isinstance(v, (int, float)) else "-" + str(v)
        t = norm(node)
        if t.startswith("self."):
            k = t[5:]
            if k in self.ctrl_args:
                return self.ctrl_args[k]
            if k == "pitch_trim" and "--pitch-trim" in self.cli:
                return self.cli["--pitch-trim"]
        if t in self.consts:
            return self.consts[t]
        try:
            return ast.literal_eval(node)
        except Exception:
            return t

    def field(self, block, key, value, ev=""):
        self.blocks[block].append(dict(k=key, v=value if value not in (None, "") else "not in this code", ev=ev[:200]))

    def walk_conds(self, body, conds=()):
        """(statement, conditions on the way) for every statement in the function, nested ifs included."""
        for st in body:
            yield st, conds
            if isinstance(st, ast.If):
                yield from self.walk_conds(st.body, conds + (norm(st.test),))
                yield from self.walk_conds(st.orelse, conds + ("not (" + norm(st.test) + ")",))
            elif isinstance(st, (ast.While, ast.For, ast.With)):
                yield from self.walk_conds(st.body, conds + (("loop",) if isinstance(st, (ast.While, ast.For)) else ()))
            elif isinstance(st, ast.Try):
                yield from self.walk_conds(st.body, conds)

    def calls_in(self, fn):
        return [n for n in ast.walk(fn) if isinstance(n, ast.Call)]

    # ---- the blocks ----
    def b1_input(self):
        txt = ast.unparse(self.flight)
        self.field(0, "camera frame", "yes" if ".frame" in txt else "no")
        self.field(0, "keys", "yes" if "kbhit" in txt else "no")
        self.field(0, "clock", "yes" if "time.time" in txt else "no")
        self.field(0, "other sensors", "none (the drone sends nothing else)")

    def b2_measure(self):
        meas = [c for c in self.calls_in(self.flight) if call_name(c) in ("update", "measure", "match", "track") and
                not norm(c.func).endswith("sticks.update")]
        keys = sorted({x.slice.value for x in ast.walk(self.flight) if isinstance(x, ast.Subscript) and
                       isinstance(x.value, ast.Name) and x.value.id == "m" and isinstance(x.slice, ast.Constant)})
        main = [c for c in meas if "m =" in ast.unparse(self.flight) and call_name(c) in ("update", "measure")]
        self.field(1, "method", "picture matched to the reference, gives sideways / height / size"
                   if {"x", "y", "s"} <= set(keys) else ("not recognized" if meas else None),
                   "; ".join(sorted({norm(c) for c in meas})))
        self.field(1, "outputs used", ", ".join(k for k in ("x", "y", "s", "n", "ok") if k in keys) or None)
        mf = re.findall(r"wall_flow\w*|ORB|orb|RefTracker|Anchor", self.src)
        self.field(1, "matcher (implementation)", ", ".join(dict.fromkeys(mf)) or None)

    def b3_reference(self):
        locks = [(st, conds) for st, conds in self.walk_conds(self.flight.body)
                 for c in ast.walk(st) if isinstance(c, ast.Call) and call_name(c) == "lock" and not isinstance(st, (ast.If, ast.While, ast.For))]
        if not locks:
            self.field(2, "type", "fixed for the whole flight (given before it starts)", "no lock() in the flight function")
            self.field(2, "replaced in flight", "never")
            return
        when = []
        for st, conds in locks:
            c = " ".join(conds)
            if "is None" in c and "ref" in c:
                when.append("at the start")
            elif "ok" in c and "not" in c:
                when.append("when the match fails")
            elif "lift" in c or "RELOCK" in c:
                when.append("after liftoff + " + str(self.consts.get("ALT_RELOCK_S", "?")) + " s")
            else:
                when.append("when: " + " & ".join(conds)[-80:])
        self.field(2, "type", "locked in flight")
        self.field(2, "replaced in flight", ", ".join(dict.fromkeys(when)), "; ".join(" › ".join(c) for _, c in locks))

    def b4_stages(self):
        names = []
        for n in ast.walk(self.flight):
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "phase" for t in n.targets):
                names += [x.value for x in ast.walk(n.value) if isinstance(x, ast.Constant) and isinstance(x.value, str)]
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Tuple) and any(isinstance(e, ast.Name) and e.id == "phase" for e in t.elts) for t in n.targets):
                names += [x.value for x in ast.walk(n.value) if isinstance(x, ast.Constant) and isinstance(x.value, str) and x.value.isalpha()]
        order = ["wait_ref", "climb", "takeoff", "search", "hold", "land"]
        names = list(dict.fromkeys(names))
        names = [n for n in order if n in names] + [n for n in names if n not in order]
        self.field(3, "stages", " → ".join(names) or None)
        hold = []
        for st, conds in self.walk_conds(self.flight.body):
            if isinstance(st, ast.Assign) and not isinstance(st.value, ast.IfExp) and (
                    "'hold'" in norm(st.value) or (norm(st.targets[0]) in ("alt_locked",) and norm(st.value) == "True")):
                c = " ".join(conds)
                kind = "by time" if re.search(r"(now|t|t_rel)\s*-?\s*\w*\s*>=|LIFTOFF_S|RELOCK", c) else ""
                kind = (kind + " + " if kind else "") + ("when the reference is seen" if ("m['ok']" in c or "found" in c) else "")
                hold.append((kind.strip(" +") or "other", " › ".join(c for c in conds if c != "loop")))
        if hold:
            self.field(3, "hold starts", ", ".join(dict.fromkeys(k for k, _ in hold)), "; ".join(e for _, e in hold))

    def b5_takeoff(self):
        calls = self.calls_in(self.flight)
        flag = any(remote_text(c) and "TAKEOFF" in norm(c) for c in calls)
        arm = any(call_name(c) == "arm_motors" for c in calls) or "armed" in ast.unparse(self.flight)
        ramp = [k for k in self.consts if k.startswith("CLIMB")]
        how = (["takeoff flag"] if flag else []) + (["or ARM + throttle ramp"] if arm and ramp else [])
        self.field(4, "method", " ".join(how) or None)
        if ramp:
            self.field(4, "throttle ramp (ARM only)", ", ".join(f"{k}={self.consts[k]}" for k in sorted(ramp)))
        lift = {k: self.consts[k] for k in ("LIFT_PX", "LIFTOFF_S", "ALT_RELOCK_S", "HOVER_BELOW") if k in self.consts}
        if "LIFTOFF_S" in lift:
            self.field(4, "corrections start", f"after LIFTOFF_S = {lift['LIFTOFF_S']} s and the reference is seen")
        elif "ALT_RELOCK_S" in lift:
            self.field(4, "corrections start", f"right away; height after ALT_RELOCK_S = {lift['ALT_RELOCK_S']} s (by the clock)")
        if "LIFT_PX" in lift:
            self.field(4, "liftoff detected (ARM)", f"picture moved LIFT_PX = {lift['LIFT_PX']} px")

    def stick_formulas(self):
        """stick -> its formula node, from the controller's step (or the flight function if there is none)."""
        out = {}
        src = [f for f in (self.ctrl.body if self.ctrl else []) if isinstance(f, ast.FunctionDef) and f.name == "step"]
        for fn in src or [self.flight]:
            for n in ast.walk(fn):
                if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in STICKS:
                    out[n.targets[0].id] = n.value
        return out

    def analyse(self, expr):
        """In one stick formula: which measurement drives it, P and D gains, bias, trim, limits."""
        r = dict(axis=set(), P=[], D=[], bias=[], trim=False, limit=None)
        def terms(n):
            if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub)):
                return terms(n.left) + terms(n.right)
            if isinstance(n, ast.UnaryOp):
                return terms(n.operand)
            if isinstance(n, ast.Call) and call_name(n) in ("clamp", "c", "clip", "int", "float", "max", "min") and n.args:
                if len(n.args) >= 2 and r["limit"] is None:
                    lim = [self.val(a) for a in n.args[1:]]
                    r["limit"] = lim[-1] if len(lim) == 1 else f"{lim[0]}..{lim[-1]}"
                return terms(n.args[0])
            return [n]
        for t in terms(expr):
            if isinstance(t, ast.BinOp) and isinstance(t.op, ast.Mult):
                a, b = t.left, t.right
                for gain, var in ((a, b), (b, a)):
                    v = norm(var)
                    for ax, forms in AXES.items():
                        if v in forms["err"]:
                            r["axis"].add(ax); r["P"].append((norm(gain), self.val(gain)))
                        elif v in forms["vel"]:
                            r["axis"].add(ax); r["D"].append((norm(gain), self.val(gain)))
            else:
                tt = norm(t)
                if "trim[" in tt or tt.endswith("yaw_trim"):
                    r["trim"] = True
                elif tt.startswith("self.") and ("bias" in tt or "trim" in tt):
                    r["bias"].append((tt, self.val(t)))
        return r

    def b6_controller(self):
        used = self.sticks_used()
        f = self.stick_formulas()
        for st in ("roll", "pitch", "thr", "yaw"):
            if st not in used:
                self.field(5, st, "not used (always 128)"); continue
            if st not in f:
                self.field(5, st, "not recognized"); continue
            a = self.analyse(f[st])
            parts = []
            if a["axis"]:
                parts.append("follows " + "+".join(sorted(a["axis"])))
            if a["P"]:
                parts.append("P " + ", ".join(f"{v}" for _, v in a["P"]))
            if a["D"]:
                parts.append("D " + ", ".join(f"{v}" for _, v in a["D"]))
            if a["bias"]:
                parts.append("bias " + ", ".join(f"{v}" for _, v in a["bias"]))
            if a["trim"]:
                parts.append("learned trim")
            if a["limit"] is not None:
                parts.append(f"limit {a['limit']}")
            self.field(5, st, " | ".join(parts) or "not recognized", norm(f[st]))
        dz = {k: v for k, v in self.ctrl_args.items() if k.startswith("dead")}
        if dz:
            self.field(5, "dead zone", ", ".join(f"{k}={v}" for k, v in dz.items()))

    def sticks_used(self):
        used = set()
        for c in self.calls_in(self.flight):
            if call_name(c) == "update" and norm(c.func).endswith("sticks.update"):
                for k in c.keywords:
                    if not isinstance(k.value, ast.Constant) and not norm(k.value) in ("128",):
                        used.add(k.arg)
        return used

    def b7_special(self):
        rules = []
        if any(k.startswith("CLOSE") for k in self.consts):
            rules.append(("brake when closing in", f"picture grows to x{self.consts.get('CLOSE_START')}: "
                          f"+{self.consts.get('CLOSE_STEP')} lean back every {self.consts.get('CLOSE_STEP_S')} s, up to {self.consts.get('CLOSE_MAX_EXTRA')}"))
        if "blind" in self.funcs or any(call_name(c) == "blind" for c in self.calls_in(self.flight)):
            rules.append(("picture lost", "flies blind on its trims, throttle a bit lower"))
        if not rules:
            self.field(6, "rules", None)
        for k, v in rules:
            self.field(6, k, v)

    def fence_fn(self):
        for name, fn in self.funcs.items():
            if any(isinstance(r, ast.Return) and isinstance(r.value, ast.JoinedStr) for r in ast.walk(fn)) and \
                    "m[" in ast.unparse(fn) and fn is not self.flight:
                return fn
        return None

    def b8_safety(self):
        fn = self.fence_fn()
        got = {}
        if fn:
            for iff in [n for n in ast.walk(fn) if isinstance(n, ast.If)]:
                for cmp in [n for n in ast.walk(iff.test) if isinstance(n, ast.Compare)]:
                    left, op, right = norm(cmp.left), cmp.ops[0], cmp.comparators[0]
                    v = self.val(right)
                    if left == "abs(m['x'])":
                        got["sideways fence"] = f"{v} px"
                    elif left == "abs(m['y'])":
                        got["height fence"] = f"{v} px"
                    elif left == "m['s']" and isinstance(op, ast.Gt):
                        got["closer fence"] = f"x{v}"
                    elif left == "m['s']" and isinstance(op, ast.Lt):
                        got["farther fence"] = f"x{v}"
        for k in ("sideways fence", "height fence", "closer fence", "farther fence"):
            self.field(7, k, got.get(k), f"{fn.name}()" if fn else "")
        lost = [norm(n.value) for n in ast.walk(self.flight) if isinstance(n, ast.Assign) and
                any(isinstance(t, ast.Name) and t.id == "reason" for t in n.targets) and "lost" in norm(n.value)]
        self.field(7, "picture lost", lost[0].strip("'f") if lost else "takes a new reference (no stop)")
        never = [norm(n.value) for n in ast.walk(self.flight) if isinstance(n, ast.Assign) and
                 any(isinstance(t, ast.Name) and t.id == "reason" for t in n.targets) and "never seen" in norm(n.value)]
        self.field(7, "reference never found", "stops (" + never[0].strip("'f")[:60] + ")" if never else "no rule")
        self.field(7, "max time", f"--fly {self.cli['--fly']} s" if "--fly" in self.cli else "set by the console (secs)")
        self.field(7, "keys", "space = motors off, other = land")

    def b9_landing(self):
        txt = ast.unparse(self.flight)
        inside = "LAND" in txt and "phase == 'land'" in txt
        if inside or self.after == "main":
            self.field(8, "sequence", "land flag → throttle 0 → motors off")
        self.field(8, "done by", "the flight code itself" if inside else ("its main() after the flight code" if self.after == "main" else None))

    def b10_output(self):
        self.field(9, "sticks used", ", ".join(s for s in ("roll", "pitch", "thr", "yaw") if s in self.sticks_used()))
        self.field(9, "rate", "every camera frame (link sends every 50 ms)")

    def b11_record(self):
        txt = ast.unparse(self.tree)
        self.field(10, "black box (csv)", "yes" if "writerow" in txt else "no")
        self.field(10, "video", "yes" if "VideoWriter" in txt else "no")
        self.field(10, "every frame saved", "yes" if "save_flow_frame" in txt else "no")
        self.field(10, "learned trim saved", "yes" if "save_trim" in txt or "trim.json" in txt else "no")

    def build(self):
        for f in (self.b1_input, self.b2_measure, self.b3_reference, self.b4_stages, self.b5_takeoff, self.b6_controller,
                  self.b7_special, self.b8_safety, self.b9_landing, self.b10_output, self.b11_record):
            try:
                f()
            except Exception as e:                               # one block failing must not hide the others
                self.blocks[[self.b1_input, self.b2_measure, self.b3_reference, self.b4_stages, self.b5_takeoff,
                             self.b6_controller, self.b7_special, self.b8_safety, self.b9_landing, self.b10_output,
                             self.b11_record].index(f)].append(dict(k="error", v="not recognized: " + repr(e)[:120], ev=""))
        return [dict(title=f"{i + 1}. {t}", what=w, fields=self.blocks[i]) for i, (t, w) in enumerate(flowcode.SLOTS)]


def build(program):
    return Card(program).build()


if __name__ == "__main__":
    for b in build(sys.argv[1]):
        print("=====", b["title"])
        for f in b["fields"]:
            print(f"  {f['k']:24} {f['v']}")
