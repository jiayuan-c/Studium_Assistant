import json, pathlib

PROC = pathlib.Path("data/processed")
PROGRAMS = ["stat", "eco", "lps"]

# DATA[program] = {"modules": {code: module}, "rules": {...}} — each handbook kept separate
# (module codes collide across programs, e.g. stat "P 1" vs eco "P 1", so never share a dict)
DATA = {}
for _p in PROGRAMS:
    DATA[_p] = {
        "modules": {m["code"]: m for m in json.loads((PROC / f"{_p}_modules.json").read_text())},
        "rules": json.loads((PROC / f"{_p}_rules.json").read_text()),
    }


def ects_of(program, codes):
    modules = DATA[program]["modules"]
    return sum(modules[c]["ects"] for c in codes if c in modules)

# 'WP 32..WP 34' -> ['WP 32','WP 33','WP 34'];  'WP 8' -> ['WP 8']
def expand(tokens):
    out = []
    for t in tokens:
        if ".." in t:
            a, b = t.split("..")
            prefix, lo = a.rsplit(" ", 1)
            hi = b.rsplit(" ", 1)[1]
            out += [f"{prefix} {i}" for i in range(int(lo), int(hi) + 1)]
        else:
            out.append(t)
    return out

# sort codes by (prefix, NUMBER) so "WP 2" < "WP 10" (string sort would put "WP 10" first)
def code_key(c):
    p = c.split()
    return (p[0], int(p[1])) if len(p) == 2 and p[1].isdigit() else (c, 0)

def validate_plan(program, chosen, track_name):
    modules = DATA[program]["modules"]
    rules = DATA[program]["rules"]
    chosen = set(chosen)
    track = rules["tracks"][track_name]
    v = []  # validation errors

    for c in rules["mandatory"]:
        if c not in chosen:
            v.append(f"Mandatory module {c} is missing")

    for cl in track["clauses"]:
        t = cl["type"]

        # hard: required modules must be chosen
        if t == "required":
            for c in expand(cl["modules"]):
                if c not in chosen:
                    v.append(f"{track_name}: required module {c} is missing")

        # hard: at least one of the options must be chosen
        elif t == "one_of":
            if not (set(cl["modules"]) & chosen):
                v.append(f"{track_name}: need one of {cl['modules']}")

        # hard: need at least n from the options
        elif t == "choose_modules":
            picked = chosen & set(expand(cl["from"]))
            if len(picked) < cl["n"]:
                v.append(f"{track_name}: need >={cl['n']} from {cl['from']}, have {len(picked)}")

        # hard: need at least n ECTS from the options
        elif t == "ects_from":
            got = ects_of(program, chosen & set(expand(cl["from"])))
            if got < cl["min"]:
                v.append(f"{track_name}: need >={cl['min']} ECTS from {cl['from']}, have {got}")
            if "max" in cl and got > cl["max"]:
                v.append(f"{track_name}: need <={cl['max']} ECTS from {cl['from']}, have {got}")

    # hard: total ECTS must match program; elective ECTS must match track requirement
    total = ects_of(program, chosen)
    if total != rules["total_ects"]:
        v.append(f"total {total} ECTS != required {rules['total_ects']}")
    electives = [c for c in chosen if modules.get(c, {}).get("kind") == "elective"]
    el = ects_of(program, electives)
    if el != track["total_ects"]:
        v.append(f"elective {el} ECTS != track requirement {track['total_ects']}")

    return {"valid": not v, "violations": v}

def pick_exact(program, pool, target):
    modules = DATA[program]["modules"]
    def rec(i, remaining, accumulator):
        if remaining == 0:
            return accumulator
        if i >= len(pool) or remaining < 0:
            return None
        take = rec(i + 1, remaining - modules[pool[i]]["ects"], accumulator + [pool[i]])
        if take is not None:
            return take
        else:
            return rec(i + 1, remaining, accumulator)
    return rec(0, target, [])

def select_electives(program, track_name, preferred=None):
    modules = DATA[program]["modules"]
    rules = DATA[program]["rules"]
    preferred = preferred or []
    track = rules["tracks"][track_name]

    def order(codes):
        # preferred first; otherwise spread the default pick across recommended semesters
        # (round-robin by recommended_semester) so a no-preference plan follows the
        # handbook's recommended distribution instead of clustering on the lowest codes
        codes = list(dict.fromkeys(codes))
        rec = lambda c: modules[c].get("recommended_semester") or 99
        seen, rank = {}, {}
        for c in sorted(codes, key=code_key):
            rank[c] = seen.get(rec(c), 0)
            seen[rec(c)] = rank[c] + 1
        return sorted(codes, key=lambda c: (
            preferred.index(c) if c in preferred else 10**9,
            rank[c], rec(c), code_key(c)))

    chosen = set()
    for cl in track["clauses"]:
        t = cl["type"]
        if t == "required":
            chosen |= set(expand(cl["modules"]))

        elif t == "one_of":
            chosen.add(order(cl["modules"])[0])

        elif t == "choose_modules":
            pool = [c for c in expand(cl["from"]) if c not in chosen]
            for c in pool[:cl["n"]]:
                chosen.add(c)

        elif t == "ects_from":
            group = set(expand(cl["from"]))
            if "max" in cl:         # both min and max exist
                sub = pick_exact(program, order([c for c in group if c not in chosen]),
                                 cl["min"] - ects_of(program, chosen & group))  # min == max
                if sub is None:
                    return None
                chosen |= set(sub)
            else:
                got = ects_of(program, chosen & group)
                for c in order(c for c in group if c not in chosen):
                    if got >= cl["min"]:
                        break
                    chosen.add(c); got += modules[c]["ects"]

    locked = set()
    for cl in track["clauses"]:
        if cl["type"] == "ects_from" and "max" in cl:
            locked |= set(expand(cl["from"]))

    free_clause = next((cl for cl in track["clauses"] if cl["type"] == "free_choice"), None)
    free_pool = expand(free_clause["from"]) if free_clause else []
    free = order([c for c in free_pool if c in modules and c not in chosen and c not in locked])

    fill = pick_exact(program, free, track["total_ects"] - ects_of(program, chosen))
    if fill is None:
        return None
    chosen |= set(fill)

    # self-verify
    if not validate_plan(program, list(rules["mandatory"]) + list(chosen), track_name)["valid"]:
        return None
    return chosen


def schedule_plan(program, plan_codes, start="WiSe", n_sem=4, max_ects_per_sem=None):
    modules = DATA[program]["modules"]
    rules = DATA[program]["rules"]
    seq = ["WiSe", "SoSe"] if start == "WiSe" else ["SoSe", "WiSe"]
    season = {s: seq[(s - 1) % 2] for s in range(1, n_sem + 1)}   # season of each semester
    sems = {s: [] for s in range(1, n_sem + 1)}  # each semester: [modules]
    load = {s: 0 for s in range(1, n_sem + 1)}   # each semester: accumulated ECTS
    cap = max_ects_per_sem or rules["total_ects"] / n_sem   # soft per-semester target

    def rota(c):
        return modules[c].get("rota") or ["WiSe", "SoSe"]
    def recommend(c):
        return modules[c].get("recommended_semester") or 0

    # thesis (largest ECTS) -> last semester
    thesis = max(plan_codes, key=lambda c: modules[c]["ects"])
    sems[n_sem].append(thesis)
    load[n_sem] += modules[thesis]["ects"]

    rest = [c for c in plan_codes if c != thesis]
    tradeoffs = []
    placed = set()

    # Pass 1: claim recommended semesters — put each module in its recommended semester
    # if the season matches and it still fits the cap. Bigger modules claim first.
    for c in sorted(rest, key=lambda c: -modules[c]["ects"]):
        r = recommend(c)
        if 1 <= r <= n_sem and season[r] in rota(c) and load[r] + modules[c]["ects"] <= cap:
            sems[r].append(c); load[r] += modules[c]["ects"]; placed.add(c)

    # Pass 2: place the overflow (recommended semester full / season mismatch) in the best
    # matching semester — these are the only real deviations.
    for c in sorted((c for c in rest if c not in placed), key=lambda c: (len(rota(c)), recommend(c))):
        matched_semester = [s for s in range(1, n_sem + 1) if season[s] in rota(c)]  # last sem allowed too (a course alongside the thesis)
        if not matched_semester:
            return {"status": "infeasible", "reason": f"{c} only in {rota(c)}"}

        # prefer the recommended semester, otherwise the currently emptiest one
        matched_semester.sort(key=lambda s: (
            load[s] + modules[c]["ects"] > cap,
            0 if s == recommend(c) else 1,
            load[s]
        ))
        s = matched_semester[0]
        sems[s].append(c)
        load[s] += modules[c]["ects"]

        if recommend(c) and s != recommend(c):
            tradeoffs.append(f"{c}: placed in sem {s} (recommended {recommend(c)}.semester)")

    # surface (not forbid) heavy semesters so the student/agent can react & re-plan
    for s in range(1, n_sem + 1):
        if load[s] > cap:
            tradeoffs.append(f"semester {s} is heavy: {load[s]} ECTS (above the {int(cap)} target)")

    return {"status": "ok",
            "semesters": {
                s: {"season": season[s],
                    "ects": load[s],
                    "modules": [{"code": c, "name": modules[c]["name"], "ects": modules[c]["ects"]}
                                for c in sorted(sems[s])]} for s in sems},
            "tradeoffs": tradeoffs}


def build_plan(program, track_name, preferred=None, start="WiSe", num_semesters=4, max_ects_per_sem=None):
    rules = DATA[program]["rules"]
    electives = select_electives(program, track_name, preferred)
    if electives is None:
        return {"status": "infeasible"}
    sched = schedule_plan(program, rules["mandatory"] + sorted(electives), start, num_semesters, max_ects_per_sem)
    missed = [c for c in (preferred or []) if c not in electives]
    return {"status": sched["status"], "program": program, "track": track_name,
            "elective_ects": ects_of(program, electives),
            "semesters": sched.get("semesters"), "tradeoffs": sched.get("tradeoffs", []),
            "missed_preferences": missed}


if __name__ == "__main__":
    for prog, track in [("stat", "Machine Learning"), ("eco", "Economics"),
                        ("lps", "Logic and Philosophy of Science")]:
        res = build_plan(prog, track)
        print(f"\n=== {prog} / {track} === status: {res['status']}, elective_ects: {res.get('elective_ects')}")
        for s, info in (res.get("semesters") or {}).items():
            print(f"  Sem {s} ({info['season']}, {info['ects']} ECTS): {[m['code'] for m in info['modules']]}")
        for t in res.get("tradeoffs", []):
            print("   ⚠", t)
