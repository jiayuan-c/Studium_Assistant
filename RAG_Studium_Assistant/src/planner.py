import json, pathlib

PROC = pathlib.Path("data/processed")
modules = {m["code"]: m for m in json.loads((PROC / "modules.json").read_text())}
rules = json.loads((PROC / "program_rules.json").read_text())

def ects_of(codes):
    return sum(modules[c]["ects"] for c in codes if c in modules)

# WP 32..WP 34' -> ['WP 32','WP 33','WP 34'];  'WP 8' -> ['WP 8']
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

def validate_plan(chosen, track_name):
    chosen = set(chosen)
    track = rules["tracks"][track_name]
    v= [] # validation errors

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
            got = ects_of(chosen & set(expand(cl["from"])))
            if got < cl["min"]:
                v.append(f"{track_name}: need >={cl['min']} ECTS from {cl['from']}, have {got}")
            if "max" in cl and got > cl["max"]:
                v.append(f"{track_name}: need <={cl['max']} ECTS from {cl['from']}, have {got}")

    # hard: total ECTS must match program requirement; elective ECTS must match track requirement
    total = ects_of(chosen)
    if total != rules["total_ects"]:
        v.append(f"total {total} ECTS != required {rules['total_ects']}")
    electives = [c for c in chosen if modules.get(c, {}).get("kind") == "elective"]
    el = ects_of(electives)
    if el != track["total_ects"]:
        v.append(f"elective {el} ECTS != track requirement {track['total_ects']}")

    return {"valid": not v, "violations": v}

def pick_exact(pool, target):
    # i: current index in pool
    # remaining: how many ECTS we still need to pick
    # acc: the modules we have picked so far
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

def select_electives(track_name, preferred = None):
    preferred = preferred or []
    track = rules["tracks"][track_name]

    def order(codes):
        codes = list(dict.fromkeys(codes))
        return sorted(codes, key = lambda c: (preferred.index(c) if c in preferred else 10**9, c))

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
                sub = pick_exact(order([c for c in group if c not in chosen]),
                                 cl["min"] - ects_of(chosen & group)) # min == max
                if sub is None:
                    return None
                chosen |= set(sub)
            else:                                       
                got = ects_of(chosen & group)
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

    fill = pick_exact(free, track["total_ects"] - ects_of(chosen))
    if fill is None:
        return None
    chosen |= set(fill)

    # pass validation
    if not validate_plan(list(rules["mandatory"]) + list(chosen), track_name)["valid"]:
        return None
    return chosen


def schedule_plan(plan_codes, start="WiSe", n_sem=4):
    seq = [ "WiSe", "SoSe" ] if start == "WiSe" else ["SoSe", "WiSe"]
    season = {s: seq[(s - 1) % 2] for s in range(1, n_sem + 1)}   # season of each semester
    sems = {s: [] for s in range(1, n_sem + 1)} # each semester: [modules]
    load = {s: 0 for s in range(1, n_sem + 1)}  # each semester: accumulated ECTS
    cap = rules["total_ects"] / n_sem

    def rota(c): 
        return modules[c].get("rota") or ["WiSe", "SoSe"]
    def recommend(c): 
        return modules[c].get("recommended_semester") or 0

    # thesis (largest ECTS) -> last semester
    thesis = max(plan_codes, key=lambda c: modules[c]["ects"])
    sems[n_sem].append(thesis)
    load[n_sem] += modules[thesis]["ects"]

    # place the rest: tightly-constrained modules (offered in fewer seasons) first,
    # then by recommended semester
    rest = sorted((c for c in plan_codes if c != thesis),
                  key=lambda c: (len(rota(c)), recommend(c)))
    tradeoffs = []
    for c in rest:
        matched_semester = [s for s in range(1, n_sem) if season[s] in rota(c)]   # semesters whose season matches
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

    return {"status": "ok",
            "semesters":{
                            s: {
                                "season": season[s], 
                                "ects": load[s],
                                "modules":[{"code": c,
                                            "name": modules[c]["name"],
                                            "ects": modules[c]["ects"]}
                                            for c in sorted(sems[s])]} for s in sems},
            "tradeoffs": tradeoffs}


def build_plan(track_name, preferred=None, start="WiSe", num_semesters=4):
    electives = select_electives(track_name, preferred)
    if electives is None:
        return {"status": "infeasible"}
    sched = schedule_plan(rules["mandatory"] + sorted(electives), start, num_semesters)
    missed = [c for c in (preferred or []) if c not in electives]
    return {"status": sched["status"], "track": track_name,
            "elective_ects": ects_of(electives),
            "semesters": sched.get("semesters"), "tradeoffs": sched.get("tradeoffs", []),
            "missed_preferences": missed}


if __name__ == "__main__":
    res = build_plan("Machine Learning")
    print("status:", res["status"])
    for s, info in (res.get("semesters") or {}).items():
        print(f"  Sem {s} ({info['season']}, {info['ects']} ECTS): {info['modules']}")
    for t in res["tradeoffs"]:
        print("  tradeoff:", t)