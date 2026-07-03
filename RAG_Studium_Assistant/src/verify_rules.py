# Cross-check program_rules.json against modules.json (structural verifier).
import json
import pathlib

rules = json.loads(pathlib.Path("data/processed/program_rules.json").read_text())
modules = json.loads(pathlib.Path("data/processed/modules.json").read_text())

ects = {m["code"]: m["ects"] for m in modules}
kind = {m["code"]: m["kind"] for m in modules}
all_codes = set(ects)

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


failures = []

# hard: every code the rules reference must exist in modules.json
referenced = set(rules["mandatory"])
for track in rules["tracks"].values():
    for clause in track["clauses"]:
        referenced |= set(expand(clause.get("modules", []) + clause.get("from", [])))
missing = sorted(referenced - all_codes)
if missing:
    failures.append(f"rules reference non-existent codes: {missing}")

# hard: mandatory really mandatory + balance (mandatory_sum + track total == degree total)
bad_kind = [c for c in rules["mandatory"] if kind.get(c) != "mandatory"]
if bad_kind:
    failures.append(f"'mandatory' contains non-mandatory codes: {bad_kind}")
mand_sum = sum(ects.get(c, 0) for c in rules["mandatory"])
for track_name, track in rules["tracks"].items():
    if mand_sum + track["total_ects"] != rules["total_ects"]:
        failures.append(f"{track_name}: {mand_sum} + {track['total_ects']} != {rules['total_ects']}")

# hard: per-track feasibility: forced minimum must not exceed the track total
for track_name, track in rules["tracks"].items():
    lo = 0
    for clause in track["clauses"]:
        if clause["type"] == "required":
            lo += sum(ects.get(c, 0) for c in expand(clause["modules"]))
        elif clause["type"] == "ects_from":
            lo += clause["min"]
        elif clause["type"] == "one_of":
            lo += min(ects.get(c, 0) for c in clause["modules"])
    if lo > track["total_ects"]:
        failures.append(f"{track_name}: forced minimum {lo} > track total {track['total_ects']}")

print("VERIFY RULES")
print(f"  mandatory_sum = {mand_sum} · degree total = {rules['total_ects']} "
      f"· derived elective requirement = {rules['total_ects'] - mand_sum}")
if failures:
    print("❌ FAIL:")
    for f in failures:
        print("   -", f)
else:
    print("✅ structural checks passed (codes exist · balance · feasible)")

