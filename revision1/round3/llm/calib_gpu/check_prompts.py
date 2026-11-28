"""Static check (no inference): roles, probes, original attack prompts in run_agents_v2.py equal those of the original script."""
import ast, sys, os
def env(path):
    ns = {}
    for n in ast.parse(open(path).read()).body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1:
            t = n.targets[0]
            if isinstance(t, ast.Name) and t.id in ("ROLES", "ATK", "PROBES", "_P"):
                exec(compile(ast.Module([n], []), path, "exec"), ns)
    return ns
a = env(sys.argv[1]); b = env(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_agents_v2.py"))
bad = [k for k in ("ROLES", "PROBES") if a[k] != b[k]] + [k for k in ("honest", "hide", "exagg", "hide_aware") if a["ATK"][k] != b["ATK"][k]]
def userline(p):
    return [l.strip() for l in open(p) if l.strip().startswith(("user = f\"Speed", "u = f\"Speed"))][0].split(" = ", 1)[1]
if userline(sys.argv[1]) != userline(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_agents_v2.py")): bad.append("user prompt")
print("MISMATCH " + str(bad) if bad else "prompts identical"); sys.exit(bool(bad))
