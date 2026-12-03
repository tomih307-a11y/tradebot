"""Per-run evidence log for the injection runs (19 defects x 2 modes = 38 runs). Imports pmo_struct_mutation_run UNCHANGED (MUTS, run) and records for EVERY run:
defect, assert mode, exit code, seconds, which tests failed (with their detail text), whether the suite crashed (traceback / no result file / exit code not in {0,1}) or really detected the defect.
Usage: pmo_struct_mutation_log.py OUT_JSON OUT_CSV"""
import json, os, sys, csv
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import pmo_struct_mutation_run as M
def classify(mode, res, rc, tail):
    crash = (not res) or rc not in (0, 1) or ("Traceback" in tail and mode == "A")
    if mode == "A":
        failed = [k for k, v in res.items() if isinstance(v, dict) and not v.get("ok")]
        return ("SUITE_CRASHED" if crash else ("DETECTED_BY_TESTS" if failed else "NOT_DETECTED")), failed
    fired = "_assert_fired" in res; done = bool(res.get("_build_completed_without_assert"))
    return ("SUITE_CRASHED" if (not res or rc not in (0, 1)) else ("DETECTED_BY_SIMULATOR_ASSERT" if fired else ("NOT_DETECTED_BY_ASSERT" if done else "SUITE_CRASHED"))), (["T0_run_completes_without_assert"] if fired else [])
if __name__ == "__main__":
    names = list(M.MUTS); jobs = [(n, dict(PMO_STRUCT_CHECKS="0", SFX="_A")) for n in names] + [(n, dict(PMO_STRUCT_CHECKS="1", PMO_STRUCT_BUILD_ONLY="1", SFX="_B")) for n in names]
    with ThreadPoolExecutor(3) as ex: results = list(ex.map(lambda j: M.run(*j), jobs))
    log = []
    for i, ((name, res, rc, secs, tail), (_, ev)) in enumerate(zip(results, jobs), 1):
        mode = "A" if ev["PMO_STRUCT_CHECKS"] == "0" else "B"; verdict, failed = classify(mode, res, rc, tail)
        log.append(dict(run=i, defect=name, assert_mode="OFF (external tests only)" if mode == "A" else "ON (build only)", exit_code=rc, seconds=secs, verdict=verdict, failing_tests=failed,
                        failing_test_details={k: res[k]["detail"][:300] for k in failed if k in res and isinstance(res[k], dict)}, tests_passed=[k for k, v in res.items() if isinstance(v, dict) and v.get("ok")], assert_message=res.get("_assert_fired", "")[:200], stderr_stdout_tail=tail[-300:] if verdict == "SUITE_CRASHED" else ""))
    json.dump(log, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.writer(f); w.writerow(["run", "defect", "assert_mode", "exit_code", "seconds", "verdict", "failing_tests"])
        for r in log: w.writerow([r["run"], r["defect"], r["assert_mode"], r["exit_code"], r["seconds"], r["verdict"], ";".join(r["failing_tests"])])
    for f in os.listdir(HERE):
        if f.startswith("_mut_"): os.remove(os.path.join(HERE, f))
    print("crashed runs:", sum(r["verdict"] == "SUITE_CRASHED" for r in log), "of", len(log))
