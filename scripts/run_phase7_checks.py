"""Run PlasticWatch's Phase 6/7 checks and save actual evaluation evidence.

From project root: python scripts/run_phase7_checks.py
No application or data input is modified. Reports go to docs/testing/.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import sys
import time
import unittest
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
OUT = ROOT / "docs" / "testing"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path, rows, fields):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def snapshots():
    """Hash the exact bytes of every data input plus the application logic."""
    paths=[]
    for folder in ("raw","metadata","processed"):
        paths.extend(p for p in (ROOT/"data"/folder).rglob("*.csv") if p.is_file())
    for rel in ("app.py","src/plasticwatch_dashboard_data.py",".streamlit/config.toml"):
        p=ROOT/rel
        if p.is_file():paths.append(p)
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(paths))}


class RecordedResult(unittest.TextTestResult):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.rows=[]
        self.starts={}

    def startTest(self,test):
        self.starts[str(test)]=time.perf_counter()
        super().startTest(test)

    def record(self,test,status,details=""):
        label=str(test)
        elapsed=time.perf_counter()-self.starts[label] if label in self.starts else None
        self.rows.append({"test":test.id() if hasattr(test,"id") else label,
                          "status":status,
                          "seconds":round(elapsed,4) if elapsed is not None else "",
                          "details":details})

    def addSuccess(self,test):
        super().addSuccess(test);self.record(test,"PASS")

    def addFailure(self,test,err):
        super().addFailure(test,err);self.record(test,"FAIL",self.failures[-1][1])

    def addError(self,test,err):
        super().addError(test,err);self.record(test,"ERROR",self.errors[-1][1])

    def addSkip(self,test,reason):
        super().addSkip(test,reason);self.record(test,"SKIP",reason)

    def addSubTest(self,test,subtest,err):
        super().addSubTest(test,subtest,err)
        if err is not None:
            self.record(subtest,"FAIL/ERROR",str(err[1]))

    def addExpectedFailure(self,test,err):
        super().addExpectedFailure(test,err);self.record(test,"EXPECTED FAILURE",str(err[1]))

    def addUnexpectedSuccess(self,test):
        super().addUnexpectedSuccess(test);self.record(test,"UNEXPECTED SUCCESS")


def run_group(name, pattern):
    loader=unittest.TestLoader()
    suite=loader.discover(str(ROOT/"tests"),pattern=pattern)
    planned=suite.countTestCases()
    t0=time.perf_counter()
    print(f"\n=== {name}: {planned} planned tests ===",flush=True)
    result=unittest.TextTestRunner(verbosity=2,resultclass=RecordedResult).run(suite)
    summary={"group":name,"planned":planned,"executed":result.testsRun,
             "passed":sum(r["status"]=="PASS" for r in result.rows),
             "failures":len(result.failures),"errors":len(result.errors),
             "skipped":len(result.skipped),"seconds":round(time.perf_counter()-t0,3),
             "successful":bool(result.wasSuccessful() and planned>0 and
                               result.testsRun==planned and not result.skipped and
                               all(r["status"]=="PASS" for r in result.rows))}
    rows=[{"group":name,**r} for r in result.rows]
    return summary,rows


def benchmark():
    """Measure server-side Python calculation time only (not browser latency)."""
    from src.plasticwatch_dashboard_data import (
        load_tables,kpis,select_regions,simulate_fixed,scenario_for_scope,
        nonlinear_check,csv_bytes
    )
    data=load_tables(ROOT)
    full=data["full"]
    asia=select_regions(full,["Asia"])
    jobs=[
        ("Read and validate CSV exports",lambda:load_tables(ROOT),3.0),
        ("Compute all-area KPIs",lambda:kpis(full),.10),
        ("Filter Asia and compute KPIs",lambda:kpis(select_regions(full,["Asia"])),.10),
        ("Fixed 25% intervention",lambda:simulate_fixed(full,.25),.10),
        ("Rescale 60,000 Monte Carlo draws",lambda:scenario_for_scope(full,data["draws"],10e6),1.0),
        ("Recompute four nonlinear models and holdouts",lambda:nonlinear_check(data["gdp"]),2.0),
        ("Generate filtered CSV download bytes",lambda:csv_bytes(asia),.50)
    ]
    records=[]
    for label,fn,target in jobs:
        # One unmeasured warm-up, then five repeated local measurements.
        fn()
        durations=[]
        for _ in range(5):
            start=time.perf_counter()
            fn()
            durations.append(time.perf_counter()-start)
        median=statistics.median(durations)
        records.append({"operation":label,"repetitions":5,
                        "median_seconds":round(median,6),
                        "min_seconds":round(min(durations),6),
                        "max_seconds":round(max(durations),6),
                        "illustrative_target_seconds":target,
                        "target_met":bool(median <= target)})
        print(f"{label}: median {median:.4f}s (target {target}s)",flush=True)
    models,folds=nonlinear_check(data["gdp"])
    models.to_csv(OUT/"phase7_nonlinear_models.csv",index=False)
    folds.to_csv(OUT/"phase7_nonlinear_folds.csv",index=False)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-ui",action="store_true",help="Diagnostic only: skip AppTest; report evaluation incomplete.")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    before=snapshots()
    environment={"run_utc":datetime.now(timezone.utc).isoformat(),
                 "python":platform.python_version(),"system":platform.system(),
                 "machine":platform.machine(),"packages":{}}
    for p in ("numpy","pandas","scipy","streamlit","plotly","statsmodels"):
        try:environment["packages"][p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:environment["packages"][p]="not installed"
    write_json(OUT/"phase7_environment.json",environment)
    groups,rows=[],[]
    for name,pattern in [
        ("Phase 6 calculation unit tests","test_phase6_dashboard.py"),
        ("Phase 7 real-data integration","test_phase7_integration.py"),
        ("Phase 7 headless Streamlit interactions","test_phase7_streamlit.py")
    ]:
        if args.skip_ui and "Streamlit" in name:
            groups.append({"group":name,"status":"NOT RUN","successful":False})
            continue
        summary,records=run_group(name,pattern)
        groups.append(summary);rows.extend(records)
    write_csv(OUT/"phase7_automated_results.csv", rows,
              ["group","test","status","seconds","details"])
    print("\n=== Local performance measurements ===",flush=True)
    performance_error=None
    try:
        perf=benchmark()
    except Exception as e:
        performance_error=f"{type(e).__name__}: {e}"
        perf=[]
        print("Performance checks could not run:",performance_error,flush=True)
        # Remove stale model evidence if this run could not produce it.
        for name in ["phase7_nonlinear_models.csv","phase7_nonlinear_folds.csv"]:
            path=OUT/name
            if path.is_file():path.unlink()
    write_csv(OUT/"phase7_performance.csv",perf,
              ["operation","repetitions","median_seconds","min_seconds","max_seconds","illustrative_target_seconds","target_met"])
    after=snapshots()
    integrity=[{"path":p,"before_sha256":before.get(p,""),"after_sha256":after.get(p,""),
                "unchanged":before.get(p)==after.get(p)}
               for p in sorted(set(before)|set(after))]
    unchanged=bool(integrity and all(r["unchanged"] for r in integrity))
    write_csv(OUT/"phase7_input_integrity.csv",integrity,
              ["path","before_sha256","after_sha256","unchanged"])
    complete=all(g["successful"] for g in groups) and unchanged and performance_error is None
    summary={"run_utc":environment["run_utc"],"groups":groups,
             "automated_passed":sum(g.get("passed",0) for g in groups),
             "automated_executed":sum(g.get("executed",0) for g in groups),
             "inputs_unchanged":unchanged,"performance_error":performance_error,
             "performance_targets_met":sum(r["target_met"] for r in perf),
             "performance_operations_measured":len(perf),
             "automated_status":"PASS" if complete else "INCOMPLETE OR FAILED",
             "manual_browser_accessibility_usability":"PENDING — complete the manual checklist",
             "scope":"Headless widget execution and server calculation timings; not browser rendering or accessibility certification."}
    write_json(OUT/"phase7_summary.json",summary)
    print("\n=== Phase 7 summary ===",flush=True)
    print(json.dumps(summary,indent=2),flush=True)
    print("\nEvidence saved to docs/testing/.",flush=True)
    return 0 if complete else 1


if __name__=="__main__":
    raise SystemExit(main())
