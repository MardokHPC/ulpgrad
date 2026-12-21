#!/usr/bin/env python3
"""The device suites on real GPUs through Modal, one container per architecture.

  python tools/modal_device_check.py --dry-run          # the plan and the price, no account, no GPU
  modal run tools/modal_device_check.py                 # same plan, stops before spending
  modal run tools/modal_device_check.py --confirm       # seven containers, then the report
  modal run tools/modal_device_check.py --confirm --only sm_100,sm_120 --timeout 600
  python tools/modal_device_check.py --dry-run --skip sm_120 --run-seconds 60

Each container compiles exp_smoke (47 float32 functions, arity 1 to 3), harness_selfcheck
(pair, triple and typed), fp64_smoke, fp64_selfcheck (the typed fp64 fixture with its
mutation control) and ftz_check (golden sample, every float32 subnormal, eight
two-argument blocks, five typed outputs and the fma ternary grid) with
`-arch=sm_XX -cudart=static`, runs them
against data/reference and data/reference64 as tests/device/run.sh does, and prints the GPU,
the compute capability, the driver, the `total: ... parity comparisons` line and PASS/FAIL per
suite. A run also writes data/modal-device-check.json (every line, every second, the cost) and
data/modal-device-check.md (the table to paste into docs/portability.md, one row per
architecture, the raw lines as evidence). The pass never costs more than --max-usd: the
container timeout is cut to fit it.
"""

import argparse
import os
import re
import subprocess
import sys
import time

try:  # the plan and its price are plain Python: a dry run works without the client
    import modal
except ModuleNotFoundError:
    modal = None


# One entry per architecture: (compute capability, GPU string Modal accepts, $ per GPU-second).
# Prices from modal.com/pricing on 2026-12-11; the RTX PRO 6000 is the only sm_120 card there.
GPUS = (
    (75, "T4", 0.000150),
    (80, "A100-40GB", 0.000608),
    (86, "A10", 0.000275),
    (89, "L4", 0.000206),
    (90, "H100", 0.001192),
    (100, "B200", 0.002081),
    (120, "RTX-PRO-6000", 0.000942),
)

# Modal bills the container, not just the kernel: CPU per physical core and memory per GiB.
# MEMORY_GIB is what the estimate assumes the container allocates; it is not a request.
CPU_PER_CORE_SECOND = 0.0000131
MEMORY_PER_GIB_SECOND = 0.00000222
CORES = 1.0
MEMORY_GIB = 4

# Image: nvcc 12.8 is the toolkit the Linux sm_100/sm_120 measurement used, and it still takes
# sm_75, so one image covers every architecture in GPUS (12.4 cannot reach sm_100). The suites are
# compiled inside this same container, because a binary built on the dev machine (glibc 2.43) does
# not load on any Modal base (2.39 at best): an older sysroot costs more than the 16 s of nvcc.
IMAGE_REF = "nvidia/cuda:12.8.1-devel-ubuntu24.04"
REPO_REMOTE = "/repo"
BUILD_DIR = "/tmp/ulpgrad-device"

# Seconds a container is alive, worst case. COMPILE is measured (8-25 s for the suites on
# the 34-function tree); RUN is the one assumption and deliberately above the expected 20-40 s:
# see --run-seconds. STARTUP_SECONDS is the plan's assumption only: cost_usd is the measured
# body, and the invoice adds the startup it cannot see (on 2026-12-17: 13 s per container in
# the first pass, 1 to 3 s in the second).
STARTUP_SECONDS = 30.0
COMPILE_SECONDS = 20.0
RUN_SECONDS = 40.0
SCALEDOWN_SECONDS = 2.0

# Per-step ceilings inside the container, so a hung suite reports instead of eating the budget.
COMPILE_TIMEOUT = 180.0
RUN_TIMEOUT = 240.0

# The budget the run must not pass, in USD of GPU, CPU and memory. The per-container timeout is
# derived from it, so the worst case (every container hitting its timeout) stays under it.
MAX_USD = 0.50
# Seconds a container may spend starting: the image pull is paid and is not part of the body
# timeout, and a 5.2 GB image on a cold host needs more than a compile does.
STARTUP_TIMEOUT = 240

# What tests/device/run.sh compiles the host half with: the pair the parity claim is about.
HOST_FLAGS = ("-O3", "-march=native", "-ffp-contract=off")

REPO_LOCAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOTAL_RE = re.compile(r"total: (\d+) parity comparisons")
BOUND_RE = re.compile(r"\|\s+(\d+) bound comparisons")
CC_RE = re.compile(r"sm_(\d+)")


# --- the plan ---------------------------------------------------------------------------------


def _normalise(text):
    """`sm_90`, `90`, `H100` and `h100` all have to name the same entry, so compare without punctuation."""
    return text.strip().lower().replace("sm_", "").replace("sm-", "").replace("-", "").replace("_", "")


def _requested(wanted, spec):
    """One --only/--skip list against one entry: the arch number or the GPU name, either spelling."""
    keys = {_normalise(spec["arch"]), _normalise(spec["gpu"])}
    return any(_normalise(word) in keys for word in wanted.split(",") if word.strip())


def plan(only="", skip=""):
    """The architectures this run touches, filtered by --only/--skip."""
    specs = [{"cc": cc, "arch": f"sm_{cc}", "gpu": gpu, "price": price} for cc, gpu, price in GPUS]
    if only:
        specs = [spec for spec in specs if _requested(only, spec)]
    if skip:
        specs = [spec for spec in specs if not _requested(skip, spec)]
    return specs


def _suite_commands(spec):
    """The nvcc invocations and the four runs, in order: one owner for the container and the plan.

    `spec['arch']` may be a placeholder in the dry run; paths are the container's, not this host's.
    """
    arch = f"-arch={spec['arch']}"
    base = [arch, "-std=c++17", "-O2", f"-I{REPO_REMOTE}/include", f"-I{REPO_REMOTE}/tools",
            "-cudart=static"]
    host = []
    for flag in HOST_FLAGS:
        host += ["-Xcompiler", flag]
    where = f"{REPO_REMOTE}/tests/device"
    compile_steps = [
        ("exp_smoke", base + host + ["-o", f"{BUILD_DIR}/exp_smoke", f"{where}/exp_smoke.cu"]),
        ("harness_selfcheck", base + host + ["-o", f"{BUILD_DIR}/harness_selfcheck",
                                             f"{where}/harness_selfcheck.cu"]),
        ("fp64_smoke", base + host + ["-o", f"{BUILD_DIR}/fp64_smoke", f"{where}/fp64_smoke.cu"]),
        ("fp64_selfcheck", base + host + ["-o", f"{BUILD_DIR}/fp64_selfcheck",
                                          f"{where}/fp64_selfcheck.cu"]),
        # Two device translation units, one flag apart, plus the host main: run.sh --ftz, one process.
        ("ftz_off", base + host + ["-ftz=false", "-c", f"{where}/ftz_off.cu",
                                   "-o", f"{BUILD_DIR}/ftz_off.o"]),
        ("ftz_on", base + host + ["-ftz=true", "-c", f"{where}/ftz_on.cu",
                                  "-o", f"{BUILD_DIR}/ftz_on.o"]),
        ("ftz_main", base + host + ["-c", f"{where}/ftz_check.cu", "-o", f"{BUILD_DIR}/ftz_check.o"]),
        ("ftz_link", [arch, "-cudart=static", "-o", f"{BUILD_DIR}/ftz_check",
                      f"{BUILD_DIR}/ftz_off.o", f"{BUILD_DIR}/ftz_on.o", f"{BUILD_DIR}/ftz_check.o"]),
    ]
    # Same order and same arguments as run.sh; --ftz is its second invocation, folded in here.
    run_steps = [
        ("exp_smoke", [f"{BUILD_DIR}/exp_smoke", f"{REPO_REMOTE}/data/reference"]),
        ("harness_selfcheck", [f"{BUILD_DIR}/harness_selfcheck", f"{REPO_REMOTE}/tests/data"]),
        ("fp64_smoke", [f"{BUILD_DIR}/fp64_smoke", f"{REPO_REMOTE}/data/reference64"]),
        ("fp64_selfcheck", [f"{BUILD_DIR}/fp64_selfcheck", f"{REPO_REMOTE}/tests/data"]),
        ("ftz_check", [f"{BUILD_DIR}/ftz_check", f"{REPO_REMOTE}/data/reference"]),
    ]
    return compile_steps, run_steps


def print_steps(spec):
    """What one container actually executes, so a plan is reviewable before it is paid for."""
    compile_steps, run_steps = _suite_commands(spec)
    print(f"  per container ({spec['arch']}): {len(compile_steps)} nvcc invocations, "
          f"then {len(run_steps)} programs")
    for _, arguments in compile_steps:
        print(f"    nvcc {' '.join(arguments)}")
    for _, arguments in run_steps:
        print(f"    {' '.join(arguments)}")


def estimate(spec, compile_seconds=COMPILE_SECONDS, run_seconds=RUN_SECONDS,
             startup_seconds=STARTUP_SECONDS):
    """Seconds the container is billed for and the three parts of the bill."""
    seconds = startup_seconds + compile_seconds + run_seconds + SCALEDOWN_SECONDS
    gpu = seconds * spec["price"]
    cpu = seconds * CORES * CPU_PER_CORE_SECOND
    memory = seconds * MEMORY_GIB * MEMORY_PER_GIB_SECOND
    return {"seconds": seconds, "gpu": gpu, "cpu": cpu, "memory": memory, "total": gpu + memory + cpu}


def spent(spec, seconds):
    """The bill for `seconds` of one container on this GPU, the three parts apart."""
    gpu = seconds * spec["price"]
    cpu = seconds * CORES * CPU_PER_CORE_SECOND
    memory = seconds * MEMORY_GIB * MEMORY_PER_GIB_SECOND
    return {"seconds": seconds, "gpu": gpu, "cpu": cpu, "memory": memory, "total": gpu + cpu + memory}


def budget_timeout(specs, max_usd):
    """The body timeout that keeps the worst case (every container timing out) inside the budget.

    A container that hits its timeout still costs, so the ceiling is per container and uniform: the
    sum over the selected architectures of timeout * price must not pass max_usd. Returns 0 when the
    budget cannot buy a usable run at all.
    """
    rate = sum(spec["price"] + CORES * CPU_PER_CORE_SECOND + MEMORY_GIB * MEMORY_PER_GIB_SECOND
               for spec in specs)
    return int(max_usd / rate) if rate > 0 else 0


def budget_line(specs, max_usd, requested):
    """The timeout actually used, and what the pass costs if every container hits it."""
    ceiling = budget_timeout(specs, max_usd)
    effective = min(requested, ceiling)
    worst = sum(spent(spec, effective)["total"] for spec in specs)
    return ceiling, effective, worst


def print_plan(specs, timeout, compile_seconds, run_seconds, startup_seconds=STARTUP_SECONDS,
               max_usd=None):
    """The plan and its worst-case price, without touching a GPU."""
    ceiling, effective, worst = budget_line(specs, max_usd, timeout) if max_usd else (0, timeout, None)
    print("ulpgrad device suites on Modal")
    print(f"  image    {IMAGE_REF}, nvcc 12.8, built once on CPU and cached")
    print(f"  repo     {REPO_LOCAL} mounted read-only at {REPO_REMOTE}, built in {BUILD_DIR}")
    print(f"  budget   Modal timeout {effective} s per container, the container stops itself at "
          f"{int(effective - 10)} s")
    if max_usd:
        print(f"  cap      {max_usd:.2f} USD: worst case {worst:.3f} USD if every container times "
              f"out, ceiling {ceiling} s per container")
    print(f"  assume   startup {startup_seconds:.0f} s, compile {compile_seconds:.0f} s, "
          f"run {run_seconds:.0f} s, scaledown {SCALEDOWN_SECONDS:.0f} s")
    print()
    header = (f"{'arch':6}  {'gpu':14}  {'$/gpu-s':>9}  {'start':>5}  {'build':>5}  {'run':>4}  "
              f"{'cont s':>6}  {'gpu $':>8}  {'cpu $':>8}  {'mem $':>8}  {'total $':>9}")
    print(header)
    print("-" * len(header))
    totals = {"seconds": 0.0, "gpu": 0.0, "cpu": 0.0, "memory": 0.0, "total": 0.0}
    for spec in specs:
        cost = estimate(spec, compile_seconds, run_seconds, startup_seconds)
        for key in totals:
            totals[key] += cost[key]
        print(f"{spec['arch']:6}  {spec['gpu']:14}  {spec['price']:9.6f}  {startup_seconds:5.0f}  "
              f"{compile_seconds:5.0f}  {run_seconds:4.0f}  {cost['seconds']:6.0f}  "
              f"{cost['gpu']:8.4f}  {cost['cpu']:8.4f}  {cost['memory']:8.4f}  {cost['total']:9.4f}")
    print("-" * len(header))
    count = len(specs)
    label = f"{count} container{'' if count == 1 else 's'}"
    print(f"{'total':6}  {label:14}  {'':9}  {'':5}  {'':5}  {'':4}  "
          f"{totals['seconds']:6.0f}  {totals['gpu']:8.4f}  {totals['cpu']:8.4f}  "
          f"{totals['memory']:8.4f}  {totals['total']:9.4f}")
    print()
    wall = (max((estimate(spec, compile_seconds, run_seconds, startup_seconds)["seconds"]
                 for spec in specs), default=0.0))
    print(f"Worst case {totals['total']:.2f} USD of GPU, CPU and memory for the whole pass: "
          f"{totals['seconds']:.0f} container-seconds billed, about {wall:.0f} s of wall clock "
          f"with one container per architecture in parallel.")
    print("The image build is CPU only (about 30 s, 0.0004 USD) and cached: only the first pass pays it.")
    cold = sum(60.0 * (spec["price"] + CORES * CPU_PER_CORE_SECOND
                       + MEMORY_GIB * MEMORY_PER_GIB_SECOND) for spec in specs)
    print(f"A cold 5.2 GB image is pulled while the container starts: add up to {cold:.2f} USD if the "
          f"host has never seen it, once.")
    print()
    print("What each container runs; the architecture in -arch is the only part that changes:")
    print_steps(dict(specs[0], arch="sm_XX"))


# --- the container ----------------------------------------------------------------------------


def _run(command, timeout, budget_end):
    """One subprocess with its own ceiling and the run's overall ceiling, both in seconds."""
    left = budget_end - time.monotonic()
    if left <= 1.0:
        return {"command": " ".join(command), "rc": None, "output": "",
                "seconds": 0.0, "error": "the container budget ran out before this step"}
    start = time.monotonic()
    try:
        done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=min(timeout, left))
        rc, output, error = done.returncode, done.stdout, None
    except subprocess.TimeoutExpired as expired:
        rc = None
        output = (expired.output or "") if isinstance(expired.output, str) else ""
        error = f"timeout after {min(timeout, left):.0f} s"
    except OSError as problem:
        rc, output, error = None, "", f"{type(problem).__name__}: {problem}"
    return {"command": " ".join(command), "rc": rc, "output": output,
            "seconds": time.monotonic() - start, "error": error}


def _keys(output):
    """The lines a document may quote, and the two counts in them."""
    found = {"device": None, "total": None, "verdict": None, "totals": None,
             "parity": None, "bound": None}
    for line in output.splitlines():
        text = line.strip()
        if text.startswith("device: "):
            found["device"] = text[len("device: "):]
        elif text.startswith("total: "):
            found["total"] = text
            match = TOTAL_RE.match(text)
            if match:
                found["parity"] = int(match.group(1))
            match = BOUND_RE.search(text)
            if match:
                found["bound"] = int(match.group(1))
        elif text.startswith(("PASS: ", "FAIL: ")):
            found["verdict"] = text
        elif text.startswith("Totals: "):
            found["totals"] = text
    return found


def _identity():
    """GPU name, compute capability and driver, from the driver and from the runtime."""
    asked = ["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"]
    step = _run(asked, 30.0, time.monotonic() + 60.0)
    if step["rc"] == 0 and step["output"].strip():
        fields = [field.strip() for field in step["output"].strip().splitlines()[0].split(",")]
        return {"name": fields[0] if fields else "?", "compute_cap": fields[1] if len(fields) > 1 else "?",
                "driver": fields[2] if len(fields) > 2 else "?", "source": "nvidia-smi", "raw": None}
    # Older nvidia-smi has no compute_cap column; the runtime reports it, so keep the name only.
    step = _run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                30.0, time.monotonic() + 60.0)
    if step["rc"] == 0 and step["output"].strip():
        fields = [field.strip() for field in step["output"].strip().splitlines()[0].split(",")]
        return {"name": fields[0] if fields else "?", "compute_cap": "?", "driver": fields[-1] if fields else "?",
                "source": "nvidia-smi (no compute_cap)", "raw": None}
    return {"name": "?", "compute_cap": "?", "driver": "?", "source": "nvidia-smi unavailable",
            "raw": step["error"] or step["output"][-400:]}


def _compile(spec, budget_end):
    """The seven nvcc steps, built by the container that runs them: run.sh's flags, per arch."""
    os.makedirs(BUILD_DIR, exist_ok=True)
    built = {}
    for name, arguments in _suite_commands(spec)[0]:
        built[name] = _run(["nvcc"] + arguments, COMPILE_TIMEOUT, budget_end)
        if built[name]["rc"] != 0:
            return built, name
    return built, None


def check_architecture(spec, timeout=900):
    """Compile and run the device suites on one GPU. Returns a report, never raises on a FAIL."""
    started = time.monotonic()
    budget_end = started + timeout - 10.0
    report = {"arch": spec["arch"], "gpu": spec["gpu"], "price": spec["price"],
              "identity": _identity(), "compile": {}, "suites": [], "error": None}
    if report["identity"]["compute_cap"] not in ("?", ""):
        seen = CC_RE.search(f"sm_{report['identity']['compute_cap']}".replace(".", ""))
        if seen and int(seen.group(1)) != spec["cc"]:
            report["error"] = (f"the card reports compute capability "
                               f"{report['identity']['compute_cap']}, not {spec['cc']}")

    built, broken = _compile(spec, budget_end)
    report["compile"] = {name: {"rc": step["rc"], "seconds": round(step["seconds"], 1),
                                "error": step["error"]} for name, step in built.items()}
    report["compile_seconds"] = round(sum(step["seconds"] for step in built.values()), 1)
    if broken:
        report["error"] = report["error"] or f"compile failed at {broken}"
        report["compile"]["tail"] = built[broken]["output"][-2000:]
        report["seconds"] = round(time.monotonic() - started, 1)
        report["cost"] = spent(spec, report["seconds"])
        return report

    # The four programs, in run.sh's order, each with its reference directory.
    report["run_seconds"] = 0.0
    for name, arguments in _suite_commands(spec)[1]:
        step = _run(arguments, RUN_TIMEOUT, budget_end)
        entry = {"name": name, "rc": step["rc"], "seconds": round(step["seconds"], 1),
                 "error": step["error"]}
        entry.update(_keys(step["output"]))
        if step["rc"] == 77:
            entry["state"] = "SKIPPED"
        elif step["rc"] == 0:
            entry["state"] = "PASS"
        else:
            entry["state"] = "FAIL"
            entry["tail"] = step["output"][-2000:]
        if entry["state"] == "PASS" and entry["verdict"] and entry["verdict"].startswith("FAIL"):
            entry["state"] = "FAIL"
            entry["tail"] = step["output"][-2000:]
        print(f"  {name:17} rc={step['rc']} {entry['state']} {entry['seconds']:.1f} s")
        if entry.get("total"):
            print(f"    {entry['total']}")
        if entry.get("verdict"):
            print(f"    {entry['verdict']}")
        report["run_seconds"] = round(report["run_seconds"] + step["seconds"], 1)
        report["suites"].append(entry)

    report["identity"]["runtime_line"] = next((suite["device"] for suite in report["suites"]
                                               if suite.get("device")), None)
    report["seconds"] = round(time.monotonic() - started, 1)
    report["cost"] = spent(spec, report["seconds"])
    if not report["error"] and all(suite["state"] != "PASS" for suite in report["suites"]):
        report["error"] = "no suite passed"
    return report


def markdown_table(reports, commit=None):
    """The compact table to paste into docs/portability.md: one row per architecture."""
    stamp = time.strftime("%Y-%m-%d", time.gmtime())
    head = f"Modal, image {IMAGE_REF} (nvcc 12.8), host half built with {' '.join(HOST_FLAGS)}"
    if commit:
        head += f", ulpgrad {commit}"
    lines = [head + f", run of {stamp}.", "",
             "| arch | GPU | driver | suites | parity comparisons | bound comparisons | container s |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for report in reports:
        identity = report.get("identity") or {}
        suites = report.get("suites", [])
        passed = sum(1 for suite in suites if suite.get("state") == "PASS")
        state = f"{passed}/{len(suites)} PASS" if suites else (report.get("error") or "no run")
        parity = next((suite.get("parity") for suite in suites if suite.get("parity")), None)
        bound = next((suite.get("bound") for suite in suites if suite.get("bound")), None)
        name = identity.get("name") or report.get("gpu", "?")
        lines.append(f"| {report['arch']} | {name} | {identity.get('driver', '?')} | {state} | "
                     f"{f'{parity:,}' if parity is not None else '?'} | "
                     f"{f'{bound:,}' if bound is not None else '?'} | {report.get('seconds', '?')} |")
    return "\n".join(lines)


def write_results(reports, commit, max_usd, json_path, md_path):
    """The JSON the repository keeps untracked, and the Markdown table for docs/portability.md."""
    import json

    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    payload = {
        "date": stamp,
        "commit": commit,
        "image": IMAGE_REF,
        "host_flags": " ".join(HOST_FLAGS),
        "arch": "one container per architecture",
        "budget_usd": max_usd,
        "assumed_startup_seconds": None,
        "cost_note": ("cost_usd is the measured container body (container_seconds) times the GPU, "
                      "CPU and memory rate; the invoice also bills the container startup, which "
                      "happens before the body the container can time (2026-12-17: about 13 s per "
                      "container in the first pass, 1 to 3 s in the second)"),
        "architectures": [],
        "cost_usd": {},
        "markdown": None,
    }
    total = {"seconds": 0.0, "gpu": 0.0, "cpu": 0.0, "memory": 0.0, "total": 0.0}
    for report in reports:
        identity = report.get("identity") or {}
        suites = report.get("suites", [])
        cost = report.get("cost") or {}
        for key in total:
            total[key] += cost.get(key, 0.0)
        payload["architectures"].append({
            "arch": report["arch"],
            "gpu_requested": report["gpu"],
            "gpu": identity.get("name"),
            "compute_capability": identity.get("compute_cap"),
            "driver": identity.get("driver"),
            "runtime_line": identity.get("runtime_line"),
            "compile_seconds": report.get("compile_seconds"),
            "run_seconds": report.get("run_seconds"),
            "container_seconds": report.get("seconds"),
            "suites": [{key: suite.get(key) for key in
                        ("name", "state", "rc", "seconds", "total", "parity", "bound", "verdict",
                         "totals", "device", "error", "tail")}
                       for suite in suites],
            "parity_comparisons": next((suite.get("parity") for suite in suites if suite.get("parity")), None),
            "bound_comparisons": next((suite.get("bound") for suite in suites if suite.get("bound")), None),
            "compile": report.get("compile"),
            "error": report.get("error"),
            "cost_usd": cost or None,
        })
    table = markdown_table(reports, commit)
    payload["cost_usd"] = {"total": total["total"], "gpu": total["gpu"], "cpu": total["cpu"],
                           "memory": total["memory"], "seconds": total["seconds"]}
    payload["markdown"] = table
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write(table + "\n")
    return payload


def report_block(reports):
    """The block that goes into docs/portability.md: a row per architecture, then the evidence."""
    lines = [f"Modal, image {IMAGE_REF}, nvcc 12.8: host half built with "
             f"{' '.join(HOST_FLAGS)} on the container's gcc, device per -arch.",
             "",
             "| arch | GPU | CC | driver | suites | parity comparisons | container s |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for report in reports:
        identity = report.get("identity") or {}
        suites = report.get("suites", [])
        passed = sum(1 for suite in suites if suite.get("state") == "PASS")
        parity = next((suite.get("parity") for suite in suites if suite.get("parity")), None)
        state = f"{passed}/{len(suites)} PASS" if suites else (report.get("error") or "no run")
        lines.append(f"| {report['arch']} | {identity.get('name', '?')} | "
                     f"{identity.get('compute_cap', '?')} | {identity.get('driver', '?')} | {state} | "
                     f"{parity if parity is not None else '?'} | {report.get('seconds', '?')} |")
    lines.append("")
    for report in reports:
        lines.append(f"== {report['arch']} {report['gpu']} -- {report.get('error') or 'all suites PASS'}")
        if report.get("identity", {}).get("runtime_line"):
            lines.append(f"   {report['identity']['runtime_line']}")
        tail = (report.get("compile") or {}).get("tail")
        if tail:
            lines.append("   the compiler said, last lines:")
            for line in tail.strip().splitlines()[-12:]:
                lines.append(f"     {line}")
        for suite in report.get("suites", []):
            for key in ("total", "verdict", "totals", "error"):
                if suite.get(key):
                    lines.append(f"   {suite['name']}: {suite[key]}")
    return "\n".join(lines)


def _git_short(args, timeout=10):
    """One git question; None when git is missing or says no."""
    try:
        done = subprocess.run(["git"] + args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    return done.stdout.strip() or None


def _commit():
    """The commit this pass measured, so the row it writes names the tree it verified.

    A worktree checked out on Windows carries a Windows gitdir in its .git file, which a WSL git
    cannot follow: rewrite that one path and ask the same question through --git-dir.
    """
    short = _git_short(["-C", REPO_LOCAL, "rev-parse", "--short=12", "HEAD"])
    if short:
        return short
    try:
        with open(os.path.join(REPO_LOCAL, ".git"), encoding="utf-8") as handle:
            line = handle.readline().strip()
        gitdir = line[len("gitdir: "):] if line.startswith("gitdir: ") else ""
        if len(gitdir) > 3 and gitdir[0].isalpha() and gitdir[1] == ":" and gitdir[2] in "/\\":
            gitdir = "/mnt/" + gitdir[0].lower() + "/" + gitdir[3:].replace("\\", "/")
        if gitdir:
            return _git_short(["--git-dir", gitdir, "rev-parse", "--short=12", "HEAD"])
    except OSError:
        pass
    return None


# --- the Modal app ----------------------------------------------------------------------------

if modal is not None:
    app = modal.App("ulpgrad-device-check")

    def _image():
        """The CUDA devel image, with Python for the driver code and the repo mounted read-only."""
        image = modal.Image.from_registry(IMAGE_REF, add_python="3.12")
        # Only what the suites read: the headers, the golden CSVs and the harness. copy=False keeps
        # them a run-time mount, so a run never bakes the checkout into a cached image layer.
        for local in ("include", "tools", "tests/device", "tests/data", "data/reference",
                      "data/reference64"):
            image = image.add_local_dir(os.path.join(REPO_LOCAL, local),
                                        remote_path=f"{REPO_REMOTE}/{local}", copy=False)
        return image

    @app.function(image=_image(), timeout=900, startup_timeout=STARTUP_TIMEOUT, scaledown_window=2,
                  single_use_containers=True)
    def check(spec, timeout=900):
        return check_architecture(spec, timeout)

    @app.local_entrypoint()
    def main(confirm: bool = False, only: str = "", skip: str = "", timeout: int = 900,
             run_seconds: float = RUN_SECONDS, max_usd: float = MAX_USD):
        specs = plan(only, skip)
        if not specs:
            print("nothing selected: --only and --skip left no architecture")
            raise SystemExit(2)
        ceiling, effective, worst = budget_line(specs, max_usd, timeout)
        print_plan(specs, timeout, COMPILE_SECONDS, run_seconds, max_usd=max_usd)
        if not confirm:
            print()
            print("Nothing was started and nothing was spent. Add --confirm to run it:")
            print(f"  modal run tools/modal_device_check.py --confirm --max-usd {max_usd}")
            return
        if effective < 60:
            print()
            print(f"Refusing to start: {max_usd:.2f} USD buys {ceiling} s per container on these "
                  f"{len(specs)} architectures, too little for a 16 s compile and the suites.")
            print("Narrow the pass with --only, or raise --max-usd.")
            raise SystemExit(2)
        # One container per architecture, spawned together: the wall clock is the slowest card,
        # the bill is the sum. A card the workspace cannot get fails on its own, not the pass.
        handles = [(spec, check.with_options(gpu=spec["gpu"], timeout=effective).spawn(spec, effective))
                   for spec in specs]
        reports = []
        for spec, handle in handles:
            try:
                report = handle.get()
            except Exception as problem:  # noqa: BLE001 -- an unavailable GPU is a report line
                report = {"arch": spec["arch"], "gpu": spec["gpu"], "price": spec["price"],
                          "identity": {}, "suites": [], "seconds": 0.0, "cost": None,
                          "error": f"{type(problem).__name__}: {problem}"}
            reports.append(report)
        commit = _commit()
        print()
        print(report_block(reports))
        print()
        payload = write_results(reports, commit, max_usd,
                                os.path.join(REPO_LOCAL, "data", "modal-device-check.json"),
                                os.path.join(REPO_LOCAL, "data", "modal-device-check.md"))
        total = payload["cost_usd"]
        print(markdown_table(reports, commit))
        print()
        print(f"billed, measured body seconds at the GPU, CPU and memory rate: {total['total']:.4f} USD "
              f"(gpu {total['gpu']:.4f}, cpu {total['cpu']:.4f}, memory {total['memory']:.4f}), "
              f"worst case with the {max_usd:.2f} cap {worst:.4f}")
        print("written: data/modal-device-check.json and data/modal-device-check.md")
        if any(report.get("error") or any(suite.get("state") != "PASS" for suite in report.get("suites", []))
               for report in reports):
            raise SystemExit(1)


# --- the dry run ------------------------------------------------------------------------------


def cli(argv):
    parser = argparse.ArgumentParser(
        description="The ulpgrad device suites on Modal. Without --confirm (and always from a "
                    "plain python run) this prints the plan and the price and touches no GPU.")
    # The plain python path never starts a container, so --dry-run is the default here; the flag
    # stays accepted so the documented command is the one that runs.
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan and the price, spend nothing (the default here)")
    parser.add_argument("--only", default="", help="architectures to keep: sm_90, 90, H100")
    parser.add_argument("--skip", default="", help="architectures to drop")
    parser.add_argument("--timeout", type=int, default=900, help="Modal timeout per container, seconds")
    parser.add_argument("--max-usd", type=float, default=MAX_USD,
                        help="the pass must not cost more than this, the timeout is cut to fit")
    parser.add_argument("--run-seconds", type=float, default=RUN_SECONDS,
                        help="the assumed run phase in the estimate; replace it with the measured one")
    parser.add_argument("--compile-seconds", type=float, default=COMPILE_SECONDS,
                        help="the measured compile phase in the estimate")
    args = parser.parse_args(argv)
    specs = plan(args.only, args.skip)
    if not specs:
        print("nothing selected: --only and --skip left no architecture")
        return 2
    print_plan(specs, args.timeout, args.compile_seconds, args.run_seconds, max_usd=args.max_usd)
    ceiling = budget_timeout(specs, args.max_usd)
    if ceiling < 60:
        print()
        print(f"--max-usd {args.max_usd:.2f} buys only {ceiling} s per container on these "
              f"{len(specs)} architectures: the run would refuse to start. Narrow it with --only.")
    print()
    if modal is None:
        print("The Modal client is not installed: this was the plan only. `pip install modal` for the real run.")
    else:
        print("This is the plan only: a plain python run never starts a container. To spend:")
        print("  modal run tools/modal_device_check.py --confirm")
    return 0


if __name__ == "__main__":
    sys.exit(cli(sys.argv[1:]))
