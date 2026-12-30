#!/usr/bin/env python3
"""Release hygiene: the version, and the numbers the documents quote.

Version: compares the VERSION file, the version CMake derives from it, the tag the
README tells a consumer to fetch, and the newest released heading in CHANGELOG.md.
Then the same idea for the prose: the case count in README.md against the TEST()
macros in tests/, every name in the README's structure tree against the tree
itself, the README's minimal example against examples/minimal.cpp, the call sheet
against examples/all_functions.cpp and its CMake target, and the key numbers
against the artifacts they come from (the float32 and fp64 golden files, the float32
and fp64 measurements, the seven-GPU run); the README's seven-row glance table is
checked against the same artifacts. Last, a guard: no path of this machine in any
tracked file, since the tree ships and the paths do not. Exit 0 when they agree, 1 when one of
them has drifted. No dependencies.

What the number check does not do: it proves the number each artifact produces is
cited somewhere, which catches a re-measurement that leaves the old figure in the
text. It cannot know which number a sentence "meant", so a hand-edited figure
next to a correct one elsewhere is not caught.

Run with no argument for the standalone check; ctest passes PROJECT_VERSION so
the comparison uses the number CMake actually configured with.
"""

import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEMVER = re.compile(r"\d+\.\d+\.\d+")
TEST_CASE = re.compile(r"\bTEST\(")
TEST_SUITE = re.compile(r"ulpgrad_add_test\(")
README_COUNTS = re.compile(r"(\d+)\s+host suites,\s*(\d+)\s+cases")
TREE_ENTRY = re.compile(r"(?:\u251c|\u2514)\u2500\u2500 ")
# The thirteen functions of the FTZ and compiler-parity tables: the trig block and the two
# two-argument files have their own sample, which is why they are not part of the 112,813.
FTZ_FUNCTIONS = (
    "erf", "erfc", "exp", "exp2", "expm1", "gelu_tanh", "log", "log2",
    "log1p", "rsqrt", "sigmoid", "silu", "tanh",
)
# Fragments of this machine's paths. `Desktop` is the folder form, not the vendor string in
# Nsight Compute's install path, which is not personal and is quoted in the M0 report. The
# pieces are assembled so that this file does not contain the patterns: it scans itself.
WIN = "\\"
PERSONAL_PATHS = (
    "Users/" + "Simone",
    "Users" + WIN + "Simone",
    "/home/" + "simone",
    "/mnt/c/" + "Users",
    "Documents/" + "LAVORO",
    "Q-" + "CORP",
    WIN + "Desktop" + WIN,
    "/" + "Desktop" + "/",
)
# Skipped for speed only: the golden CSVs are hex pairs, no path can be in them.
SCAN_SKIP = ("data/reference/", "data/reference64/")
# The README's opening glance table: two-column rows under the `| | |` header.
GLANCE_ROW = re.compile(r"^\| ([^|]+?) \| ([^|]+?) \|$")
GLANCE_LABELS = (
    "`float32` scalar",
    "`float32` complex",
    "`fp64`, opt-in",
    "`alpaka 3` adapter, opt-in",
    "Golden reference",
    "Bound comparisons",
    "Verified on",
)
COMPLEX_OPERATORS = frozenset(("add", "sub", "neg", "mul", "div", "eq", "ne"))
ALPAKA_OP = re.compile(r"^\s*struct\s+\w+::Op<", re.M)
GLANCE_ERROR = "README.md glance table row %s: %s"


def read(name):
    path = ROOT / name
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8", errors="replace")


def fenced_block(text, heading):
    """The first fenced block of a markdown section, its fences removed."""
    lines = text.splitlines()
    try:
        start = lines.index(heading)
    except ValueError:
        return None
    block = []
    inside = False
    for line in lines[start:]:
        if line.lstrip().startswith("```"):
            if inside:
                return block
            inside = True
            continue
        if inside:
            block.append(line.rstrip())
    return None


def doc_pages():
    """README and docs/: every page a reader can quote a number from."""
    pages = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))
    return [(path.name, path.read_text(encoding="utf-8", errors="replace")) for path in pages]


def golden_rows(directory):
    """Points per golden file: a data row is non-blank and does not start with '#'."""
    rows = {}
    for path in sorted((ROOT / directory).glob("*.csv")):
        text = path.read_text(encoding="utf-8", errors="replace")
        rows[path.stem] = sum(
            1 for line in text.splitlines() if line.strip() and not line.startswith("#")
        )
    return rows


def case_count(problems):
    """README: '<n> host suites, <m> cases' against the build and the TEST() macros."""
    readme = read("README.md") or ""
    match = README_COUNTS.search(readme)
    if match is None:
        problems.append("README.md no longer states '<n> host suites, <m> cases'")
        return
    suites, cases = int(match.group(1)), int(match.group(2))
    built = len(TEST_SUITE.findall(read("CMakeLists.txt") or ""))
    found = 0
    for name in sorted(os.listdir(ROOT / "tests")):
        if name.endswith(".cpp"):
            found += len(TEST_CASE.findall(read("tests/" + name) or ""))
    if (suites, cases) != (built, found):
        problems.append(
            "README.md says %d suites and %d cases, the tree builds %d suites and %d TEST() cases"
            % (suites, cases, built, found)
        )
    else:
        print("OK   README suites and cases          %d suites, %d cases" % (suites, cases))


def structure_paths(problems):
    """Every name in the README's repository tree exists in the tree."""
    block = fenced_block(read("README.md") or "", "## Repository structure")
    if block is None:
        problems.append("README.md has no fenced '## Repository structure' tree")
        return
    present = set()
    for _, dirs, files in os.walk(ROOT):
        dirs[:] = [name for name in dirs if name != ".git" and not name.startswith("build")]
        present.update(dirs)
        present.update(files)
    names, missing = [], []
    for line in block:
        if TREE_ENTRY.search(line) is None:
            continue
        for token in line.split("\u2500\u2500 ", 1)[1].split("#", 1)[0].split():
            names.append(token.rstrip("/"))
    for name in names:
        found = (ROOT / name).exists() if "/" in name else name in present
        if not found:
            missing.append(name)
    if missing:
        problems.append(
            "README.md structure cites %d name(s) that are not in the tree: %s"
            % (len(missing), ", ".join(sorted(missing)))
        )
    else:
        print("OK   README structure                 %d names, all present" % len(names))


def minimal_example(problems):
    """The block under '## Minimal example' is examples/minimal.cpp, which CI builds."""
    source = read("examples/minimal.cpp")
    if source is None:
        problems.append("examples/minimal.cpp is missing: the README quotes it and CI builds it")
        return
    block = fenced_block(read("README.md") or "", "## Minimal example")
    if not block:
        problems.append("README.md has no fenced example under '## Minimal example'")
    elif block != [line.rstrip() for line in source.splitlines()]:
        problems.append(
            "README.md's minimal example and examples/minimal.cpp have drifted apart"
        )
    else:
        print("OK   README minimal example           %d lines, examples/minimal.cpp" % len(block))


def all_functions_example(problems):
    """The full call sheet exists, the README names it, and CMake builds it."""
    source = read("examples/all_functions.cpp")
    if source is None:
        problems.append(
            "examples/all_functions.cpp is missing: the README points to it and CI builds it"
        )
        return
    readme = read("README.md") or ""
    cmake = read("CMakeLists.txt") or ""
    target = "add_executable(ulpgrad_example_all_functions examples/all_functions.cpp)"
    if "examples/all_functions.cpp" not in readme:
        problems.append("README.md does not name examples/all_functions.cpp")
    elif target not in cmake:
        problems.append(
            "CMakeLists.txt does not build examples/all_functions.cpp as the call sheet"
        )
    else:
        print(
            "OK   README call sheet                %d lines, examples/all_functions.cpp"
            % len(source.splitlines())
        )


def quoted_numbers(problems):
    """The key numbers a page prints equal the artifact they come from."""
    rows = golden_rows("data/reference")
    rows64 = golden_rows("data/reference64")
    bounds = json.loads(read("data/error-bounds.json") or "{}")
    bounds64 = json.loads(read("data/error-bounds-fp64.json") or "{}")
    device_run = json.loads(read("data/modal-device-check.json") or "{}")
    if not rows or not rows64 or not bounds or not bounds64 or not device_run:
        problems.append("an artifact the quoted numbers come from is missing")
        return
    parity = {
        entry.get("parity_comparisons") for entry in device_run.get("architectures", [])
    } - {None}
    if len(parity) != 1:
        problems.append(
            "data/modal-device-check.json has %d different parity totals, expected one"
            % len(parity)
        )
        return
    union = sum(rows[name] for name in FTZ_FUNCTIONS if name in rows)
    values = (
        ("parity comparisons", parity.pop()),
        ("bound comparisons", sum(function["points"] for function in bounds["functions"])),
        ("golden points", sum(rows.values())),
        ("FTZ sample points", union),
        ("FTZ bit comparisons", len(FTZ_FUNCTIONS) * union),
        ("fp64 golden points", sum(rows64.values())),
        ("fp64 bound comparisons",
         sum(function["points"] for function in bounds64["functions"])),
    )
    pages = doc_pages()
    for label, value in values:
        printed = format(value, ",")
        cited = [name for name, text in pages if printed in text]
        if cited:
            print("OK   %-31s %14s  %s" % (label, printed, cited[0]))
        else:
            problems.append(
                "%s: the artifacts give %s and no page cites that number" % (label, printed)
            )


def glance_table(problems):
    """The README's seven-row glance table equals the artifacts it summarizes."""
    lines = (read("README.md") or "").splitlines()
    rows = {}
    for index, line in enumerate(lines):
        if line.strip() != "| | |":
            continue
        if index + 1 >= len(lines) or lines[index + 1].strip() != "|---|---|":
            continue
        for row in lines[index + 2:]:
            match = GLANCE_ROW.match(row)
            if match is None:
                break
            rows[match.group(1).strip()] = match.group(2).strip()
        break
    missing = [label for label in GLANCE_LABELS if label not in rows]
    if missing:
        problems.append(
            "README.md glance table is missing row(s): %s" % ", ".join(missing)
        )
        return
    rows32 = golden_rows("data/reference")
    rows64 = golden_rows("data/reference64")
    bounds = json.loads(read("data/error-bounds.json") or "{}")
    bounds64 = json.loads(read("data/error-bounds-fp64.json") or "{}")
    device_run = json.loads(read("data/modal-device-check.json") or "{}")
    if not rows32 or not rows64 or not bounds or not bounds64 or not device_run:
        problems.append("an artifact the README glance table comes from is missing")
        return

    def report(detail):
        print("OK   %-31s %s" % ("README glance table", detail))

    def mismatch(label, message):
        problems.append(GLANCE_ERROR % (label, message))

    def check(label, pattern, value, expected, detail):
        match = re.fullmatch(pattern, value)
        if match is None:
            mismatch(label, "cannot parse %r" % value)
            return
        if match.groups() != expected:
            mismatch(
                label,
                "says %s, the artifacts give %s"
                % (" / ".join(match.groups()), " / ".join(expected)),
            )
            return
        report(detail)

    def complex_split(document):
        names = {
            function["name"][len("complex_"):]
            for function in document["functions"]
            if function["name"].startswith("complex_")
        }
        return (
            str(len(names - COMPLEX_OPERATORS)),
            str(len(names & COMPLEX_OPERATORS)),
        )

    scalar_names = {
        function["name"]
        for function in bounds["functions"]
        if not function["name"].startswith("complex_")
    }
    headers = sorted(
        path
        for path in (ROOT / "include/ulpgrad").glob("*.h")
        if path.name not in ("config.h", "tables.h", "complex.h")
    )
    bare = [
        path.name
        for path in headers
        if not any(
            re.search(
                r"\b%s\b" % re.escape(name),
                path.read_text(encoding="utf-8", errors="replace"),
            )
            for name in scalar_names
        )
    ]
    if bare:
        mismatch(
            "`float32` scalar", "no scalar function name in header(s): %s" % ", ".join(bare)
        )
    else:
        check(
            "`float32` scalar",
            r"(\d+) functions, (\d+) headers",
            rows["`float32` scalar"],
            (str(len(scalar_names)), str(len(headers))),
            "`float32` scalar: %s functions, %s headers" % (len(scalar_names), len(headers)),
        )
    fp32_functions, fp32_operators = complex_split(bounds)
    check(
        "`float32` complex",
        r"(\d+) functions and (\d+) operators, `ulpgrad/complex\.h`",
        rows["`float32` complex"],
        (fp32_functions, fp32_operators),
        "`float32` complex: %s functions, %s operators" % (fp32_functions, fp32_operators),
    )
    fp64_scalar = str(
        len({f["name"] for f in bounds64["functions"] if not f["name"].startswith("complex_")})
    )
    fp64_functions, fp64_operators = complex_split(bounds64)
    check(
        "`fp64`, opt-in",
        r"(\d+) scalar functions, (\d+) complex functions, (\d+) operators",
        rows["`fp64`, opt-in"],
        (fp64_scalar, fp64_functions, fp64_operators),
        "`fp64`, opt-in: %s scalar functions, %s complex functions, %s operators"
        % (fp64_scalar, fp64_functions, fp64_operators),
    )
    adapter_dir = ROOT / "include/ulpgrad/alpaka"
    adapter_files = sorted(adapter_dir.glob("math_impl*.h"))
    specialisations = sum(
        len(ALPAKA_OP.findall(path.read_text(encoding="utf-8", errors="replace")))
        for path in adapter_files
    )
    if len(adapter_files) != 6 or not (adapter_dir / "use.h").is_file():
        mismatch(
            "`alpaka 3` adapter, opt-in",
            "%d math_impl*.h headers, use.h %s"
            % (len(adapter_files), "present" if (adapter_dir / "use.h").is_file() else "missing"),
        )
    else:
        check(
            "`alpaka 3` adapter, opt-in",
            r"(\d+) specialisations, six headers plus `use\.h`",
            rows["`alpaka 3` adapter, opt-in"],
            (str(specialisations),),
            "`alpaka 3` adapter, opt-in: %s specialisations, six headers plus `use.h`"
            % specialisations,
        )
    check(
        "Golden reference",
        r"([\d,]+) `float32` points \((\d+) files\) and ([\d,]+) `fp64` points \((\d+) files\)",
        rows["Golden reference"],
        (
            format(sum(rows32.values()), ","),
            str(len(rows32)),
            format(sum(rows64.values()), ","),
            str(len(rows64)),
        ),
        "Golden reference: %s float32 points (%d files), %s fp64 points (%d files)"
        % (format(sum(rows32.values()), ","), len(rows32),
           format(sum(rows64.values()), ","), len(rows64)),
    )
    check(
        "Bound comparisons",
        r"([\d,]+) `float32` and ([\d,]+) `fp64`",
        rows["Bound comparisons"],
        (
            format(sum(f["points"] for f in bounds["functions"]), ","),
            format(sum(f["points"] for f in bounds64["functions"]), ","),
        ),
        "Bound comparisons: %s float32, %s fp64"
        % (
            format(sum(f["points"] for f in bounds["functions"]), ","),
            format(sum(f["points"] for f in bounds64["functions"]), ","),
        ),
    )
    architectures = device_run.get("architectures", [])
    parity = {entry.get("parity_comparisons") for entry in architectures} - {None}
    lowest = highest = None
    if architectures and all(
        re.fullmatch(r"sm_\d+", entry.get("arch", "")) for entry in architectures
    ):
        ordered = sorted(architectures, key=lambda entry: int(entry["arch"].split("_")[1]))
        lowest, highest = ordered[0]["arch"], ordered[-1]["arch"]
    failed = []
    for entry in architectures:
        suites = entry.get("suites") or []
        if not suites:
            failed.append("%s has no suites" % entry.get("arch"))
        for suite in suites:
            if suite.get("state") != "PASS":
                failed.append(
                    "%s/%s state %s" % (entry.get("arch"), suite.get("name"), suite.get("state"))
                )
            total = suite.get("total")
            if total is not None and "0 mismatch" not in total:
                failed.append("%s/%s total %r" % (entry.get("arch"), suite.get("name"), total))
    match = re.fullmatch(
        r"seven GPUs, `(sm_\d+)` to `(sm_\d+)`: ([\d,]+) parity comparisons, 0 mismatch",
        rows["Verified on"],
    )
    if match is None:
        mismatch("Verified on", "cannot parse %r" % rows["Verified on"])
    elif len(architectures) != 7 or len(parity) != 1:
        mismatch(
            "Verified on",
            "artifacts give %d architectures and %d parity totals"
            % (len(architectures), len(parity)),
        )
    elif failed:
        mismatch("Verified on", "not all suites green with 0 mismatch: %s" % "; ".join(failed))
    else:
        parity_value = format(parity.pop(), ",")
        if match.groups() != (lowest, highest, parity_value):
            mismatch(
                "Verified on",
                "says %s, the artifacts give %s"
                % (
                    " / ".join(match.groups()),
                    " / ".join((str(lowest), str(highest), parity_value)),
                ),
            )
        else:
            report(
                "Verified on: 7 GPUs, %s to %s, %s parity comparisons, 0 mismatch"
                % (lowest, highest, parity_value)
            )


def tracked_files():
    """The paths git tracks, split on NUL so a space in a name cannot cut one in two."""
    try:
        result = subprocess.run(("git", "ls-files", "-z"), cwd=str(ROOT), capture_output=True)
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return [name for name in result.stdout.decode("utf-8", "replace").split("\0") if name]


def personal_paths(problems):
    """No path of this machine in a tracked file: the tree ships, the paths do not.

    Reads the working-tree bytes of every tracked path, so a file that is `git add`ed and
    not committed is caught before the commit. data/reference*/ is skipped for speed only:
    those CSVs are hex pairs and hold no path. The machine name is added at run time rather
    than written here, where it would be the leak this check exists to find.
    """
    files = tracked_files()
    if files is None:
        print("SKIP personal paths                  git ls-files is not available")
        return
    host = platform.node().strip()
    patterns = list(PERSONAL_PATHS) + ([host] if len(host) >= 5 else [])
    lowered = [(pattern, pattern.lower()) for pattern in patterns]
    scanned = skipped = 0
    hits = []
    for name in files:
        if name.startswith(SCAN_SKIP):
            skipped += 1
            continue
        try:
            text = (ROOT / name).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        scanned += 1
        low = text.lower()
        if not any(pattern in low for _, pattern in lowered):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            plain = line.lower()
            for pattern, lowered_pattern in lowered:
                if lowered_pattern in plain:
                    hits.append((name, number, pattern))
                    break
    if hits:
        for name, number, pattern in hits[:10]:
            problems.append(
                "personal path in a tracked file: %s:%d matches '%s'" % (name, number, pattern)
            )
        if len(hits) > 10:
            problems.append("... and %d more personal paths in tracked files" % (len(hits) - 10))
    else:
        print(
            "OK   personal paths                  %d files scanned, %d reference CSVs skipped"
            % (scanned, skipped)
        )


def cmake_mechanism(cmake):
    """Check that project() takes its version from VERSION instead of a literal."""
    problems = []
    variable = None
    token = None

    strings = re.search(
        r"file\(\s*STRINGS\s+[^)]*?VERSION[^)]*?(\w+)\s+LIMIT_COUNT", cmake
    )
    if strings is None:
        problems.append("CMakeLists.txt has no file(STRINGS ... VERSION ... LIMIT_COUNT)")
    else:
        variable = strings.group(1)

    project = re.search(r"project\s*\((.*?)\)\s*(?:\n|$)", cmake, re.S)
    if project is None:
        problems.append("CMakeLists.txt has no project() call")
        return token, variable, problems

    match = re.search(r"(?:^|\s)VERSION\s+(\S+)", project.group(1))
    if match is None:
        problems.append("CMakeLists.txt project() has no VERSION argument")
        return token, variable, problems

    token = match.group(1).rstrip(")")
    if variable and token == "${" + variable + "}":
        pass
    elif SEMVER.fullmatch(token):
        problems.append(
            "CMakeLists.txt project() hardcodes VERSION %s instead of reading VERSION" % token
        )
    else:
        problems.append("CMakeLists.txt project() VERSION %s is not a version" % token)
    return token, variable, problems


def main(argv):
    print("release check, %s" % ROOT)
    problems = []

    version_text = read("VERSION")
    if version_text is None:
        print("FAIL VERSION is missing: the file ships and is read by CMakeLists.txt")
        return 1
    version = version_text.strip()
    if SEMVER.fullmatch(version) is None:
        print("FAIL VERSION is %r, not X.Y.Z" % version_text)
        return 1
    print("OK   VERSION                          %s" % version)

    cmake = read("CMakeLists.txt")
    readme = read("README.md")
    changelog = read("CHANGELOG.md")
    for name, text in (
        ("CMakeLists.txt", cmake),
        ("README.md", readme),
        ("CHANGELOG.md", changelog),
    ):
        if text is None:
            print("FAIL %s is missing" % name)
            return 1

    token, variable, cmake_problems = cmake_mechanism(cmake)
    problems.extend(cmake_problems)

    configured = argv[1] if len(argv) > 1 else None
    if configured is None:
        if token is not None and not cmake_problems:
            print("OK   project() VERSION                ${%s} from VERSION" % variable)
        else:
            print("SKIP project() VERSION                run from ctest, or pass PROJECT_VERSION")
    elif configured != version:
        problems.append("CMake PROJECT_VERSION is %s, VERSION is %s" % (configured, version))
    else:
        print("OK   project() VERSION                %s, from VERSION" % configured)

    tags = re.findall(r"GIT_TAG\s+v?(\d+\.\d+\.\d+)", readme)
    if len(tags) != 1:
        problems.append("README.md has %d GIT_TAG versions, expected 1" % len(tags))
    elif tags[0] == version:
        print("OK   README.md GIT_TAG               v%s" % tags[0])
    else:
        problems.append("README.md GIT_TAG v%s, VERSION is %s" % (tags[0], version))

    headings = re.findall(r"(?m)^##\s+\[?(\d+\.\d+\.\d+)\]?", changelog)
    if not headings:
        problems.append("CHANGELOG.md has no released heading")
    elif headings[0] == version:
        print("OK   CHANGELOG.md newest heading     %s" % headings[0])
    else:
        problems.append(
            "CHANGELOG.md newest heading %s, VERSION is %s" % (headings[0], version)
        )

    case_count(problems)
    structure_paths(problems)
    minimal_example(problems)
    all_functions_example(problems)
    quoted_numbers(problems)
    glance_table(problems)
    personal_paths(problems)

    for problem in problems:
        print("FAIL %s" % problem)
    if problems:
        print("%d problem(s): release hygiene." % len(problems))
        return 1
    print("version consistent: %s in VERSION, CMake, README and CHANGELOG." % version)
    print("release consistent: the README counts, its structure and its numbers agree.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
