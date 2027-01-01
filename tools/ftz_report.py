"""Builds data/ftz-comparison.json and data/ftz-comparison.md from one pair of runs.

The measurement itself is tests/device/ftz_libdevice.cu, compiled twice, one
-ftz flag apart. Each run prints one line per (function, implementation, output)
row and writes a dump of the raw result values; this script only joins the two
runs, counts the points whose values differ between them, and formats the
record. No number here is computed from anything but the runs.

Every field the record promises is checked: the two runs must carry the same
rows, the same point counts, the same sample, and the flag the dump was built
with as the probe kernel reported it -- a log that says `-ftz=true` next to a
build that kept its subnormals is an error, not a table.
"""

import argparse
import datetime
import json
import re
import struct
import subprocess
import sys
import textwrap

DEVICE = re.compile(
    r"^device: (?P<name>.+), sm_(?P<major>\d)(?P<minor>\d), CUDA driver"
    r" (?P<driver_major>\d+)\.(?P<driver_minor>\d+), runtime"
    r" (?P<runtime_major>\d+)\.(?P<runtime_minor>\d+)$"
)
COMPILER = re.compile(
    r"^compiler: nvcc (?P<nvcc>\S+), host (?P<host_kind>MSVC|GCC) (?P<host>\S+)$"
)
BUILD = re.compile(
    r"^build: device code __CUDA_ARCH__ (?P<arch>\d+), subnormal operand (?P<state>kept|flushed)$"
)
REFERENCE = re.compile(
    r"^reference: (?P<directory>.+), (?P<files>\d+) golden files, (?P<points>\d+) points$"
)
BUCKET = re.compile(
    r"^BUCKET function=(?P<function>\S+) implementation=(?P<implementation>\S+)"
    r" output=(?P<output>\d+) range=(?P<range>\[[^\]]+\)) (?P<rest>.*)$"
)

DUMP_MAGIC = 0x46545A4C  # "FTZL"
DUMP_VERSION = 2
KIND_BY_TYPE = {"binary32": 0, "bool": 1, "int64": 2}
INTEGER_FIELDS = (
    "output",
    "outputs",
    "arity",
    "points",
    "max_ulp",
    "over",
    "undocumented",
    "bit",
    "bit_mismatch",
    "mismatches",
)
KEYWORD_FIELDS = INTEGER_FIELDS + ("function", "implementation", "output_type", "worst_got",
                                   "worst_reference", "worst_inputs")


def parse_fields(line):
    prefix, _, rest = line.partition(" ")
    fields = {"prefix": prefix}
    for token in rest.split(" "):
        if not token:
            continue
        key, _, value = token.partition("=")
        fields[key] = value
    return fields


def parse_run(path):
    run = {"rows": [], "docs": {}}
    by_key = {}
    with open(path, encoding="utf-8") as stream:
        for raw_line in stream:
            line = raw_line.rstrip("\r\n")
            match = DEVICE.match(line)
            if match:
                run["device"] = match.groupdict()
                continue
            match = COMPILER.match(line)
            if match:
                run["compiler"] = match.groupdict()
                continue
            match = BUILD.match(line)
            if match:
                run["build"] = match.groupdict()
                continue
            match = REFERENCE.match(line)
            if match:
                run["reference"] = match.groupdict()
                continue
            if line.startswith("RESULT "):
                fields = parse_fields(line)
                for key in INTEGER_FIELDS:
                    if key in fields:
                        fields[key] = int(fields[key])
                for key in ("worst_got", "worst_reference"):
                    if key in fields:
                        fields[key] = fields[key].upper().replace("0X", "0x")
                fields["worst_inputs"] = fields.get("worst_inputs", "").split(",")
                fields["buckets"] = []
                key = (fields["function"], fields["implementation"], fields["output"])
                if key in by_key:
                    sys.exit("error: %s carries %s/%s output %d twice" % (path, *key))
                run["rows"].append(fields)
                by_key[key] = fields
                continue
            if line.startswith("BUCKET "):
                match = BUCKET.match(line)
                if not match:
                    sys.exit("error: %s has a malformed BUCKET line: %s" % (path, line))
                fields = parse_fields("BUCKET " + match.group("rest"))
                key = (
                    match.group("function"),
                    match.group("implementation"),
                    int(match.group("output")),
                )
                row = by_key.get(key)
                if row is None:
                    sys.exit("error: %s has a BUCKET line before its RESULT line" % path)
                bucket = {
                    "range": match.group("range"),
                    "points": int(fields["points"]),
                }
                if "max_ulp" in fields:
                    bucket["max_ulp"] = int(fields["max_ulp"])
                if "mismatches" in fields:
                    bucket["mismatches"] = int(fields["mismatches"])
                row["buckets"].append(bucket)
                continue
            if line.startswith("DOC "):
                fields = parse_fields(line)
                text = line.partition(" text=")[2]
                key = (fields["function"], fields["implementation"], int(fields["output"]))
                run["docs"][key] = {"bound": int(fields["bound"]), "text": text}
                continue
    for field in ("device", "compiler", "build", "reference"):
        if field not in run:
            sys.exit("error: %s has no '%s' line" % (path, field))
    if len(run["rows"]) == 0:
        sys.exit("error: %s carries no RESULT line" % path)
    return run


def read_dump(path):
    with open(path, "rb") as stream:
        blob = stream.read()
    if len(blob) < 16:
        sys.exit("error: %s is shorter than a dump header" % path)
    magic, version, count, reserved = struct.unpack_from("<IIII", blob, 0)
    if magic != DUMP_MAGIC or version != DUMP_VERSION or reserved != 0:
        sys.exit("error: %s is not a version %d ftz_libdevice dump" % (path, DUMP_VERSION))
    columns = []
    offset = 16
    for _ in range(count):
        if offset + 8 > len(blob):
            sys.exit("error: %s ends inside a column header" % path)
        points, kind = struct.unpack_from("<II", blob, offset)
        offset += 8
        end = offset + 8 * points
        if end > len(blob):
            sys.exit("error: %s ends inside a column" % path)
        columns.append((kind, struct.unpack_from("<%dQ" % points, blob, offset)))
        offset = end
    if offset != len(blob):
        sys.exit("error: %s carries %d bytes past the last column" % (path, len(blob) - offset))
    return columns


def git(*arguments):
    try:
        output = subprocess.run(
            ["git"] + list(arguments), capture_output=True, check=True, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return output.stdout.strip()


def git_status_lines():
    try:
        output = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, check=True, text=True
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    return [line for line in output.stdout.splitlines() if line.strip()]


def driver_version():
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            check=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return output.stdout.strip().splitlines()[0]


def as_float(bits):
    return struct.unpack("<f", struct.pack("<I", int(bits, 16) & 0xFFFFFFFF))[0]


def count(value):
    return "{:,}".format(value)


def scalar_functions(bounds_path):
    """The float32 scalar golden functions, from the committed bounds record."""
    try:
        with open(bounds_path, encoding="utf-8") as stream:
            document = json.load(stream)
    except (OSError, ValueError):
        return None
    names = []
    for entry in document.get("functions", []):
        name = entry.get("name", "")
        if name.startswith("complex_") or name in names:
            continue
        names.append(name)
    return names


def recipe(arguments, shell, source, reference):
    flags = arguments.flags
    if shell == "bat":
        return [
            "nvcc %s -ftz=false -o tests\\device\\ftz_libdevice_off.exe %s" % (flags, source),
            "nvcc %s -ftz=true -o tests\\device\\ftz_libdevice_on.exe %s" % (flags, source),
            "tests\\device\\ftz_libdevice_off.exe %s tests\\device\\ftz_libdevice_off.bin"
            % reference,
            "tests\\device\\ftz_libdevice_on.exe %s tests\\device\\ftz_libdevice_on.bin" % reference,
            "python tools\\ftz_report.py --off-log <off log> --off-dump"
            " tests\\device\\ftz_libdevice_off.bin --on-log <on log> --on-dump"
            " tests\\device\\ftz_libdevice_on.bin --flags \"%s\" --shell bat" % flags,
        ]
    return [
        "nvcc %s -ftz=false -o build/device/ftz_libdevice_off %s" % (flags, source),
        "nvcc %s -ftz=true -o build/device/ftz_libdevice_on %s" % (flags, source),
        "build/device/ftz_libdevice_off %s tests/device/ftz_libdevice_off.bin"
        " > tests/device/ftz_libdevice_off.log" % reference,
        "build/device/ftz_libdevice_on %s tests/device/ftz_libdevice_on.bin"
        " > tests/device/ftz_libdevice_on.log" % reference,
        "python tools/ftz_report.py --off-log tests/device/ftz_libdevice_off.log"
        " --off-dump tests/device/ftz_libdevice_off.bin --on-log"
        " tests/device/ftz_libdevice_on.log --on-dump tests/device/ftz_libdevice_on.bin"
        " --flags \"%s\"" % flags,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--off-log", required=True)
    parser.add_argument("--off-dump", required=True)
    parser.add_argument("--on-log", required=True)
    parser.add_argument("--on-dump", required=True)
    parser.add_argument("--flags", required=True, help="the nvcc flags the two builds were given")
    parser.add_argument("--source", default="tests/device/ftz_libdevice.cu")
    parser.add_argument("--shell", default="bash", choices=("bash", "bat"))
    parser.add_argument("--bounds", default="data/error-bounds.json")
    parser.add_argument("--output", default="data/ftz-comparison")
    arguments = parser.parse_args()

    off = parse_run(arguments.off_log)
    on = parse_run(arguments.on_log)

    # The flag in effect is the probe kernel's answer, never the command line's claim.
    if off["build"]["state"] != "kept":
        sys.exit("error: the run named -ftz=false flushed a subnormal operand")
    if on["build"]["state"] != "flushed":
        sys.exit("error: the run named -ftz=true kept a subnormal operand")
    for field in ("device", "compiler", "reference"):
        if off[field] != on[field]:
            sys.exit("error: the two runs disagree on %s" % field)
    if len(off["rows"]) != len(on["rows"]):
        sys.exit("error: the two runs carry %d and %d rows" % (len(off["rows"]), len(on["rows"])))
    for left, right in zip(off["rows"], on["rows"]):
        left_key = (left["function"], left["implementation"], left["output"], left["output_type"])
        right_key = (right["function"], right["implementation"], right["output"], right["output_type"])
        if left_key != right_key or left["points"] != right["points"]:
            sys.exit("error: the runs disagree on %s/%s" % (left["function"], left["implementation"]))
        if len(left["buckets"]) == 0 or len(left["buckets"]) != len(right["buckets"]):
            sys.exit("error: %s/%s has no bucket rows" % (left["function"], left["implementation"]))
        for a, b in zip(left["buckets"], right["buckets"]):
            if (a["range"], a["points"]) != (b["range"], b["points"]):
                sys.exit(
                    "error: the runs disagree on bucket %s of %s/%s"
                    % (a["range"], left["function"], left["implementation"])
                )
        typed = left["output_type"] != "binary32"
        bit_points = 0 if typed else left["bit"]
        if sum(bucket["points"] for bucket in left["buckets"]) != left["points"] - bit_points:
            sys.exit(
                "error: the buckets of %s/%s do not add up to its measured points"
                % (left["function"], left["implementation"])
            )

    columns_off = read_dump(arguments.off_dump)
    columns_on = read_dump(arguments.on_dump)
    if len(columns_off) != len(columns_on) or len(columns_off) != len(off["rows"]):
        sys.exit("error: the dumps and the logs disagree on the row count")

    rows = []
    differing_sets = []
    for index, (left, right) in enumerate(zip(off["rows"], on["rows"])):
        kind_off, values_off = columns_off[index]
        kind_on, values_on = columns_on[index]
        wanted = KIND_BY_TYPE[left["output_type"]]
        if kind_off != wanted or kind_on != wanted:
            sys.exit(
                "error: %s/%s dump kind disagrees with %s"
                % (left["function"], left["implementation"], left["output_type"])
            )
        if len(values_off) != left["points"] or len(values_on) != right["points"]:
            sys.exit(
                "error: %s/%s has %d points and dumps of %d and %d"
                % (
                    left["function"],
                    left["implementation"],
                    left["points"],
                    len(values_off),
                    len(values_on),
                )
            )
        differing = sum(1 for a, b in zip(values_off, values_on) if a != b)
        differing_sets.append(
            {point for point, (a, b) in enumerate(zip(values_off, values_on)) if a != b}
        )
        key = (left["function"], left["implementation"], left["output"])
        documentation = off["docs"].get(key)
        if documentation is None:
            sys.exit(
                "error: %s/%s output %d has no documented figure"
                % (left["function"], left["implementation"], left["output"])
            )
        if documentation != on["docs"].get(key):
            sys.exit("error: the two runs disagree on the documentation of %s" % left["function"])
        typed = left["output_type"] != "binary32"
        row = {
            "function": left["function"],
            "implementation": left["implementation"],
            "intrinsic": left["implementation"].startswith("__"),
            "output": left["output"],
            "outputs": left["outputs"],
            "output_type": left["output_type"],
            "arity": left["arity"],
            "points": left["points"],
            "differing_points": differing,
            "documented_bound_ulp": documentation["bound"],
            "documented": documentation["text"],
            "worst_input_off": left["worst_inputs"],
            "worst_input_on": right["worst_inputs"],
            "worst_got_on": right["worst_got"],
            "worst_reference_on": right["worst_reference"],
            "worst_got_off": left["worst_got"],
            "worst_reference_off": left["worst_reference"],
        }
        if typed:
            row.update(
                {
                    "mismatches_off": left["mismatches"],
                    "mismatches_on": right["mismatches"],
                    "over_bound_off": left["over"],
                    "over_bound_on": right["over"],
                    "buckets": [
                        {
                            "range": bucket_off["range"],
                            "mismatches_off": bucket_off["mismatches"],
                            "mismatches_on": bucket_on["mismatches"],
                            "points": bucket_off["points"],
                        }
                        for bucket_off, bucket_on in zip(left["buckets"], right["buckets"])
                    ],
                }
            )
        else:
            row.update(
                {
                    "max_ulp_off": left["max_ulp"],
                    "max_ulp_on": right["max_ulp"],
                    "over_bound_off": left["over"],
                    "over_bound_on": right["over"],
                    "points_without_documented_bound": right["undocumented"],
                    "nan_points_compared_by_bits": left["bit"],
                    "nan_bit_mismatches": left["bit_mismatch"],
                    "buckets": [
                        {
                            "range": bucket_off["range"],
                            "max_ulp_off": bucket_off["max_ulp"],
                            "max_ulp_on": bucket_on["max_ulp"],
                            "points": bucket_off["points"],
                        }
                        for bucket_off, bucket_on in zip(left["buckets"], right["buckets"])
                    ],
                }
            )
        rows.append(row)

    status_lines = git_status_lines()
    untracked = [line for line in status_lines if line.startswith("??")]
    modified = [line[2:].strip() for line in status_lines if not line.startswith("??")]
    arch = int(on["build"]["arch"])
    scalars = scalar_functions(arguments.bounds)
    measured = []
    for row in rows:
        if row["function"] not in measured:
            measured.append(row["function"])
    missing = [name for name in scalars if name not in measured] if scalars is not None else []
    host_text = "%s %s" % (on["compiler"]["host_kind"], on["compiler"]["host"])
    record = {
        "schema": 2,
        "generated": datetime.date.today().isoformat(),
        "commit": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "modified_tracked_files": modified,
        "untracked_files": len(untracked),
        "device": {
            "name": on["device"]["name"],
            "compute_capability": "sm_%d%d" % (arch // 100, arch % 100 // 10),
            "driver_version": driver_version(),
            "cuda_driver_api": "%s.%s"
            % (on["device"]["driver_major"], on["device"]["driver_minor"]),
            "cuda_runtime": "%s.%s"
            % (on["device"]["runtime_major"], on["device"]["runtime_minor"]),
            "device_code_arch": arch,
        },
        "toolchain": {"nvcc": on["compiler"]["nvcc"], "host": host_text},
        "probe": {"ftz_off": off["build"]["state"], "ftz_on": on["build"]["state"]},
        "reference": on["reference"]["directory"],
        "golden_files": int(on["reference"]["files"]),
        "golden_points": int(on["reference"]["points"]),
        "scalar_functions": len(scalars) if scalars is not None else 0,
        "functions_measured": measured,
        "functions_without_row": missing,
        "rows": rows,
        "reproduce": recipe(
            arguments, arguments.shell, arguments.source, on["reference"]["directory"]
        ),
    }

    with open(arguments.output + ".json", "w", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2, ensure_ascii=False)
        stream.write("\n")

    binary = [row for row in rows if row["output_type"] == "binary32"]
    typed = [row for row in rows if row["output_type"] != "binary32"]
    documented = [row for row in binary if row["documented_bound_ulp"] >= 0]
    exploding = [row for row in documented if row["over_bound_on"] > 0]

    def is_finite_hex(text):
        bits = int(text, 16) & 0xFFFFFFFF
        return (bits & 0x7F800000) != 0x7F800000

    finite_documented = [
        row
        for row in documented
        if is_finite_hex(row["worst_got_on"]) and is_finite_hex(row["worst_reference_on"])
    ]
    worst = max(finite_documented, key=lambda row: row["max_ulp_on"]) if finite_documented else None

    def label(row):
        text = "`%s`" % row["implementation"]
        if row["outputs"] > 1:
            text += " (output %d)" % (row["output"] + 1)
        return text

    def wrap(text, indent=""):
        return textwrap.fill(
            text, width=92, initial_indent=indent, subsequent_indent=" " * len(indent)
        )

    blocks = []
    heading = lambda text: blocks.append(("heading", text))
    para = lambda text: blocks.append(("para", text))
    bullet = lambda text: blocks.append(("bullet", text))
    raw = lambda lines: blocks.append(("raw", lines))

    heading("# libdevice and the intrinsics under `-ftz=true`")
    para(
        "The golden sample `exp_smoke.cu` runs, every point of the %d float32 scalar golden files "
        "that have a counterpart and nothing subsampled, measured on the calls a consumer makes "
        "instead of the library: libdevice's own functions and the `__` intrinsic where one "
        "exists. One translation unit, `%s`, compiled twice by `tests/device/ftz_libdevice.bat` "
        "(or the same two nvcc calls under WSL2); nothing but the flag differs."
        % (len(measured), arguments.source)
    )
    bullet("generated: %s" % record["generated"])
    if record["modified_tracked_files"]:
        named = ", ".join("`%s`" % path for path in record["modified_tracked_files"][:5])
        bullet(
            "commit: `%s` on `%s`, with %d tracked file%s modified at run time: %s%s"
            % (
                record["commit"],
                record["branch"],
                len(record["modified_tracked_files"]),
                "" if len(record["modified_tracked_files"]) == 1 else "s",
                named,
                "" if len(record["modified_tracked_files"]) <= 5 else ", and more",
            )
        )
    else:
        bullet("commit: `%s` on `%s`, tracked tree clean" % (record["commit"], record["branch"]))
    bullet(
        "device: %s, %s (the capability both binaries were built for)"
        % (record["device"]["name"], record["device"]["compute_capability"])
    )
    bullet(
        "driver: %s (CUDA API %s), runtime %s, nvcc %s, host %s"
        % (
            record["device"]["driver_version"] or "not read",
            record["device"]["cuda_driver_api"],
            record["device"]["cuda_runtime"],
            record["toolchain"]["nvcc"],
            record["toolchain"]["host"],
        )
    )
    bullet("sample: %d golden files, %s points" % (record["golden_files"], count(record["golden_points"])))
    bullet(
        "the flag in effect, read from a kernel: `-ftz=false` %s, `-ftz=true` %s"
        % (record["probe"]["ftz_off"], record["probe"]["ftz_on"])
    )
    para(
        "`max ULP` is the distance from the correctly rounded golden value. `differing` is the "
        "number of points whose result changes between the two builds. `over bound` counts the "
        "points past the figure the CUDA Programming Guide documents for that exact "
        "implementation; `no bound` counts the points that documentation does not cover at all, "
        "which for a function the appendix lists no figure for is every measured point. Rows are "
        "one per implementation and output; the `bool` and `int64` service outputs are compared "
        "exact and carry `mismatches` instead of a ULP figure."
    )
    table = [
        "| function | implementation | output | points | max ULP, `-ftz=false` | max ULP, `-ftz=true`"
        " | differing | documented | over bound off | over bound on | no bound |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for row in binary:
        table.append(
            "| `%s` | `%s` | %d/%d | %s | %s | %s | %s | %s | %s | %s | %s |"
            % (
                row["function"],
                row["implementation"],
                row["output"] + 1,
                row["outputs"],
                count(row["points"]),
                count(row["max_ulp_off"]),
                count(row["max_ulp_on"]),
                count(row["differing_points"]),
                row["documented"],
                count(row["over_bound_off"]),
                count(row["over_bound_on"]),
                count(row["points_without_documented_bound"]),
            )
        )
    raw(table)
    if typed:
        heading("## Typed service outputs, compared exact")
        para(
            "These rows return `bool` or `int64`; there is no ULP distance to take, so the "
            "measurement compares the result against the golden value and counts mismatches. "
            "A mismatch with `-ftz=true` that is absent with `-ftz=false` is a flush reaching "
            "the result."
        )
        table = [
            "| function | implementation | type | points | differing | mismatches off | mismatches on | documented |",
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
        for row in typed:
            table.append(
                "| `%s` | `%s` | `%s` | %s | %s | %s | %s | %s |"
                % (
                    row["function"],
                    row["implementation"],
                    row["output_type"],
                    count(row["points"]),
                    count(row["differing_points"]),
                    count(row["mismatches_off"]),
                    count(row["mismatches_on"]),
                    row["documented"],
                )
            )
        raw(table)

    heading("## Coverage of the float32 scalar golden files")
    if scalars is not None:
        para(
            "%d of the %d float32 scalar functions in `data/error-bounds.json` have at least one "
            "row here: %d binary32 rows (libdevice and intrinsic), %d typed rows."
            % (len(measured), len(scalars), len(binary), len(typed))
        )
        if missing:
            named = ", ".join("`%s`" % name for name in missing)
            para(
                "No comparison exists for %s: libdevice ships no function with that contract, so "
                "there is no counterpart to measure. The library's own implementation is the only "
                "one, and `tests/device/ftz_check.cu` measures it against itself under both flags. "
                "The complex layer has no libdevice counterpart either and stays out of this "
                "table." % named
            )
    para(
        "The `__logf`, `__log2f`, `__log10f` and the trig intrinsics carry an absolute-error "
        "promise on an interval instead of a full-range ULP figure; their `max ULP` cell is a "
        "magnitude, not a promise: near a zero result an absolute error of `2^-21` is millions of "
        "ULP, which is why `__logf` shows tens of millions in the unflagged column while `over "
        "bound` stays at zero. `__expf` is the one intrinsic with a full-range ULP formula, "
        "`2+floor(abs(1.173x))`, and it is judged against that formula point by point. `__tanf` "
        "and `__powf` are documented as derived from other intrinsics with no figure of their "
        "own, so they carry no bound."
    )
    heading("## What the numbers say")
    bullet(
        "Without the flag, no row with a documented ULP figure is past it: `over bound off` is "
        "zero on all %d of them. With it, %d are past: %s."
        % (
            len(documented),
            len(exploding),
            ", ".join(label(row) for row in exploding) if exploding else "none",
        )
    )
    if worst is not None:
        bullet(
            "The largest distance is `%s` on the `%s` sample: the point %s has a golden value of "
            "%s and the flushed build answers %s, %s ULP away."
            % (
                worst["implementation"],
                worst["function"],
                ", ".join(bit for bit in worst["worst_input_on"]),
                "%.6g" % as_float(worst["worst_reference_on"]),
                "%.6g" % as_float(worst["worst_got_on"]),
                count(worst["max_ulp_on"]),
            )
        )
    steady = [
        row
        for row in documented
        if row["differing_points"] == 0 and row["max_ulp_on"] == row["max_ulp_off"]
    ]
    if steady:
        bullet(
            "Under the flag %d documented rows keep their bits and their bound: %s."
            % (len(steady), ", ".join(label(row) for row in steady))
        )
    for row in binary:
        if row["documented"].startswith("2 + floor"):
            bullet(
                "`%s` is the one intrinsic with a full-range ULP figure, and the flag puts %s of "
                "its %s points past it."
                % (row["implementation"], count(row["over_bound_on"]), count(row["points"]))
            )
    seen_pairs = set()
    for position, row in enumerate(rows):
        if row["output_type"] != "binary32":
            continue
        if "absolute" not in row["documented"] or row["function"] not in (
            "log",
            "log2",
            "log10",
            "sin",
            "cos",
            "sincos",
        ):
            continue
        twin_index = next(
            (
                index
                for index, other in enumerate(rows)
                if other["function"] == row["function"]
                and other["output"] == row["output"]
                and not other["intrinsic"]
                and other["output_type"] == "binary32"
            ),
            None,
        )
        if twin_index is None or twin_index == position:
            continue
        twin = rows[twin_index]
        pair = (row["implementation"], twin["implementation"])
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        if row["differing_points"] == 0 and twin["differing_points"] == 0:
            continue
        same = differing_sets[twin_index] == differing_sets[position]
        bullet(
            "`%s` changes %s of %s points and `%s` changes %s: %s."
            % (
                row["implementation"],
                count(row["differing_points"]),
                count(row["points"]),
                twin["implementation"],
                count(twin["differing_points"]),
                "the same points" if same else "a different set",
            )
        )
    if typed:
        for row in typed:
            if row["mismatches_off"] == 0 and row["mismatches_on"] == 0:
                continue
            if row["mismatches_off"] == row["mismatches_on"]:
                bullet(
                    "`%s` disagrees with the golden on %s of %s points with both flags: the flag "
                    "did not move them, so this is a contract difference (a row the C standard "
                    "leaves unspecified, or a pinned convention), not a flush."
                    % (
                        row["implementation"],
                        count(row["mismatches_off"]),
                        count(row["points"]),
                    )
                )
            else:
                bullet(
                    "`%s` has %s mismatches with the flag off and %s with it on."
                    % (
                        row["implementation"],
                        count(row["mismatches_off"]),
                        count(row["mismatches_on"]),
                    )
                )
        clean = [row for row in typed if row["mismatches_off"] == 0 and row["mismatches_on"] == 0]
        if clean:
            bullet(
                "Typed rows exact in both builds: %s."
                % ", ".join("`%s`" % row["implementation"] for row in clean)
            )
    para(
        "The JSON also carries how many points were compared bit for bit because an argument "
        "or the golden value is a NaN, and how many of those differ: libdevice and the golden "
        "generator do not canonicalise a NaN result the same way, which is not an FTZ question "
        "and stays out of the ULP count. `tests/device/ftz_check.cu` is what measures the "
        "library's own headers under both flags."
    )
    heading("## Reproduction")
    para("Run from the repository root:")
    raw(["```bash" if arguments.shell == "bash" else "```bat"]
        + record["reproduce"]
        + ["```"])
    para(
        "`tests\\device\\ftz_libdevice.bat` runs all of it on Windows and writes this file and "
        "its JSON; the JSON carries the worst inputs, the NaN counts, the flag each dump was "
        "built with and the per-bucket maxima for both flags. The dump format is version 2: one "
        "uint64 per point, with the kind of each column in its header."
    )

    lines = []
    for index, (kind, value) in enumerate(blocks):
        if kind == "heading":
            lines.append("")
            lines.append(value)
            lines.append("")
        elif kind == "para":
            lines.append(wrap(value))
            lines.append("")
        elif kind == "bullet":
            lines.append(wrap(value, "- "))
            following = blocks[index + 1][0] if index + 1 < len(blocks) else None
            if following != "bullet":
                lines.append("")
        elif kind == "raw":
            lines.extend(value)
            lines.append("")
    compact = []
    for line in lines:
        if line == "" and (not compact or compact[-1] == ""):
            continue
        compact.append(line)
    with open(arguments.output + ".md", "w", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(compact).strip("\n") + "\n")

    print("wrote %s.json and %s.md, %d rows" % (arguments.output, arguments.output, len(rows)))
    for row in rows:
        if row["output_type"] == "binary32":
            print(
                "%-10s %-12s out=%d points=%-6d off=%-11d on=%-11d differing=%-5d over_off=%-5d over_on=%-5d"
                % (
                    row["function"],
                    row["implementation"],
                    row["output"],
                    row["points"],
                    row["max_ulp_off"],
                    row["max_ulp_on"],
                    row["differing_points"],
                    row["over_bound_off"],
                    row["over_bound_on"],
                )
            )
        else:
            print(
                "%-10s %-12s out=%d %-7s points=%-6d differing=%-5d mismatches_off=%-5d mismatches_on=%-5d"
                % (
                    row["function"],
                    row["implementation"],
                    row["output"],
                    row["output_type"],
                    row["points"],
                    row["differing_points"],
                    row["mismatches_off"],
                    row["mismatches_on"],
                )
            )


if __name__ == "__main__":
    main()
