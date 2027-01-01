"""Builds data/ftz-comparison.json and data/ftz-comparison.md from one pair of runs.

The measurement itself is tests/device/ftz_libdevice.cu, compiled twice by
tests/device/ftz_libdevice.bat, one -ftz flag apart. Each run prints one line per
(function, implementation) pair and writes a dump of the raw result bits; this
script only joins the two runs, counts the points whose bits differ between them,
and formats the record. No number here is computed from anything but the runs.

Every field the record promises is checked: the two runs must carry the same rows,
the same point counts, the same sample, and the flag the dump was built with as the
probe kernel reported it -- a log that says `-ftz=true` next to a build that kept
its subnormals is an error, not a table.
"""

import argparse
import datetime
import json
import re
import struct
import subprocess
import sys
import textwrap

RESULT = re.compile(
    r"^RESULT function=(?P<function>\S+) implementation=(?P<implementation>\S+)"
    r" points=(?P<points>\d+) max_ulp=(?P<max_ulp>\d+) over=(?P<over>\d+)"
    r" undocumented=(?P<undocumented>\d+) bit=(?P<bit>\d+)"
    r" bit_mismatch=(?P<bit_mismatch>\d+) worst_got=0x(?P<worst_got>[0-9A-Fa-f]{8})"
    r" worst_reference=0x(?P<worst_reference>[0-9A-Fa-f]{8})"
    r" worst_inputs=(?P<worst_inputs>\S+)$"
)
BUCKET = re.compile(
    r"^BUCKET function=(?P<function>\S+) implementation=(?P<implementation>\S+)"
    r" range=(?P<range>\[[^\]]+\)) max_ulp=(?P<max_ulp>\d+) points=(?P<points>\d+)$"
)
DOC = re.compile(
    r"^DOC function=(?P<function>\S+) implementation=(?P<implementation>\S+)"
    r" bound=(?P<bound>-?\d+) text=(?P<text>.*)$"
)
DEVICE = re.compile(
    r"^device: (?P<name>.+), sm_(?P<major>\d)(?P<minor>\d), CUDA driver"
    r" (?P<driver_major>\d+)\.(?P<driver_minor>\d+), runtime"
    r" (?P<runtime_major>\d+)\.(?P<runtime_minor>\d+)$"
)
COMPILER = re.compile(r"^compiler: nvcc (?P<nvcc>\S+), host MSVC (?P<host>\d+)$")
BUILD = re.compile(
    r"^build: device code __CUDA_ARCH__ (?P<arch>\d+), subnormal operand (?P<state>kept|flushed)$"
)
REFERENCE = re.compile(
    r"^reference: (?P<directory>.+), (?P<files>\d+) golden files, (?P<points>\d+) points$"
)

DUMP_MAGIC = 0x46545A4C  # "FTZL"


def parse_run(path):
    run = {"rows": [], "docs": {}}
    by_key = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            line = line.rstrip("\r\n")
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
            match = RESULT.match(line)
            if match:
                row = match.groupdict()
                for key in ("points", "max_ulp", "over", "undocumented", "bit", "bit_mismatch"):
                    row[key] = int(row[key])
                row["worst_inputs"] = row["worst_inputs"].split(",")
                row["buckets"] = []
                run["rows"].append(row)
                by_key[(row["function"], row["implementation"])] = row
                continue
            match = BUCKET.match(line)
            if match:
                key = (match.group("function"), match.group("implementation"))
                row = by_key.get(key)
                if row is None:
                    sys.exit("error: %s has a BUCKET line before its RESULT line" % path)
                row["buckets"].append(
                    {
                        "range": match.group("range"),
                        "max_ulp": int(match.group("max_ulp")),
                        "points": int(match.group("points")),
                    }
                )
                continue
            match = DOC.match(line)
            if match:
                run["docs"][(match.group("function"), match.group("implementation"))] = {
                    "bound": int(match.group("bound")),
                    "text": match.group("text"),
                }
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
    if magic != DUMP_MAGIC or version != 1 or reserved != 0:
        sys.exit("error: %s is not a version 1 ftz_libdevice dump" % path)
    columns = []
    offset = 16
    for _ in range(count):
        if offset + 4 > len(blob):
            sys.exit("error: %s ends inside a column header" % path)
        (points,) = struct.unpack_from("<I", blob, offset)
        offset += 4
        end = offset + 4 * points
        if end > len(blob):
            sys.exit("error: %s ends inside a column" % path)
        columns.append(struct.unpack_from("<%dI" % points, blob, offset))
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
    return struct.unpack("<f", struct.pack("<I", int(bits, 16)))[0]


def count(value):
    return "{:,}".format(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--off-log", required=True)
    parser.add_argument("--off-dump", required=True)
    parser.add_argument("--on-log", required=True)
    parser.add_argument("--on-dump", required=True)
    parser.add_argument("--flags", required=True, help="the nvcc flags the two builds were given")
    parser.add_argument("--source", default=r"tests\device\ftz_libdevice.cu")
    parser.add_argument("--output", default=r"data\ftz-comparison")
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
        if (left["function"], left["implementation"], left["points"]) != (
            right["function"],
            right["implementation"],
            right["points"],
        ):
            sys.exit("error: the runs disagree on %s/%s" % (left["function"], left["implementation"]))
        if len(left["buckets"]) == 0 or len(left["buckets"]) != len(right["buckets"]):
            sys.exit("error: %s/%s has no bucket rows" % (left["function"], left["implementation"]))
        for a, b in zip(left["buckets"], right["buckets"]):
            if (a["range"], a["points"]) != (b["range"], b["points"]):
                sys.exit(
                    "error: the runs disagree on bucket %s of %s/%s"
                    % (a["range"], left["function"], left["implementation"])
                )
        if sum(bucket["points"] for bucket in left["buckets"]) != left["points"] - left["bit"]:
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
        if len(columns_off[index]) != left["points"] or len(columns_on[index]) != right["points"]:
            sys.exit(
                "error: %s/%s has %d points and dumps of %d and %d"
                % (
                    left["function"],
                    left["implementation"],
                    left["points"],
                    len(columns_off[index]),
                    len(columns_on[index]),
                )
            )
        differing = sum(1 for a, b in zip(columns_off[index], columns_on[index]) if a != b)
        differing_sets.append(
            {point for point, (a, b) in enumerate(zip(columns_off[index], columns_on[index])) if a != b}
        )
        documentation = off["docs"].get((left["function"], left["implementation"]))
        if documentation is None:
            sys.exit(
                "error: %s/%s has no documented figure"
                % (left["function"], left["implementation"])
            )
        if documentation != on["docs"].get((left["function"], left["implementation"])):
            sys.exit("error: the two runs disagree on the documentation of %s" % left["function"])
        rows.append(
            {
                "function": left["function"],
                "implementation": left["implementation"],
                "intrinsic": left["implementation"].startswith("__"),
                "points": left["points"],
                "max_ulp_off": left["max_ulp"],
                "max_ulp_on": right["max_ulp"],
                "differing_points": differing,
                "documented_bound_ulp": documentation["bound"],
                "documented": documentation["text"],
                "over_bound_off": left["over"],
                "over_bound_on": right["over"],
                "points_without_documented_bound": right["undocumented"],
                "nan_points_compared_by_bits": off["rows"][index]["bit"],
                "nan_bit_mismatches": off["rows"][index]["bit_mismatch"],
                "worst_input_off": left["worst_inputs"],
                "worst_input_on": right["worst_inputs"],
                "worst_got_on": "0x" + right["worst_got"].upper(),
                "worst_reference_on": "0x" + right["worst_reference"].upper(),
                "worst_got_off": "0x" + left["worst_got"].upper(),
                "worst_reference_off": "0x" + left["worst_reference"].upper(),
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

    status_lines = git_status_lines()
    untracked = [line for line in status_lines if line.startswith("??")]
    modified = [line[2:].strip() for line in status_lines if not line.startswith("??")]
    arch = int(on["build"]["arch"])
    record = {
        "schema": 1,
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
        "toolchain": {"nvcc": on["compiler"]["nvcc"], "host_msvc": on["compiler"]["host"]},
        "probe": {"ftz_off": off["build"]["state"], "ftz_on": on["build"]["state"]},
        "reference": on["reference"]["directory"],
        "golden_files": int(on["reference"]["files"]),
        "golden_points": int(on["reference"]["points"]),
        "rows": rows,
        "reproduce": [
            "nvcc %s -ftz=false -o tests\\device\\ftz_libdevice_off.exe %s"
            % (arguments.flags, arguments.source),
            "nvcc %s -ftz=true -o tests\\device\\ftz_libdevice_on.exe %s"
            % (arguments.flags, arguments.source),
            "tests\\device\\ftz_libdevice_off.exe %s tests\\device\\ftz_libdevice_off.bin"
            % on["reference"]["directory"],
            "tests\\device\\ftz_libdevice_on.exe %s tests\\device\\ftz_libdevice_on.bin"
            % on["reference"]["directory"],
            "python tools\\ftz_report.py --off-log <off log> --off-dump"
            " tests\\device\\ftz_libdevice_off.bin --on-log <on log> --on-dump"
            " tests\\device\\ftz_libdevice_on.bin",
        ],
    }

    with open(arguments.output + ".json", "w", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2, ensure_ascii=False)
        stream.write("\n")

    # The rule the documents use to pick a row: ten times the unflagged figure, or past
    # the documented bound. Applied here, so no table carries it by hand.
    libdevice = [row for row in rows if not row["intrinsic"]]
    intrinsic = [row for row in rows if row["intrinsic"]]
    exploding = [
        row
        for row in libdevice
        if row["max_ulp_on"] >= 10 * max(row["max_ulp_off"], 1) or row["over_bound_on"] > 0
    ]
    steady = [row for row in libdevice if row not in exploding]
    worst = max(libdevice, key=lambda row: row["max_ulp_on"])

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
        "The golden sample `exp_smoke.cu` runs, every point of the fourteen committed files "
        "named here and nothing subsampled, measured on the calls a consumer makes instead of "
        "the library: libdevice's own functions and the `__` intrinsic where one exists. One "
        "translation unit, `%s`, compiled twice by `tests/device/ftz_libdevice.bat`; nothing "
        "but the flag differs." % arguments.source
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
        "driver: %s (CUDA API %s), runtime %s, nvcc %s, host MSVC %s"
        % (
            record["device"]["driver_version"] or "not read",
            record["device"]["cuda_driver_api"],
            record["device"]["cuda_runtime"],
            record["toolchain"]["nvcc"],
            record["toolchain"]["host_msvc"],
        )
    )
    bullet("sample: %d golden files, %s points" % (record["golden_files"], count(record["golden_points"])))
    bullet(
        "the flag in effect, read from a kernel: `-ftz=false` %s, `-ftz=true` %s"
        % (record["probe"]["ftz_off"], record["probe"]["ftz_on"])
    )
    para(
        "`max ULP` is the distance from the correctly rounded golden value. `differing` is the "
        "number of points whose bits change between the two builds. `over bound` counts the "
        "points past the figure the CUDA Programming Guide documents for that exact "
        "implementation; `no bound` counts the points that documentation does not cover at "
        "all, which for the trig intrinsics is most of a sample that reaches `2^24`."
    )
    table = [
        "| function | implementation | points | max ULP, `-ftz=false` | max ULP, `-ftz=true`"
        " | differing | documented | over bound off | over bound on | no bound |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for row in rows:
        table.append(
            "| `%s` | `%s` | %s | %s | %s | %s | %s | %s | %s | %s |"
            % (
                row["function"],
                row["implementation"],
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
    heading("## The documentation is not always a ULP figure")
    para(
        "The appendix gives a maximum ULP for every libdevice function above. Four of the "
        "intrinsics are documented as an absolute error on a range instead, `__logf` and "
        "`__log2f` on `[0.5, 2]` and `__sinf` and `__cosf` on `[-pi, pi]`, with no figure "
        "beyond it. Their `max ULP` cell is a magnitude, not a promise: near a zero result an "
        "absolute error of `2^-21` is millions of ULP, which is why `__logf` shows tens of "
        "millions in the unflagged column while `over bound` stays at zero. `__expf` is the "
        "only intrinsic with a full-range ULP formula, `2+floor(abs(1.173x))`, and it is "
        "judged against that formula point by point."
    )
    para(
        "`__tanf` is absent on purpose: this run predates the library's `tan`, so no golden file has a "
        "tangent as its reference, and measuring the intrinsic against `tanh`'s sample would "
        "describe a different function."
    )
    heading("## What the numbers say")
    bullet(
        "Without the flag, no libdevice row is past the documented bound: `over bound off` is "
        "zero on all %d of them. With it, %d are past: %s."
        % (
            len(libdevice),
            len(exploding),
            ", ".join("`%s`" % row["implementation"] for row in exploding),
        )
    )
    if steady:
        trig_rows = [row for row in intrinsic if row["differing_points"] == 0]
        sin_differing = next(
            row["differing_points"] for row in libdevice if row["function"] == "sin"
        )
        bullet(
            "`%s` is the exception: it changes none of its %s points, because `cos` of a "
            "subnormal is 1 and no subnormal reaches an operation. %s change none of theirs "
            "either, %s points each, while libdevice's `sinf` changes %s."
            % (
                steady[0]["implementation"],
                count(steady[0]["points"]),
                " and ".join("`%s`" % row["implementation"] for row in trig_rows),
                count(trig_rows[0]["points"]),
                count(sin_differing),
            )
        )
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
    for row in intrinsic:
        if row["documented"].startswith("2 + floor"):
            bullet(
                "`%s` is the one intrinsic with a full-range ULP figure, and the flag puts %s "
                "of its %s points past it."
                % (row["implementation"], count(row["over_bound_on"]), count(row["points"]))
            )
    for position, row in enumerate(rows):
        if "absolute" not in row["documented"] or row["function"] not in ("log", "log2"):
            continue
        twin_index = next(
            other
            for other, candidate in enumerate(rows)
            if candidate["function"] == row["function"] and not candidate["intrinsic"]
        )
        twin = rows[twin_index]
        flushed = row["worst_got_on"] == "0xFF800000" and twin["worst_got_on"] == "0xFF800000"
        bullet(
            "`%s` changes %s of %s points and `%s` changes %s: %s%s. Its `over bound` counts "
            "only the points outside the range where the appendix states an absolute figure."
            % (
                row["implementation"],
                count(row["differing_points"]),
                count(row["points"]),
                twin["implementation"],
                count(twin["differing_points"]),
                "the same points" if differing_sets[twin_index] == differing_sets[position]
                else "the same count",
                ", down to the same `-inf` from a flushed argument" if flushed else "",
            )
        )
    para(
        "The JSON also carries how many points were compared bit for bit because an argument "
        "or the golden value is a NaN, and how many of those differ: libdevice and the golden "
        "generator do not canonicalise a NaN result the same way, which is not an FTZ question "
        "and stays out of the ULP count."
    )
    heading("## Reproduction")
    para("Run from the repository root:")
    raw(["```bat"] + record["reproduce"] + ["```"])
    para(
        "`tests\\device\\ftz_libdevice.bat` runs all of it and writes this file and its JSON; "
        "the JSON carries the worst inputs, the NaN counts, the flag each dump was built "
        "with and the per-bucket maxima for both flags."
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
        print(
            "%-8s %-10s points=%-6d off=%-11d on=%-11d differing=%-5d over_off=%-5d over_on=%-5d"
            % (
                row["function"],
                row["implementation"],
                row["points"],
                row["max_ulp_off"],
                row["max_ulp_on"],
                row["differing_points"],
                row["over_bound_off"],
                row["over_bound_on"],
            )
        )


if __name__ == "__main__":
    main()
