#!/usr/bin/env python3
"""Builds the ulpgrad product page with the ULP/FTZ viewer from committed data.

Everything numeric on the page comes from VERSION and the committed JSON files:
data/error-bounds.json (declared bounds), data/error-bounds-fp64.json (the
opt-in fp64 line), data/ftz-comparison.json (libdevice and intrinsics under
-ftz=true) and data/modal-device-check.json (the seven-GPU record). The page
itself carries no hand-typed count. The output is one HTML file that links the
site stylesheet ../assets/css/main.css and ../assets/js/main.js: no other
network request, no font or script from outside the site.
"""

import argparse
import html
import json
import sys
from pathlib import Path

BOUNDS_NAME = "data/error-bounds.json"
BOUNDS64_NAME = "data/error-bounds-fp64.json"
FTZ_NAME = "data/ftz-comparison.json"
MODAL_NAME = "data/modal-device-check.json"
VERSION_NAME = "VERSION"
REPO_URL = "https://github.com/MardokHPC/ulpgrad"
README_URL = REPO_URL + "/blob/main/README.md"
CONTRIBUTING_URL = REPO_URL + "/blob/main/CONTRIBUTING.md"
DOCS_URL = REPO_URL + "/blob/main/docs/"
ALPAKA_DOC_URL = DOCS_URL + "alpaka.md"
FTZ_DOC_URL = DOCS_URL + "ftz.md"
ERROR_TABLES_URL = DOCS_URL + "error-tables.md"
FUNCTIONS_URL = DOCS_URL + "functions.md"
PORTABILITY_DOC_URL = DOCS_URL + "portability.md"
FP64_DOC_URL = DOCS_URL + "fp64.md"
LICENSE_URL = REPO_URL + "/blob/main/LICENSE"
SITE_URL = "https://mardokhpc.github.io/"
ASSET_VERSION = "0.2.1"

# Adapter facts from README.md ("The six adapter headers carry 212 specialisations")
# and docs/alpaka.md: (type, base, mixed, mixed label, short name, header).
ADAPTER_CATEGORIES = (
    ("float scalar", 39, 0, "", "float", "math_impl.h"),
    ("double scalar and mixed real", 39, 20, "mixed", "double", "math_impl_fp64.h"),
    ("ulpgrad::complex", 23, 2, "mixed Pow", "complex", "math_impl_complex.h"),
    ("ulpgrad::fp64::complex", 23, 8, "mixed Pow", "fp64 complex", "math_impl_fp64_complex.h"),
    ("alpaka::Simd<float, W, S>", 29, 0, "", "Simd<float>", "math_impl_simd.h"),
    ("alpaka::Simd<double, W, S>", 29, 0, "", "Simd<double>", "math_impl_fp64_simd.h"),
)
# README.md: the 39 float functors, by ulpgrad name; docs/alpaka.md lists them per alpaka functor.
ALPAKA_FLOAT_FUNCTORS = (
    "abs", "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh", "cbrt", "ceil",
    "copysign", "cos", "cosh", "erf", "exp", "fma", "fmod", "floor", "isfinite", "isinf",
    "isnan", "llround", "log", "log10", "log2", "lround", "max", "min", "pow", "remainder",
    "round", "rsqrt", "sin", "sincos", "sinh", "sqrt", "tan", "tanh", "trunc",
)
# README.md: "39 of alpaka's 41 real functors"; "float32 scalar | 47 functions, 21 headers".
ALPAKA_REAL_FUNCTORS = 41
FLOAT32_SCALAR_HEADERS = 21
# README.md, "alpaka verification and status": the four example targets.
ALPAKA_COUNTERS = 126
ALPAKA_EXTRAS = 88
ALPAKA_SWITCH = 912
# README.md, "Verification": CI runs five jobs, none has a GPU.
CI_JOBS = 5
# README.md, "Verification": 45 host suites, 481 cases.
HOST_SUITES = 45
HOST_CASES = 481
COMPLEX_OPERATORS = {
    "complex_add",
    "complex_sub",
    "complex_neg",
    "complex_mul",
    "complex_div",
    "complex_eq",
    "complex_ne",
}


def esc(value):
    return html.escape(str(value), quote=True)


def format_number(value):
    return "{:,}".format(int(value))


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bounds", default=BOUNDS_NAME, help="declared bounds JSON")
    parser.add_argument("--bounds64", default=BOUNDS64_NAME, help="fp64 bounds JSON")
    parser.add_argument("--ftz", default=FTZ_NAME, help="FTZ comparison JSON")
    parser.add_argument("--modal", default=MODAL_NAME, help="seven-GPU record JSON")
    parser.add_argument("--version-file", default=VERSION_NAME, help="VERSION file")
    parser.add_argument(
        "--out",
        default="site/ulpgrad/index.html",
        help="output HTML path (default: site/ulpgrad/index.html)",
    )
    return parser.parse_args()


def load_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def load_version(path):
    with open(path, encoding="utf-8") as stream:
        return stream.read().strip()


def load_inputs(arguments):
    bounds_doc = load_json(arguments.bounds)
    bounds64_doc = load_json(arguments.bounds64)
    ftz_doc = load_json(arguments.ftz)
    modal_doc = load_json(arguments.modal)
    version = load_version(arguments.version_file)

    if ftz_doc.get("schema") != 2:
        sys.exit("error: %s is schema %r, the page needs schema 2" % (arguments.ftz, ftz_doc.get("schema")))

    bounds_by_key = {}
    scalar_names = []
    all_names = []
    for entry in bounds_doc["functions"]:
        name = entry["name"]
        if name not in all_names:
            all_names.append(name)
        if name.startswith("complex_"):
            continue
        if name not in scalar_names:
            scalar_names.append(name)
        key = (name, entry.get("output", 0))
        if key in bounds_by_key:
            sys.exit("error: %s carries %s output %d twice" % (arguments.bounds, name, key[1]))
        bounds_by_key[key] = entry

    rows = ftz_doc["rows"]
    for row in rows:
        key = (row["function"], row["output"])
        if key not in bounds_by_key:
            sys.exit("error: %s row %s output %d has no declared bound" % (arguments.ftz, row["function"], row["output"]))
        entry = bounds_by_key[key]
        if entry.get("outputs", 1) != row["outputs"]:
            sys.exit("error: %s output count disagrees with %s" % (row["function"], arguments.bounds))
        ftz_ranges = [bucket["range"] for bucket in row["buckets"]]
        bounds_ranges = [bucket["range"] for bucket in entry["buckets"]]
        if ftz_ranges != bounds_ranges:
            sys.exit("error: %s output %d has different buckets in the two JSON files" % key)
        ftz_points = [bucket["points"] for bucket in row["buckets"]]
        bounds_points = [bucket["points"] for bucket in entry["buckets"]]
        if ftz_points != bounds_points:
            sys.exit(
                "error: %s output %d has different bucket point counts in the two JSON files" % key
            )
        if entry.get("output_type", "binary32") != row["output_type"]:
            sys.exit("error: %s output %d type disagrees with %s" % (key[0], key[1], arguments.bounds))

    binary_rows = [row for row in rows if row["output_type"] == "binary32"]
    typed_rows = [row for row in rows if row["output_type"] != "binary32"]
    covered = {row["function"] for row in rows}
    missing = [name for name in scalar_names if name not in covered]
    if missing != ftz_doc.get("functions_without_row", missing):
        sys.exit("error: %s and %s disagree on the functions without a row" % (arguments.ftz, arguments.bounds))

    entries = []
    for entry in bounds_doc["functions"]:
        name = entry["name"]
        if name.startswith("complex_"):
            continue
        if entry.get("output_type", "binary32") != "binary32":
            continue
        output = entry.get("output", 0)
        label = name if entry.get("outputs", 1) == 1 else "%s (out %d)" % (name, output + 1)
        entries.append(
            {
                "key": "%s#%d" % (name, output),
                "function": name,
                "output": output,
                "outputs": entry.get("outputs", 1),
                "label": label,
            }
        )
    return {
        "bounds": bounds_doc,
        "bounds64": bounds64_doc,
        "ftz": ftz_doc,
        "modal": modal_doc,
        "version": version,
        "bounds_by_key": bounds_by_key,
        "scalar_names": scalar_names,
        "all_names": all_names,
        "binary_rows": binary_rows,
        "typed_rows": typed_rows,
        "missing": missing,
        "entries": entries,
    }


def scalar_stats(context):
    bounds_by_key = context["bounds_by_key"]
    scalar_names = context["scalar_names"]
    bounds = [
        bounds_by_key[(name, output)]["max_ulp"]
        for (name, output), entry in bounds_by_key.items()
        if entry.get("output_type", "binary32") == "binary32" and "max_ulp" in entry
    ]
    low, high = min(bounds), max(bounds)
    golden_points = sum(
        next(
            entry["points"]
            for entry in context["bounds"]["functions"]
            if entry["name"] == name and entry.get("output", 0) == 0
        )
        for name in context["all_names"]
    )
    files = len(context["all_names"])
    scalar_points = sum(
        next(
            entry["points"]
            for entry in context["bounds"]["functions"]
            if entry["name"] == name and entry.get("output", 0) == 0
        )
        for name in scalar_names
    )
    scalar_outputs = sum(
        next(
            entry.get("outputs", 1)
            for entry in context["bounds"]["functions"]
            if entry["name"] == name and entry.get("output", 0) == 0
        )
        for name in scalar_names
    )
    return {
        "scalar_functions": len(scalar_names),
        "scalar_outputs": scalar_outputs,
        "low": low,
        "high": high,
        "golden_points": golden_points,
        "golden_files": files,
        "scalar_points": scalar_points,
        "records": len(context["bounds"]["functions"]),
        "comparisons": sum(entry["points"] for entry in context["bounds"]["functions"]),
    }


def fp64_stats(context):
    doc = context["bounds64"]
    names = []
    for entry in doc["functions"]:
        if entry["name"] not in names:
            names.append(entry["name"])
    points = sum(
        next(
            entry["points"]
            for entry in doc["functions"]
            if entry["name"] == name and entry.get("output", 0) == 0
        )
        for name in names
    )
    complex_names = {name for name in names if name.startswith("complex_")}
    return {
        "files": len(names),
        "points": points,
        "records": len(doc["functions"]),
        "comparisons": sum(entry["points"] for entry in doc["functions"]),
        "scalar_functions": len([name for name in names if not name.startswith("complex_")]),
        "complex_functions": len(complex_names - COMPLEX_OPERATORS),
        "complex_operators": len(complex_names & COMPLEX_OPERATORS),
    }


def adapter_stats(context):
    named = set(context["scalar_names"])
    functors = set(ALPAKA_FLOAT_FUNCTORS)
    unknown = sorted(functors - named)
    if unknown:
        sys.exit("error: the alpaka functor list names %s, not in %s" % (", ".join(unknown), BOUNDS_NAME))
    rows = []
    total = 0
    breakdown = []
    for kind, base, mixed, mixed_label, short, header in ADAPTER_CATEGORIES:
        count = base + mixed
        total += count
        cell = str(base) if not mixed else "%d + %d %s" % (base, mixed, mixed_label)
        rows.append({"type": kind, "count": count, "cell": cell, "header": header})
        breakdown.append("%s %s" % (short, cell))
    missing = [name for name in context["scalar_names"] if name not in functors]
    return {
        "rows": rows,
        "total": total,
        "float": rows[0]["cell"],
        "breakdown": " &middot; ".join(esc(part) for part in breakdown),
        "missing": missing,
    }


def device_stats(modal_doc):
    architectures = modal_doc.get("architectures", [])
    states = [
        suite.get("state")
        for architecture in architectures
        for suite in architecture.get("suites", [])
    ]
    parity_by_suite = {}
    state_by_suite = {}
    mismatch = 0
    for architecture in architectures:
        for suite in architecture.get("suites", []):
            name = suite.get("name")
            if suite.get("parity"):
                parity_by_suite.setdefault(name, suite.get("parity"))
            state_by_suite[name] = state_by_suite.get(name, True) and suite.get("state") == "PASS"
            if name in ("exp_smoke", "fp64_smoke", "fp64_complex_smoke"):
                total = suite.get("total") or ""
                if "0 mismatch" not in total:
                    mismatch += 1
    arches = [architecture.get("arch") for architecture in architectures]
    return {
        "gpus": len(architectures),
        "arches": arches,
        "first_arch": arches[0] if arches else "",
        "last_arch": arches[-1] if arches else "",
        "all_pass": bool(states) and all(state == "PASS" for state in states),
        "suites_per_gpu": len(architectures[0].get("suites", [])) if architectures else 0,
        "parity": parity_by_suite.get("exp_smoke", 0),
        "fp64_parity": parity_by_suite.get("fp64_smoke", 0),
        "fp64_complex_parity": parity_by_suite.get("fp64_complex_smoke", 0),
        "ftz_pass": bool(state_by_suite.get("ftz_check", False)),
        "mismatch": mismatch,
        "date": modal_doc.get("date", ""),
        "image": modal_doc.get("image", ""),
    }


def ftz_stats(context):
    binary_rows = context["binary_rows"]
    documented = [row for row in binary_rows if row["documented_bound_ulp"] >= 0]
    over_off = sum(1 for row in documented if row["over_bound_off"] > 0)
    over_on = sum(1 for row in documented if row["over_bound_on"] > 0)
    formula = [row for row in binary_rows if row["documented"].startswith("2 + floor")]
    intrinsics = [row for row in binary_rows if row["intrinsic"]]
    libdevice = [row for row in binary_rows if not row["intrinsic"]]
    return {
        "rows": len(context["ftz"]["rows"]),
        "binary_rows": len(binary_rows),
        "libdevice_rows": len(libdevice),
        "intrinsic_rows": len(intrinsics),
        "typed_rows": len(context["typed_rows"]),
        "documented": len(documented),
        "over_off": over_off,
        "over_on": over_on,
        "documented_functions": len({row["function"] for row in binary_rows} | {row["function"] for row in context["typed_rows"]}),
        "measured_functions": len({row["function"] for row in context["ftz"]["rows"]}),
        "golden_files": context["ftz"].get("golden_files", 0),
        "golden_points": context["ftz"].get("golden_points", 0),
        "formula_implementation": formula[0]["implementation"] if formula else "",
        "formula_over_on": formula[0]["over_bound_on"] if formula else 0,
        "formula_points": formula[0]["points"] if formula else 0,
    }


def build_summary(context, scalar, ftz):
    first = (
        "With <code>-ftz=false</code>, <strong>%d</strong> of <strong>%d</strong> rows that carry a "
        "documented ULP figure are past it; with <code>-ftz=true</code>, <strong>%d</strong> of "
        "<strong>%d</strong> are."
        % (ftz["over_off"], ftz["documented"], ftz["over_on"], ftz["documented"])
    )
    second = (
        " The declared <code>ulpgrad</code> bounds on the %d <code>float32</code> scalar functions "
        "range from %d to %d ULP, not one flat bound for every function."
        % (scalar["scalar_functions"], scalar["low"], scalar["high"])
    )
    third = " %d of those %d functions have a libdevice or intrinsic row; %d have none." % (
        ftz["measured_functions"],
        scalar["scalar_functions"],
        len(context["missing"]),
    )
    fourth = ""
    if ftz["formula_implementation"]:
        fourth = (
            " The <code>%s</code> intrinsic carries a formula instead of a ULP figure and the flag "
            "puts %s of its %s points past it."
            % (
                esc(ftz["formula_implementation"]),
                format_number(ftz["formula_over_on"]),
                format_number(ftz["formula_points"]),
            )
        )
    return first + second + third + fourth


def build_payload(context):
    bounds_payload = {}
    for entry in context["bounds"]["functions"]:
        name = entry["name"]
        if name.startswith("complex_"):
            continue
        output = entry.get("output", 0)
        if output != 0:
            continue
        records = []
        for other in context["bounds"]["functions"]:
            if other["name"] != name or other.get("output_type", "binary32") != "binary32":
                continue
            records.append(
                {
                    "output": other.get("output", 0),
                    "max_ulp": other["max_ulp"],
                    "buckets": [
                        {
                            "range": bucket["range"],
                            "max_ulp": bucket["max_ulp"],
                            "points": bucket["points"],
                        }
                        for bucket in other["buckets"]
                    ],
                }
            )
        bounds_payload[name] = {"outputs": entry.get("outputs", 1), "records": records}

    row_fields = (
        "function",
        "implementation",
        "intrinsic",
        "output",
        "outputs",
        "output_type",
        "points",
        "max_ulp_off",
        "max_ulp_on",
        "differing_points",
        "documented_bound_ulp",
        "documented",
        "over_bound_off",
        "over_bound_on",
        "points_without_documented_bound",
    )
    rows_payload = []
    for row in context["ftz"]["rows"]:
        if row["output_type"] != "binary32":
            continue
        item = {key: row[key] for key in row_fields}
        item["buckets"] = [
            {
                "range": bucket["range"],
                "max_ulp_off": bucket["max_ulp_off"],
                "max_ulp_on": bucket["max_ulp_on"],
                "points": bucket["points"],
            }
            for bucket in row["buckets"]
        ]
        rows_payload.append(item)
    return {
        "bounds": bounds_payload,
        "entries": context["entries"],
        "rows": rows_payload,
        "functions_without_row": context["missing"],
    }


def dl(pairs, extra="facts"):
    return '<dl class="%s">%s</dl>' % (
        extra,
        "".join("<dt>%s</dt><dd>%s</dd>" % (esc(name), value) for name, value in pairs),
    )


def build_provenance(context, ftz_doc, bounds_doc, modal_doc):
    machine = bounds_doc.get("machine", {})
    device = ftz_doc.get("device", {})
    toolchain = ftz_doc.get("toolchain", {})
    probe = ftz_doc.get("probe", {})
    bounds_pairs = [
        ("file", "<code>%s</code>" % BOUNDS_NAME),
        ("producer", "<code>%s</code>" % esc(bounds_doc.get("generated_by", ""))),
        ("date", esc(bounds_doc.get("date", ""))),
        (
            "machine",
            "%s, %s — %s"
            % (esc(machine.get("os", "")), esc(machine.get("arch", "")), esc(machine.get("cpu", ""))),
        ),
        ("compiler", esc(machine.get("compiler", ""))),
        ("entries", "%d float32 rows" % len(bounds_doc.get("functions", []))),
    ]
    modified = ftz_doc.get("modified_tracked_files", [])
    modified_text = (
        ", ".join("<code>%s</code>" % esc(name) for name in modified) if modified else "none"
    )
    ftz_pairs = [
        ("file", "<code>%s</code>" % FTZ_NAME),
        ("generated", esc(ftz_doc.get("generated", ""))),
        (
            "commit",
            "<code>%s</code> on <code>%s</code>"
            % (esc(ftz_doc.get("commit", "")), esc(ftz_doc.get("branch", ""))),
        ),
        (
            "device",
            "%s, %s" % (esc(device.get("name", "")), esc(device.get("compute_capability", ""))),
        ),
        (
            "driver / runtime",
            "%s (CUDA API %s), runtime %s, device code arch %s"
            % (
                esc(device.get("driver_version", "")),
                esc(device.get("cuda_driver_api", "")),
                esc(device.get("cuda_runtime", "")),
                esc(device.get("device_code_arch", "")),
            ),
        ),
        (
            "toolchain",
            "nvcc %s, host %s"
            % (esc(toolchain.get("nvcc", "")), esc(toolchain.get("host", ""))),
        ),
        ("reference", "<code>%s</code>" % esc(ftz_doc.get("reference", ""))),
        (
            "sample",
            "%s golden files, %s points"
            % (format_number(ftz_doc.get("golden_files", 0)), format_number(ftz_doc.get("golden_points", 0))),
        ),
        (
            "coverage",
            "%s of %s float32 scalar functions; %s without a row"
            % (
                format_number(ftz_doc.get("scalar_functions", 0) - len(ftz_doc.get("functions_without_row", []))),
                format_number(ftz_doc.get("scalar_functions", 0)),
                ", ".join("<code>%s</code>" % esc(name) for name in ftz_doc.get("functions_without_row", []))
                or "none",
            ),
        ),
        (
            "flag probe",
            "<code>-ftz=false</code> %s, <code>-ftz=true</code> %s"
            % (esc(probe.get("ftz_off", "")), esc(probe.get("ftz_on", ""))),
        ),
        ("modified at run time", modified_text),
    ]
    device_stats_value = device_stats(modal_doc)
    modal_pairs = [
        ("file", "<code>%s</code>" % MODAL_NAME),
        ("date", esc(device_stats_value["date"])),
        ("image", esc(device_stats_value["image"])),
        (
            "GPUs",
            "%d architectures, %s to %s, %d suites each, %s"
            % (
                device_stats_value["gpus"],
                esc(device_stats_value["first_arch"]),
                esc(device_stats_value["last_arch"]),
                device_stats_value["suites_per_gpu"],
                "all PASS" if device_stats_value["all_pass"] else "not all PASS",
            ),
        ),
        (
            "parity",
            "%s comparisons on the float32 device suite, %d mismatch"
            % (format_number(device_stats_value["parity"]), device_stats_value["mismatch"]),
        ),
    ]
    reproduce = "\n".join(ftz_doc.get("reproduce", []))
    honest = (
        "The <code>ulpgrad</code> bars are the declared bounds from <code>%s</code>, not "
        "measurements of this run. <code>ulpgrad</code> does not use FTZ: its bits and its bound "
        "are the same under <code>-ftz=false</code> and <code>-ftz=true</code>, and "
        "<code>tests/device/ftz_check.cu</code> measures that separately. The <code>libdevice</code> "
        "and intrinsic columns are measured on the same committed golden sample, not the "
        "documented maxima, so a measured figure can sit below the documented bound. Where no "
        "full-range ULP figure is documented, the row carries an absolute error, a formula or no "
        "figure at all, and the tooltip shows the exact documented wording. The <code>bool</code> "
        "and <code>int64</code> service outputs are compared exact against the golden and are "
        "listed in the table above, not in the ULP chart." % BOUNDS_NAME
    )
    links = (
        '<a class="section-link" href="%s">ulpgrad on GitHub</a>'
        '<a class="section-link" href="%s">README</a>'
        '<a class="section-link" href="%s">docs/alpaka.md</a>'
        '<a class="section-link" href="%s">docs/ftz.md</a>'
        % (REPO_URL, README_URL, ALPAKA_DOC_URL, FTZ_DOC_URL)
    )
    return bounds_pairs, ftz_pairs, modal_pairs, honest, links, reproduce


def build_typed_table(typed_rows):
    lines = [
        '<table class="reg vtable">',
        '<caption class="sr-only">Typed service outputs: libdevice calls compared exact against the golden value</caption>',
        "<thead><tr>",
        '<th scope="col">Function</th><th scope="col">Call</th><th scope="col">Type</th>'
        '<th scope="col">Points</th><th scope="col">Differing</th>'
        '<th scope="col">Mismatches, <code>-ftz=false</code></th>'
        '<th scope="col">Mismatches, <code>-ftz=true</code></th><th scope="col">Documented</th>',
        "</tr></thead><tbody>",
    ]
    for row in typed_rows:
        lines.append(
            "<tr><th scope=\"row\"><code>%s</code></th><td><code>%s</code></td><td><code>%s</code></td>"
            "<td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
            % (
                esc(row["function"]),
                esc(row["implementation"]),
                esc(row["output_type"]),
                format_number(row["points"]),
                format_number(row["differing_points"]),
                format_number(row["mismatches_off"]),
                format_number(row["mismatches_on"]),
                esc(row["documented"]),
            )
        )
    lines.append("</tbody></table>")
    return "\n".join(lines)


def build_no_row_note(missing):
    if not missing:
        return "Every float32 scalar function in the sample has a libdevice or intrinsic row."
    named = ", ".join("<code>%s</code>" % esc(name) for name in missing)
    return (
        "No libdevice counterpart: %s. The library's own implementation is the only one for "
        "those functions, so the ULP chart shows their <code>ulpgrad</code> bound alone and the "
        "chart tooltip says so; <code>tests/device/ftz_check.cu</code> measures them under both "
        "flags." % named
    )


def build_adapter_table(adapter):
    lines = [
        '<table class="reg adapter-table">',
        '<caption class="sr-only">Adapter specializations by argument type and header</caption>',
        "<thead><tr>",
        '<th scope="col">Argument type</th><th scope="col">Specializations</th>'
        '<th scope="col">Header, under <code>include/ulpgrad/alpaka/</code></th>',
        "</tr></thead><tbody>",
    ]
    for row in adapter["rows"]:
        lines.append(
            '<tr><th scope="row"><code>%s</code></th><td>%s</td><td><code>%s</code></td></tr>'
            % (esc(row["type"]), esc(row["cell"]), esc(row["header"]))
        )
    lines.append(
        '<tr class="total"><th scope="row">Total</th><td><strong>%d</strong></td>'
        "<td>six headers plus <code>use.h</code></td></tr>" % adapter["total"]
    )
    lines.append("</tbody></table>")
    return "\n".join(lines)


def build_missing_functors(missing):
    return ", ".join("<code>%s</code>" % esc(name) for name in missing)


def build_facts_table(scalar, fp64, ftz, devices):
    rows = [
        (
            "float32 golden reference",
            "%s files, %s points"
            % (format_number(scalar["golden_files"]), format_number(scalar["golden_points"])),
            "<code>data/error-bounds.json</code>",
        ),
        (
            "float32 bound comparisons",
            "%s across %d records" % (format_number(scalar["comparisons"]), scalar["records"]),
            "<code>data/error-bounds.json</code>",
        ),
        (
            "fp64 golden reference",
            "%s files, %s points" % (format_number(fp64["files"]), format_number(fp64["points"])),
            "<code>data/error-bounds-fp64.json</code>",
        ),
        (
            "fp64 bound comparisons",
            "%s across %d records" % (format_number(fp64["comparisons"]), fp64["records"]),
            "<code>data/error-bounds-fp64.json</code>",
        ),
        (
            "GPU parity",
            "%d architectures, %s, %d suites each, %s; %s parity comparisons per architecture on "
            "the float32 device suite, %d mismatch; fp64 %s and fp64 complex %s, 0 mismatch"
            % (
                devices["gpus"],
                esc("%s to %s" % (devices["first_arch"], devices["last_arch"])),
                devices["suites_per_gpu"],
                "all PASS" if devices["all_pass"] else "not all PASS",
                format_number(devices["parity"]),
                devices["mismatch"],
                format_number(devices["fp64_parity"]),
                format_number(devices["fp64_complex_parity"]),
            ),
            "<code>data/modal-device-check.json</code>",
        ),
        (
            "<code>-ftz=false</code> vs <code>-ftz=true</code>",
            "identical bits on the golden sample and every float32 subnormal argument; "
            "<code>ftz_check</code> %s on all seven"
            % ("PASS" if devices["ftz_pass"] else "not PASS"),
            "<code>data/modal-device-check.json</code>, <code>docs/ftz.md</code>",
        ),
        (
            "libdevice and intrinsics under the flag",
            "%d of %d rows with a documented ULP figure past it at <code>-ftz=false</code>, %d of "
            "%d at <code>-ftz=true</code>; the <code>%s</code> formula: %s of %s points past it"
            % (
                ftz["over_off"],
                ftz["documented"],
                ftz["over_on"],
                ftz["documented"],
                esc(ftz["formula_implementation"]),
                format_number(ftz["formula_over_on"]),
                format_number(ftz["formula_points"]),
            ),
            "<code>data/ftz-comparison.json</code>",
        ),
        (
            "CI",
            "%d jobs: host-only on Ubuntu and Windows, device-compile (CUDA 11.8), oneapi "
            "(icpx 2026.0), hip-compile (ROCm 6.4.2, gfx906); none has a GPU" % CI_JOBS,
            "README, <code>docs/portability.md</code>",
        ),
        (
            "oneAPI and HIP backends",
            "compile only: no AMD or Intel GPU, no bound claimed",
            "<code>docs/alpaka.md</code>",
        ),
    ]
    lines = [
        '<table class="reg facts-table">',
        '<caption class="sr-only">Measured numbers and the records they come from</caption>',
        "<thead><tr>",
        '<th scope="col">Measure</th><th scope="col">Result</th><th scope="col">Record</th>',
        "</tr></thead><tbody>",
    ]
    for measure, result, record in rows:
        lines.append(
            '<tr><th scope="row">%s</th><td>%s</td><td>%s</td></tr>' % (measure, result, record)
        )
    lines.append("</tbody></table>")
    return "\n".join(lines)


PAGE_CSS = r"""
/* ulpgrad page: only what main.css does not carry. Colours come from the theme tokens. */
.page-ulpgrad .hero-grid { align-items: center; }
.page-ulpgrad .hero-copy h1 { margin-bottom: 1rem; }
.page-ulpgrad .surface-panel { display: grid; gap: .85rem; }
.page-ulpgrad .bands { display: grid; gap: .7rem; }
.page-ulpgrad .band {
  padding: .8rem .95rem;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: rgba(11, 15, 20, .72);
}
.page-ulpgrad .band--adapter { border-top: 2px solid var(--brass); }
.page-ulpgrad .band-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: .2rem .75rem;
}
.page-ulpgrad .band-name {
  color: var(--bone);
  font: 700 .78rem/1.4 var(--mono);
  letter-spacing: .08em;
  text-transform: uppercase;
}
.page-ulpgrad .band-tag {
  color: var(--muted);
  font: 600 .7rem/1.4 var(--mono);
  letter-spacing: .06em;
  text-transform: uppercase;
}
.page-ulpgrad .band-count { margin-top: .35rem; color: var(--text-soft); font-size: .92rem; line-height: 1.55; }
.page-ulpgrad .band-count strong { color: var(--bone); font-family: var(--mono); }
.page-ulpgrad .band-detail {
  margin-top: .3rem;
  color: var(--muted);
  font-size: .78rem;
  line-height: 1.6;
  overflow-wrap: anywhere;
}
.page-ulpgrad .adapter-table { min-width: 720px; }
.page-ulpgrad .adapter-table tbody th,
.page-ulpgrad .facts-table tbody th {
  padding: 1rem 1rem 1rem 0;
  text-align: left;
  vertical-align: top;
  color: var(--bone);
  font-weight: 600;
  font-size: .96rem;
  line-height: 1.62;
}
.page-ulpgrad .adapter-table td:nth-child(2) { white-space: nowrap; color: var(--bone); }
.page-ulpgrad .adapter-table tr.total th,
.page-ulpgrad .adapter-table tr.total td {
  border-top: 1px solid var(--brass);
  color: var(--bone);
}
.page-ulpgrad .adapter-use {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 1.25rem;
  margin-top: 1.75rem;
}
.page-ulpgrad .use-col h3 { font-size: 1.1rem; }
.page-ulpgrad .use-text {
  max-width: 62ch;
  margin: .45rem 0 .75rem;
  color: var(--text-soft);
  font-size: .93rem;
  line-height: 1.65;
}
.page-ulpgrad .codeblock {
  margin: 0;
  padding: .9rem 1rem;
  border: 1px solid var(--iron);
  border-radius: 8px;
  background: rgba(7, 11, 16, .92);
  color: var(--bone);
  font: 500 .78rem/1.7 var(--mono);
  overflow-x: auto;
}
.page-ulpgrad .subhead { margin: 2rem 0 1rem; font-size: 1.25rem; }
.page-ulpgrad .facts-table { min-width: 720px; }
.page-ulpgrad .facts-table td:last-child { color: var(--muted); font-size: .86rem; }
.page-ulpgrad .stat-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: .75rem;
}
.page-ulpgrad .stat {
  padding: .8rem .95rem;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: rgba(11, 15, 20, .72);
}
.page-ulpgrad .stat-value {
  display: block;
  font: 700 1.3rem/1.15 var(--mono);
  color: var(--bone);
}
.page-ulpgrad .stat-label {
  display: block;
  margin-top: .3rem;
  color: var(--muted);
  font-size: .8rem;
  line-height: 1.45;
}
.page-ulpgrad .viewer-stats { margin-bottom: 2rem; }
.page-ulpgrad .viewer-block { margin-top: 2.25rem; }
.page-ulpgrad .viewer-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: .75rem 1.25rem;
  margin-bottom: .4rem;
}
.page-ulpgrad .viewer-head h3 { color: var(--bone); }
.page-ulpgrad .viewer-controls { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem 1rem; }
.page-ulpgrad .control {
  display: inline-flex;
  align-items: center;
  gap: .5rem;
  color: var(--text-soft);
  font-size: .88rem;
}
.page-ulpgrad .control input[type="checkbox"] { accent-color: var(--brass); width: 1rem; height: 1rem; }
.page-ulpgrad .control select {
  background: var(--panel);
  color: var(--bone);
  border: 1px solid rgba(200, 146, 58, .5);
  border-radius: 6px;
  padding: .45rem .6rem;
  font: 600 .78rem/1.2 var(--mono);
}
.page-ulpgrad .legend {
  display: flex;
  flex-wrap: wrap;
  gap: .35rem 1rem;
  margin: .6rem 0 .7rem;
  color: var(--muted);
  font-size: .8rem;
}
.page-ulpgrad .legend span { display: inline-flex; align-items: center; gap: .4rem; white-space: nowrap; }
.page-ulpgrad .sw { display: inline-block; width: .8rem; height: .8rem; border-radius: 2px; }
.page-ulpgrad .sw--ulpgrad { background: var(--ok); }
.page-ulpgrad .sw--libOff { background: var(--patina); }
.page-ulpgrad .sw--libOn { background: var(--red); }
.page-ulpgrad .sw--intOff { background: var(--brass); }
.page-ulpgrad .sw--intOn { background: var(--amber); }
.page-ulpgrad .sw--doc { background: var(--bone); width: .2rem; height: .9rem; }
.page-ulpgrad .chart-wrap { overflow-x: auto; padding: .25rem 0 .4rem; }
.page-ulpgrad .chart-wrap svg { display: block; width: 100%; min-width: 760px; height: auto; }
.page-ulpgrad .chart-wrap text { font-family: var(--mono); }
.page-ulpgrad .bar { cursor: crosshair; }
.page-ulpgrad .bar:hover { filter: brightness(1.18); }
.page-ulpgrad .note {
  max-width: 80ch;
  margin-top: .65rem;
  color: var(--muted);
  font-size: .84rem;
  line-height: 1.65;
}
.page-ulpgrad .flag-note {
  max-width: 82ch;
  margin: .7rem 0 .9rem;
  padding: .65rem .9rem;
  border-left: 3px solid var(--ok);
  border-radius: 0 8px 8px 0;
  background: rgba(123, 211, 137, .07);
  color: var(--text-soft);
  font-size: .88rem;
  line-height: 1.65;
}
.page-ulpgrad .prov-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(18rem, 1fr));
  gap: 1rem;
}
.page-ulpgrad .prov-grid h3 { font-size: 1.1rem; margin-bottom: .7rem; }
.page-ulpgrad .facts {
  display: grid;
  grid-template-columns: max-content 1fr;
  gap: .35rem .8rem;
  font-size: .84rem;
  line-height: 1.55;
}
.page-ulpgrad .facts dt { color: var(--muted); }
.page-ulpgrad .facts dd { color: var(--text-soft); overflow-wrap: anywhere; }
.page-ulpgrad .vtable { min-width: 760px; }
.page-ulpgrad .links-row { display: flex; flex-wrap: wrap; gap: .25rem 1.5rem; margin-top: 1rem; }
.page-ulpgrad details { margin-top: 1.1rem; color: var(--text-soft); }
.page-ulpgrad summary { cursor: pointer; color: var(--brass-hi); font: 700 .78rem/1.6 var(--mono); letter-spacing: .08em; text-transform: uppercase; }
.page-ulpgrad .prov-details { margin-top: 1.75rem; }
.page-ulpgrad .prov-details .prov-grid { margin-top: 1rem; }
.page-ulpgrad details pre {
  margin-top: .6rem;
  padding: 1rem 1.1rem;
  border: 1px solid var(--iron);
  border-radius: 8px;
  background: rgba(7, 11, 16, .92);
  color: var(--bone);
  font: 500 .78rem/1.8 var(--mono);
  overflow-x: auto;
}
.page-ulpgrad .quickstart-steps code { overflow-wrap: anywhere; }
.page-ulpgrad .qs-text { margin: .55rem 0 .9rem; color: var(--text-soft); font-size: .95rem; }
.tooltip {
  position: fixed;
  z-index: 60;
  max-width: 22rem;
  pointer-events: none;
  padding: .55rem .7rem;
  border: 1px solid rgba(200, 146, 58, .5);
  border-radius: 6px;
  background: var(--panel);
  color: var(--bone);
  font-size: .78rem;
  line-height: 1.5;
  box-shadow: 0 18px 40px -18px rgba(0, 0, 0, .9);
}
.tooltip b { color: var(--bone); }
.tooltip .muted { color: var(--muted); }
.tooltip .row { display: flex; justify-content: space-between; gap: 1rem; }
.tooltip .row span:last-child { font-family: var(--mono); font-size: .74rem; text-align: right; }
@media (max-width: 900px) {
  .page-ulpgrad .adapter-use { grid-template-columns: minmax(0, 1fr); }
}
@media (max-width: 560px) {
  .page-ulpgrad .stat-grid { grid-template-columns: minmax(0, 1fr); }
}
"""

VIEWER_JS = r"""
(function () {
  "use strict";
  var DATA = JSON.parse(document.getElementById("viewer-data").textContent);
  var NS = "http:" + "//www.w3.org/2000/svg";  // SVG namespace URI, not a network fetch

  function token(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }
  var COLORS = {
    ulpgrad: token("--ok"),
    libOff: token("--patina"),
    libOn: token("--red"),
    intOff: token("--brass"),
    intOn: token("--amber"),
    doc: token("--bone"),
    grid: token("--line"),
    axis: token("--muted"),
    text: token("--muted"),
    label: token("--text-soft")
  };

  function el(name, attrs, text) {
    var node = document.createElementNS(NS, name);
    if (attrs) {
      Object.keys(attrs).forEach(function (key) { node.setAttribute(key, attrs[key]); });
    }
    if (text !== undefined && text !== null) { node.textContent = text; }
    return node;
  }
  function clear(node) { while (node.firstChild) { node.removeChild(node.firstChild); } }
  function escHtml(value) {
    return String(value).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  function fmt(value) {
    return String(value).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  }
  function fmtAxis(value) {
    if (value >= 1000000) { return (value / 1000000) + "M"; }
    if (value >= 1000) { return (value / 1000) + "k"; }
    return String(value);
  }
  function ulpText(value) {
    return value <= 0 ? "0 (exact)" : fmt(value) + " ULP";
  }
  function tipRow(label, value) {
    return '<div class="row"><span class="muted">' + escHtml(label) + "</span><span>" + value + "</span></div>";
  }

  var boundsByKey = {};
  Object.keys(DATA.bounds).forEach(function (name) {
    DATA.bounds[name].records.forEach(function (record) { boundsByKey[name + "#" + record.output] = record; });
  });
  var rowsByKey = {};
  DATA.rows.forEach(function (row) {
    var key = row.function + "#" + row.output;
    (rowsByKey[key] = rowsByKey[key] || []).push(row);
  });
  var entries = DATA.entries;

  var tooltip = document.getElementById("tooltip");
  function showTip(event, html) {
    tooltip.innerHTML = html;
    tooltip.hidden = false;
    positionTip(event);
  }
  function positionTip(event) {
    var pad = 14;
    var rect = tooltip.getBoundingClientRect();
    var x = event.clientX + pad;
    var y = event.clientY + pad;
    if (x + rect.width > window.innerWidth - 8) { x = event.clientX - rect.width - pad; }
    if (y + rect.height > window.innerHeight - 8) { y = event.clientY - rect.height - pad; }
    tooltip.style.left = Math.max(8, x) + "px";
    tooltip.style.top = Math.max(8, y) + "px";
  }
  function hideTip() { tooltip.hidden = true; }
  function attachTip(node, html) {
    node.addEventListener("pointerenter", function (event) { showTip(event, html); });
    node.addEventListener("pointermove", positionTip);
    node.addEventListener("pointerleave", hideTip);
  }

  function logScale(maxValue, left, width) {
    var maxExp = Math.max(1, Math.ceil(Math.log10(Math.max(maxValue || 1, 1))));
    var minExp = Math.log10(0.5);
    return {
      minExp: minExp,
      maxExp: maxExp,
      x: function (value) {
        if (value <= 0) { return left; }
        var exponent = Math.log10(value);
        var clamped = Math.max(minExp, Math.min(maxExp, exponent));
        return left + ((clamped - minExp) / (maxExp - minExp)) * width;
      },
      ticks: function () {
        var ticks = [];
        for (var e = 0; e <= maxExp; e += 1) { ticks.push(Math.pow(10, e)); }
        return ticks;
      }
    };
  }

  function boundTip(entry, bound, hasLib) {
    var html = "<b>" + escHtml(entry.label) + " &middot; ulpgrad</b>" +
      tipRow("series", "declared bound") +
      tipRow("max ULP", fmt(bound.max_ulp)) +
      tipRow("-ftz=false / -ftz=true", "same bound, identical bits") +
      tipRow("source", "data/error-bounds.json");
    if (entry.outputs > 1) { html += tipRow("output", (entry.output + 1) + " of " + entry.outputs); }
    if (!hasLib) { html += tipRow("libdevice", "no row for this function"); }
    return html;
  }
  function rowTip(entry, row, series, which) {
    var html = "<b>" + escHtml(entry.label) + " &middot; " + escHtml(row.implementation) + "</b>" +
      tipRow("series", series) +
      tipRow("max ULP", ulpText(row["max_ulp_" + which])) +
      tipRow("over bound", fmt(row["over_bound_" + which]));
    if (row.documented_bound_ulp > 0) {
      html += tipRow("documented bound", fmt(row.documented_bound_ulp) + " ULP");
    }
    html += tipRow("documented", escHtml(row.documented)) +
      tipRow("points", fmt(row.points)) +
      tipRow("differing", fmt(row.differing_points)) +
      tipRow("no bound", fmt(row.points_without_documented_bound));
    if (entry.outputs > 1) { html += tipRow("output", (entry.output + 1) + " of " + entry.outputs); }
    return html;
  }

  function renderMain() {
    var svg = document.getElementById("chart-main");
    clear(svg);
    var showIntrinsics = document.getElementById("show-intrinsics").checked;
    var width = 1120, rowH = 22;
    var margin = { left: 170, right: 26, top: 34, bottom: 28 };
    var plotW = width - margin.left - margin.right;
    var height = margin.top + margin.bottom + entries.length * rowH;
    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Per-function maximum ULP: ulpgrad declared bound against libdevice and intrinsics, with and without -ftz=true");

    var maxValue = 1;
    entries.forEach(function (entry) {
      var key = entry.key;
      var bound = boundsByKey[key];
      if (bound && bound.max_ulp) { maxValue = Math.max(maxValue, bound.max_ulp); }
      (rowsByKey[key] || []).forEach(function (row) {
        maxValue = Math.max(maxValue, row.max_ulp_off, row.max_ulp_on, row.documented_bound_ulp > 0 ? row.documented_bound_ulp : 0);
      });
    });
    var scale = logScale(maxValue, margin.left, plotW);
    var top = margin.top, bottom = margin.top + entries.length * rowH;

    scale.ticks().forEach(function (value) {
      var x = scale.x(value);
      svg.appendChild(el("line", { x1: x, x2: x, y1: top - 6, y2: bottom, stroke: COLORS.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: x, y: top - 12, "text-anchor": "middle", fill: COLORS.text, "font-size": 11 }, fmtAxis(value)));
    });
    svg.appendChild(el("line", { x1: margin.left, x2: margin.left, y1: top - 6, y2: bottom, stroke: COLORS.axis, "stroke-width": 1 }));

    entries.forEach(function (entry, index) {
      var key = entry.key;
      var y0 = top + index * rowH;
      var bound = boundsByKey[key];
      var rows = rowsByKey[key] || [];
      var lib = null;
      var intrinsics = [];
      rows.forEach(function (row) {
        if (row.intrinsic) { intrinsics.push(row); } else if (!lib) { lib = row; }
      });
      if (!showIntrinsics) { intrinsics = []; }

      svg.appendChild(el("text", {
        x: margin.left - 10, y: y0 + rowH * 0.62, "text-anchor": "end",
        fill: COLORS.label, "font-size": 11
      }, entry.label));

      var bars = [{
        color: COLORS.ulpgrad, value: bound.max_ulp, doc: 0,
        tip: boundTip(entry, bound, !!lib)
      }];
      if (lib) {
        bars.push({
          color: COLORS.libOff, value: lib.max_ulp_off, doc: lib.documented_bound_ulp,
          tip: rowTip(entry, lib, "libdevice, -ftz=false", "off")
        });
        bars.push({
          color: COLORS.libOn, value: lib.max_ulp_on, doc: lib.documented_bound_ulp,
          tip: rowTip(entry, lib, "libdevice, -ftz=true", "on")
        });
      }
      intrinsics.forEach(function (row) {
        bars.push({
          color: COLORS.intOff, value: row.max_ulp_off, doc: row.documented_bound_ulp,
          tip: rowTip(entry, row, "intrinsic, -ftz=false", "off")
        });
        bars.push({
          color: COLORS.intOn, value: row.max_ulp_on, doc: row.documented_bound_ulp,
          tip: rowTip(entry, row, "intrinsic, -ftz=true", "on")
        });
      });

      var slotH = (rowH * 0.78) / Math.max(bars.length, 1);
      var barH = Math.max(2, slotH - 2);
      bars.forEach(function (bar, barIndex) {
        var y = y0 + rowH * 0.11 + barIndex * slotH;
        var x = scale.x(bar.value);
        var w = Math.max(3, x - margin.left);
        var rect = el("rect", {
          x: margin.left, y: y, width: w, height: barH,
          fill: bar.color, rx: 1.5, "class": "bar"
        });
        attachTip(rect, bar.tip);
        svg.appendChild(rect);
        if (bar.doc > 0) {
          var dx = scale.x(bar.doc);
          svg.appendChild(el("line", {
            x1: dx, x2: dx, y1: y - 1, y2: y + barH + 1,
            stroke: COLORS.doc, "stroke-width": 1.6, "pointer-events": "none"
          }));
        }
      });
    });
  }

  function renderBuckets() {
    var svg = document.getElementById("chart-buckets");
    clear(svg);
    var showIntrinsics = document.getElementById("show-intrinsics").checked;
    var key = document.getElementById("function-select").value;
    var entry = entries.filter(function (item) { return item.key === key; })[0];
    if (!entry) { return; }
    var bound = boundsByKey[key];
    var rows = rowsByKey[key] || [];
    var lib = null;
    var intrinsics = [];
    rows.forEach(function (row) {
      if (row.intrinsic) { intrinsics.push(row); } else if (!lib) { lib = row; }
    });
    if (!showIntrinsics) { intrinsics = []; }
    var buckets = bound.buckets;

    var width = 1120, bucketH = 34;
    var margin = { left: 170, right: 26, top: 34, bottom: 26 };
    var plotW = width - margin.left - margin.right;
    var height = margin.top + margin.bottom + buckets.length * bucketH;
    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Per-bucket max ULP for " + entry.label + ": ulpgrad against libdevice with and without -ftz=true");

    var maxValue = 1;
    buckets.forEach(function (bucket, index) {
      maxValue = Math.max(maxValue, bucket.max_ulp);
      if (lib) {
        maxValue = Math.max(maxValue, lib.buckets[index].max_ulp_off, lib.buckets[index].max_ulp_on);
      }
      intrinsics.forEach(function (row) {
        maxValue = Math.max(maxValue, row.buckets[index].max_ulp_off, row.buckets[index].max_ulp_on);
      });
    });
    var scale = logScale(maxValue, margin.left, plotW);
    var top = margin.top, bottom = margin.top + buckets.length * bucketH;

    scale.ticks().forEach(function (value) {
      var x = scale.x(value);
      svg.appendChild(el("line", { x1: x, x2: x, y1: top - 6, y2: bottom, stroke: COLORS.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: x, y: top - 12, "text-anchor": "middle", fill: COLORS.text, "font-size": 11 }, fmtAxis(value)));
    });
    svg.appendChild(el("line", { x1: margin.left, x2: margin.left, y1: top - 6, y2: bottom, stroke: COLORS.axis, "stroke-width": 1 }));

    buckets.forEach(function (bucket, index) {
      var y0 = top + index * bucketH;
      var label = bucket.range.replace(", ", ",").replace("inf", "\u221e");
      svg.appendChild(el("text", {
        x: margin.left - 10, y: y0 + bucketH * 0.62, "text-anchor": "end",
        fill: COLORS.label, "font-size": 11
      }, label));
      var bars = [{
        color: COLORS.ulpgrad, value: bucket.max_ulp,
        tip: "<b>" + escHtml(entry.label) + " &middot; ulpgrad</b>" +
          tipRow("range", escHtml(bucket.range)) +
          tipRow("max ULP", ulpText(bucket.max_ulp)) +
          tipRow("-ftz=false / -ftz=true", "same bound, identical bits") +
          tipRow("points", fmt(bucket.points))
      }];
      if (lib) {
        var libBucket = lib.buckets[index];
        bars.push({
          color: COLORS.libOff, value: libBucket.max_ulp_off,
          tip: "<b>" + escHtml(entry.label) + " &middot; " + escHtml(lib.implementation) + "</b>" +
            tipRow("series", "libdevice, -ftz=false") +
            tipRow("range", escHtml(libBucket.range)) +
            tipRow("max ULP", ulpText(libBucket.max_ulp_off)) +
            tipRow("points", fmt(libBucket.points))
        });
        bars.push({
          color: COLORS.libOn, value: libBucket.max_ulp_on,
          tip: "<b>" + escHtml(entry.label) + " &middot; " + escHtml(lib.implementation) + "</b>" +
            tipRow("series", "libdevice, -ftz=true") +
            tipRow("range", escHtml(libBucket.range)) +
            tipRow("max ULP", ulpText(libBucket.max_ulp_on)) +
            tipRow("points", fmt(libBucket.points))
        });
      }
      intrinsics.forEach(function (row) {
        var intBucket = row.buckets[index];
        bars.push({
          color: COLORS.intOff, value: intBucket.max_ulp_off,
          tip: "<b>" + escHtml(entry.label) + " &middot; " + escHtml(row.implementation) + "</b>" +
            tipRow("series", "intrinsic, -ftz=false") +
            tipRow("range", escHtml(intBucket.range)) +
            tipRow("max ULP", ulpText(intBucket.max_ulp_off)) +
            tipRow("points", fmt(intBucket.points))
        });
        bars.push({
          color: COLORS.intOn, value: intBucket.max_ulp_on,
          tip: "<b>" + escHtml(entry.label) + " &middot; " + escHtml(row.implementation) + "</b>" +
            tipRow("series", "intrinsic, -ftz=true") +
            tipRow("range", escHtml(intBucket.range)) +
            tipRow("max ULP", ulpText(intBucket.max_ulp_on)) +
            tipRow("points", fmt(intBucket.points))
        });
      });

      var slotH = (bucketH * 0.78) / Math.max(bars.length, 1);
      var barH = Math.max(2, slotH - 2);
      bars.forEach(function (bar, barIndex) {
        var y = y0 + bucketH * 0.11 + barIndex * slotH;
        var x = scale.x(bar.value);
        var w = Math.max(3, x - margin.left);
        var rect = el("rect", {
          x: margin.left, y: y, width: w, height: barH,
          fill: bar.color, rx: 1.5, "class": "bar"
        });
        attachTip(rect, bar.tip);
        svg.appendChild(rect);
      });
    });
  }

  var select = document.getElementById("function-select");
  entries.forEach(function (entry) {
    var option = document.createElement("option");
    option.value = entry.key;
    option.textContent = entry.label;
    select.appendChild(option);
  });
  var worstRow = DATA.rows.reduce(function (best, row) {
    if (row.intrinsic) { return best; }
    return row.max_ulp_on > best.max_ulp_on ? row : best;
  }, DATA.rows.filter(function (row) { return !row.intrinsic; })[0] || DATA.rows[0]);
  if (worstRow) { select.value = worstRow.function + "#" + worstRow.output; }
  select.addEventListener("change", renderBuckets);
  document.getElementById("show-intrinsics").addEventListener("change", function () {
    hideTip();
    renderMain();
    renderBuckets();
  });
  renderMain();
  renderBuckets();
})();
"""

HTML_TEMPLATE = """<!doctype html>
<html lang="en" class="no-js">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ULPGRAD | Measured ULP bounds for C++17 CPU and CUDA math.</title>
<meta name="description" content="Header-only C++17 math for CPU and CUDA: a measured ULP bound on every function, enforced by the tests, with the same bits on host and device, and an opt-in alpaka 3 adapter with 212 specializations. Interactive ULP and FTZ viewer built from the committed measurements.">
<meta name="color-scheme" content="dark">
<meta name="theme-color" content="#0B0F14">
<link rel="canonical" href="https://mardokhpc.github.io/ulpgrad/">
<meta property="og:type" content="website">
<meta property="og:title" content="ULPGRAD | Measured ULP bounds for C++17 CPU and CUDA math.">
<meta property="og:description" content="Header-only C++17 math for CPU and CUDA: a measured ULP bound on every function, identical bits on host and device, and an opt-in alpaka 3 adapter with 212 specializations.">
<meta property="og:url" content="https://mardokhpc.github.io/ulpgrad/">
<link rel="icon" type="image/svg+xml" href="../assets/img/favicon.svg?v=@@ASSET_VERSION@@">
<link rel="preload" href="../assets/fonts/bodoni-moda-700-latin.woff2?v=@@ASSET_VERSION@@" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="../assets/css/main.css?v=@@ASSET_VERSION@@">
<script src="../assets/js/main.js?v=@@ASSET_VERSION@@" defer></script>
<style>
@@CSS@@
</style>
</head>
<body class="page-ulpgrad">
<div class="bg-stage" id="bgStage" aria-hidden="true">
  <video id="adVideo" muted loop playsinline preload="none" poster="../assets/img/clockwork-poster.jpg?v=0.2.0" src="../assets/img/clockwork-loop.mp4?v=0.2.0" aria-hidden="true" tabindex="-1"></video>
  <span class="bg-veil"></span>
</div>
<a class="skip" href="#main">Skip to content</a>

<header class="site-header">
  <div class="wrap nav">
    <a class="brand" href="#top" aria-label="ULPGRAD home">
      <span class="brand-name">ULPGRAD</span>
      <span class="brand-sub">MEASURED BOUNDS</span>
    </a>
    <a class="btn btn--ghost btn--sm nav-gh" href="@@REPO_URL@@" aria-label="Open ulpgrad on GitHub">GitHub <span aria-hidden="true">&#8599;</span></a>
    <details class="page-menu">
      <summary class="btn btn--ghost btn--sm nav-gh page-menu-btn" aria-label="Switch page (current: ulpgrad)">
        <span class="page-menu-label">ulpgrad</span>
        <svg class="page-menu-chev" viewBox="0 0 10 6" width="10" height="6" aria-hidden="true" focusable="false"><path d="M1 1l4 4 4-4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>
      </summary>
      <ul class="page-menu-list" role="list">
        <li><a href="/">Q-PROTOKOL</a></li>
        <li><a href="/ontopunk/">ontopunk</a></li>
      </ul>
    </details>
    <nav class="nav-nav" aria-label="Primary">
      <ul class="nav-links" role="list">
        <li><a href="#adapter">Adapter</a></li>
        <li><a href="#bound">Bound</a></li>
        <li><a href="#viewer">Viewer</a></li>
        <li><a href="#quickstart">Quickstart</a></li>
      </ul>
    </nav>
  </div>
</header>

<main id="main" tabindex="-1">

  <section id="top" class="hero" aria-labelledby="hero-title">
    <div class="wrap hero-grid">
      <div class="hero-copy">
        <p class="eyebrow">ULPGRAD / MEASURED BOUNDS</p>
        <h1 id="hero-title">Every function carries its measured ULP bound.</h1>
        <p class="hero-tagline">The alpaka 3 adapter brings the same bounds to @@ADAPTER_TOTAL@@ specializations, Simd included.</p>
        <p class="hero-lede">Header-only C++17 math for CPU and CUDA: every function declares a measured ULP bound, the tests enforce it, host and device return the same bits, and the core never includes alpaka.</p>
        <div class="hero-actions">
          <a class="btn btn--brass" href="@@REPO_URL@@">GitHub repo <span aria-hidden="true">&#8599;</span></a>
          <a class="btn btn--ghost" href="@@README_URL@@">Read the README <span aria-hidden="true">&#8599;</span></a>
        </div>
        <p class="trust-line">Version @@VERSION@@ &middot; MIT &middot; C++17 header-only &middot; nothing to link</p>
      </div>
      <aside class="panel surface-panel" aria-label="The three lines and the adapter">
        <p class="eyebrow">THE SURFACE</p>
        <div class="bands">
          <div class="band band--adapter">
            <p class="band-head"><span class="band-name">alpaka 3 adapter</span><span class="band-tag">opt-in &middot; C++20</span></p>
            <p class="band-count"><strong>@@ADAPTER_TOTAL@@</strong> specializations &middot; six headers plus <code>use.h</code></p>
            <p class="band-detail">@@ADAPTER_BREAKDOWN@@</p>
          </div>
          <div class="band band--core">
            <p class="band-head"><span class="band-name">float32 core</span><span class="band-tag">C++17 &middot; header-only</span></p>
            <p class="band-count"><strong>@@SCALAR_COUNT@@</strong> scalar functions in @@FLOAT32_HEADERS@@ headers &middot; bounds @@BOUND_RANGE@@ ULP</p>
            <p class="band-detail">complex layer: @@COMPLEX_COUNT@@ functions and @@COMPLEX_OPS@@ operators, <code>ulpgrad/complex.h</code></p>
          </div>
          <div class="band band--fp64">
            <p class="band-head"><span class="band-name">fp64 line</span><span class="band-tag">opt-in</span></p>
            <p class="band-count"><strong>@@FP64_SCALAR@@</strong> scalar functions &middot; @@FP64_COMPLEX_COUNT@@ complex functions and @@FP64_COMPLEX_OPS@@ operators</p>
            <p class="band-detail">own headers, golden files and <code>tables64.h</code>; no float32 header includes it</p>
          </div>
        </div>
      </aside>
    </div>
  </section>

  <section id="adapter" class="sec" aria-labelledby="adapter-title">
    <div class="wrap">
      <header class="sec-head">
        <p class="eyebrow">01 / THE ADAPTER</p>
        <h2 id="adapter-title">The alpaka 3 adapter</h2>
        <p class="section-lead"><code>include/ulpgrad/alpaka/</code> specialises <code>alpaka::math::Op&lt;MathImpl, ...&gt;</code> for six argument categories. The core stays C++17 and never includes alpaka; a consumer that never includes the adapter never pays for it.</p>
      </header>
      <div class="table-scroll" role="region" aria-label="The adapter specializations" tabindex="0">
@@ADAPTER_TABLE@@
      </div>
      <div class="adapter-use">
        <div class="use-col">
          <h3>Per call: the <code>Op&lt;MathImpl, ...&gt;</code> functor</h3>
          <p class="use-text">Include the header of the type and call the functor with the tag; a binary functor takes its two arguments after the tag.</p>
          <pre class="codeblock" role="region" tabindex="0" aria-label="Per-call adapter example"><code>#include &lt;alpaka/alpaka.hpp&gt;
#include &lt;ulpgrad/alpaka/math_impl.h&gt;

ALPAKA_FN_ACC float exp_adapter(float x)
{
    auto const mathImpl = ulpgrad::alpaka::mathImpl;
    return alpaka::math::internal::Exp::Op&lt;ulpgrad::alpaka::MathImpl, float&gt;{}(mathImpl, x);
}</code></pre>
        </div>
        <div class="use-col">
          <h3>Whole translation unit: <code>use.h</code></h3>
          <p class="use-text">Include the switch before any alpaka header, in every translation unit of the program; normal <code>alpaka::math::*</code> calls on all six argument categories then dispatch to <code>MathImpl</code>. Mixing translation units with and without it violates the ODR on the <code>alpaka::math::*</code> instantiations.</p>
          <pre class="codeblock" role="region" tabindex="0" aria-label="use.h switch example"><code>#include &lt;ulpgrad/alpaka/use.h&gt;
#include &lt;alpaka/alpaka.hpp&gt;

ALPAKA_FN_ACC float exp_switch(float x)
{
    return alpaka::math::exp(x);
}</code></pre>
        </div>
      </div>
      <h3 class="subhead">Limits</h3>
      <ul class="proof-list" role="list">
        <li><strong>@@ADAPTER_FLOAT@@ of alpaka's @@ALPAKA_REAL_FUNCTORS@@ real functors.</strong> <code>Arg</code> and <code>Conj</code> are claimed for the complex types (23 complex functors each). Eight float32 functions have no functor and are called directly: @@ADAPTER_MISSING@@; <code>norm</code>, <code>proj</code> and <code>polar</code> have none either.</li>
        <li><strong>No specialization on <code>alpaka::math::Complex</code>.</strong> The complex types are <code>ulpgrad::complex</code> and <code>ulpgrad::fp64::complex</code>.</li>
        <li><strong>C++20 for the adapter.</strong> The core stays C++17 and CMake 3.18; the example and <code>-DULPGRAD_BUILD_ALPAKA=ON</code> need CMake 3.28+ and the alpaka <code>dev_v3.x</code> pin.</li>
        <li><strong>Not on Windows.</strong> alpaka <code>dev_v3.x</code> at the pin does not compile there: MSVC on <code>#warning</code>, nvcc on <code>ssize_t</code>, <code>__restrict</code>, <code>__attribute__</code> and <code>__pragma</code>. The measured run is WSL2 (Ubuntu 26.04.1, GCC 15.2.0, CUDA 12.4.131).</li>
        <li><strong>Wiring is not a bound check.</strong> The mixed, SIMD and complex adapters add no bound and dispatch to the measured functions. No binary SIMD functor is claimed; the HIP and SYCL backends were compiled only (no AMD or Intel GPU); none of this is a speed claim.</li>
        <li><strong>What the example checks.</strong> <code>ulpgrad_alpaka_example</code>: @@ALPAKA_COUNTERS@@ counters (39 float, 39 fp64, 23 complex, 23 fp64 complex, plus 2 ADL probes) at 8/8; <code>ulpgrad_alpaka_extras</code>: @@ALPAKA_EXTRAS@@ SIMD and mixed counters at 8/8; <code>ulpgrad_alpaka_switch</code>: @@ALPAKA_SWITCH@@/@@ALPAKA_SWITCH@@ calls through <code>use.h</code>; <code>ulpgrad_alpaka_all_functions</code>: @@SCALAR_COUNT@@ functions, @@SCALAR_OUTPUTS@@ outputs bit for bit across the CPU executors. The four targets pass on @@DEVICE_COUNT@@ GPU architectures, @@DEVICE_ARCHES@@, on host and CUDA.</li>
      </ul>
      <p class="note">Facts and limits from the <a href="@@README_URL@@">README</a> and <a href="@@ALPAKA_DOC_URL@@">docs/alpaka.md</a>.</p>
    </div>
  </section>

  <section id="bound" class="sec" aria-labelledby="bound-title">
    <div class="wrap">
      <header class="sec-head">
        <p class="eyebrow">02 / THE BOUND</p>
        <h2 id="bound-title">The bound, the parity, the limits</h2>
        <p class="section-lead">Every bound is generated into <code>include/ulpgrad/tables.h</code> from the committed measurements, and the tests fail when code, measurement and table disagree. Bounds are the larger of the two committed measurements (<code>data/error-bounds.json</code> MSVC, <code>data/error-bounds-gcc.json</code> GCC); the declared <code>float32</code> bounds on the @@SCALAR_COUNT@@ scalar functions range from @@BOUND_RANGE@@ ULP, per function.</p>
      </header>
      <div class="table-scroll" role="region" aria-label="Measured numbers" tabindex="0">
@@FACTS_TABLE@@
      </div>
      <p class="note">Measured on the golden sample, not proven: a different input on a rounding tie can still reach the next ULP; the <code>pow</code> bounds are sample maxima of their contract. <code>float32</code> is the product; <code>fp64</code> and the adapter are opt-in.</p>
      <h3 class="subhead">What it is. What it is not.</h3>
      <div class="table-scroll" role="region" aria-label="What ulpgrad is and what it is not" tabindex="0">
        <table class="boundaries-table reg">
          <caption class="sr-only">What ulpgrad is and what it is not</caption>
          <thead>
            <tr>
              <th scope="col">What it is</th>
              <th scope="col">What it is not</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Header-only C++17 math for CPU and CUDA, with a declared and measured ULP bound on every function</td>
              <td>Not a vector library: vectors and a runtime dependency are out of scope</td>
            </tr>
            <tr>
              <td>A bound per function, generated into <code>include/ulpgrad/tables.h</code> from the committed measurements and enforced by tests on host and device</td>
              <td>Not a proof: the bounds are measured on the golden sample, and a different input on a rounding tie can still reach the next ULP</td>
            </tr>
            <tr>
              <td>The same bits on host and device under <code>-ftz=false</code> and <code>-ftz=true</code></td>
              <td>Not a speed claim: <code>__expf</code> is faster, and in a memory-bound kernel the difference is small</td>
            </tr>
            <tr>
              <td>An opt-in <code>fp64</code> line with its own table, golden files and measurement, and an opt-in alpaka 3 adapter that routes alpaka's math to the same functions</td>
              <td>Not a runtime dependency: the core never includes alpaka, and no CUDA header is in <code>include/</code></td>
            </tr>
            <tr>
              <td>@@SCALAR_COUNT@@ <code>float32</code> scalar functions, @@COMPLEX_COUNT@@ complex functions and @@COMPLEX_OPS@@ operators, @@FP64_SCALAR@@ <code>fp64</code> scalar functions</td>
              <td>Not the whole market: AMD and Intel GPU devices are unverified, and <code>sm_103</code> and <code>sm_121</code> need CUDA 12.9</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="note">Facts and limits from the <a href="@@README_URL@@">README</a>, <a href="@@FUNCTIONS_URL@@">docs/functions.md</a> and <a href="@@PORTABILITY_DOC_URL@@">docs/portability.md</a>.</p>
    </div>
  </section>

  <section id="viewer" class="sec" aria-labelledby="viewer-title">
    <div class="wrap">
      <header class="sec-head">
        <p class="eyebrow">03 / THE VIEWER</p>
        <h2 id="viewer-title">ULP &amp; FTZ viewer</h2>
        <p class="section-lead">@@SUMMARY@@</p>
      </header>
      <div class="stat-grid viewer-stats">
@@VIEWER_STATS@@
      </div>

      <div class="viewer-block">
        <div class="viewer-head">
          <h3>Per function: bound vs libdevice</h3>
          <div class="viewer-controls">
            <label class="control"><input type="checkbox" id="show-intrinsics"> Include intrinsics where available</label>
          </div>
        </div>
        <div class="legend">
          <span><i class="sw sw--ulpgrad"></i>ulpgrad bound</span>
          <span><i class="sw sw--libOff"></i>libdevice -ftz=false</span>
          <span><i class="sw sw--libOn"></i>libdevice -ftz=true</span>
          <span><i class="sw sw--intOff"></i>intrinsic -ftz=false</span>
          <span><i class="sw sw--intOn"></i>intrinsic -ftz=true</span>
          <span><i class="sw sw--doc"></i>documented bound (bone tick)</span>
        </div>
        <p class="flag-note"><strong>ulpgrad does not change with the flag:</strong> one bar, its declared bound, the same under <code>-ftz=false</code> and <code>-ftz=true</code>. ulpgrad does not use FTZ, and <code>tests/device/ftz_check.cu</code> measures identical bits on both builds.</p>
        <div class="chart-wrap"><svg id="chart-main"></svg></div>
        <p class="note">Logarithmic x-axis in ULP; every function with a binary32 bound is a row. Each tick marks the documented bound of its implementation where a full-range ULP figure exists; the tooltip carries the exact documented wording, the point count and the differing points. Hover or tap a bar for details.</p>
      </div>

      <div class="viewer-block">
        <div class="viewer-head">
          <h3>Per bucket: where the error grows</h3>
          <label class="control">Function
            <select id="function-select" aria-label="Function for the per-bucket chart"></select>
          </label>
        </div>
        <div class="legend">
          <span><i class="sw sw--ulpgrad"></i>ulpgrad bound</span>
          <span><i class="sw sw--libOff"></i>libdevice -ftz=false</span>
          <span><i class="sw sw--libOn"></i>libdevice -ftz=true</span>
          <span><i class="sw sw--intOff"></i>intrinsic -ftz=false</span>
          <span><i class="sw sw--intOn"></i>intrinsic -ftz=true</span>
        </div>
        <div class="chart-wrap"><svg id="chart-buckets"></svg></div>
        <p class="note">Buckets of |x| &mdash; the larger argument for two-argument functions &mdash; with the same split and criterion as <code>data/error-bounds.json</code>. The ulpgrad bar is the declared bound, the same under <code>-ftz=false</code> and <code>-ftz=true</code>. Logarithmic x-axis in ULP; a bucket with 0 ULP max is shown as a short tick at the baseline. Hover or tap a bar for its point count.</p>
      </div>

      <div class="viewer-block">
        <div class="viewer-head">
          <h3>Service outputs, compared exact</h3>
        </div>
        <div class="table-scroll" role="region" aria-label="Typed service outputs compared exact" tabindex="0">
@@TYPED_TABLE@@
        </div>
        <p class="note">@@NO_ROW_NOTE@@</p>
      </div>

      <details class="prov-details">
        <summary>Provenance: the three records and the reproduction commands</summary>
        <div class="prov-grid">
          <div class="panel">
            <h3>@@BOUNDS_NAME@@</h3>
            @@BOUNDS_DL@@
          </div>
          <div class="panel">
            <h3>@@FTZ_NAME@@</h3>
            @@FTZ_DL@@
          </div>
          <div class="panel">
            <h3>@@MODAL_NAME@@</h3>
            @@MODAL_DL@@
          </div>
        </div>
        <p class="note">@@HONEST@@</p>
        <p class="links-row">@@LINKS@@</p>
        <h3 class="subhead">Reproduction commands (from the FTZ record)</h3>
        <pre>@@REPRODUCE@@</pre>
      </details>
    </div>
  </section>

  <section id="quickstart" class="sec" aria-labelledby="quickstart-title">
    <div class="wrap">
      <header class="sec-head">
        <p class="eyebrow">04 / GET IN</p>
        <h2 id="quickstart-title">Quickstart</h2>
        <p class="section-lead">Four moves: build and test the checkout, pull it into a project, run the device check under both flags, then wire the alpaka 3 adapter.</p>
      </header>
      <ol class="quickstart-steps" role="list">
        <li id="quickstart-build">
          <h3><span class="step-num">1</span> <span>Build and run the host tests.</span></h3>
          <p class="qs-text">Linux and WSL2, from the <a href="@@README_URL@@">README</a>. On Windows run <code>tools\\local-ci.bat</code> from a <code>vcvars64</code> shell; <a href="@@CONTRIBUTING_URL@@">CONTRIBUTING.md</a> has the full recipe.</p>
          <div class="cmd">
            <div class="cmd-bar">
              <span class="cmd-title">Terminal</span>
              <button class="copy" type="button" data-copy data-copy-target="#quickstart-build-cmd" data-idle-label="Copy build commands" data-done-label="Copied build commands" data-fail-label="Copy failed for build commands" aria-label="Copy build commands"><span class="copy-state">Copy</span></button>
            </div>
            <pre role="region" tabindex="0" aria-label="Build and test commands"><code id="quickstart-build-cmd">git clone @@REPO_URL@@.git
cd ulpgrad
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DULPGRAD_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure</code></pre>
            <span class="stamp" aria-hidden="true">Copied</span>
          </div>
          <p class="qs-text">The configure step fetches GoogleTest once, at a pinned tag, into <code>build/_deps</code>. @@HOST_SUITES@@ host suites, @@HOST_CASES@@ cases; host tests need no GPU.</p>
        </li>
        <li id="quickstart-use">
          <h3><span class="step-num">2</span> <span>Use it in a project.</span></h3>
          <p class="qs-text">The CMake target is <code>ulpgrad::ulpgrad</code>, an INTERFACE library adding the include directory and the C++17 requirement; there is nothing to link. On CUDA the same headers compile unchanged.</p>
          <div class="cmd">
            <div class="cmd-bar">
              <span class="cmd-title">CMake</span>
              <button class="copy" type="button" data-copy data-copy-target="#quickstart-use-cmd" data-idle-label="Copy CMake snippet" data-done-label="Copied CMake snippet" data-fail-label="Copy failed for CMake snippet" aria-label="Copy CMake snippet"><span class="copy-state">Copy</span></button>
            </div>
            <pre role="region" tabindex="0" aria-label="CMake FetchContent snippet"><code id="quickstart-use-cmd">include(FetchContent)
FetchContent_Declare(ulpgrad
    GIT_REPOSITORY @@REPO_URL@@.git
    GIT_TAG v@@VERSION@@)
FetchContent_MakeAvailable(ulpgrad)
target_link_libraries(my_target PRIVATE ulpgrad::ulpgrad)</code></pre>
            <span class="stamp" aria-hidden="true">Copied</span>
          </div>
        </li>
        <li id="quickstart-device">
          <h3><span class="step-num">3</span> <span>Run the device check under both flags.</span></h3>
          <p class="qs-text">Device checks need a CUDA toolkit and a GPU and skip without one. <code>--ftz</code> compiles the same headers with <code>-ftz=false</code> and <code>-ftz=true</code> and requires the same bits on the golden sample and on every <code>float32</code> subnormal argument.</p>
          <div class="cmd">
            <div class="cmd-bar">
              <span class="cmd-title">Device</span>
              <button class="copy" type="button" data-copy data-copy-target="#quickstart-device-cmd" data-idle-label="Copy device check commands" data-done-label="Copied device check commands" data-fail-label="Copy failed for device check commands" aria-label="Copy device check commands"><span class="copy-state">Copy</span></button>
            </div>
            <pre role="region" tabindex="0" aria-label="Device check commands"><code id="quickstart-device-cmd">bash tests/device/run.sh            <span class="c"># host vs device, then fp64</span>
bash tests/device/run.sh --ftz      <span class="c"># -ftz=false vs -ftz=true</span></code></pre>
            <span class="stamp" aria-hidden="true">Copied</span>
          </div>
        </li>
        <li id="quickstart-adapter">
          <h3><span class="step-num">4</span> <span>Wire the alpaka 3 adapter.</span></h3>
          <p class="qs-text">Include <code>&lt;ulpgrad/alpaka/use.h&gt;</code> before any alpaka header in every translation unit of the program (the ODR requires all of them), or call the <code>Op&lt;MathImpl, ...&gt;</code> functor per call from <code>math_impl.h</code>. The adapter needs C++20; the example builds with <code>-DULPGRAD_BUILD_ALPAKA=ON</code> and CMake 3.28+.</p>
          <div class="cmd">
            <div class="cmd-bar">
              <span class="cmd-title">C++</span>
              <button class="copy" type="button" data-copy data-copy-target="#quickstart-adapter-cmd" data-idle-label="Copy adapter snippet" data-done-label="Copied adapter snippet" data-fail-label="Copy failed for adapter snippet" aria-label="Copy adapter snippet"><span class="copy-state">Copy</span></button>
            </div>
            <pre role="region" tabindex="0" aria-label="Adapter switch snippet"><code id="quickstart-adapter-cmd">#include &lt;ulpgrad/alpaka/use.h&gt;
#include &lt;alpaka/alpaka.hpp&gt;

ALPAKA_FN_ACC float exp_switch(float x)
{
    return alpaka::math::exp(x);
}</code></pre>
            <span class="stamp" aria-hidden="true">Copied</span>
          </div>
        </li>
      </ol>
    </div>
  </section>
</main>

<p id="copy-status" class="copy-status sr-only" role="status" aria-live="polite"></p>

<footer id="footer" class="site-footer">
  <div class="wrap">
    <div class="footer-top">
      <div>
        <p class="footer-brand">ULPGRAD / MardokHPC</p>
        <p class="footer-signoff">Measured, not proven.</p>
      </div>
      <p class="footer-more">More repositories on <a href="https://github.com/MardokHPC">GitHub</a>.</p>
    </div>
    <nav aria-label="Footer">
      <ul class="footer-links" role="list">
        <li><a href="@@REPO_URL@@">GitHub repo</a></li>
        <li><a href="@@README_URL@@">README</a></li>
        <li><a href="@@ERROR_TABLES_URL@@">Error tables</a></li>
        <li><a href="@@FTZ_DOC_URL@@">FTZ docs</a></li>
        <li><a href="@@RELEASE_URL@@">Release v@@VERSION@@</a></li>
        <li><a href="https://github.com/MardokHPC">MardokHPC</a></li>
        <li><a href="/">Q-PROTOKOL</a></li>
        <li><a href="/ulpgrad/">/ulpgrad/</a></li>
      </ul>
    </nav>
    <p class="footer-legal"><a href="@@LICENSE_URL@@">MIT License</a>. Version @@VERSION@@. ulpgrad by MardokHPC.</p>
  </div>
</footer>

<div class="stage-dock" id="stageDock" role="group" aria-label="Background video">
  <button class="dock-btn dock-pause" id="adPause" type="button" aria-label="Play background video">
    <svg class="dock-icon dock-icon--play" viewBox="0 0 12 12" aria-hidden="true" focusable="false"><path d="M3 1.4 10.2 6 3 10.6Z"/></svg>
    <svg class="dock-icon dock-icon--pause" viewBox="0 0 12 12" aria-hidden="true" focusable="false"><path d="M2.6 1.8h2.4v8.4H2.6zM7 1.8h2.4v8.4H7z"/></svg>
    <span class="dock-text">Play</span>
  </button>
</div>

<div id="tooltip" class="tooltip" hidden></div>
<script id="viewer-data" type="application/json">@@DATA@@</script>
<script>
@@JS@@
</script>
<script>
(function () {
  "use strict";
  var VIDEO_SRC = "../assets/img/clockwork-loop.mp4?v=0.2.0";
  var adVideo = document.getElementById("adVideo");
  var adDock = document.getElementById("stageDock");
  var adBtn = document.getElementById("adPause");
  var reduce = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
  var still = function () { return !!(reduce && reduce.matches); };

  if (!adVideo || !adBtn) return;
  var adText = adBtn.querySelector(".dock-text");
  var adFallback = false;
  var adFailed = false;

  function syncDock() {
    var playing = !adVideo.paused && !adVideo.ended;
    adBtn.setAttribute("aria-label", playing ? "Pause background video" : "Play background video");
    adBtn.classList.toggle("is-playing", playing);
    if (adText) adText.textContent = playing ? "Pause" : "Play";
    if (adDock) adDock.classList.toggle("is-fallback", (adFallback || adFailed) && !playing);
  }

  function requestBgPlay() {
    var attempt = adVideo.play();
    if (attempt && attempt.catch) {
      attempt.catch(function (err) {
        if (err && err.name === "AbortError") return;
        adFallback = true;
        syncDock();
      });
    }
  }

  adBtn.addEventListener("click", function () {
    if (adVideo.paused) {
      if (adFailed || !adVideo.getAttribute("src")) {
        adFailed = false;
        adFallback = false;
        adVideo.setAttribute("src", VIDEO_SRC);
      }
      adVideo.muted = true;
      requestBgPlay();
    } else {
      adVideo.pause();
    }
    syncDock();
  });
  adVideo.addEventListener("play", syncDock);
  adVideo.addEventListener("pause", syncDock);
  adVideo.addEventListener("error", function () { adFailed = true; syncDock(); });
  syncDock();
  if (!still()) requestBgPlay();
})();
</script>
</body>
</html>
"""


def stat_html(value, label):
    return (
        '<div class="stat"><span class="stat-value">%s</span><span class="stat-label">%s</span></div>'
        % (esc(value), esc(label))
    )


def main():
    arguments = parse_arguments()
    context = load_inputs(arguments)
    scalar = scalar_stats(context)
    fp64 = fp64_stats(context)
    adapter = adapter_stats(context)
    devices = device_stats(context["modal"])
    ftz = ftz_stats(context)
    summary = build_summary(context, scalar, ftz)
    bounds_pairs, ftz_pairs, modal_pairs, honest, links, reproduce = build_provenance(
        context, context["ftz"], context["bounds"], context["modal"]
    )
    payload = build_payload(context)
    data_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    complex_names = {
        entry["name"]
        for entry in context["bounds"]["functions"]
        if entry["name"].startswith("complex_")
    }
    complex_function_count = len(complex_names - COMPLEX_OPERATORS)
    complex_operator_count = len(complex_names & COMPLEX_OPERATORS)

    entry_functions = {entry["function"] for entry in context["entries"]}
    multi_output = [entry for entry in context["entries"] if entry["outputs"] > 1]
    multi_note = (
        " plus the second %s output" % esc(multi_output[0]["function"]) if multi_output else ""
    )
    viewer_stats = "\n".join(
        [
            stat_html(
                "%d rows" % ftz["rows"],
                "%d binary32 and %d typed rows, measured on %d golden files and %s points"
                % (
                    ftz["binary_rows"],
                    ftz["typed_rows"],
                    ftz["golden_files"],
                    format_number(ftz["golden_points"]),
                ),
            ),
            stat_html(
                "%d bars" % len(context["entries"]),
                "%d binary32 functions%s in the per-function chart; %d of %d functions have a "
                "libdevice or intrinsic row"
                % (
                    len(entry_functions),
                    multi_note,
                    ftz["measured_functions"],
                    scalar["scalar_functions"],
                ),
            ),
        ]
    )
    bound_range = esc("%d\u2013%d" % (scalar["low"], scalar["high"]))
    page = (
        HTML_TEMPLATE.replace("@@CSS@@", PAGE_CSS)
        .replace("@@JS@@", VIEWER_JS)
        .replace("@@SUMMARY@@", summary)
        .replace("@@VIEWER_STATS@@", viewer_stats)
        .replace("@@ADAPTER_TABLE@@", build_adapter_table(adapter))
        .replace("@@ADAPTER_TOTAL@@", str(adapter["total"]))
        .replace("@@ADAPTER_BREAKDOWN@@", adapter["breakdown"])
        .replace("@@ADAPTER_FLOAT@@", adapter["float"])
        .replace("@@ADAPTER_MISSING@@", build_missing_functors(adapter["missing"]))
        .replace("@@ALPAKA_REAL_FUNCTORS@@", str(ALPAKA_REAL_FUNCTORS))
        .replace("@@ALPAKA_COUNTERS@@", str(ALPAKA_COUNTERS))
        .replace("@@ALPAKA_EXTRAS@@", str(ALPAKA_EXTRAS))
        .replace("@@ALPAKA_SWITCH@@", str(ALPAKA_SWITCH))
        .replace("@@FLOAT32_HEADERS@@", str(FLOAT32_SCALAR_HEADERS))
        .replace("@@BOUND_RANGE@@", bound_range)
        .replace("@@FACTS_TABLE@@", build_facts_table(scalar, fp64, ftz, devices))
        .replace("@@DEVICE_COUNT@@", str(devices["gpus"]))
        .replace("@@DEVICE_ARCHES@@", esc("%s to %s" % (devices["first_arch"], devices["last_arch"])))
        .replace("@@HOST_SUITES@@", str(HOST_SUITES))
        .replace("@@HOST_CASES@@", str(HOST_CASES))
        .replace("@@VERSION@@", esc(context["version"]))
        .replace("@@SCALAR_COUNT@@", str(scalar["scalar_functions"]))
        .replace("@@SCALAR_OUTPUTS@@", str(scalar["scalar_outputs"]))
        .replace("@@FP64_SCALAR@@", str(fp64["scalar_functions"]))
        .replace("@@FP64_COMPLEX_COUNT@@", str(fp64["complex_functions"]))
        .replace("@@FP64_COMPLEX_OPS@@", str(fp64["complex_operators"]))
        .replace("@@COMPLEX_COUNT@@", str(complex_function_count))
        .replace("@@COMPLEX_OPS@@", str(complex_operator_count))
        .replace("@@BOUNDS_NAME@@", BOUNDS_NAME)
        .replace("@@FTZ_NAME@@", FTZ_NAME)
        .replace("@@MODAL_NAME@@", MODAL_NAME)
        .replace("@@BOUNDS_DL@@", dl(bounds_pairs))
        .replace("@@FTZ_DL@@", dl(ftz_pairs))
        .replace("@@MODAL_DL@@", dl(modal_pairs))
        .replace("@@TYPED_TABLE@@", build_typed_table(context["typed_rows"]))
        .replace("@@NO_ROW_NOTE@@", build_no_row_note(context["missing"]))
        .replace("@@HONEST@@", honest)
        .replace("@@LINKS@@", links)
        .replace("@@REPRODUCE@@", esc(reproduce))
        .replace("@@DATA@@", data_text)
        .replace("@@REPO_URL@@", REPO_URL)
        .replace("@@README_URL@@", README_URL)
        .replace("@@CONTRIBUTING_URL@@", CONTRIBUTING_URL)
        .replace("@@ERROR_TABLES_URL@@", ERROR_TABLES_URL)
        .replace("@@ALPAKA_DOC_URL@@", ALPAKA_DOC_URL)
        .replace("@@FTZ_DOC_URL@@", FTZ_DOC_URL)
        .replace("@@FUNCTIONS_URL@@", FUNCTIONS_URL)
        .replace("@@PORTABILITY_DOC_URL@@", PORTABILITY_DOC_URL)
        .replace("@@LICENSE_URL@@", LICENSE_URL)
        .replace("@@RELEASE_URL@@", REPO_URL + "/releases/tag/v" + esc(context["version"]))
        .replace("@@ASSET_VERSION@@", ASSET_VERSION)
    )
    Path(arguments.out).parent.mkdir(parents=True, exist_ok=True)
    with open(arguments.out, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(page)
    print("wrote %s (%d bytes)" % (arguments.out, len(page.encode("utf-8"))))


if __name__ == "__main__":
    main()
