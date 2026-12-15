#!/usr/bin/env python3
"""Builds the static ULP/FTZ viewer page from the committed measurement JSON files.

Everything on the page comes from data/error-bounds.json and
data/ftz-comparison.json: the summary sentence, the charts and the provenance.
The output is one HTML file with inline CSS, JS and data; the only network
references are ordinary <a> links. No number is typed into the template.
"""

import argparse
import html
import json
import sys
from pathlib import Path

BOUNDS_NAME = "data/error-bounds.json"
FTZ_NAME = "data/ftz-comparison.json"
REPO_URL = "https://github.com/MardokHPC/ulpgrad"
README_URL = REPO_URL + "#readme"
FTZ_DOC_URL = REPO_URL + "/blob/main/docs/ftz.md"
SITE_URL = "https://mardokhpc.github.io/"


def esc(value):
    return html.escape(str(value), quote=True)


def format_number(value):
    return "{:,}".format(int(value))


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bounds", default=BOUNDS_NAME, help="declared bounds JSON")
    parser.add_argument("--ftz", default=FTZ_NAME, help="FTZ comparison JSON")
    parser.add_argument(
        "--out",
        default="site/ulpgrad/index.html",
        help="output HTML path (default: site/ulpgrad/index.html)",
    )
    return parser.parse_args()


def load_inputs(arguments):
    with open(arguments.bounds, encoding="utf-8") as stream:
        bounds_doc = json.load(stream)
    with open(arguments.ftz, encoding="utf-8") as stream:
        ftz_doc = json.load(stream)

    bounds_by_name = {}
    for entry in bounds_doc["functions"]:
        if entry.get("output", 0) != 0:
            continue
        bounds_by_name[entry["name"]] = entry

    rows = ftz_doc["rows"]
    libdevice_rows = [row for row in rows if not row["intrinsic"]]
    intrinsic_by_function = {row["function"]: row for row in rows if row["intrinsic"]}
    functions = [row["function"] for row in libdevice_rows]

    if not functions:
        sys.exit("error: the FTZ record carries no libdevice rows")
    for name in functions:
        if name not in bounds_by_name:
            sys.exit("error: %s has no entry in %s" % (name, arguments.bounds))
        bounds_entry = bounds_by_name[name]
        if bounds_entry.get("outputs", 1) != 1:
            sys.exit("error: %s has multiple outputs, the page expects one" % name)
        ftz_buckets = next(row["buckets"] for row in libdevice_rows if row["function"] == name)
        if [b["range"] for b in bounds_entry["buckets"]] != [b["range"] for b in ftz_buckets]:
            sys.exit("error: %s has different buckets in the two JSON files" % name)
        if [b["points"] for b in bounds_entry["buckets"]] != [b["points"] for b in ftz_buckets]:
            sys.exit("error: %s has different bucket point counts in the two JSON files" % name)
    for row in rows:
        if row["function"] not in bounds_by_name:
            sys.exit("error: %s row %s has no declared bound" % (row["function"], row["implementation"]))
        if len(row["buckets"]) != len(bounds_by_name[row["function"]]["buckets"]):
            sys.exit("error: %s bucket count disagrees" % row["implementation"])
    return bounds_doc, ftz_doc, bounds_by_name, libdevice_rows, intrinsic_by_function, functions


def build_summary(bounds_by_name, libdevice_rows, functions):
    total = len(libdevice_rows)
    over_off = sum(1 for row in libdevice_rows if row["over_bound_off"] > 0)
    over_on = sum(1 for row in libdevice_rows if row["over_bound_on"] > 0)
    steady = [
        row["function"]
        for row in libdevice_rows
        if row["differing_points"] == 0
        and row["max_ulp_on"] == row["max_ulp_off"]
    ]
    bounds = [bounds_by_name[name]["max_ulp"] for name in functions]
    low, high = min(bounds), max(bounds)

    first = (
        "With <code>-ftz=false</code>, %d of %d libdevice implementations are past the "
        "documented bound; with <code>-ftz=true</code>, %d of %d are." % (over_off, total, over_on, total)
    )
    if steady:
        verb = "is" if len(steady) == 1 else "are"
        second = " %s %s unchanged under the flag." % (", ".join(steady), verb)
    else:
        second = ""
    third = (
        " The declared <code>ulpgrad</code> bounds on these functions range from %d to %d ULP, "
        "not a single flat bound for every function." % (low, high)
    )
    stats = [
        ("%d / %d" % (over_off, total), "libdevice rows past documented bound, -ftz=false"),
        ("%d / %d" % (over_on, total), "libdevice rows past documented bound, -ftz=true"),
        ("%d–%d ULP" % (low, high), "declared ulpgrad bounds on these functions"),
    ]
    return first + second + third, stats


def build_payload(bounds_doc, ftz_doc, bounds_by_name, functions):
    bounds_payload = {}
    for name in functions:
        entry = bounds_by_name[name]
        bounds_payload[name] = {
            "max_ulp": entry["max_ulp"],
            "buckets": [
                {
                    "range": bucket["range"],
                    "max_ulp": bucket["max_ulp"],
                    "points": bucket["points"],
                }
                for bucket in entry["buckets"]
            ],
        }
    row_fields = (
        "function",
        "implementation",
        "intrinsic",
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
    for row in ftz_doc["rows"]:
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
        "functions": functions,
        "rows": rows_payload,
        "bounds_provenance": {
            "generated_by": bounds_doc.get("generated_by", ""),
            "date": bounds_doc.get("date", ""),
            "machine": bounds_doc.get("machine", {}),
            "function_rows": len(bounds_doc["functions"]),
        },
        "ftz_provenance": {
            "generated": ftz_doc.get("generated", ""),
            "device": ftz_doc.get("device", {}),
            "toolchain": ftz_doc.get("toolchain", {}),
        },
    }


def dl(pairs):
    return "<dl>" + "".join(
        "<dt>%s</dt><dd>%s</dd>" % (esc(name), value) for name, value in pairs
    ) + "</dl>"


def build_provenance(bounds_doc, ftz_doc, libdevice_rows, bounds_by_name, functions):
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
        ("entries", "%d float32 outputs" % len(bounds_doc.get("functions", []))),
    ]
    modified = ftz_doc.get("modified_tracked_files", [])
    modified_text = (
        ", ".join("<code>%s</code>" % esc(name) for name in modified)
        if modified
        else "none"
    )
    ftz_pairs = [
        ("file", "<code>%s</code>" % FTZ_NAME),
        ("generated", esc(ftz_doc.get("generated", ""))),
        ("commit", "<code>%s</code> on <code>%s</code>" % (esc(ftz_doc.get("commit", "")), esc(ftz_doc.get("branch", "")))),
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
            "nvcc %s, host MSVC %s"
            % (esc(toolchain.get("nvcc", "")), esc(toolchain.get("host_msvc", ""))),
        ),
        ("reference", "<code>%s</code>" % esc(ftz_doc.get("reference", ""))),
        (
            "sample",
            "%s golden files, %s points"
            % (format_number(ftz_doc.get("golden_files", 0)), format_number(ftz_doc.get("golden_points", 0))),
        ),
        (
            "flag probe",
            "<code>-ftz=false</code> %s, <code>-ftz=true</code> %s"
            % (esc(probe.get("ftz_off", "")), esc(probe.get("ftz_on", ""))),
        ),
        ("modified at run time", modified_text),
    ]
    reproduce = "\n".join(ftz_doc.get("reproduce", []))

    below = [
        row
        for row in libdevice_rows
        if row["documented_bound_ulp"] > 0 and row["max_ulp_off"] < row["documented_bound_ulp"]
    ]
    if below:
        example = below[0]
        measured_note = (
            " For example <code>%s</code> measures %d against a documented %d."
            % (
                esc(example["implementation"]),
                example["max_ulp_off"],
                example["documented_bound_ulp"],
            )
        )
    else:
        measured_note = ""
    honest = (
        "The <code>ulpgrad</code> bars are the declared bounds from "
        "<code>%s</code>, not measurements of this run. <code>ulpgrad</code> does not use FTZ: "
        "its bits and its bound are the same under <code>-ftz=false</code> and "
        "<code>-ftz=true</code>, and <code>tests/device/ftz_check.cu</code> measures that "
        "separately. The "
        "<code>libdevice</code> and intrinsic columns are measured on the same committed golden "
        "sample, not the documented maxima, so a measured figure can sit below the documented "
        "bound.%s Where no full-range ULP figure is documented, the row carries an absolute "
        "error or a formula instead and the tooltip shows the exact documented wording."
        % (BOUNDS_NAME, measured_note)
    )
    links = (
        '<a href="%s">ulpgrad on GitHub</a>'
        '<a href="%s">README</a>'
        '<a href="%s">docs/ftz.md</a>'
        % (REPO_URL, README_URL, FTZ_DOC_URL)
    )
    return bounds_pairs, ftz_pairs, honest, links, reproduce


CSS = r"""
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body {
  margin: 0;
  background: #0e1116;
  color: #d7dde5;
  font: 15px/1.6 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}
main { max-width: 76rem; margin: 0 auto; padding: 3rem 1.5rem 4rem; }
a { color: #8fb8ff; text-decoration: none; }
a:hover { text-decoration: underline; }
code, pre, .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
code { font-size: 0.93em; }
h1 {
  font: 600 1.9rem/1.2 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  letter-spacing: -0.02em;
  margin: 0;
}
h2 {
  font: 600 0.8rem/1 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  color: #7d8b9c;
  margin: 0 0 0.85rem;
}
h3 {
  font: 600 0.82rem/1.3 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  margin: 0 0 0.6rem;
  color: #d7dde5;
}
.top { display: flex; align-items: flex-start; justify-content: space-between; gap: 1rem; margin-bottom: 1.5rem; }
.sub { color: #9aa7b8; margin: 0.45rem 0 0; }
.back { font: 500 0.85rem/1 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #7d8b9c; white-space: nowrap; }
section { border-top: 1px solid #1e2530; margin-top: 2rem; padding-top: 1.4rem; }
.lede { color: #b6c2d1; margin: 0 0 1rem; max-width: 68rem; }
.stats { display: flex; flex-wrap: wrap; gap: 0.75rem; margin: 1rem 0 0; }
.stat { background: #131820; border: 1px solid #1e2530; border-radius: 8px; padding: 0.7rem 0.9rem; min-width: 12rem; flex: 1 1 12rem; }
.stat-value { display: block; font: 600 1.2rem/1.25 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: #e6edf5; }
.stat-label { display: block; font-size: 0.8rem; color: #8b98a9; margin-top: 0.2rem; }
.section-head { display: flex; align-items: baseline; justify-content: space-between; gap: 1rem; flex-wrap: wrap; margin-bottom: 0.5rem; }
.section-head h2 { margin: 0; }
.control { font-size: 0.85rem; color: #9aa7b8; display: inline-flex; align-items: center; gap: 0.45rem; }
.control input[type="checkbox"] { accent-color: #8fb8ff; }
select {
  background: #131820; color: #d7dde5; border: 1px solid #2b3440; border-radius: 6px;
  padding: 0.3rem 0.5rem; font: 0.9rem/1.2 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.legend { display: flex; flex-wrap: wrap; gap: 0.35rem 1rem; font-size: 0.8rem; color: #9aa7b8; margin: 0.4rem 0 0.6rem; }
.legend span { white-space: nowrap; }
.sw { display: inline-block; width: 0.8rem; height: 0.8rem; border-radius: 2px; vertical-align: -0.1rem; margin-right: 0.35rem; }
.sw.ulpgrad { background: #34d399; }
.sw.libOff { background: #60a5fa; }
.sw.libOn { background: #f87171; }
.sw.intOff { background: #a78bfa; }
.sw.intOn { background: #fb923c; }
.sw.doc { background: #f8fafc; height: 0.18rem; vertical-align: 0.2rem; width: 0.9rem; }
.chart-wrap { overflow-x: auto; padding: 0.25rem 0 0.4rem; }
svg { display: block; width: 100%; min-width: 760px; height: auto; }
svg text { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.bar { cursor: crosshair; }
.bar:hover { filter: brightness(1.18); }
.note { color: #8b98a9; font-size: 0.82rem; margin: 0.55rem 0 0; }
.flag-note {
  margin: 0.55rem 0 0.2rem; padding: 0.55rem 0.75rem;
  border-left: 3px solid #34d399; border-radius: 0 6px 6px 0;
  background: #131820; color: #c8d2df; font-size: 0.85rem;
}
.prov-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(20rem, 1fr)); gap: 1rem; }
.card { background: #131820; border: 1px solid #1e2530; border-radius: 8px; padding: 1rem; }
dl { margin: 0; display: grid; grid-template-columns: max-content 1fr; gap: 0.3rem 0.8rem; font-size: 0.85rem; }
dt { color: #7d8b9c; }
dd { margin: 0; color: #c8d2df; overflow-wrap: anywhere; }
.links { display: flex; flex-wrap: wrap; gap: 1rem; margin: 1rem 0 0; }
details { margin-top: 1rem; color: #9aa7b8; }
summary { cursor: pointer; }
pre { background: #131820; border: 1px solid #1e2530; border-radius: 6px; padding: 0.75rem; overflow-x: auto; font-size: 0.78rem; color: #c8d2df; }
.tooltip {
  position: fixed; z-index: 10; pointer-events: none; max-width: 20rem;
  background: #161b22; border: 1px solid #2b3440; border-radius: 6px;
  padding: 0.5rem 0.65rem; font-size: 0.78rem; line-height: 1.45; color: #d7dde5;
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.45);
}
.tooltip b { color: #f1f5f9; font-weight: 600; }
.tooltip .muted { color: #8b98a9; }
.tooltip .row { display: flex; justify-content: space-between; gap: 1rem; }
footer { margin-top: 2.5rem; color: #6b7887; font-size: 0.85rem; }
@media (max-width: 40rem) {
  main { padding: 2rem 1rem 3rem; }
  .top { flex-direction: column; }
}
"""

JS = r"""
(function () {
  "use strict";
  var DATA = JSON.parse(document.getElementById("viewer-data").textContent);
  var NS = "http:" + "//www.w3.org/2000/svg";  // SVG namespace URI, not a network fetch
  var COLORS = {
    ulpgrad: "#34d399",
    libOff: "#60a5fa",
    libOn: "#f87171",
    intOff: "#a78bfa",
    intOn: "#fb923c",
    doc: "#f8fafc",
    grid: "#1e2530",
    axis: "#6b7887",
    text: "#9aa7b8"
  };
  var LOG_BASE = Math.log10(0.5);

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
  function logScale(maxValue, top, bottom) {
    var maxExp = Math.max(1, Math.ceil(Math.log10(Math.max(maxValue || 1, 1))));
    var minExp = LOG_BASE;
    return {
      minExp: minExp,
      maxExp: maxExp,
      y: function (value) {
        if (value <= 0) { return bottom; }
        var exponent = Math.log10(value);
        var clamped = Math.max(minExp, Math.min(maxExp, exponent));
        return bottom - ((clamped - minExp) / (maxExp - minExp)) * (bottom - top);
      },
      ticks: function () {
        var ticks = [];
        for (var e = 0; e <= maxExp; e += 1) { ticks.push(Math.pow(10, e)); }
        return ticks;
      }
    };
  }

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

  var bounds = DATA.bounds;
  var functions = DATA.functions;
  var rows = DATA.rows;
  var libRows = rows.filter(function (row) { return !row.intrinsic; });
  var intrinsicByFunction = {};
  rows.filter(function (row) { return row.intrinsic; }).forEach(function (row) {
    intrinsicByFunction[row.function] = row;
  });
  var libByFunction = {};
  libRows.forEach(function (row) { libByFunction[row.function] = row; });

  function tipRow(label, value) {
    return '<div class="row"><span class="muted">' + escHtml(label) + "</span><span>" + value + "</span></div>";
  }
  function ulpText(value) {
    return value <= 0 ? "0 (exact)" : fmt(value) + " ULP";
  }

  function renderMain() {
    var svg = document.getElementById("chart-main");
    clear(svg);
    var showIntrinsics = document.getElementById("show-intrinsics").checked;
    var width = 1120, height = 440;
    var margin = { left: 58, right: 18, top: 18, bottom: 46 };
    var plotW = width - margin.left - margin.right;
    var plotH = height - margin.top - margin.bottom;
    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Per-function maximum ULP: ulpgrad declared bound against libdevice and intrinsics, with and without -ftz=true");

    var maxValue = 1;
    rows.forEach(function (row) {
      maxValue = Math.max(maxValue, row.max_ulp_off, row.max_ulp_on, row.documented_bound_ulp);
    });
    functions.forEach(function (name) { maxValue = Math.max(maxValue, bounds[name].max_ulp); });
    var scale = logScale(maxValue, margin.top, margin.top + plotH);
    var left = margin.left, bottom = margin.top + plotH;

    scale.ticks().forEach(function (value) {
      var y = scale.y(value);
      svg.appendChild(el("line", { x1: left, x2: left + plotW, y1: y, y2: y, stroke: COLORS.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: left - 8, y: y + 4, "text-anchor": "end", fill: COLORS.text, "font-size": 11 }, fmtAxis(value)));
    });
    svg.appendChild(el("line", { x1: left, x2: left, y1: margin.top, y2: bottom, stroke: COLORS.axis, "stroke-width": 1 }));
    svg.appendChild(el("line", { x1: left, x2: left + plotW, y1: bottom, y2: bottom, stroke: COLORS.axis, "stroke-width": 1 }));
    var yLabel = el("text", {
      x: 16, y: margin.top + plotH / 2, fill: COLORS.text, "font-size": 11,
      transform: "rotate(-90 16 " + (margin.top + plotH / 2) + ")", "text-anchor": "middle"
    }, "max ULP (log scale)");
    svg.appendChild(yLabel);

    var groupW = plotW / functions.length;
    var maxSlots = showIntrinsics ? 5 : 3;
    var slotW = (groupW * 0.84) / maxSlots;
    var barW = Math.max(4, slotW - 3);

    functions.forEach(function (name, index) {
      var groupStart = left + index * groupW;
      var groupCenter = groupStart + groupW / 2;
      var lib = libByFunction[name];
      var bound = bounds[name];
      var intrinsic = showIntrinsics ? intrinsicByFunction[name] : null;
      var bars = [
        {
          key: "ulpgrad", color: COLORS.ulpgrad, value: bound.max_ulp,
          tip: '<b>' + escHtml(name) + " · ulpgrad</b>" +
            tipRow("series", "declared bound") +
            tipRow("max ULP", fmt(bound.max_ulp)) +
            tipRow("-ftz=false / -ftz=true", "same bound, identical bits") +
            tipRow("source", "data/error-bounds.json")
        },
        {
          key: "libOff", color: COLORS.libOff, value: lib.max_ulp_off,
          tip: '<b>' + escHtml(name) + " · " + escHtml(lib.implementation) + "</b>" +
            tipRow("series", "libdevice, -ftz=false") +
            tipRow("max ULP", fmt(lib.max_ulp_off)) +
            tipRow("documented", escHtml(lib.documented)) +
            tipRow("points", fmt(lib.points)) +
            tipRow("differing", fmt(lib.differing_points))
        },
        {
          key: "libOn", color: COLORS.libOn, value: lib.max_ulp_on,
          tip: '<b>' + escHtml(name) + " · " + escHtml(lib.implementation) + "</b>" +
            tipRow("series", "libdevice, -ftz=true") +
            tipRow("max ULP", fmt(lib.max_ulp_on)) +
            tipRow("over bound", fmt(lib.over_bound_on)) +
            tipRow("documented", escHtml(lib.documented)) +
            tipRow("points", fmt(lib.points)) +
            tipRow("differing", fmt(lib.differing_points))
        }
      ];
      if (intrinsic) {
        bars.push({
          key: "intOff", color: COLORS.intOff, value: intrinsic.max_ulp_off,
          tip: '<b>' + escHtml(name) + " · " + escHtml(intrinsic.implementation) + "</b>" +
            tipRow("series", "intrinsic, -ftz=false") +
            tipRow("max ULP", fmt(intrinsic.max_ulp_off)) +
            tipRow("documented", escHtml(intrinsic.documented)) +
            tipRow("points", fmt(intrinsic.points)) +
            tipRow("differing", fmt(intrinsic.differing_points))
        });
        bars.push({
          key: "intOn", color: COLORS.intOn, value: intrinsic.max_ulp_on,
          tip: '<b>' + escHtml(name) + " · " + escHtml(intrinsic.implementation) + "</b>" +
            tipRow("series", "intrinsic, -ftz=true") +
            tipRow("max ULP", fmt(intrinsic.max_ulp_on)) +
            tipRow("over bound", fmt(intrinsic.over_bound_on)) +
            tipRow("documented", escHtml(intrinsic.documented)) +
            tipRow("points", fmt(intrinsic.points)) +
            tipRow("differing", fmt(intrinsic.differing_points))
        });
      }
      var startX = groupStart + (groupW - bars.length * slotW) / 2;
      bars.forEach(function (bar, barIndex) {
        var x = startX + barIndex * slotW + (slotW - barW) / 2;
        var y = scale.y(bar.value);
        var rect = el("rect", {
          x: x, y: y, width: barW, height: Math.max(1, bottom - y),
          fill: bar.color, rx: 1.5, "class": "bar"
        });
        attachTip(rect, bar.tip);
        svg.appendChild(rect);
        if (bar.key === "libOff" || bar.key === "libOn" || bar.key === "intOff" || bar.key === "intOn") {
          var row = bar.key.indexOf("int") === 0 ? intrinsicByFunction[name] : lib;
          if (row && row.documented_bound_ulp > 0) {
            var docY = scale.y(row.documented_bound_ulp);
            svg.appendChild(el("line", {
              x1: x - 1, x2: x + barW + 1, y1: docY, y2: docY,
              stroke: COLORS.doc, "stroke-width": 1.6, "pointer-events": "none"
            }));
          }
        }
      });
      svg.appendChild(el("text", {
        x: groupCenter, y: bottom + 20, "text-anchor": "middle",
        fill: COLORS.text, "font-size": 11
      }, name));
    });
  }

  function renderBuckets() {
    var svg = document.getElementById("chart-buckets");
    clear(svg);
    var showIntrinsics = document.getElementById("show-intrinsics").checked;
    var name = document.getElementById("function-select").value;
    var bound = bounds[name];
    var lib = libByFunction[name];
    var intrinsic = showIntrinsics ? intrinsicByFunction[name] : null;
    var buckets = bound.buckets;
    var intrinsicBuckets = intrinsic ? intrinsic.buckets : null;

    var width = 1120, height = 440;
    var margin = { left: 58, right: 18, top: 18, bottom: 50 };
    var plotW = width - margin.left - margin.right;
    var plotH = height - margin.top - margin.bottom;
    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Per-bucket max ULP for " + name + ": ulpgrad against libdevice with and without -ftz=true");

    var maxValue = 1;
    buckets.forEach(function (bucket, index) {
      maxValue = Math.max(maxValue, bucket.max_ulp, lib.buckets[index].max_ulp_off, lib.buckets[index].max_ulp_on);
      if (intrinsicBuckets) {
        maxValue = Math.max(maxValue, intrinsicBuckets[index].max_ulp_off, intrinsicBuckets[index].max_ulp_on);
      }
    });
    var scale = logScale(maxValue, margin.top, margin.top + plotH);
    var left = margin.left, bottom = margin.top + plotH;

    scale.ticks().forEach(function (value) {
      var y = scale.y(value);
      svg.appendChild(el("line", { x1: left, x2: left + plotW, y1: y, y2: y, stroke: COLORS.grid, "stroke-width": 1 }));
      svg.appendChild(el("text", { x: left - 8, y: y + 4, "text-anchor": "end", fill: COLORS.text, "font-size": 11 }, fmtAxis(value)));
    });
    svg.appendChild(el("line", { x1: left, x2: left, y1: margin.top, y2: bottom, stroke: COLORS.axis, "stroke-width": 1 }));
    svg.appendChild(el("line", { x1: left, x2: left + plotW, y1: bottom, y2: bottom, stroke: COLORS.axis, "stroke-width": 1 }));
    svg.appendChild(el("text", {
      x: 16, y: margin.top + plotH / 2, fill: COLORS.text, "font-size": 11,
      transform: "rotate(-90 16 " + (margin.top + plotH / 2) + ")", "text-anchor": "middle"
    }, "max ULP (log scale)"));

    var groupW = plotW / buckets.length;
    var maxSlots = showIntrinsics && intrinsicBuckets ? 5 : 3;
    var slotW = (groupW * 0.8) / maxSlots;
    var barW = Math.max(6, slotW - 4);

    buckets.forEach(function (bucket, index) {
      var groupStart = left + index * groupW;
      var groupCenter = groupStart + groupW / 2;
      var libBucket = lib.buckets[index];
      var intBucket = intrinsicBuckets ? intrinsicBuckets[index] : null;
      var bars = [
        {
          color: COLORS.ulpgrad, value: bucket.max_ulp, row: bound,
          tip: '<b>' + escHtml(name) + " · ulpgrad</b>" +
            tipRow("range", escHtml(bucket.range)) +
            tipRow("max ULP", ulpText(bucket.max_ulp)) +
            tipRow("-ftz=false / -ftz=true", "same bound, identical bits") +
            tipRow("points", fmt(bucket.points))
        },
        {
          color: COLORS.libOff, value: libBucket.max_ulp_off, row: lib, bucket: libBucket,
          tip: '<b>' + escHtml(name) + " · " + escHtml(lib.implementation) + "</b>" +
            tipRow("series", "libdevice, -ftz=false") +
            tipRow("range", escHtml(libBucket.range)) +
            tipRow("max ULP", ulpText(libBucket.max_ulp_off)) +
            tipRow("points", fmt(libBucket.points))
        },
        {
          color: COLORS.libOn, value: libBucket.max_ulp_on, row: lib, bucket: libBucket,
          tip: '<b>' + escHtml(name) + " · " + escHtml(lib.implementation) + "</b>" +
            tipRow("series", "libdevice, -ftz=true") +
            tipRow("range", escHtml(libBucket.range)) +
            tipRow("max ULP", ulpText(libBucket.max_ulp_on)) +
            tipRow("points", fmt(libBucket.points))
        }
      ];
      if (intrinsic && intBucket) {
        bars.push({
          color: COLORS.intOff, value: intBucket.max_ulp_off, row: intrinsic, bucket: intBucket,
          tip: '<b>' + escHtml(name) + " · " + escHtml(intrinsic.implementation) + "</b>" +
            tipRow("series", "intrinsic, -ftz=false") +
            tipRow("range", escHtml(intBucket.range)) +
            tipRow("max ULP", ulpText(intBucket.max_ulp_off)) +
            tipRow("points", fmt(intBucket.points))
        });
        bars.push({
          color: COLORS.intOn, value: intBucket.max_ulp_on, row: intrinsic, bucket: intBucket,
          tip: '<b>' + escHtml(name) + " · " + escHtml(intrinsic.implementation) + "</b>" +
            tipRow("series", "intrinsic, -ftz=true") +
            tipRow("range", escHtml(intBucket.range)) +
            tipRow("max ULP", ulpText(intBucket.max_ulp_on)) +
            tipRow("points", fmt(intBucket.points))
        });
      }
      var startX = groupStart + (groupW - bars.length * slotW) / 2;
      bars.forEach(function (bar, barIndex) {
        var x = startX + barIndex * slotW + (slotW - barW) / 2;
        var y = scale.y(bar.value);
        var rect = el("rect", {
          x: x, y: y, width: barW, height: Math.max(1, bottom - y),
          fill: bar.color, rx: 1.5, "class": "bar"
        });
        attachTip(rect, bar.tip);
        svg.appendChild(rect);
      });
      var label = bucket.range.replace(", ", ",").replace("inf", "∞");
      svg.appendChild(el("text", {
        x: groupCenter, y: bottom + 20, "text-anchor": "middle",
        fill: COLORS.text, "font-size": 11
      }, label));
    });
  }

  var select = document.getElementById("function-select");
  functions.forEach(function (name) {
    var option = document.createElement("option");
    option.value = name;
    option.textContent = name;
    select.appendChild(option);
  });
  var worst = libRows.reduce(function (best, row) {
    return row.max_ulp_on > best.max_ulp_on ? row : best;
  }, libRows[0]);
  select.value = worst.function;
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
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ulpgrad — ULP and FTZ viewer</title>
<meta name="description" content="Interactive view of ulpgrad declared ULP bounds against libdevice and the CUDA intrinsics, with and without -ftz=true.">
<style>
@@CSS@@
</style>
</head>
<body>
<main>
  <header class="top">
    <div>
      <h1>ulpgrad — ULP &amp; FTZ</h1>
      <p class="sub">Declared ULP bounds against libdevice and the CUDA intrinsics, with and without <code>-ftz=true</code>, from the committed measurements.</p>
    </div>
    <a class="back" href="@@SITE_URL@@">MardokHPC &#8599;</a>
  </header>

  <section>
    <h2>Summary</h2>
    <p class="lede">@@SUMMARY@@</p>
    <div class="stats">
@@STATS@@
    </div>
  </section>

  <section>
    <div class="section-head">
      <h2>Per function: bound vs libdevice</h2>
      <label class="control"><input type="checkbox" id="show-intrinsics"> Include intrinsics where available</label>
    </div>
    <div class="legend">
      <span><i class="sw ulpgrad"></i>ulpgrad bound</span>
      <span><i class="sw libOff"></i>libdevice -ftz=false</span>
      <span><i class="sw libOn"></i>libdevice -ftz=true</span>
      <span><i class="sw intOff"></i>intrinsic -ftz=false</span>
      <span><i class="sw intOn"></i>intrinsic -ftz=true</span>
      <span><i class="sw doc"></i>documented bound (white tick)</span>
    </div>
    <p class="flag-note"><strong>ulpgrad does not change with the flag:</strong> one bar, its declared bound, the same under <code>-ftz=false</code> and <code>-ftz=true</code>. ulpgrad does not use FTZ, and <code>tests/device/ftz_check.cu</code> measures identical bits on both builds.</p>
    <div class="chart-wrap"><svg id="chart-main"></svg></div>
    <p class="note">Logarithmic y-axis in ULP. Each white tick marks the documented bound of its implementation where a full-range ULP figure exists; the tooltip carries the exact documented wording and point count. Hover or tap a bar for details.</p>
  </section>

  <section>
    <div class="section-head">
      <h2>Per bucket: where the error grows</h2>
      <label class="control">Function
        <select id="function-select" aria-label="Function for the per-bucket chart"></select>
      </label>
    </div>
    <div class="legend">
      <span><i class="sw ulpgrad"></i>ulpgrad bound</span>
      <span><i class="sw libOff"></i>libdevice -ftz=false</span>
      <span><i class="sw libOn"></i>libdevice -ftz=true</span>
      <span><i class="sw intOff"></i>intrinsic -ftz=false</span>
      <span><i class="sw intOn"></i>intrinsic -ftz=true</span>
    </div>
    <div class="chart-wrap"><svg id="chart-buckets"></svg></div>
    <p class="note">Buckets of |x| — the larger argument for two-argument functions — with the same split and criterion as <code>data/error-bounds.json</code>. The ulpgrad bar is the declared bound, the same under <code>-ftz=false</code> and <code>-ftz=true</code>. Logarithmic y-axis in ULP; a bucket with 0 ULP max is shown as a tick at the baseline. Hover or tap a bar for its point count.</p>
  </section>

  <section>
    <h2>Provenance</h2>
    <div class="prov-grid">
      <div class="card">
        <h3>@@BOUNDS_NAME@@</h3>
        @@BOUNDS_DL@@
      </div>
      <div class="card">
        <h3>@@FTZ_NAME@@</h3>
        @@FTZ_DL@@
      </div>
    </div>
    <p class="note">@@HONEST@@</p>
    <p class="links">@@LINKS@@</p>
    <details>
      <summary>Reproduction commands (from the FTZ record)</summary>
      <pre>@@REPRODUCE@@</pre>
    </details>
  </section>

  <footer>Built by <code>tools/site_report.py</code> from the committed JSON files; no network requests.</footer>
</main>
<div id="tooltip" class="tooltip" hidden></div>
<script id="viewer-data" type="application/json">@@DATA@@</script>
<script>
@@JS@@
</script>
</body>
</html>
"""


def main():
    arguments = parse_arguments()
    bounds_doc, ftz_doc, bounds_by_name, libdevice_rows, intrinsic_by_function, functions = load_inputs(arguments)
    summary, stats = build_summary(bounds_by_name, libdevice_rows, functions)
    bounds_pairs, ftz_pairs, honest, links, reproduce = build_provenance(
        bounds_doc, ftz_doc, libdevice_rows, bounds_by_name, functions
    )
    payload = build_payload(bounds_doc, ftz_doc, bounds_by_name, functions)
    data_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    stats_html = "\n".join(
        '      <div class="stat"><span class="stat-value">%s</span><span class="stat-label">%s</span></div>'
        % (esc(value), esc(label))
        for value, label in stats
    )
    page = (
        HTML_TEMPLATE.replace("@@CSS@@", CSS)
        .replace("@@JS@@", JS)
        .replace("@@SUMMARY@@", summary)
        .replace("@@STATS@@", stats_html)
        .replace("@@BOUNDS_NAME@@", BOUNDS_NAME)
        .replace("@@FTZ_NAME@@", FTZ_NAME)
        .replace("@@BOUNDS_DL@@", dl(bounds_pairs))
        .replace("@@FTZ_DL@@", dl(ftz_pairs))
        .replace("@@HONEST@@", honest)
        .replace("@@LINKS@@", links)
        .replace("@@REPRODUCE@@", esc(reproduce))
        .replace("@@DATA@@", data_text)
        .replace("@@SITE_URL@@", SITE_URL)
    )
    Path(arguments.out).parent.mkdir(parents=True, exist_ok=True)
    with open(arguments.out, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(page)
    print("wrote %s (%d bytes)" % (arguments.out, len(page.encode("utf-8"))))


if __name__ == "__main__":
    main()
