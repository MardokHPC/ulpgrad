#!/usr/bin/env python3
"""Release hygiene: the version has one owner and three places that quote it.

Compares the VERSION file, the version CMake derives from it, the tag the README
tells a consumer to fetch, and the newest released heading in CHANGELOG.md.
Exit 0 when they agree, 1 when one of them has drifted. No dependencies.

Run with no argument for the standalone check; ctest passes PROJECT_VERSION so
the comparison uses the number CMake actually configured with.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEMVER = re.compile(r"\d+\.\d+\.\d+")


def read(name):
    path = ROOT / name
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8", errors="replace")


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

    for problem in problems:
        print("FAIL %s" % problem)
    if problems:
        print("%d problem(s): the version has drifted." % len(problems))
        return 1
    print("version consistent: %s in VERSION, CMake, README and CHANGELOG." % version)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
