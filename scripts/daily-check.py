#!/usr/bin/env python
"""The parts of the daily check (``.github/workflows/daily.yml``) that aren't
running tests::

    python scripts/daily-check.py versions
    python scripts/daily-check.py report RESULTS TARGET... --orange 3.41.0
        --python 3.15 --run-url URL --assignee LOGIN [--by-hand]

``versions`` prints what to test, as ``name=value`` lines: the newest
``orange`` on PyPI, the newest ``python`` it has Linux wheels for, and the
add-on's latest ``release`` on GitHub (its tag).

``report`` reads the results of the tests of each target (``main`` and the
release's tag) and reports failures in the issue "Breaks with Orange X.Y": it
opens the issue or, if it is open, comments on it, but only with the failures
that the issue doesn't list yet. The issue is assigned to ``LOGIN``, so GitHub
notifies them of it and of each comment. ``RESULTS`` has a folder per target:

- ``outcome``: how the test step ended (``success``, ``failure``, ...),
- ``failed.json``: pytest's ``lastfailed``, whose keys are the failed tests,
- ``packages``: the installed versions of Orange's packages.

The exit code is 1 for new failures and, with ``--by-hand``, for any failure.
Both use GitHub's ``gh`` and its ``GH_TOKEN``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

PYPI_URL = "https://pypi.org/pypi/orange3/json"
#: The wheels for normal (not free-threaded) CPython on Linux.
_LINUX_WHEEL = re.compile(r"-cp3(\d+)-cp3\d+-manylinux.*x86_64")
#: The most failures in one issue or comment, whose text GitHub limits to
#: 65,536 characters. The next run reports the rest.
MAX_FAILURES = 300


def gh(*args: str, text: str | None = None) -> str:
    """The output of GitHub's command-line tool, with ``text`` as its input."""
    done = subprocess.run(["gh", *args], input=text, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"gh {' '.join(args[:2])} failed: {done.stderr.strip()}")
    return done.stdout


def newest_versions(pypi: dict) -> dict[str, str]:
    """The newest Orange in PyPI's answer, and the newest Python for it."""
    minors = [int(m[1]) for f in pypi["urls"] if (m := _LINUX_WHEEL.search(f["filename"]))]
    return {"orange": pypi["info"]["version"], "python": f"3.{max(minors)}"}


def failures(results: Path, targets: list[str]) -> list[str]:
    """A line for each failure in the results, as the issue lists it."""
    lines = []
    for target in targets:
        folder = results / target
        outcome = folder / "outcome"
        if outcome.exists() and outcome.read_text().strip() == "success":
            continue
        failed = folder / "failed.json"
        tests = sorted(json.loads(failed.read_text())) if failed.exists() else []
        lines += [f"- `{target}`: `{test}`" for test in tests] or [
            f"- `{target}`: the tests didn't run, or didn't finish"
        ]
    return lines


def packages(results: Path, targets: list[str]) -> str:
    """The versions of Orange's packages in the first result that has them."""
    for target in targets:
        path = results / target / "packages"
        if path.exists() and (names := re.findall(r"^([\w-]+)==(\S+)$", path.read_text(), re.M)):
            return ", ".join(f"{name} {version}" for name, version in names)
    return "unknown"


def reported(issue: dict) -> set[str]:
    """The lines that this check wrote in the issue and its comments."""
    posts = [issue, *issue["comments"]]
    ours = [p["body"] for p in posts if p["author"]["login"].endswith("github-actions")]
    return {line.strip() for body in ours for line in body.splitlines()}


def report(found: list[str], title: str, intro: str, assignee: str) -> bool:
    """Report the failures that the open issue ``title`` doesn't list yet;
    whether there were any."""
    fields = "number,title,url,body,author,comments"
    issues = json.loads(gh("issue", "list", "--state=open", "--limit=500", f"--json={fields}"))
    issue = next((i for i in issues if i["title"] == title), None)
    known = reported(issue) if issue else set()
    new = [line for line in found if line not in known]
    if not new:
        print(f"::warning::Still failing, as {issue['url']} says; nothing new to report.")
        return False
    more = [f"- and {len(new) - MAX_FAILURES} more"] if len(new) > MAX_FAILURES else []
    body = "\n".join([intro, "", *new[:MAX_FAILURES], *more])
    if issue:
        print(gh("issue", "comment", str(issue["number"]), "--body-file=-", text=body))
    else:
        options = (f"--title={title}", f"--assignee={assignee}", "--body-file=-")
        print(gh("issue", "create", *options, text=body))
    return True


def main(argv: list[str] | None = None) -> int:
    """Run a command; the exit code."""
    parser = argparse.ArgumentParser(description="The daily check's versions and report.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("versions")
    command = commands.add_parser("report")
    command.add_argument("results", type=Path)
    command.add_argument("targets", nargs="+")
    for option in ("--orange", "--python", "--run-url", "--assignee"):
        command.add_argument(option, required=True)
    command.add_argument("--by-hand", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "versions":
        with urllib.request.urlopen(PYPI_URL, timeout=60) as response:
            versions = newest_versions(json.load(response))
        latest = json.loads(gh("release", "view", "--json=tagName"))
        for name, value in {**versions, "release": latest["tagName"]}.items():
            print(f"{name}={value}")
        return 0

    found = failures(args.results, args.targets)
    if not found:
        print(f"{' and '.join(args.targets)} work with Orange {args.orange}.")
        return 0
    print("\n".join(found))
    title = f"Breaks with Orange {'.'.join(args.orange.split('.')[:2])}"
    intro = (
        f"The daily check failed with Orange {args.orange} on Python {args.python}: "
        f"{args.run_url}\n\nInstalled: {packages(args.results, args.targets)}."
    )
    return int(report(found, title, intro, args.assignee) or args.by_hand)


if __name__ == "__main__":
    sys.exit(main())
