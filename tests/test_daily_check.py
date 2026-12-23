"""The daily check's report (``scripts/daily-check.py``, run by the daily
workflow): only new failures reach GitHub."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
TITLE = "Breaks with Orange 3.41"
MAIN, RELEASE = "- `main`: `tests/test_a.py::test_one`", "- `v1.0.4`: `tests/test_b.py::test_two`"


def load_script():
    path = ROOT / "scripts" / "daily-check.py"
    spec = importlib.util.spec_from_file_location("daily_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


daily = load_script()


@pytest.fixture
def check(tmp_path, monkeypatch):
    """Runs the report on the failed tests of main and the release (``None``:
    no result) with the open issues; gives the exit code and what it posted."""

    def run(main, release, issues=(), *options):
        for target, failed in (("main", main), ("v1.0.4", release)):
            if failed is not None:
                folder = tmp_path / target
                folder.mkdir(exist_ok=True)
                (folder / "outcome").write_text("failure\n" if failed else "success\n")
                (folder / "failed.json").write_text(json.dumps(dict.fromkeys(failed, True)))
                (folder / "packages").write_text("orange-canvas-core==0.2.11\norange3==3.41.0\n")
        posts = []

        def gh(*args, text=None):
            if args[:2] == ("issue", "list"):
                return json.dumps(list(issues))
            assert args[1] == "comment" or "--assignee=owner" in args  # who gets the e-mail
            posts.append((args[1], text))
            return "https://github.com/o/r/issues/1\n"

        monkeypatch.setattr(daily, "gh", gh)
        versions = ["--orange=3.41.0", "--python=3.15", "--run-url=https://run", "--assignee=owner"]
        code = daily.main(["report", str(tmp_path), "main", "v1.0.4", *versions, *options])
        return code, posts

    return run


def post(body, login="github-actions"):
    return {"body": body, "author": {"login": login}}


def issue(body, *comments, title=TITLE):
    return {"number": 1, "title": title, "url": "https://issue", "comments": list(comments)} | post(
        body, "app/github-actions"
    )


def test_passing_reports_nothing(check):
    assert check([], []) == (0, [])


def test_new_failures_open_an_issue(check):
    code, [(action, text)] = check(["tests/test_a.py::test_one"], ["tests/test_b.py::test_two"])
    assert (code, action) == (1, "create")
    assert text.splitlines()[-2:] == [MAIN, RELEASE]
    assert "Orange 3.41.0 on Python 3.15: https://run" in text
    assert "orange-canvas-core 0.2.11" in text


def test_only_unlisted_failures_are_commented(check):
    failed = ["tests/test_a.py::test_one"], ["tests/test_b.py::test_two"]
    listed = issue(MAIN, post(RELEASE))
    assert check(*failed, [listed]) == (0, [])
    assert check(*failed, [listed], "--by-hand") == (1, [])
    code, [(action, text)] = check(*failed, [issue(MAIN)])
    assert (code, action) == (1, "comment") and RELEASE in text and MAIN not in text
    # Someone else's comment doesn't silence the check, nor does another issue.
    assert check(*failed, [issue(MAIN, post(RELEASE, "someone"))])[0] == 1
    assert check(*failed, [issue(f"{MAIN}\n{RELEASE}", title="Another")])[1][0][0] == "create"


def test_missing_results_are_failures(check):
    code, [(_, text)] = check([], None)
    assert code == 1 and "- `v1.0.4`: the tests didn't run, or didn't finish" in text


def test_newest_python_with_linux_wheels():
    names = ["orange3-3.41.0-cp39-cp39-manylinux_2_28_x86_64.whl",
             "orange3-3.41.0-cp315-cp315-manylinux_2_28_x86_64.whl",
             "orange3-3.41.0-cp316-cp316t-manylinux_2_28_x86_64.whl",
             "orange3-3.41.0-cp316-cp316-macosx_11_0_arm64.whl"]  # fmt: skip
    pypi = {"info": {"version": "3.41.0"}, "urls": [{"filename": name} for name in names]}
    assert daily.newest_versions(pypi) == {"orange": "3.41.0", "python": "3.15"}
