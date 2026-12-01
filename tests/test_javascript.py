"""JavaScript repositories: runner detection, failure classification, and a real end-to-end
reproduction with Node's built-in test runner (skipped when Node is not installed)."""

import shutil
import sys

import pytest

from custodian import sandbox
from custodian.failures import classify, runner_kind
from custodian.github_client import Issue
from custodian.search import IssueIndex
from custodian.workflows import Context, reproduce
from custodian.workspace import RepoWorkspace
from custodian.config import Settings

from conftest import FakeGitHub, ScriptedModel, call, final

VITEST_ASSERTION = """ FAIL  src/clamp.test.ts > clamp > applies the upper bound
AssertionError: expected 9 to be 5 // Object.is equality

- Expected
+ Received

- 5
+ 9
 Test Files  1 failed (1)"""
VITEST_CRASH = """ FAIL  src/clamp.test.ts > clamp > applies the upper bound
TypeError: clamp is not a function
 Test Files  1 failed (1)"""
JEST_ASSERTION = """expect(received).toBe(expected) // Object.is equality

    Expected: 5
    Received: 9"""


def test_runner_kind():
    assert runner_kind(["npx", "vitest", "run", "a.test.ts"]) == "js"
    assert runner_kind(["npm", "test", "--", "a.test.js"]) == "js"
    assert runner_kind([r"C:\Program Files\nodejs\npm.cmd", "test"]) == "js"
    assert runner_kind(["node", "--test", "a.test.mjs"]) == "js"
    assert runner_kind(["python", "-m", "pytest"]) == "pytest"
    assert runner_kind(["python", "tests/runtests.py"]) == "other"


def test_js_classification():
    assert classify(VITEST_ASSERTION, False, is_js=True).is_assertion_failure
    assert classify(JEST_ASSERTION, False, is_js=True).is_assertion_failure
    assert not classify(VITEST_CRASH, False, is_js=True).is_assertion_failure
    assert not classify("Error: Cannot find module './clamp'", False, is_js=True).is_assertion_failure
    assert not classify("No test files found, exiting with code 1", False, is_js=True).is_assertion_failure


# node:test output from Node 20, which does not print the error's type for crashes.
NODE20_CRASH = """not ok 1 - upper
  ---
  duration_ms: 0.71
  failureType: 'testCodeFailure'
  error: 'clamp.nope is not a function'
  code: 'ERR_TEST_FAILURE'
  stack: |-
    TestContext.<anonymous> (file:///repo/src/clamp.test.mjs:3:29)
  ..."""
NODE20_ASSERTION = """not ok 1 - upper
  ---
  duration_ms: 0.80
  failureType: 'testCodeFailure'
  error: |-
    Expected values to be strictly equal:

    9 !== 5

  code: 'ERR_ASSERTION'
  name: 'AssertionError'
  ..."""
NODE20_UNKNOWN_THROW = NODE20_CRASH.replace("clamp.nope is not a function", "boom")


def test_crashes_are_recognized_without_the_error_type():
    crash = classify(NODE20_CRASH, False, is_js=True)
    assert not crash.is_assertion_failure and "TypeError" in crash.reason
    assert classify(NODE20_ASSERTION, False, is_js=True).is_assertion_failure
    assert not classify(NODE20_UNKNOWN_THROW, False, is_js=True).is_assertion_failure
    reference = classify("Error: hi is not defined", False, is_js=True)
    assert "ReferenceError" in reference.reason


def test_js_test_file_names(tmp_path):
    ws = RepoWorkspace(tmp_path)
    for name in ("src/a.test.ts", "src/a.spec.jsx", "src/a.test.mjs", "src/a.test.cts", "__tests__/a.js"):
        ws.write_test_file(name, "// test")
    try:
        ws.write_test_file("src/clamp.js", "// not a test")
    except Exception:
        return
    raise AssertionError("non-test JavaScript files must be refused")


NODE_TEST = (
    "import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
    "import { clamp } from './clamp.mjs';\n"
)


@pytest.fixture
def js_ctx(tmp_path):
    root = tmp_path / "jsdemo"
    (root / "src").mkdir(parents=True)
    (root / "package.json").write_text('{"name": "jsdemo", "type": "module"}\n')
    (root / "src" / "clamp.mjs").write_text("export function clamp(x, lo, hi) {\n  return Math.max(x, lo);\n}\n")
    issue = Issue(3, "clamp ignores hi", "clamp(9, 0, 5) returns 9", "open")

    def make(model):
        return Context(
            settings=Settings(allowed_commands=[["node", "--test"]], command_timeout=60, max_steps=6),
            model=model,
            github=FakeGitHub([issue]),
            issue=issue,
            comments=[],
            repo_labels=set(),
            index=IssueIndex([issue]),
            workspace=RepoWorkspace(root),
        )

    return make


def claim(content):
    return ScriptedModel([
        call("write_test_file", path="src/clamp.test.mjs", content=content),
        final({"reproduced": True, "test_path": "src/clamp.test.mjs",
               "command": "node --test src/clamp.test.mjs", "explanation": "clamp ignores hi"}),
    ])


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_node_assertion_failure_is_a_reproduction(js_ctx):
    test = NODE_TEST + "test('upper', () => { assert.equal(clamp(9, 0, 5), 5); });\n"
    result = reproduce(js_ctx(claim(test)))
    assert result.verified["reproduced"] is True, result.warnings


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_node_crash_is_rejected(js_ctx):
    test = NODE_TEST + "test('upper', () => { clamp.nope(); });\n"
    result = reproduce(js_ctx(claim(test)))
    assert result.verified["reproduced"] is False
    assert any("TypeError" in w for w in result.warnings), result.warnings


def test_local_runs_are_non_interactive(tmp_path):
    # JavaScript runners such as Vitest start in watch mode in a terminal; CI=1 and an empty
    # stdin make them run once, so the verifier never waits forever.
    script = "import os, sys; print(os.environ.get('CI'), sys.stdin.read() == '')"
    result = sandbox.run_command(tmp_path, f'{sys.executable} -c "{script}"', [[sys.executable]], timeout=30)
    assert result.output.strip() == "1 True"


def test_windows_resolves_npm_cmd(monkeypatch):
    monkeypatch.setattr(sandbox.os, "name", "nt")
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: rf"C:\Program Files\nodejs\{name}.cmd")
    assert sandbox.resolve_executable(["npm", "test"]) == [r"C:\Program Files\nodejs\npm.cmd", "test"]
