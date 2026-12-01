"""Decide whether a failing test run shows a real assertion failure or just a crash.

A reproduction should fail because the code did the wrong thing (an assertion compared the
expected behavior with the actual behavior and they differed), not because the test itself is
broken (a typo, a missing fixture, an import error). Test runners report these two cases
differently, so each runner gets its own check:

* pytest: the short summary has one line per problem, such as
  "FAILED tests/test_x.py::test_y - assert 'A' == 'a'" (an assertion) or
  "FAILED tests/test_x.py::test_y - NameError: name 'z' is not defined" (a crash).
* unittest and Django's runtests.py: the final line reads "FAILED (failures=1)" for assertions
  and "FAILED (errors=1)" for crashes.
* JavaScript runners (npm test, Vitest, Jest, node --test): the run must show an assertion
  message (such as Vitest's "AssertionError: expected 9 to be 5" or Jest's "Expected: 5"), and
  no crash such as "TypeError: x is not a function" or setup problem such as "Cannot find module".
* Anything else: best effort, by looking for assertion messages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Extra pytest flags added when the verifier re-runs a test, so the short summary is always
# printed (-rfE) and tracebacks stay readable, even if the agent's command turned them off.
PYTEST_VERIFY_FLAGS = ["-rfE", "--tb=short"]

_PYTEST_SUMMARY = re.compile(r"^(FAILED|ERROR) (\S+)(?: - (.*))?$", re.MULTILINE)
_UNITTEST_SUMMARY = re.compile(r"^FAILED \(([^)]*)\)\s*$", re.MULTILINE)
_PYTEST_ASSERTION = ("assert", "AssertionError", "Failed: DID NOT RAISE")
_GENERIC_ASSERTION = ("AssertionError", "Expected:", "DID NOT RAISE")


@dataclass
class Verdict:
    is_assertion_failure: bool
    reason: str


JS_RUNNERS = {"npm", "npx", "pnpm", "yarn", "node", "bun", "vitest", "jest"}
_JS_SETUP_PROBLEMS = (
    "Cannot find module",
    "ERR_MODULE_NOT_FOUND",
    "Failed to load url",
    "Failed to resolve import",
    "No test files found",
    "No tests found",
    "Transform failed",
    "Could not find '",
    "SyntaxError",
)
# A crash shows as "TypeError: x is not a function" (Vitest, Jest) or, in node:test's TAP
# output, as a line reading "name: 'TypeError'".
_JS_CRASH = re.compile(r"^\s*(?:name: ')?(TypeError|ReferenceError|RangeError)(?:'|: )", re.MULTILINE)
# Not every runner prints the error's type. Node 20's TAP output, for example, shows only
# "error: 'clamp.nope is not a function'". These are the standard JavaScript engine messages
# for each kind of crash, so the type can be recognized from the message alone.
_JS_CRASH_MESSAGES = (
    ("is not a function", "TypeError"),
    ("is not a constructor", "TypeError"),
    ("is not iterable", "TypeError"),
    ("Cannot read properties of", "TypeError"),
    ("Cannot set properties of", "TypeError"),
    ("Cannot destructure", "TypeError"),
    ("is not defined", "ReferenceError"),
    ("before initialization", "ReferenceError"),
    ("Maximum call stack size exceeded", "RangeError"),
    ("Invalid array length", "RangeError"),
)
# node:test marks a test that threw anything other than an assertion error this way.
_NODE_TEST_CODE_FAILURE = "failureType: 'testCodeFailure'"
_JS_ASSERTION = ("AssertionError", "Expected:", "expect(", "ERR_ASSERTION")


def runner_kind(argv: list[str]) -> str:
    """Classify a test command as "pytest", "js", or "other" from its program name."""
    if "pytest" in argv:
        return "pytest"
    # Split on both separators, since a resolved Windows path ends in something like \npm.cmd.
    program = re.split(r"[\\/]", argv[0])[-1].lower() if argv else ""
    program = program.removesuffix(".cmd").removesuffix(".exe")
    if program in JS_RUNNERS or any(token in {"vitest", "jest"} for token in argv):
        return "js"
    return "other"


def classify(output: str, is_pytest: bool, is_js: bool = False) -> Verdict:
    if is_pytest:
        return _classify_pytest(output)
    if is_js:
        return _classify_js(output)
    if _UNITTEST_SUMMARY.search(output):
        return _classify_unittest(output)
    return _classify_generic(output)


def _classify_pytest(output: str) -> Verdict:
    entries = _PYTEST_SUMMARY.findall(output)
    if not entries:
        return Verdict(False, "pytest printed no FAILED lines, so the failure could not be confirmed")
    errors = [node for kind, node, _ in entries if kind == "ERROR"]
    if errors:
        return Verdict(False, f"pytest reported setup or collection errors in {errors[0]}")
    crashes = []
    assertions = 0
    for _kind, node, message in entries:
        message = (message or "").strip()
        if _is_truncated_assertion(message) or message.startswith(_PYTEST_ASSERTION):
            assertions += 1
        else:
            crashes.append(f"{node}: {message or 'unknown error'}")
    if crashes:
        return Verdict(False, f"The test crashed instead of failing an assertion ({crashes[0]})")
    return Verdict(True, f"{assertions} assertion failure(s)")


def _is_truncated_assertion(message: str) -> bool:
    """pytest shortens long summary lines with "...". "As..." can only be "AssertionError"."""
    if not message.endswith("...") or len(message) < 5:
        return False
    head = message[:-3]
    return any(marker.startswith(head) for marker in ("AssertionError", "assert ", "Failed: DID NOT RAISE"))


def _classify_unittest(output: str) -> Verdict:
    summary = _UNITTEST_SUMMARY.findall(output)[-1]
    counts = {key.strip(): int(value) for key, value in re.findall(r"(\w+)=(\d+)", summary)}
    failures, errors = counts.get("failures", 0), counts.get("errors", 0)
    if errors:
        return Verdict(False, f"The test run had {errors} error(s), meaning tests crashed instead of failing an assertion")
    if not failures:
        return Verdict(False, f"The run failed without any assertion failures ({summary})")
    return Verdict(True, f"{failures} assertion failure(s)")


def _classify_js(output: str) -> Verdict:
    for marker in _JS_SETUP_PROBLEMS:
        if marker in output:
            return Verdict(False, f"The test run hit a setup problem ({marker}), so the test never really ran")
    crash = _JS_CRASH.search(output)
    if crash:
        return Verdict(False, f"The test crashed with a {crash.group(1)} instead of failing an assertion")
    for message, kind in _JS_CRASH_MESSAGES:
        if message in output:
            return Verdict(False, f"The test crashed with a {kind} ({message}) instead of failing an assertion")
    if _NODE_TEST_CODE_FAILURE in output and "ERR_ASSERTION" not in output:
        return Verdict(False, "The test crashed with an error instead of failing an assertion")
    if any(marker in output for marker in _JS_ASSERTION):
        return Verdict(True, "assertion failure found in the test output")
    return Verdict(False, "No assertion failure found in the output, so the failure could not be confirmed")


def _classify_generic(output: str) -> Verdict:
    if any(marker in output for marker in _GENERIC_ASSERTION):
        return Verdict(True, "assertion message found in the output")
    return Verdict(False, "No assertion failure found in the output, so the failure could not be confirmed")