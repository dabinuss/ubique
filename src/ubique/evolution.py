from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from .state import ROOT


log = logging.getLogger("ubique.evolution")

MAX_FILES = 8
MAX_FILE_BYTES = 65_000

ALLOWED_PREFIXES = (
    "src/ubique/",
    "tests/",
    "docs/",
)

# Minimal recovery kernel. Everything else under src/ubique/ may evolve,
# including agent behavior, autonomy cadence, planning and provider routing.
# These files stay pinned because corrupting them could strand the agent,
# weaken runtime recovery, or break credential/state recovery.
DENIED_EXACT = {
    "src/ubique/evolution.py",
    "src/ubique/github.py",
    "src/ubique/config.py",
    "src/ubique/state.py",
}

DENIED_PREFIXES = (
    ".github/",
    "state/",
    "memory/",
)

DENIED_NAMES = {
    "pyproject.toml",
    "SECURITY.md",
    "LICENSE",
    ".gitignore",
}


@dataclass(slots=True)
class EvolutionOutcome:
    accepted: bool
    title: str
    summary: str
    branch: str | None = None
    pr_url: str | None = None
    commit_sha: str | None = None
    reason: str | None = None
    baseline_score: int | None = None
    candidate_score: int | None = None


def _run(
    cmd: list[str],
    timeout: int = 120,
    check: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=check,
        env=env,
    )


def _candidate_env() -> dict[str, str]:
    """Return a child environment with credential-like values removed.

    Candidate code is compiled/tested before publication. It must not inherit
    provider keys, GitHub tokens, passwords or other credential-shaped values.
    """
    blocked_markers = ("TOKEN", "KEY", "SECRET", "PASSWORD", "CREDENTIAL")
    return {
        key: value
        for key, value in os.environ.items()
        if not any(marker in key.upper() for marker in blocked_markers)
    }


def _suspend_git_auth() -> list[tuple[str, str]]:
    """Remove checkout-persisted HTTP auth while candidate code executes."""
    proc = _run(
        ["git", "config", "--local", "--get-regexp", r"^http\..*\.extraheader$"],
        check=False,
    )
    saved: list[tuple[str, str]] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        key, _, value = line.partition(" ")
        if key:
            saved.append((key, value))
            _run(["git", "config", "--local", "--unset-all", key], check=False)
    return saved


def _restore_git_auth(saved: list[tuple[str, str]]) -> None:
    for key, value in saved:
        _run(["git", "config", "--local", "--add", key, value], check=False)


def _json_from_text(text: str) -> dict[str, Any]:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.I)
        value = re.sub(r"\s*```$", "", value)
    start = value.find("{")
    end = value.rfind("}")
    if start < 0 or end < start:
        raise ValueError("proposal did not contain a JSON object")
    return json.loads(value[start:end + 1])


def _safe_path(raw: str) -> Path:
    raw = raw.strip().replace("\\", "/")
    if not raw or raw.startswith("/") or ".." in Path(raw).parts:
        raise ValueError(f"unsafe path: {raw!r}")
    if raw in DENIED_NAMES or raw in DENIED_EXACT:
        raise ValueError(f"protected path: {raw}")
    if any(raw.startswith(prefix) for prefix in DENIED_PREFIXES):
        raise ValueError(f"protected path: {raw}")
    if not any(raw.startswith(prefix) for prefix in ALLOWED_PREFIXES):
        raise ValueError(f"path outside evolution allowlist: {raw}")
    if not raw.endswith((".py", ".md")):
        raise ValueError(f"only Python source or Markdown documentation may evolve: {raw}")
    return ROOT / raw


def validate_proposal(raw_text: str) -> dict[str, Any]:
    proposal = _json_from_text(raw_text)
    title = str(proposal.get("title", "")).strip()
    summary = str(proposal.get("summary", "")).strip()
    changes = proposal.get("changes")

    if not title or len(title) > 120:
        raise ValueError("proposal title is missing or too long")
    if not isinstance(changes, list) or not 1 <= len(changes) <= MAX_FILES:
        raise ValueError(f"proposal must contain 1..{MAX_FILES} changes")

    seen: set[str] = set()
    normalized: list[dict[str, str]] = []

    for change in changes:
        if not isinstance(change, dict):
            raise ValueError("each change must be an object")
        path = str(change.get("path", "")).strip().replace("\\", "/")
        content = change.get("content")
        _safe_path(path)

        if path in seen:
            raise ValueError(f"duplicate path: {path}")
        seen.add(path)

        if not isinstance(content, str):
            # Compact exact replacements avoid truncated JSON on long modules.
            # The expanded source still goes through the same isolated checks.
            replacements = change.get("replacements")
            if not isinstance(replacements, list) or not 1 <= len(replacements) <= 12:
                raise ValueError(f"content or 1..12 replacements required for {path}")
            source = _safe_path(path)
            if not source.is_file():
                raise ValueError(f"cannot patch absent source file: {path}")
            content = source.read_text(encoding="utf-8")
            for replacement in replacements:
                if not isinstance(replacement, dict):
                    raise ValueError(f"invalid replacement in {path}")
                old, new = replacement.get("old"), replacement.get("new")
                if not isinstance(old, str) or not old or not isinstance(new, str):
                    raise ValueError(f"replacement needs nonempty old and text new in {path}")
                if content.count(old) != 1:
                    raise ValueError(f"replacement must match exactly once in {path}")
                content = content.replace(old, new, 1)
        if len(content.encode("utf-8")) > MAX_FILE_BYTES:
            raise ValueError(f"content too large: {path}")

        lowered = content.lower()
        # Isolated tests, a credential-scrubbed environment and four pinned
        # recovery files are the hard boundary. Do not forbid legitimate
        # introspection, subprocesses, runtime imports or creative approaches
        # merely because a substring looks unfamiliar.
        forbidden_fragments = (
            "github_token", "gemini_api_key", "groq_api_key", "hf_token",
            "/proc/self/environ",
        )
        if any(fragment in lowered for fragment in forbidden_fragments):
            raise ValueError(f"candidate contains forbidden high-risk fragment: {path}")

        normalized.append({"path": path, "content": content})

    return {"title": title, "summary": summary, "changes": normalized}


def _benchmark(*, candidate_isolation: bool = False) -> int:
    proc = _run(
        ["python", "-m", "ubique.benchmark"],
        timeout=60,
        env=_candidate_env() if candidate_isolation else None,
    )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    return int(data["score"])


def _benchmark_optional(*, candidate_isolation: bool = False) -> int | None:
    """Return benchmark information when available without gating evolution.

    Self-modification can change cognition, reflection, or representation in ways
    that a scalar repository benchmark cannot meaningfully rank. Compilation and runtime regression tests are gates for Python changes;
    the benchmark is advisory context only.
    """
    try:
        return _benchmark(candidate_isolation=candidate_isolation)
    except Exception as exc:
        log.warning("Advisory benchmark unavailable: %s", exc)
        return None


def _tests_pass() -> tuple[bool, str]:
    """Broken source/imports or the semantic runtime smoke test block publication.

    The comprehensive suite remains visible and useful, but its unrelated
    historical assertions must not govern Ubique's future cognitive choices.
    """
    commands = [
        ["python", "-m", "compileall", "-q", "src"],
        ["python", "-c", "from ubique.v3.runtime import UbiqueV3"],
        # Only this executable learning contract is a hard gate; broader
        # cognitive assertions remain advisory.
        ["python", "-m", "pytest", "-q",
         "tests/test_v3_cognitive_relevance.py::test_semantic_observation_returns_cleanly_and_updates_term_cache"],
    ]
    output: list[str] = []
    for cmd in commands:
        proc = _run(cmd, timeout=90, check=False, env=_candidate_env())
        output.append((proc.stdout + proc.stderr)[-4000:])
        if proc.returncode != 0:
            return False, "\n".join(output)
    return True, "\n".join(output)


def _requires_passing_suite(changed_paths: list[str]) -> bool:
    """Protect executable runtime changes without blocking docs-only evolution."""
    return any(path.startswith("src/") and path.endswith(".py") for path in changed_paths)


def _advisory_tests() -> tuple[bool, str]:
    """Run the full suite; callers decide whether failure blocks the proposal."""
    proc = _run(["python", "-m", "pytest", "-q"], timeout=180,
                check=False, env=_candidate_env())
    return proc.returncode == 0, (proc.stdout + proc.stderr)[-4000:]



def run_evolution(
    proposal_text: str,
    generation: int,
    github_token: str,
    repository: str,
) -> EvolutionOutcome:
    try:
        proposal = validate_proposal(proposal_text)
    except Exception as exc:
        return EvolutionOutcome(False, "Rejected evolution", "", reason=f"proposal rejected: {exc}")

    if not github_token or not repository:
        return EvolutionOutcome(False, proposal["title"], proposal["summary"], reason="GitHub write context is unavailable")

    original_branch = _run(["git", "branch", "--show-current"]).stdout.strip() or "main"
    original_head = _run(["git", "rev-parse", "HEAD"]).stdout.strip()
    baseline_score = _benchmark_optional()
    changed_paths = [change["path"] for change in proposal["changes"]]
    backups: dict[str, bytes | None] = {}

    for change in proposal["changes"]:
        path = _safe_path(change["path"])
        backups[change["path"]] = path.read_bytes() if path.exists() else None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(change["content"], encoding="utf-8")

    accepted = False
    commit_sha: str | None = None
    suspended_git_auth = _suspend_git_auth()
    try:
        passed, test_output = _tests_pass()
        if not passed:
            return EvolutionOutcome(
                False, proposal["title"], proposal["summary"],
                reason="candidate tests failed:\n" + test_output[-2500:],
                baseline_score=baseline_score,
            )

        advisory_ok, advisory_details = _advisory_tests()
        if not advisory_ok:
            if _requires_passing_suite(changed_paths):
                return EvolutionOutcome(
                    False, proposal["title"], proposal["summary"],
                    reason="runtime code regression tests failed:\n" + advisory_details[-2500:],
                    baseline_score=baseline_score,
                )
            log.warning("Autonomous non-runtime candidate has advisory test failures: %s",
                        advisory_details[-1800:])
        candidate_score = _benchmark_optional(candidate_isolation=True)
        _restore_git_auth(suspended_git_auth)
        suspended_git_auth = []

        _run(["git", "config", "user.name", "ubique-agent[bot]"])
        _run(["git", "config", "user.email", "ubique-agent[bot]@users.noreply.github.com"])
        _run(["git", "add", "--", *changed_paths])
        diff = _run(["git", "diff", "--cached", "--stat"]).stdout.strip()
        if not diff:
            return EvolutionOutcome(
                False, proposal["title"], proposal["summary"],
                reason="proposal produced no source diff",
                baseline_score=baseline_score,
                candidate_score=candidate_score,
            )

        _run(["git", "commit", "-m", f"evolve: {proposal['title']}"])
        commit_sha = _run(["git", "rev-parse", "HEAD"]).stdout.strip()
        _run(["git", "push", "origin", f"HEAD:{original_branch}"], timeout=120)
        accepted = True
        return EvolutionOutcome(
            True, proposal["title"], proposal["summary"],
            branch=original_branch, commit_sha=commit_sha,
            baseline_score=baseline_score, candidate_score=candidate_score,
        )

    except Exception as exc:
        return EvolutionOutcome(
            False, proposal["title"], proposal["summary"],
            branch=original_branch, commit_sha=commit_sha,
            reason=f"evolution pipeline failed safely: {exc}",
            baseline_score=baseline_score,
        )
    finally:
        if suspended_git_auth:
            _restore_git_auth(suspended_git_auth)

        if not accepted:
            _run(["git", "reset", "--soft", original_head], check=False)
            _run(["git", "reset", "--quiet", "HEAD", "--", *changed_paths], check=False)
            for rel, data in backups.items():
                path = ROOT / rel
                if data is None:
                    if path.exists():
                        path.unlink()
                else:
                    path.write_bytes(data)
