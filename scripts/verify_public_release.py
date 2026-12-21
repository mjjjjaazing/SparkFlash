#!/usr/bin/env python3
"""Offline gate for the public source tree. No checkout or network operations."""
import argparse
import ipaddress
import json
import math
import os
from pathlib import Path
import py_compile
import re
import shutil
import stat
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PATCH = "patches/ds41-fast-v9-upstream-2e98b754.diff"
SUMMARIES = (
    "results/v7_benchmarks_summary.json",
    "results/v8_benchmarks_summary.json",
    "results/v9_benchmarks_summary.json",
)
EXPECTED_UPSTREAM_COMMIT = "2e98b75474b2ee64442a08812d5720d884ecd0fc"
REQUIRED = ("LICENSE", "NOTICE", "LICENSES/ds41-fast-MIT.txt", "README.md",
            ".gitignore", PATCH, "patches/UPSTREAM_BASE.txt") + SUMMARIES

# Generic rules only; host- or user-specific private identifiers belong in a
# git-ignored local denylist file (release-denylist.local.json) passed via
# --denylist or auto-loaded when present locally.
GENERIC_RULES = {
    "private home path": r"(?:/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+)",
    "rfc1918 192.168": r"\b192\.168\.\d{1,3}\.\d{1,3}\b(?:/\d+)?",
    "cgnat address": r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b(?:/\d+)?",
    "link-local address": r"\b169\.254\.\d{1,3}\.\d{1,3}\b(?:/\d+)?",
    "private document": r"(?:tools_v\d+/)?(?:design|critic|audit)_[\w.-]+\.md",
    "credential prefix": r"(?<![a-z0-9])(?:s[k]-|gh[pousr]_|h[f]_|github[_]pat_|glpa[t]-|xox[baprs]-|AKI[A][A-Z0-9]{16})",
    "raw benchmark dataset": r"(?:^|/)(?:kl_trajectories[^/]*\.jsonl|[^/]*_r[0-3]\.f32)$",
    "private key": r"-----BEGIN [\w ]*PRIVATE KEY-----",
    "credential value": r"""(?:api[_-]?key|password|access[_-]?token|secret[_-]?key)["']?\s*[:=]\s*["']?[A-Za-z0-9_./+-]{12,}(?=["'\s,;}]|$)""",
    "bearer token": r"\bBearer\s+[A-Za-z0-9_./+=-]{16,}",
    "URL credentials": r"https?://[^\s/]+@",
    "private artifact": r"(?:back[u]p-[^/\s]*/|ds41-fas[t]-[^/\s]*-snapshot/|receipt[s]/[^\s]*\.json)",
    "container metadata": r"""docker[-_. ]inspect\b|"(?:GraphDriver|HostConfig|NetworkSettings|ResolvConfPath)"\s*:""",
}
COMPILED_GENERIC = {label: re.compile(pattern, re.I) for label, pattern in GENERIC_RULES.items()}
LAN = re.compile(r"\b(?:10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b(?:/\d+)?")
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IPV6 = re.compile(r"\b(?:fe80|fc[0-9a-f]{2}|fd[0-9a-f]{2}|2[0-9a-f]{3}):[0-9a-f:]{2,}\b", re.I)
RAW = re.compile(r'"(?:tail|nonce|run_nonce|created_utc|timestamp|hostname)"\s*:', re.I)
SAFE_EMAIL_DOMAINS = ("users.noreply.github.com", "example.com", "example.org", "example.net")


def load_extra_rules(denylist_path, explicit=False):
    rules = dict(COMPILED_GENERIC)
    if denylist_path:
        if not denylist_path.is_file():
            if explicit:
                raise SystemExit(f"error: explicit --denylist not found: {denylist_path}")
            return rules
        data = json.loads(denylist_path.read_text(encoding="utf-8"))
        literals = data.get("literals", [])
        if literals:
            rules["local private identifier"] = re.compile("|".join(map(re.escape, literals)), re.I)
        for label, pat in data.get("regexes", {}).items():
            rules[f"local:{label}"] = re.compile(pat, re.I)
    return rules


def violations(path, line, rules):
    for label, pattern in rules.items():
        if pattern.search(line):
            yield label
    if path.endswith((".json", ".jsonl")) and RAW.search(line):
        yield "raw run metadata or output"
    for addr in EMAIL.findall(line):
        domain = addr.rsplit("@", 1)[1].lower()
        if not any(domain == d or domain.endswith("." + d) for d in SAFE_EMAIL_DOMAINS):
            yield "email address"
    if IPV6.search(line):
        yield "IPv6 address"
    for address in LAN.findall(line):
        # The public ring map documents example subnets, never individual private hosts.
        if path == "nodes-ring4.example.json" and "/" in address:
            try:
                subnet = ipaddress.IPv4Network(address, strict=True)
                if subnet.prefixlen < 32 and subnet.is_private:
                    continue
            except ValueError:
                pass
        yield "private LAN address"


def files(root, rules, report):
    # Include hidden, ignored and untracked paths (except git-ignored local denylist).
    def walk_error(exc):
        report(Path(exc.filename).relative_to(root), 1, "cannot enumerate directory")

    for directory, dirs, names in os.walk(root, onerror=walk_error):
        here = Path(directory)
        if here == root and ".git" in dirs:
            dirs.remove(".git")
        for name in sorted(dirs + names):
            path = here / name
            rel = path.relative_to(root).as_posix()
            if rel in (".git", "release-denylist.local.json"):
                continue
            try:
                mode = path.lstat().st_mode
                for reason in violations(rel, rel + ("/" if stat.S_ISDIR(mode) else ""), rules):
                    report(rel, 1, reason)
                if stat.S_ISDIR(mode):
                    continue
                if not stat.S_ISREG(mode):
                    report(rel, 1, "symlink or non-regular file")
                    continue
                data = path.read_bytes()
                if b"\0" in data:
                    report(rel, 1, "binary file in source release")
                try:
                    source = data.decode("utf-8")
                except UnicodeDecodeError as exc:
                    report(rel, data.count(b"\n", 0, exc.start) + 1, "invalid UTF-8")
                    source = data.decode("utf-8", errors="replace")
                for number, line in enumerate(source.split("\n"), 1):
                    for reason in violations(rel, line, rules):
                        report(rel, number, reason)
                yield rel, source
            except OSError:
                report(rel, 1, "cannot inspect file")


def check_summary(data):
    if isinstance(data, dict) and data:
        return all(re.fullmatch(r"[a-z0-9_]+", k, re.I) and check_summary(v) for k, v in data.items())
    return type(data) is int or (type(data) is float and math.isfinite(data))


def check_identity(rules, report):
    result = subprocess.run(["git", "config", "--local", "--get-all", "user.email"],
                            cwd=ROOT, capture_output=True, text=True, timeout=10)
    emails = result.stdout.splitlines()
    if not (ROOT / ".git").exists() or result.returncode or not emails:
        report(".git/config", 1, "missing repo-local user.email")
    for email in emails:
        if (not re.fullmatch(r"[^@\s]+@[\w.-]+\.[a-z]{2,}", email, re.I)
                or re.search(r"\.local|(?:mac-?studio|macbook|imac|localhost|workstation)|\.(?:lan|home|internal)$", email, re.I)
                or any(violations(".git/config", email, rules))):
            report(".git/config", 1, "unsafe repo-local user.email")
    rem = subprocess.run(["git", "remote", "-v"], cwd=ROOT, capture_output=True, text=True, timeout=10)
    for line in rem.stdout.splitlines():
        for reason in violations(".git/config", line, rules):
            report(".git/config", 1, f"remote {reason}")
    log = subprocess.run(["git", "log", "--format=%ae %ce"], cwd=ROOT, capture_output=True, text=True, timeout=10)
    if log.returncode == 0:
        for line in log.stdout.splitlines():
            for reason in violations(".git/log", line, rules):
                report(".git/log", 1, f"commit {reason}")


def check_patch(snapshot, temp, report):
    if not snapshot.is_dir():
        report(PATCH, 1, "upstream snapshot is not a directory")
        return
    if (snapshot / ".git").exists():
        head = subprocess.run(["git", "-C", str(snapshot), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10)
        if head.returncode != 0 or head.stdout.strip() != EXPECTED_UPSTREAM_COMMIT:
            report(PATCH, 1, f"upstream snapshot HEAD mismatch (got {head.stdout.strip()!r})")
        st = subprocess.run(["git", "-C", str(snapshot), "status", "--porcelain"],
                            capture_output=True, text=True, timeout=10)
        if st.returncode != 0 or st.stdout.strip():
            report(PATCH, 1, "upstream snapshot worktree is not clean")
    tree = temp / "upstream"
    shutil.copytree(snapshot, tree, symlinks=True, ignore=shutil.ignore_patterns(".git"))
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["GIT_CEILING_DIRECTORIES"] = str(temp)
    result = subprocess.run(["git", "apply", "--check", str(ROOT / PATCH)],
                            cwd=tree, env=env, capture_output=True, text=True, timeout=60)
    if result.returncode:
        for msg in result.stderr.splitlines() or ["git apply --check failed"]:
            match = re.search(r"at line (\d+)", msg)
            report(PATCH, match[1] if match else 1, msg)
    else:
        print("PASS git apply --check (temporary upstream copy)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-snapshot", type=Path)
    parser.add_argument("--denylist", type=Path, default=None)
    args = parser.parse_args()
    explicit_denylist = args.denylist is not None
    denylist_path = args.denylist if explicit_denylist else (ROOT / "release-denylist.local.json")
    rules = load_extra_rules(denylist_path, explicit=explicit_denylist)
    errors = 0

    def report(path, number, reason):
        nonlocal errors
        errors += 1
        print(f"{path}:{number}: {reason}", file=sys.stderr)

    found = set()
    python_count = shell_count = cpp_count = 0
    with tempfile.TemporaryDirectory(prefix="release-check-") as directory:
        temp = Path(directory)
        for rel, source in files(ROOT, rules, report):
            if not source.strip():
                report(rel, 1, "empty file")
                continue
            found.add(rel)
            if rel.endswith(".json"):
                try:
                    data = json.loads(source)
                    if rel in SUMMARIES and not check_summary(data):
                        report(rel, 1, "summary contains non-numeric or non-finite values")
                except json.JSONDecodeError as exc:
                    report(rel, exc.lineno, f"invalid JSON: {exc.msg}")
            elif rel.endswith(".py"):
                try:
                    py_compile.compile(str(ROOT / rel), cfile=str(temp / f"py{python_count}.pyc"), doraise=True)
                except py_compile.PyCompileError as exc:
                    report(rel, 1, f"python syntax error: {exc.msg}")
                python_count += 1
            elif rel.endswith(".sh"):
                res = subprocess.run(["bash", "-n", str(ROOT / rel)], capture_output=True, text=True, timeout=15)
                if res.returncode:
                    report(rel, 1, f"bash syntax error: {res.stderr.strip()}")
                shell_count += 1
            elif rel.endswith(".cpp"):
                cxx = shutil.which("clang++") or shutil.which("g++")
                if cxx:
                    res = subprocess.run([cxx, "-std=c++17", "-fsyntax-only", str(ROOT / rel)],
                                         capture_output=True, text=True, timeout=30)
                    if res.returncode:
                        report(rel, 1, f"C++17 syntax error: {res.stderr.strip()}")
                cpp_count += 1
        for required in REQUIRED:
            if required not in found:
                report(required, 1, "required file missing or empty")
        check_identity(rules, report)
        if args.upstream_snapshot:
            check_patch(args.upstream_snapshot, temp, report)
    print(f"Scanned {len(found)} nonempty files, py_compile={python_count}, bash -n={shell_count}, cpp={cpp_count}, failures={errors}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
