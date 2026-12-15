#!/usr/bin/env python3
"""Mirror tyr0nsur/Darner -> rafaelvitoadrian/vito-xbox.

Syncs every git ref (heads + tags), every release, and every release asset.
Idempotent: safe to run every 30 minutes forever.

Exit 0 only when source and target match completely.
"""
import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SRC = "tyr0nsur/Darner"
DST = "rafaelvitoadrian/vito-xbox"
HOME = Path(
    os.environ.get("DAR_MIRROR_HOME") or (Path.home() / ".config" / "darner-mirror")
)
REPO = HOME / "repo.git"
STATUS = HOME / "status.json"
LOG = HOME / "sync.log"
TOKEN_FILE = HOME / "token"
API = "https://api.github.com"

CI_FILES = {
    "scripts/mirror_sync.py": None,  # filled from this file at runtime
    ".github/workflows/mirror-sync.yml": None,
}


def log(msg):
    line = msg.rstrip()
    print(line, flush=True)
    try:
        with LOG.open("a") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def token():
    for name in ("MIRROR_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"):
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()
    if TOKEN_FILE.exists():
        return TOKEN_FILE.read_text().strip()
    raise SystemExit("no token: set MIRROR_TOKEN or write " + str(TOKEN_FILE))


def git(*args, check=True, env=None, cwd=None):
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd or REPO),
        env=env,
        text=True,
        capture_output=True,
    )
    if check and proc.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed:\n{proc.stderr.strip()}")
    return proc


def api(path, method="GET", body=None, raw=None, ctype=None):
    url = path if path.startswith("https://") else f"{API}{path}"
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": "Bearer " + token(),
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "darner-mirror",
    }
    data = raw
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    elif raw is not None:
        headers["Content-Type"] = ctype or "application/octet-stream"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            payload = resp.read()
            link = resp.headers.get("Link", "")
            return (json.loads(payload) if payload else None), link
    except urllib.error.HTTPError as err:
        detail = err.read()[:500].decode("utf-8", "replace")
        raise SystemExit(f"API {method} {url} -> {err.code}: {detail}") from None


def paged(path):
    page = 1
    while True:
        rows, link = api(f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")
        for row in rows or []:
            yield row
        if 'rel="next"' not in link:
            return
        page += 1


def ensure_repo():
    HOME.mkdir(parents=True, exist_ok=True)
    if not (REPO / "config").exists():
        log(f"cloning mirror {SRC}")
        subprocess.run(
            ["git", "clone", "--mirror", f"https://github.com/{SRC}.git", str(REPO)],
            check=True,
        )
    fetch = git(
        "fetch",
        "--prune",
        "--force",
        "origin",
        "+refs/heads/*:refs/heads/*",
        "+refs/tags/*:refs/tags/*",
        check=False,
    )
    if fetch.returncode != 0:
        raise SystemExit("fetch failed:\n" + fetch.stderr.strip())


def source_refs():
    out = git(
        "for-each-ref",
        "--format=%(refname) %(objectname)",
        "refs/heads",
        "refs/tags",
    ).stdout
    refs = {}
    for line in out.splitlines():
        name, sha = line.split()
        if name.startswith("refs/heads/"):
            refs[name] = sha
        else:
            refs[name] = sha
    return refs


def askpass_env(tok):
    helper = HOME / "askpass.sh"
    if not helper.exists():
        helper.write_text('#!/bin/sh\ncase "$1" in\n*Username*) echo x-access-token ;;\n*) echo "$MIRROR_TOKEN" ;;\nesac\n')
        helper.chmod(0o700)
    env = dict(os.environ)
    env["MIRROR_TOKEN"] = tok
    env["GIT_ASKPASS"] = str(helper)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def ci_commit(env):
    """Return sha of source main + committed CI files (deterministic)."""
    main_sha = git("rev-parse", "refs/heads/main").stdout.strip()
    tree_env = dict(env)
    idx = tempfile.mkdtemp(prefix="darner-idx-")
    tree_env["GIT_INDEX_FILE"] = os.path.join(idx, "index")
    git("read-tree", main_sha, env=tree_env)
    for path, content in CI_FILES.items():
        if content is None:
            continue
        proc = subprocess.run(
            ["git", "hash-object", "-w", "--stdin"],
            cwd=str(REPO),
            input=content,
            text=True,
            capture_output=True,
            env=tree_env,
        )
        if proc.returncode != 0:
            raise SystemExit("hash-object failed: " + proc.stderr)
        sha = proc.stdout.strip()
        git("update-index", "--add", "--cacheinfo", f"100644,{sha},{path}", env=tree_env)
    tree = git("write-tree", env=tree_env).stdout.strip()
    stamp = git("log", "-1", "--format=%ct %ai", main_sha).stdout.strip().split(" ", 1)
    epoch, when = stamp[0], stamp[1]
    commit = subprocess.run(
        ["git", "commit-tree", tree, "-p", main_sha, "-m", "ci: mirror sync workflow"],
        cwd=str(REPO),
        text=True,
        capture_output=True,
        env={
            **env,
            "GIT_AUTHOR_NAME": "mirror-bot",
            "GIT_AUTHOR_EMAIL": "mirror-bot@users.noreply.github.com",
            "GIT_COMMITTER_NAME": "mirror-bot",
            "GIT_COMMITTER_EMAIL": "mirror-bot@users.noreply.github.com",
            "GIT_AUTHOR_DATE": f"{epoch} +0000",
            "GIT_COMMITTER_DATE": f"{epoch} +0000",
        },
    )
    if commit.returncode != 0:
        raise SystemExit("commit-tree failed: " + commit.stderr)
    return commit.stdout.strip()


def push_refs(env, with_ci):
    refs = source_refs()
    spec = []
    for name in refs:
        if with_ci and name == "refs/heads/main":
            continue
        spec.append(f"+{name}:{name}")
    if with_ci:
        sha = ci_commit(env)
        spec.append(f"+{sha}:refs/heads/main")
        refs["refs/heads/main"] = sha
    cmd = ["git", "push", "--force", "--prune", f"https://github.com/{DST}.git", *spec]
    proc = subprocess.run(cmd, cwd=str(REPO), env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        raise SystemExit("push failed:\n" + proc.stderr.strip())
    if proc.stderr.strip():
        log(proc.stderr.strip())
    return refs


def sync_meta():
    src = api(f"/repos/{SRC}")[0]
    body = {
        "description": (
            "Mirror of tyr0nsur/Darner (Xbox Series X|S emulator for Windows). "
            "Auto-synced every 30 minutes, including releases."
        ),
        "homepage": src.get("homepage") or "",
        "has_issues": False,
        "has_wiki": False,
        "has_projects": False,
    }
    api(f"/repos/{DST}", "PATCH", body)
    if src.get("topics"):
        api(f"/repos/{DST}/topics", "PUT", {"names": src["topics"]})


def sync_releases():
    src_releases = list(paged(f"/repos/{SRC}/releases"))
    dst_releases = {r["tag_name"]: r for r in paged(f"/repos/{DST}/releases")}
    created = updated = uploaded = 0
    for rel in src_releases:
        tag = rel["tag_name"]
        payload = {
            "tag_name": tag,
            "target_commitish": "main",
            "name": rel.get("name") or tag,
            "body": rel.get("body") or "",
            "draft": bool(rel.get("draft")),
            "prerelease": bool(rel.get("prerelease")),
        }
        dst = dst_releases.get(tag)
        if dst is None:
            try:
                dst = api(f"/repos/{DST}/releases", "POST", payload)[0]
                created += 1
                log(f"release created: {tag}")
            except SystemExit as err:
                log(f"release create failed {tag}: {err}")
                continue
        else:
            if (
                (dst.get("name") or "") != payload["name"]
                or (dst.get("body") or "") != payload["body"]
                or bool(dst.get("prerelease")) != payload["prerelease"]
                or bool(dst.get("draft")) != payload["draft"]
            ):
                api(f"/repos/{DST}/releases/{dst['id']}", "PATCH", payload)
                updated += 1
                log(f"release updated: {tag}")
        have = {a["name"] for a in dst.get("assets", [])}
        for asset in rel.get("assets", []):
            name = asset["name"]
            if name in have:
                continue
            log(f"uploading asset {name} ({asset['size']} bytes) -> {tag}")
            with urllib.request.urlopen(asset["browser_download_url"], timeout=300) as resp:
                data = resp.read()
            if len(data) != asset["size"]:
                log(f"WARN size mismatch for {name}: {len(data)} != {asset['size']}")
            api(
                f"https://uploads.github.com/repos/{DST}/releases/{dst['id']}/assets?name={urllib.parse.quote(name)}",
                "POST",
                raw=data,
                ctype="application/octet-stream",
            )
            uploaded += 1
    return {"created": created, "updated": updated, "uploaded": uploaded, "source": len(src_releases)}


def verify():
    problems = []
    src = source_refs()
    out = subprocess.run(
        ["git", "ls-remote", f"https://github.com/{DST}.git"],
        text=True,
        capture_output=True,
        env=askpass_env(token()),
    )
    dst = {}
    for line in out.stdout.splitlines():
        sha, name = line.split("\t", 1)
        dst[name] = sha
    for name, sha in src.items():
        if name == "refs/heads/main":
            continue
        if dst.get(name) != sha:
            problems.append(f"ref {name}: {dst.get(name)} != {sha}")
    src_rel = {r["tag_name"]: r for r in paged(f"/repos/{SRC}/releases")}
    dst_rel = {r["tag_name"]: r for r in paged(f"/repos/{DST}/releases")}
    for tag, rel in src_rel.items():
        if tag not in dst_rel:
            problems.append(f"release missing: {tag}")
            continue
        want = sorted((a["name"], a["size"]) for a in rel.get("assets", []))
        have = sorted((a["name"], a["size"]) for a in dst_rel[tag].get("assets", []))
        if want != have:
            problems.append(f"assets differ {tag}: {have} != {want}")
    return problems, len(src), len(src_rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ci", action="store_true", help="also publish CI workflow commit on main")
    ap.add_argument("--check", action="store_true", help="verify only")
    args = ap.parse_args()

    CI_FILES["scripts/mirror_sync.py"] = Path(__file__).read_text()
    CI_FILES[".github/workflows/mirror-sync.yml"] = WORKFLOW

    ensure_repo()
    env = askpass_env(token())
    if not args.check:
        log("pushing refs")
        refs = push_refs(env, args.ci)
        log(f"pushed {len(refs)} refs")
        try:
            sync_meta()
        except SystemExit as err:
            log(f"meta sync skipped: {err}")
        stats = sync_releases()
        log("releases: " + json.dumps(stats))

    problems, ref_count, rel_count = verify()
    ok = not problems
    STATUS.write_text(
        json.dumps(
            {
                "ok": ok,
                "checked_at": __import__("datetime").datetime.now(
                    __import__("datetime").timezone.utc
                ).isoformat(),
                "refs": ref_count,
                "releases": rel_count,
                "problems": problems,
            },
            indent=2,
        )
        + "\n"
    )
    if ok:
        log(f"SYNC OK: {ref_count} refs, {rel_count} releases")
        return 0
    log("SYNC INCOMPLETE:")
    for problem in problems[:20]:
        log("  - " + problem)
    return 1


WORKFLOW = """name: mirror-sync
on:
  schedule:
    - cron: "*/30 * * * *"
  workflow_dispatch:
  push:
    branches: [main]
permissions:
  contents: write
concurrency:
  group: mirror-sync
  cancel-in-progress: false
jobs:
  sync:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 1
      - name: Sync mirror
        env:
          MIRROR_TOKEN: ${{ secrets.MIRROR_TOKEN }}
        run: python3 scripts/mirror_sync.py --ci
"""

if __name__ == "__main__":
    sys.exit(main())
