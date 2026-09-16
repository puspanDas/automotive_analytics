"""
GitHub Auto-Push Script
=======================
Automatically detects changes in the local repo, stages them,
commits with a descriptive message, and pushes to GitHub.

Repository: https://github.com/puspanDas/automotive_analytics

Usage:
    python auto_push.py                  # Auto-commit with generated message
    python auto_push.py "your message"   # Commit with a custom message
"""

import subprocess
import sys
import io
from datetime import datetime

# Fix Windows console encoding for UTF-8 output
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


# ── Configuration ────────────────────────────────────────────────────────────
REMOTE_NAME = "origin"
REMOTE_URL = "https://github.com/puspanDas/automotive_analytics.git"
BRANCH = "main"
# ─────────────────────────────────────────────────────────────────────────────


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    """Run a git command and return the result."""
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result


def ensure_remote():
    """Make sure the remote is configured correctly."""
    result = run(["git", "remote", "-v"])

    if REMOTE_NAME not in result.stdout:
        print(f"[*] Adding remote '{REMOTE_NAME}' -> {REMOTE_URL}")
        run(["git", "remote", "add", REMOTE_NAME, REMOTE_URL])
    else:
        # Update the URL in case it changed
        run(["git", "remote", "set-url", REMOTE_NAME, REMOTE_URL])


def ensure_branch():
    """Make sure we're on the correct branch."""
    result = run(["git", "branch", "--show-current"])
    current = result.stdout.strip()

    if current != BRANCH:
        # Check if the branch exists
        check = run(["git", "branch", "--list", BRANCH])
        if BRANCH in check.stdout:
            run(["git", "checkout", BRANCH])
        else:
            run(["git", "checkout", "-b", BRANCH])
        print(f"[~] Switched to branch '{BRANCH}'")


def get_changes() -> dict:
    """Detect all changes (staged, unstaged, and untracked)."""
    status = run(["git", "status", "--porcelain"])
    lines = [l for l in status.stdout.strip().splitlines() if l.strip()]

    changes = {"added": [], "modified": [], "deleted": [], "renamed": []}

    for line in lines:
        code = line[:2].strip()
        filepath = line[3:].strip()

        if code == "??":
            changes["added"].append(filepath)
        elif code in ("M", "MM", "AM"):
            changes["modified"].append(filepath)
        elif code == "D":
            changes["deleted"].append(filepath)
        elif code.startswith("R"):
            changes["renamed"].append(filepath)
        else:
            # Catch-all for any other status
            changes["modified"].append(filepath)

    return changes


def build_commit_message(changes: dict) -> str:
    """Generate a descriptive commit message from the detected changes."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    parts = []

    total = sum(len(v) for v in changes.values())

    if changes["added"]:
        parts.append(f"{len(changes['added'])} added")
    if changes["modified"]:
        parts.append(f"{len(changes['modified'])} modified")
    if changes["deleted"]:
        parts.append(f"{len(changes['deleted'])} deleted")
    if changes["renamed"]:
        parts.append(f"{len(changes['renamed'])} renamed")

    summary = ", ".join(parts)
    title = f"Auto-update: {summary} ({total} file{'s' if total != 1 else ''})"

    # Build detailed body
    body_lines = [f"Timestamp: {now}", ""]
    for category, files in changes.items():
        if files:
            body_lines.append(f"{category.upper()}:")
            for f in files:
                body_lines.append(f"  - {f}")
            body_lines.append("")

    body = "\n".join(body_lines)
    return f"{title}\n\n{body}"


def main():
    print("=" * 55)
    print("  >>  GitHub Auto-Push Script")
    print("  >>  puspanDas/automotive_analytics")
    print("=" * 55)
    print()

    # 1 -- Ensure remote & branch
    ensure_remote()
    ensure_branch()

    # 2 -- Detect changes
    changes = get_changes()
    total = sum(len(v) for v in changes.values())

    if total == 0:
        print("[OK] No changes detected. Repository is up to date!")
        return

    # 3 -- Show summary
    print(f"[i] Detected {total} change(s):\n")
    for category, files in changes.items():
        if files:
            icon = {"added": "[+]", "modified": "[~]", "deleted": "[-]", "renamed": "[>]"}[category]
            print(f"   {icon} {category.upper()}:")
            for f in files:
                print(f"       - {f}")
    print()

    # 4 -- Stage all changes
    print("[*] Staging all changes...")
    result = run(["git", "add", "-A"])
    if result.returncode != 0:
        print(f"[FAIL] Failed to stage changes:\n{result.stderr}")
        sys.exit(1)

    # 5 -- Commit
    if len(sys.argv) > 1:
        commit_msg = " ".join(sys.argv[1:])
    else:
        commit_msg = build_commit_message(changes)

    print(f'[*] Committing with message:\n    "{commit_msg.splitlines()[0]}"')
    result = run(["git", "commit", "-m", commit_msg])
    if result.returncode != 0:
        print(f"[FAIL] Commit failed:\n{result.stderr}")
        sys.exit(1)

    # 6 -- Push
    print(f"\n[*] Pushing to {REMOTE_NAME}/{BRANCH}...")
    result = run(["git", "push", "-u", REMOTE_NAME, BRANCH])
    if result.returncode != 0:
        print(f"\n[FAIL] Push failed:\n{result.stderr}")
        print("\n[TIP] Troubleshooting tips:")
        print("   1. Make sure you're authenticated with GitHub")
        print("   2. Run: git config --global credential.helper manager")
        print("   3. Or use SSH: git remote set-url origin git@github.com:puspanDas/automotive_analytics.git")
        sys.exit(1)

    print("\n[OK] Successfully pushed all changes to GitHub!")
    print("     https://github.com/puspanDas/automotive_analytics")


if __name__ == "__main__":
    main()
