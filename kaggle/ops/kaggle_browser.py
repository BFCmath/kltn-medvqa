#!/usr/bin/env python3
"""Multi-account Kaggle browser session manager and queue canceller.

Maintains one isolated Microsoft Edge profile per Kaggle account under
~/.kltn-kaggle/browser-profiles/<account>/ (outside the repo, chmod 700).
Sign in to each account once interactively; afterwards, all commands
auto-switch accounts headlessly without logging in/out.

Usage (run with ../tools/kaggle-team-control-plane/.venv/bin/python):
  kaggle_browser.py login <account> [<account2> ...]   # interactive one-time sign-in
  kaggle_browser.py login --all                        # sign in to all control-plane accounts in sequence
  kaggle_browser.py status [account...]                # verify saved sessions headlessly
  kaggle_browser.py list [account...] [--json]         # list queued/running kernel sessions
  kaggle_browser.py cancel [account...] [--all] [--include-running] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from playwright.sync_api import BrowserContext, Page, sync_playwright

PROFILES_ROOT = Path.home() / ".kltn-kaggle" / "browser-profiles"
CONTROL_PLANE_URL = os.environ.get("KCP_URL", "http://127.0.0.1:8775")
FALLBACK_ACCOUNTS = ["phandai", "hcmuser", "biefsi", "pthnhan"]
EDGE_BIN = "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"
WEB = "https://www.kaggle.com"


def discover_accounts() -> list[str]:
    """Read enabled Kaggle usernames from the local control plane, with fallback."""
    try:
        with urllib.request.urlopen(f"{CONTROL_PLANE_URL}/api/accounts", timeout=3) as r:
            data = json.loads(r.read().decode("utf-8"))
        names = [
            a["kaggle_username"]
            for a in data.get("accounts", [])
            if a.get("kaggle_username") and a.get("state") == "enabled"
        ]
        if names:
            return names
    except Exception:
        pass
    return list(FALLBACK_ACCOUNTS)


def profile_dir(account: str) -> Path:
    PROFILES_ROOT.mkdir(parents=True, exist_ok=True)
    os.chmod(PROFILES_ROOT, 0o700)
    p = PROFILES_ROOT / account
    p.mkdir(parents=True, exist_ok=True)
    os.chmod(p, 0o700)
    return p


def launch_profile(pw, account: str, *, headless: bool) -> BrowserContext:
    pdir = profile_dir(account)
    return pw.chromium.launch_persistent_context(
        str(pdir),
        channel="msedge",
        headless=headless,
        ignore_default_args=["--enable-automation"],
        viewport={"width": 1280, "height": 900},
    )


def _xsrf_token(page: Page) -> str:
    return page.evaluate(
        """() => {
            const m = document.cookie.match(/(?:^|;\\s*)XSRF-TOKEN=([^;]+)/);
            return m ? decodeURIComponent(m[1]) : "";
        }"""
    )


def internal_rpc(page: Page, method: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Call a Kaggle internal web RPC from inside the signed-in browser page."""
    res = page.evaluate(
        """async ([method, payload]) => {
            const m = document.cookie.match(/(?:^|;\\s*)XSRF-TOKEN=([^;]+)/);
            const xsrf = m ? decodeURIComponent(m[1]) : "";
            const r = await fetch(`/api/i/${method}`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                    "X-XSRF-TOKEN": xsrf,
                },
                body: JSON.stringify(payload || {}),
                credentials: "include",
            });
            const text = await r.text();
            let data = null;
            try { data = JSON.parse(text); } catch {}
            return { ok: r.ok, status: r.status, data, text: text.slice(0, 400) };
        }""",
        [method, payload or {}],
    )
    if not res["ok"]:
        raise RuntimeError(f"{method}: HTTP {res['status']}: {res['text']}")
    data = res["data"]
    if isinstance(data, dict) and "result" in data:
        return data["result"]
    return data if isinstance(data, dict) else {"raw": data}


def detect_signed_in_user(page: Page) -> str | None:
    """Return the signed-in Kaggle username on the current page, or None."""
    # Try Kaggle's internal GetCurrentUser RPC first
    for method in (
        "users.UsersService/GetCurrentUser",
        "users.LegacyUsersService/GetCurrentUser",
    ):
        try:
            res = internal_rpc(page, method, {})
            for key in ("userName", "username"):
                if isinstance(res, dict) and res.get(key):
                    return str(res[key])
            if isinstance(res, dict) and isinstance(res.get("user"), dict):
                u = res["user"]
                for key in ("userName", "username"):
                    if u.get(key):
                        return str(u[key])
        except Exception:
            pass

    # Fallback: inspect DOM / embedded page scripts for signed-in profile link
    return page.evaluate(
        """() => {
            // Check header avatar / profile menu link or embedded JSON
            for (const s of document.querySelectorAll("script")) {
                const txt = s.textContent || "";
                const m = txt.match(/"userName"\\s*:\\s*"([A-Za-z0-9_-]+)"/);
                if (m && m[1] && m[1] !== "null") return m[1];
            }
            const avatar = document.querySelector('a[aria-label*="Profile"], a[data-testid="profile-link"]');
            if (avatar) {
                const href = avatar.getAttribute("href") || "";
                const m = href.match(/^\\/([A-Za-z0-9_-]+)$/);
                if (m) return m[1];
            }
            return null;
        }"""
    )


def cmd_login(accounts: list[str], timeout_sec: int = 300) -> int:
    """Launch stock Microsoft Edge (no Playwright/CDP) so Google OAuth works."""
    if not Path(EDGE_BIN).exists():
        print(f"Microsoft Edge not found at {EDGE_BIN}", file=sys.stderr)
        return 1

    for idx, account in enumerate(accounts, 1):
        pdir = profile_dir(account)
        print(f"\n[{idx}/{len(accounts)}] Opening stock Microsoft Edge for Kaggle account: {account}", flush=True)
        print(f"    Profile dir: {pdir}", flush=True)
        print(f"    Sign in as '{account}' (Google Sign-In works here), wait for Kaggle /work to load, then press Cmd+Q to save & continue.", flush=True)

        proc = subprocess.Popen(
            [
                EDGE_BIN,
                f"--user-data-dir={pdir}",
                "--use-mock-keychain",
                "--password-store=basic",
                "--no-first-run",
                "--no-default-browser-check",
                f"{WEB}/account/login?returnUrl=%2Fwork",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            proc.terminate()
            print(f"    [!] Timed out waiting for {account} login.", flush=True)
            return 1

        # Verify the saved session headlessly right away
        with sync_playwright() as pw:
            st = check_account_status(pw, account)
        if st["signed_in"]:
            msg = f"    [OK] Saved session for '{account}'"
            if st["username"]:
                msg += f" (verified as: {st['username']})"
            if st.get("mismatch"):
                msg += " [WARNING: username mismatch!]"
            print(msg, flush=True)
        else:
            print(f"    [!] Session for '{account}' is not signed in yet. You can re-run: login {account}", flush=True)
    return 0


def check_account_status(pw, account: str) -> dict[str, Any]:
    pdir = PROFILES_ROOT / account
    if not pdir.exists():
        return {"account": account, "saved": False, "signed_in": False, "username": None}
    ctx = launch_profile(pw, account, headless=True)
    try:
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto(f"{WEB}/work", wait_until="domcontentloaded", timeout=30000)
        # Allow client-side redirect if session expired
        try:
            page.wait_for_load_state("networkidle", timeout=8000)
        except Exception:
            pass
        if "/account/login" in page.url:
            return {"account": account, "saved": True, "signed_in": False, "username": None}
        user = detect_signed_in_user(page)
        return {
            "account": account,
            "saved": True,
            "signed_in": True,
            "username": user,
            "mismatch": bool(user and user.lower() != account.lower()),
        }
    finally:
        ctx.close()


def cmd_status(accounts: list[str], as_json: bool = False) -> int:
    rows = []
    with sync_playwright() as pw:
        for account in accounts:
            rows.append(check_account_status(pw, account))
    if as_json:
        print(json.dumps(rows, indent=2))
    else:
        for r in rows:
            state = "OK" if r["signed_in"] else ("EXPIRED" if r["saved"] else "NOT_SAVED")
            extra = f" (as {r['username']})" if r["username"] else ""
            if r.get("mismatch"):
                extra += " [MISMATCH!]"
            print(f"  {r['account']:12s}  {state:10s}{extra}")
    return 0 if all(r["signed_in"] for r in rows) else 1


def _open_active_events_panel(page: Page) -> bool:
    """Open Kaggle's Active Events panel on /work/code via JS click."""
    page.goto(f"{WEB}/work/code", wait_until="domcontentloaded", timeout=30000)
    # Wait up to 8s for either login redirect or Active Events button
    for _ in range(16):
        if "/account/login" in page.url:
            return False
        has_btn = page.evaluate(
            """() => !!document.querySelector('[aria-controls="active-events-panel"]')"""
        )
        if has_btn:
            break
        time.sleep(0.5)

    if "/account/login" in page.url:
        return False

    opened = page.evaluate(
        """() => {
            const btn = document.querySelector('[aria-controls="active-events-panel"]');
            if (!btn) return false;
            if (btn.getAttribute("aria-expanded") !== "true") btn.click();
            return true;
        }"""
    )
    if opened:
        time.sleep(3.5)
    return bool(opened)


def _read_active_events(page: Page, account: str) -> list[dict[str, Any]]:
    """Parse active/queued kernel runs from #active-events-panel."""
    items = page.evaluate(
        """() => {
            const panel = document.getElementById("active-events-panel");
            if (!panel) return [];
            const buttons = [...panel.querySelectorAll('button[aria-label^="More options for "]')];
            const out = [];
            for (const btn of buttons) {
                const aria = btn.getAttribute("aria-label") || "";
                const kernel = aria.replace(/^More options for\\s+/i, "").trim();
                // Walk up until container includes the kernel title
                let card = btn.parentElement;
                for (let i = 0; i < 6 && card && card !== panel; i++) {
                    if ((card.innerText || "").includes(kernel)) break;
                    card = card.parentElement;
                }
                const lines = ((card && card.innerText) || "")
                    .split("\\n")
                    .map(s => s.trim())
                    .filter(s => s && s !== "more_horiz");
                const joined = lines.join(" | ");
                let status = "ACTIVE";
                if (/\\bqueued\\b/i.test(joined)) status = "QUEUED";
                else if (/\\brunning\\b/i.test(joined)) status = "RUNNING";
                else if (/\\bcancelled\\b|\\bcanceled\\b/i.test(joined)) status = "CANCELLED";
                else if (/\\bcancel/i.test(joined)) status = "CANCELLING";
                else if (/\\bfailed\\b|\\berror\\b/i.test(joined)) status = "ERROR";
                else if (/\\bcomplete/i.test(joined)) status = "COMPLETE";
                out.push({
                    kernel,
                    aria_label: aria,
                    status,
                    details: joined,
                });
            }
            return out;
        }"""
    )
    return [{"account": account, **item} for item in items]


def list_active_sessions_for_account(
    pw, account: str
) -> tuple[bool, list[dict[str, Any]]]:
    """Open account profile headlessly, open Active Events panel, and collect sessions."""
    pdir = PROFILES_ROOT / account
    if not pdir.exists():
        return False, []

    ctx = launch_profile(pw, account, headless=True)
    try:
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        if not _open_active_events_panel(page):
            return False, []
        return True, _read_active_events(page, account)
    finally:
        ctx.close()


def cancel_sessions_for_account(
    pw,
    account: str,
    *,
    kernels: set[str] | None = None,
    include_running: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Open account profile headlessly, find matching runs, and stop them.

    If `kernels` is provided, only exact-matching kernel names on `account`
    are targeted (both QUEUED and RUNNING). Otherwise all QUEUED runs (plus
    RUNNING if `include_running=True`) are targeted.
    """
    pdir = PROFILES_ROOT / account
    if not pdir.exists():
        return {"account": account, "signed_in": False, "cancelled": [], "skipped": []}

    ctx = launch_profile(pw, account, headless=True)
    try:
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        if not _open_active_events_panel(page):
            return {"account": account, "signed_in": False, "cancelled": [], "skipped": []}

        sessions = _read_active_events(page, account)
        if kernels is not None:
            target_statuses = {"QUEUED", "RUNNING", "ACTIVE"}
        else:
            target_statuses = {"QUEUED"}
            if include_running:
                target_statuses.add("RUNNING")

        cancelled = []
        skipped = []
        matched_kernels: set[str] = set()
        for s in sessions:
            if kernels is not None:
                if s["kernel"] not in kernels:
                    skipped.append(s)
                    continue
                matched_kernels.add(s["kernel"])
            if s["status"] not in target_statuses:
                skipped.append(s)
                continue
            if s["status"] == "ACTIVE" and re.search(r"successful|complete|error|cancel", s.get("raw", "") or str(s), re.I):
                skipped.append(s)  # a finished version still listed in the panel: nothing to stop
                continue
            if dry_run:
                cancelled.append({**s, "action": "dry_run"})
                continue

            # Click "More options for <kernel>" -> "Stop Session"
            # Several rows of one kernel (e.g. a finished version and a running one) share the same
            # "More options for <kernel>" label: click the button of *this* row (nth with that label).
            nth = sum(1 for o in sessions[: sessions.index(s)] if o.get("aria_label") == s["aria_label"])
            clicked_more = page.evaluate(
                """([aria, nth]) => {
                    const panel = document.getElementById("active-events-panel");
                    if (!panel) return false;
                    const bs = [...panel.querySelectorAll("button")].filter(
                        el => el.getAttribute("aria-label") === aria
                    );
                    const b = bs[nth];
                    if (!b) return false;
                    b.click();
                    return true;
                }""",
                [s["aria_label"], nth],
            )
            if not clicked_more:
                cancelled.append({**s, "action": "error", "error": "More options button not found"})
                continue

            time.sleep(0.8)
            clicked_stop = page.evaluate(
                """() => {
                    const items = [...document.querySelectorAll('[role="menuitem"], [role="menu"] li, [role="menu"] button')];
                    const stop = items.find(el => /stop session|cancel/i.test(el.innerText || ""));
                    if (!stop) return null;
                    stop.click();
                    return stop.innerText.trim();
                }"""
            )
            if not clicked_stop:
                cancelled.append({**s, "action": "error", "error": "Stop Session menu item not found"})
                continue

            time.sleep(1.2)
            # If Kaggle shows a confirmation dialog, confirm it
            confirmed = page.evaluate(
                """() => {
                    const dialogs = [...document.querySelectorAll('[role="dialog"], [role="alertdialog"]')];
                    for (const d of dialogs) {
                        if (d.id === "active-events-panel") continue;
                        const btn = [...d.querySelectorAll("button")].find(
                            b => /stop|confirm|yes|cancel session/i.test(b.innerText || "")
                        );
                        if (btn) { btn.click(); return btn.innerText.trim(); }
                    }
                    return null;
                }"""
            )
            time.sleep(2.0)
            cancelled.append(
                {
                    **s,
                    "action": "cancelled",
                    "menu_clicked": clicked_stop,
                    "confirmed": confirmed,
                }
            )

        # Re-read remaining events after cancellations
        remaining = _read_active_events(page, account)
        not_found = sorted(kernels - matched_kernels) if kernels is not None else []
        return {
            "account": account,
            "signed_in": True,
            "cancelled": cancelled,
            "skipped": skipped,
            "not_found": not_found,
            "remaining": remaining,
        }
    finally:
        ctx.close()


def cmd_list(accounts: list[str], as_json: bool = False) -> int:
    all_sessions = []
    with sync_playwright() as pw:
        for account in accounts:
            ok, sessions = list_active_sessions_for_account(pw, account)
            if not ok:
                print(f"[{account}] NOT SIGNED IN (run: login {account})", file=sys.stderr)
                continue
            all_sessions.extend(sessions)

    if as_json:
        print(json.dumps(all_sessions, indent=2))
    else:
        if not all_sessions:
            print("No active/queued sessions found.")
        else:
            for s in all_sessions:
                print(
                    f"  {s['account']:10s}  {s['status']:10s}  {s['kernel']:32s}  ({s['details']})"
                )
    return 0


def _print_cancel_results(results: list[dict[str, Any]], as_json: bool) -> int:
    if as_json:
        print(json.dumps(results, indent=2, default=str))
    else:
        for r in results:
            if not r["signed_in"]:
                print(f"  {r['account']:10s}  NOT SIGNED IN")
                continue
            c = r["cancelled"]
            nf = r.get("not_found") or []
            if not c and not nf:
                print(f"  {r['account']:10s}  no matching active runs")
            for item in c:
                print(
                    f"  {r['account']:10s}  {item['kernel']:32s}  {item['status']:8s} -> {item['action']}"
                    + (f" ({item['error']})" if item.get("error") else "")
                )
            for missing in nf:
                print(f"  {r['account']:10s}  {missing:32s}  NOT FOUND in Active Events")
            rem = r.get("remaining") or []
            if rem:
                print(f"  {r['account']:10s}  remaining active events: {[x['kernel'] + ':' + x['status'] for x in rem]}")
    has_err = any(
        (not r["signed_in"])
        or any(x.get("action") == "error" for x in r["cancelled"])
        for r in results
    )
    return 1 if has_err else 0


def cmd_cancel(
    accounts: list[str],
    kernels: list[str] | None,
    include_running: bool,
    dry_run: bool,
    as_json: bool,
) -> int:
    kset = set(kernels) if kernels else None
    results = []
    with sync_playwright() as pw:
        for account in accounts:
            res = cancel_sessions_for_account(
                pw, account, kernels=kset, include_running=include_running, dry_run=dry_run
            )
            results.append(res)
    return _print_cancel_results(results, as_json=as_json)


def cmd_kill(targets: list[str], dry_run: bool, as_json: bool) -> int:
    """Cancel specific <account>/<kernel> targets (exact match)."""
    by_account: dict[str, set[str]] = {}
    for t in targets:
        if "/" not in t:
            print(f"Invalid target '{t}': expected <account>/<kernel>", file=sys.stderr)
            return 2
        acct, kernel = t.split("/", 1)
        acct, kernel = acct.strip(), kernel.strip()
        if not acct or not kernel:
            print(f"Invalid target '{t}': expected <account>/<kernel>", file=sys.stderr)
            return 2
        by_account.setdefault(acct, set()).add(kernel)

    results = []
    with sync_playwright() as pw:
        for acct, kset in by_account.items():
            res = cancel_sessions_for_account(pw, acct, kernels=kset, dry_run=dry_run)
            results.append(res)
    return _print_cancel_results(results, as_json=as_json)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Multi-account Kaggle browser session manager")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_login = sub.add_parser("login", help="Interactive one-time sign-in per account")
    p_login.add_argument("accounts", nargs="*", help="Account names")
    p_login.add_argument("--all", action="store_true", help="Sign in to all control-plane accounts")
    p_login.add_argument("--timeout", type=int, default=300, help="Per-account login timeout (seconds)")

    p_status = sub.add_parser("status", help="Verify saved browser sessions headlessly")
    p_status.add_argument("accounts", nargs="*")
    p_status.add_argument("--json", action="store_true")

    p_list = sub.add_parser("list", help="List active/queued sessions across accounts")
    p_list.add_argument("accounts", nargs="*")
    p_list.add_argument("--json", action="store_true")

    p_cancel = sub.add_parser("cancel", help="Cancel queued (or running) sessions across accounts")
    p_cancel.add_argument("accounts", nargs="*")
    p_cancel.add_argument("--all", action="store_true", help="Check all accounts")
    p_cancel.add_argument("--kernel", action="append", help="Only cancel exact kernel name(s) (repeatable)")
    p_cancel.add_argument("--include-running", action="store_true", help="Also cancel RUNNING sessions")
    p_cancel.add_argument("--dry-run", action="store_true", help="Show what would be cancelled without cancelling")
    p_cancel.add_argument("--json", action="store_true")

    p_kill = sub.add_parser("kill", help="Cancel specific <account>/<kernel> run(s) by exact name")
    p_kill.add_argument("targets", nargs="+", help="Targets in <account>/<kernel> format")
    p_kill.add_argument("--dry-run", action="store_true", help="Preview without cancelling")
    p_kill.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    default_accounts = discover_accounts()

    if args.cmd == "login":
        accts = default_accounts if (args.all or not args.accounts) else args.accounts
        return cmd_login(accts, timeout_sec=args.timeout)
    if args.cmd == "status":
        accts = args.accounts or default_accounts
        return cmd_status(accts, as_json=args.json)
    if args.cmd == "list":
        accts = args.accounts or default_accounts
        return cmd_list(accts, as_json=args.json)
    if args.cmd == "cancel":
        accts = default_accounts if (args.all or not args.accounts) else args.accounts
        return cmd_cancel(
            accts,
            kernels=args.kernel,
            include_running=args.include_running,
            dry_run=args.dry_run,
            as_json=args.json,
        )
    if args.cmd == "kill":
        return cmd_kill(args.targets, dry_run=args.dry_run, as_json=args.json)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
