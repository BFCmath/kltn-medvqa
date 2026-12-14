#!/usr/bin/env python3
"""Multi-account Google Colab CLI cycler (isolated per-account OAuth ADC + sessions).

Maintains one isolated credential + session directory per Google account under
~/.kltn-colab/accounts/<account>/ (outside the repo, chmod 700/600).

Each account logs in once interactively via google-colab-cli's built-in copy-paste
OAuth2 flow (no gcloud CLI or browser automation required). Afterwards, every
command runs `colab --auth adc --config <account>/sessions.json` with
`GOOGLE_APPLICATION_CREDENTIALS=<account>/adc.json`, so accounts never collide
in macOS Keychain and can run concurrently or cycle automatically.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Any

ROOT_DIR = Path.home() / ".kltn-colab"
ACCOUNTS_DIR = ROOT_DIR / "accounts"
CYCLE_STATE_PATH = ROOT_DIR / "cycle_state.json"
ACCOUNT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

# Error substrings from colab-cli that indicate an account cannot currently
# allocate a runtime (quota / too many assignments / auth) so cycling should
# try the next account.
RETRYABLE_ASSIGN_ERRORS = (
    "cannot assign",
    "too many",
    "quota",
    "compute unit",
    "usage limit",
    "resource exhausted",
    "429",
    "rate limit",
    "no backend",
    "unavailable",
    "no valid default credentials",
    "invalid_grant",
)


def _colab_bin() -> str:
    candidate = Path(sys.executable).parent / "colab"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    found = shutil.which("colab")
    if found:
        return found
    raise SystemExit("Error: 'colab' binary not found in the active venv or PATH.")


def _ensure_private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def _validate_account(name: str) -> str:
    if not ACCOUNT_RE.match(name):
        raise SystemExit(
            f"Invalid account name {name!r}. Use letters, digits, '.', '_', '-'."
        )
    return name


def _account_dir(name: str, *, create: bool = False) -> Path:
    _validate_account(name)
    d = ACCOUNTS_DIR / name
    if create:
        _ensure_private_dir(ROOT_DIR)
        _ensure_private_dir(ACCOUNTS_DIR)
        _ensure_private_dir(d)
    return d


def _adc_path(name: str) -> Path:
    return _account_dir(name) / "adc.json"


def _sessions_path(name: str) -> Path:
    return _account_dir(name) / "sessions.json"


def _meta_path(name: str) -> Path:
    return _account_dir(name) / "meta.json"


def _list_accounts() -> list[str]:
    if not ACCOUNTS_DIR.exists():
        return []
    names = [
        p.name
        for p in sorted(ACCOUNTS_DIR.iterdir())
        if p.is_dir() and (p / "adc.json").is_file()
    ]
    return names


def _load_meta(name: str) -> dict[str, Any]:
    p = _meta_path(name)
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"account": name}


def _save_private_json(path: Path, data: dict[str, Any]) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.chmod(path, 0o600)


def _colab_env(name: str) -> dict[str, str]:
    adc = _adc_path(name)
    if not adc.is_file():
        raise SystemExit(
            f"Account {name!r} is not logged in. Run: colab-cycle login {name}"
        )
    env = os.environ.copy()
    env["GOOGLE_APPLICATION_CREDENTIALS"] = str(adc)
    return env


def _colab_cmd(name: str, args: list[str]) -> list[str]:
    return [
        _colab_bin(),
        "--auth",
        "adc",
        "--config",
        str(_sessions_path(name)),
        *args,
    ]


def _run_colab(
    name: str,
    args: list[str],
    *,
    capture: bool = False,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = _colab_cmd(name, args)
    env = _colab_env(name)
    if capture:
        return subprocess.run(
            cmd, env=env, text=True, capture_output=True, timeout=timeout
        )
    return subprocess.run(cmd, env=env, text=True, timeout=timeout)


def _fetch_userinfo_email(access_token: str) -> str | None:
    try:
        req = urllib.request.Request(
            "https://www.googleapis.com/oauth2/v2/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            info = json.loads(resp.read().decode("utf-8"))
        return info.get("email")
    except Exception:
        return None


def _load_cycle_state() -> dict[str, Any]:
    if CYCLE_STATE_PATH.is_file():
        try:
            return json.loads(CYCLE_STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def _save_cycle_state(state: dict[str, Any]) -> None:
    _ensure_private_dir(ROOT_DIR)
    _save_private_json(CYCLE_STATE_PATH, state)


def cmd_login(args: argparse.Namespace) -> int:
    from colab_cli.auth import _run_remote_flow

    config_resource = resources.files("colab_cli").joinpath("oauth_config.json")
    client_config = json.loads(config_resource.read_text(encoding="utf-8"))

    for account in args.accounts:
        _account_dir(account, create=True)
        print(f"\n=== Logging in account: {account} ===", flush=True)
        print(
            "Sign in with the Google account you want to bind to "
            f"'{account}' (tip: use an incognito window or pick the right profile).",
            flush=True,
        )
        creds = _run_remote_flow(client_config)
        data = json.loads(creds.to_json())
        data["type"] = "authorized_user"
        _save_private_json(_adc_path(account), data)

        email = _fetch_userinfo_email(creds.token) if creds.token else None
        meta = {
            "account": account,
            "email": email or "unknown",
            "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        _save_private_json(_meta_path(account), meta)
        print(f"Saved credentials for '{account}' ({meta['email']}).", flush=True)

        # Verify against Colab API immediately
        check = _run_colab(account, ["usage"], capture=True, timeout=30)
        if check.returncode == 0:
            usage_line = " ".join(check.stdout.strip().splitlines())
            print(f"Verified Colab access: {usage_line or 'OK'}", flush=True)
        else:
            err = (check.stderr or check.stdout).strip()
            print(f"Warning: saved token, but `colab usage` returned {check.returncode}: {err}", flush=True)
    return 0


def _active_sessions_for(account: str) -> tuple[bool, list[str]]:
    res = _run_colab(account, ["sessions"], capture=True, timeout=30)
    if res.returncode != 0:
        return False, [(res.stderr or res.stdout).strip() or f"exit {res.returncode}"]
    lines = [
        ln.strip()
        for ln in res.stdout.splitlines()
        if ln.strip() and "no active sessions" not in ln.strip().lower()
    ]
    return True, lines


def cmd_status(args: argparse.Namespace) -> int:
    accounts = args.accounts or _list_accounts()
    if not accounts:
        print("No Colab accounts configured. Run: colab-cycle login <account>")
        return 0

    rows: list[dict[str, Any]] = []
    for account in accounts:
        meta = _load_meta(account)
        if not _adc_path(account).is_file():
            rows.append(
                {
                    "account": account,
                    "email": meta.get("email", "-"),
                    "auth": "NOT LOGGED IN",
                    "usage": "-",
                    "sessions": [],
                }
            )
            continue

        u = _run_colab(account, ["usage"], capture=True, timeout=30)
        if u.returncode == 0:
            auth_status = "OK"
            usage_text = " | ".join(
                ln.strip() for ln in u.stdout.splitlines() if ln.strip()
            )
        else:
            auth_status = "ERROR"
            usage_text = ((u.stderr or u.stdout).strip().splitlines() or ["error"])[-1]

        ok_s, sess = _active_sessions_for(account)
        rows.append(
            {
                "account": account,
                "email": meta.get("email", "unknown"),
                "auth": auth_status,
                "usage": usage_text or "-",
                "sessions": sess if ok_s else [],
            }
        )

    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    for r in rows:
        sess_summary = f"{len(r['sessions'])} active" if r["sessions"] else "idle"
        print(
            f"{r['account']:<16} {r['email']:<32} [{r['auth']}]  "
            f"sessions={sess_summary}  |  {r['usage']}"
        )
        for s in r["sessions"]:
            print(f"    {s}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    accounts = args.accounts or _list_accounts()
    if not accounts:
        print("No Colab accounts configured.")
        return 0
    for account in accounts:
        ok, lines = _active_sessions_for(account)
        if not ok:
            print(f"[{account}] ERROR: {lines[0]}")
        elif not lines:
            print(f"[{account}] (no active sessions)")
        else:
            for ln in lines:
                print(f"[{account}] {ln}")
    return 0


def cmd_use(args: argparse.Namespace) -> int:
    colab_args = list(args.colab_args)
    if colab_args and colab_args[0] == "--":
        colab_args = colab_args[1:]
    if not colab_args:
        raise SystemExit("Pass a colab subcommand, e.g.: colab-cycle use acc1 usage")
    res = _run_colab(args.account, colab_args, capture=False)
    return res.returncode


def _ordered_cycle_candidates(accounts: list[str]) -> list[str]:
    """Rotate round-robin from the last used account, preferring idle accounts first."""
    if not accounts:
        return []
    state = _load_cycle_state()
    last = state.get("last_account")
    if last in accounts:
        idx = (accounts.index(last) + 1) % len(accounts)
        rotated = accounts[idx:] + accounts[:idx]
    else:
        rotated = list(accounts)

    idle: list[str] = []
    busy: list[str] = []
    for acc in rotated:
        ok, sess = _active_sessions_for(acc)
        if ok and not sess:
            idle.append(acc)
        else:
            busy.append(acc)
    return idle + busy


def cmd_run(args: argparse.Namespace) -> int:
    if args.account:
        candidates = [args.account]
    else:
        all_accounts = _list_accounts()
        if not all_accounts:
            raise SystemExit("No Colab accounts configured. Run: colab-cycle login <account>")
        candidates = _ordered_cycle_candidates(all_accounts)

    run_flags: list[str] = ["run"]
    if args.gpu:
        run_flags += ["--gpu", args.gpu]
    if args.tpu:
        run_flags += ["--tpu", args.tpu]
    if args.high_mem:
        run_flags.append("--high-mem")
    if args.keep:
        run_flags.append("--keep")
    run_flags.append(args.script)
    script_args = list(args.script_args)
    if script_args and script_args[0] == "--":
        script_args = script_args[1:]
    run_flags.extend(script_args)

    last_rc = 1
    for i, account in enumerate(candidates):
        print(f"[colab-cycle] Attempting run on account '{account}'...", file=sys.stderr, flush=True)
        # Stream stdout/stderr live while also inspecting stderr for retryable
        # runtime-assignment errors when cycling across multiple accounts.
        if len(candidates) == 1:
            res = _run_colab(account, run_flags, capture=False)
            _save_cycle_state({"last_account": account})
            return res.returncode

        proc = subprocess.Popen(
            _colab_cmd(account, run_flags),
            env=_colab_env(account),
            stdout=sys.stdout,
            stderr=subprocess.PIPE,
            text=True,
        )
        stderr_chunks: list[str] = []
        assert proc.stderr is not None
        for line in proc.stderr:
            sys.stderr.write(line)
            sys.stderr.flush()
            stderr_chunks.append(line)
        rc = proc.wait()
        last_rc = rc
        _save_cycle_state({"last_account": account})
        if rc == 0:
            return 0

        err_lower = "".join(stderr_chunks).lower()
        is_retryable = any(tok in err_lower for tok in RETRYABLE_ASSIGN_ERRORS)
        if is_retryable and i + 1 < len(candidates):
            print(
                f"[colab-cycle] Account '{account}' hit a runtime/quota error; "
                f"cycling to next account '{candidates[i + 1]}'...",
                file=sys.stderr,
                flush=True,
            )
            continue
        return rc

    return last_rc


def cmd_stop(args: argparse.Namespace) -> int:
    if args.all_accounts:
        accounts = _list_accounts()
        rc = 0
        for acc in accounts:
            print(f"[{acc}] Stopping all sessions...", flush=True)
            r = _run_colab(acc, ["stop", "--all"], capture=False)
            if r.returncode != 0:
                rc = r.returncode
        return rc

    if not args.account:
        raise SystemExit("Specify an account name or --all-accounts.")
    stop_args = ["stop"]
    if args.all:
        stop_args.append("--all")
    elif args.session:
        stop_args += ["-s", args.session]
    else:
        stop_args.append("--all")
    return _run_colab(args.account, stop_args, capture=False).returncode


def cmd_remove(args: argparse.Namespace) -> int:
    d = _account_dir(args.account)
    if not d.exists():
        print(f"Account '{args.account}' not found.")
        return 1
    shutil.rmtree(d)
    print(f"Removed local credentials and session state for '{args.account}'.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="colab-cycle",
        description="Multi-account Google Colab CLI cycler (isolated per-account OAuth ADC).",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_login = sub.add_parser("login", help="One-time OAuth login for one or more accounts")
    p_login.add_argument("accounts", nargs="+", help="Local nickname(s), e.g. acc1 acc2 acc3")
    p_login.set_defaults(func=cmd_login)

    p_status = sub.add_parser("status", help="Show auth, compute units, and sessions for accounts")
    p_status.add_argument("accounts", nargs="*", help="Optional subset of accounts")
    p_status.add_argument("--json", action="store_true", help="Output JSON")
    p_status.set_defaults(func=cmd_status)

    p_list = sub.add_parser("list", help="List active Colab sessions across accounts")
    p_list.add_argument("accounts", nargs="*", help="Optional subset of accounts")
    p_list.set_defaults(func=cmd_list)

    p_use = sub.add_parser(
        "use",
        help="Run any raw `colab` subcommand isolated to a specific account",
    )
    p_use.add_argument("account", help="Account nickname")
    p_use.add_argument("colab_args", nargs=argparse.REMAINDER, help="Arguments passed to `colab`")
    p_use.set_defaults(func=cmd_use)

    p_run = sub.add_parser(
        "run",
        help="Run a Python script on Colab (specific account or automatic multi-account cycling)",
    )
    p_run.add_argument("--account", help="Target one specific account (omit to auto-cycle)")
    p_run.add_argument("--gpu", help="GPU type: T4, L4, G4, A100, H100")
    p_run.add_argument("--tpu", help="TPU type: v5e1, v6e1")
    p_run.add_argument("--high-mem", action="store_true", help="Request high-RAM VM")
    p_run.add_argument("--keep", action="store_true", help="Keep session alive after run")
    p_run.add_argument("script", help="Local Python script to run on Colab")
    p_run.add_argument("script_args", nargs=argparse.REMAINDER, help="Args forwarded to script")
    p_run.set_defaults(func=cmd_run)

    p_stop = sub.add_parser("stop", help="Stop session(s) on one account or all accounts")
    p_stop.add_argument("account", nargs="?", help="Account nickname")
    p_stop.add_argument("session", nargs="?", help="Optional session name (defaults to --all)")
    p_stop.add_argument("--all", action="store_true", help="Stop all sessions on this account")
    p_stop.add_argument("--all-accounts", action="store_true", help="Stop all sessions on every account")
    p_stop.set_defaults(func=cmd_stop)

    p_rm = sub.add_parser("remove", help="Remove saved local credentials for an account")
    p_rm.add_argument("account", help="Account nickname")
    p_rm.set_defaults(func=cmd_remove)

    return ap


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
