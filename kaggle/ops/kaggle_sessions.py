"""List and cancel Kaggle kernel run sessions (queued or running) without a browser.

Kaggle's public API needs a kernel_session_id to cancel a run but never reports it
(push returns a version number; status has no id). The kaggle.com web app's internal
RPCs do report it: GetKernelViewModel -> kernel id, ListKernelVersions -> run.id
(= kernel_session_id). These are undocumented and may change.

STATUS (tested 2026-12-12): `list` does NOT work with a Kaggle API bearer token. On
www.kaggle.com/api/i, GetKernelViewModel returns 404 and ListKernelVersions returns 403
"Permission 'kernels.get' was denied" for our own private kernel, with or without XSRF;
api.kaggle.com doesn't serve these methods (404). They appear to need a signed-in browser
session. `cancel` uses the public CancelKernelSession RPC and only needs the id, which the
owner can copy from the run's URL (...?scriptVersionId=<id>).

Auth reuses the Kaggle SDK session built from the active account's saved credentials
(select another account with KAGGLE_CONFIG_DIR); the token is never read or printed here.

Run with the control plane's venv interpreter (it has kaggle + kagglesdk):
  ../tools/kaggle-team-control-plane/.venv/bin/python kaggle/ops/kaggle_sessions.py list OWNER SLUG...
  ../tools/kaggle-team-control-plane/.venv/bin/python kaggle/ops/kaggle_sessions.py cancel SESSION_ID...
"""
from __future__ import annotations

import json
import socket
import sys

_orig = socket.getaddrinfo
socket.getaddrinfo = lambda h, p, f=0, *a, **k: _orig(h, p, socket.AF_INET, *a, **k)  # IPv6 hangs here

from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: E402

WEB = "https://www.kaggle.com"


def _session():
    api = KaggleApi()
    api.authenticate()
    client = api.build_kaggle_client().__enter__()
    http = client.kernels.kernels_api_client._client  # KaggleHttpClient
    http._init_session()
    s = http._session  # requests.Session carrying the SDK's auth
    if "XSRF-TOKEN" not in s.cookies:
        s.get(WEB, timeout=30)
    if "XSRF-TOKEN" in s.cookies:
        s.headers["X-XSRF-TOKEN"] = s.cookies["XSRF-TOKEN"]
    return api, client, s


def _internal(s, method: str, payload: dict) -> dict:
    r = s.post(f"{WEB}/api/i/{method}", json=payload, timeout=30)
    if r.status_code >= 400:
        raise RuntimeError(f"{method}: HTTP {r.status_code}: {r.text[:300]}")
    data = r.json()
    return data.get("result", data)


def list_runs(owner: str, slugs: list[str]) -> list[dict]:
    _, _, s = _session()
    rows = []
    for slug in slugs:
        view = _internal(s, "kernels.LegacyKernelsService/GetKernelViewModel",
                         {"authorUserName": owner, "kernelSlug": slug, "tab": "output"})
        kernel_id = view["kernel"]["id"]
        data = _internal(s, "kernels.KernelsService/ListKernelVersions",
                         {"kernelId": kernel_id, "sortOption": "VERSION_ID", "pageSize": 200})
        for item in data.get("items", []):
            version, run = item.get("version") or {}, item.get("run") or {}
            rows.append({"kernel": f"{owner}/{slug}", "version": version.get("versionNumber"),
                         "session_id": run.get("id"), "status": run.get("status"),
                         "created": run.get("dateCreated")})
    return rows


def cancel(session_ids: list[int]) -> list[dict]:
    from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest
    _, client, _ = _session()
    out = []
    for sid in session_ids:
        req = ApiCancelKernelSessionRequest()
        req.kernel_session_id = int(sid)
        resp = client.kernels.kernels_api_client.cancel_kernel_session(req)
        out.append({"session_id": sid, "response": resp.to_dict() if resp else None})
    return out


def main(argv: list[str]) -> int:
    if len(argv) >= 3 and argv[0] == "list":
        result = list_runs(argv[1], argv[2:])
    elif len(argv) >= 2 and argv[0] == "cancel" and all(a.isdigit() for a in argv[1:]):
        result = cancel([int(a) for a in argv[1:]])
    else:
        print(__doc__)
        return 2
    print(json.dumps(result, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
