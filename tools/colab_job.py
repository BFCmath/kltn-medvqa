#!/usr/bin/env python3
"""Run a jobs/<job>.sh on a free Colab T4 like a Kaggle kernel would, via colab-cycle accounts.

Layout on the VM (same paths the jobs already use):
  /kaggle/input/<name>     inputs: --hf downloads (public HF repos) and --upload local folders
  /kaggle/working          job state; /kaggle/working/outputs = OUT_DIR (small results)
  /content/run.log         full log; /kaggle/working/outputs/EXIT holds the exit code when the job ends

The VM is lost when Colab reclaims it (free tier: up to ~12 h, may end earlier), so `collect` often and relaunch
with --resume: it uploads the last collected /kaggle/working back before the job starts (jobs skip finished steps).

Usage (repo root; push the branch first, the VM clones it):
  T=tools/colab_job.py; PY=../tools/colab-venv/bin/python
  $PY $T launch --job hello --name hello-colab [--account acc1] [--ref craft-repro] \\
      [--hf qwen2.5-vl-7b=Qwen/Qwen2.5-VL-7B-Instruct] [--upload vqa-rad-craft=/path/to/dir] [--env K=V] [--resume]
  $PY $T status hello-colab        # last log lines, EXIT if finished
  $PY $T collect hello-colab       # /kaggle/working -> outputs/colab/<name>/working (+ run.log)
  $PY $T stop hello-colab
"""
import argparse
import json
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
CYCLE = REPO_DIR / ".agents/skills/colab-cycle/scripts/colab-cycle"
STATE = Path.home() / ".kltn-colab" / "jobs.json"   # name -> account
REPO = "https://github.com/BFCmath/kltn-medvqa.git"
# Same pins as the Modal image (kaggle/modal/run.py) so jobs see the libraries they were written for.
PINS = ("torch==2.6.0 torchvision==0.21.0 transformers==4.57.1 'accelerate>=1.0' 'datasets>=3.0' qwen-vl-utils "
        "'huggingface_hub[hf_transfer]' pandas openpyxl 'numpy<2.3' scipy scikit-learn matplotlib pillow tqdm "
        "sentencepiece protobuf safetensors einops timm opencv-python-headless decord kaggle")


def jobs() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save(d: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(d, indent=1))


def cyc(*args, capture=False, check=True, tries=4) -> str:
    """colab-cycle call; retries the CLI's transient tunnel errors (ReadTimeout etc.). Remote commands are idempotent."""
    for i in range(tries):
        p = subprocess.run([str(CYCLE), *args], text=True, capture_output=True)
        err = (p.stdout or "") + (p.stderr or "")
        if p.returncode == 0 or not any(s in err for s in ("Timeout", "ConnectionError", "Connection aborted", "502", "503")):
            break
        print(f"[colab-job] transient error, retry {i + 1}: {err.strip().splitlines()[-1][:120]}", file=sys.stderr)
        time.sleep(10 * (i + 1))
    if check and p.returncode:
        sys.exit(f"colab-cycle {' '.join(args[:3])} failed ({p.returncode}): {err[-600:]}")
    if not capture and p.stdout:
        print(p.stdout.rstrip()[-400:])
    return p.stdout or ""


def remote_py(acc: str, name: str, code: str) -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
    return cyc("use", acc, "exec", "-s", name, "--timeout", "0", "-f", f.name, capture=True)


def remote_sh(acc: str, name: str, cmd: str) -> str:
    return remote_py(acc, name, "import subprocess\nr=subprocess.run(%r,shell=True,capture_output=True,text=True)\n"
                                "print(r.stdout[-6000:]+r.stderr[-2000:])" % cmd)


def upload_dir(acc: str, name: str, local: Path, dest: str) -> None:
    with tempfile.TemporaryDirectory() as d:
        tgz = Path(d) / "u.tgz"
        with tarfile.open(tgz, "w:gz") as t:
            t.add(local, arcname=".")
        cyc("use", acc, "upload", "-s", name, str(tgz), "/content/u.tgz")
    remote_sh(acc, name, f"mkdir -p {dest} && tar xzf /content/u.tgz -C {dest} && rm /content/u.tgz")


def pick_account() -> str:
    busy = set(jobs().values())
    out = cyc("status", capture=True)
    for line in out.splitlines():
        parts = line.split()
        if parts and "[OK]" in line and "sessions=idle" in line and parts[0] not in busy:
            return parts[0]
    sys.exit("no idle Colab account (colab-cycle status)")


def launch(a) -> None:
    acc = a.account or pick_account()
    print(f"[colab-job] {a.name} on {acc}")
    cyc("use", acc, "new", "--gpu", a.gpu, "-s", a.name)
    d = jobs(); d[a.name] = acc; save(d)
    # Colab VMs mount a read-only disk at /kaggle/input: bind a writable dir over it.
    out = remote_sh(acc, a.name, "mkdir -p /content/kin /kaggle/working/outputs && mount --bind /content/kin /kaggle/input "
                                 "&& touch /kaggle/input/.w && echo INPUT_OK")
    if "INPUT_OK" not in out:
        sys.exit(f"could not make /kaggle/input writable: {out[-300:]}")
    if a.resume:
        prev = REPO_DIR / "outputs" / "colab" / a.name / "working"
        if not prev.is_dir():
            sys.exit(f"--resume: nothing collected at {prev}")
        upload_dir(acc, a.name, prev, "/kaggle/working")
    for spec in a.upload:
        n, p = spec.split("=", 1)
        upload_dir(acc, a.name, Path(p).expanduser(), f"/kaggle/input/{n}")
    hf = "\n".join(
        f"python -c \"from huggingface_hub import snapshot_download as s; s({r.split('@')[0]!r}, "
        f"revision={(r.split('@') + [None])[1]!r}, local_dir='/kaggle/input/{n}')\""
        for n, r in (s.split("=", 1) for s in a.hf))
    env = " ".join(f"{k}={shlex.quote(v)}" for k, v in (e.split("=", 1) for e in a.env))
    script = f"""#!/bin/bash
set -x
mkdir -p /kaggle/working/outputs /tmp/kltn; rm -f /kaggle/working/outputs/EXIT
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
pip install -q {PINS} || exit_code=90
{hf}
git clone -q {REPO} /tmp/kltn/src && git -C /tmp/kltn/src checkout -q {shlex.quote(a.ref)}
git -C /tmp/kltn/src rev-parse HEAD > /kaggle/working/outputs/COMMIT
cd /tmp/kltn/src && OUT_DIR=/kaggle/working/outputs WORK_DIR=/tmp/kltn/work PYTHONPATH=/tmp/kltn/src {env} \\
  bash jobs/{a.job}.sh
echo $? > /kaggle/working/outputs/EXIT
"""
    remote_py(acc, a.name, f"open('/content/job.sh','w').write({script!r})\nimport subprocess\n"
                           "subprocess.Popen('nohup bash /content/job.sh > /content/run.log 2>&1 &', shell=True)\n"
                           "print('started')")
    print(f"[colab-job] started; check: status {a.name}")


def acc_of(name: str) -> str:
    try:
        return jobs()[name]
    except KeyError:
        sys.exit(f"unknown job {name!r}")


def status(a) -> None:
    acc = acc_of(a.name)
    print(remote_sh(acc, a.name, f"tail -n {a.lines} /content/run.log; echo; echo EXIT=$(cat /kaggle/working/outputs/EXIT 2>/dev/null || echo running)"))


def collect(a) -> None:
    acc = acc_of(a.name)
    dest = REPO_DIR / "outputs" / "colab" / a.name
    dest.mkdir(parents=True, exist_ok=True)
    remote_sh(acc, a.name, "cp /content/run.log /kaggle/working/outputs/run.log; tar czf /content/w.tgz -C /kaggle working")
    cyc("use", acc, "download", "-s", a.name, "/content/w.tgz", str(dest / "w.tgz"))
    with tarfile.open(dest / "w.tgz") as t:
        t.extractall(dest, filter="data")
    (dest / "w.tgz").unlink()
    print(f"[colab-job] collected -> {dest}/working")


def stop(a) -> None:
    acc = acc_of(a.name)
    cyc("stop", acc, a.name, check=False)
    d = jobs(); d.pop(a.name, None); save(d)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("launch")
    p.add_argument("--job", required=True); p.add_argument("--name", required=True)
    p.add_argument("--account"); p.add_argument("--ref", default="craft-repro"); p.add_argument("--gpu", default="T4")
    p.add_argument("--hf", action="append", default=[], help="name=owner/repo[@revision] -> /kaggle/input/name")
    p.add_argument("--upload", action="append", default=[], help="name=/local/dir -> /kaggle/input/name")
    p.add_argument("--env", action="append", default=[]); p.add_argument("--resume", action="store_true")
    p.set_defaults(f=launch)
    for c, f in (("status", status), ("collect", collect), ("stop", stop)):
        q = sub.add_parser(c); q.add_argument("name"); q.set_defaults(f=f)
        if c == "status":
            q.add_argument("--lines", type=int, default=15)
    a = ap.parse_args(); a.f(a)


if __name__ == "__main__":
    main()
