"""Drive the M0 pod through Runpod's REST API v2 from any machine (stdlib only).

  export RUNPOD_API_KEY=...
  python infra/pod.py gpus                       # H100 SXM / H200 stock per data center, now
  python infra/pod.py volume [--dc DC]           # find the network volume, or create it in DC
                                                 # (refused unless DC has the GPU in stock now)
  python infra/pod.py up --volume VOL            # 1x GPU pod in the volume's data center, volume at /workspace
  python infra/pod.py exec POD 'nvidia-smi'      # a short command (the API waits at most 25 s)
  python infra/pod.py run POD JOB 'CMD'          # detached; log in /workspace/jobs/JOB.log, exit code in JOB.rc
  python infra/pod.py tail POD JOB               # the job's last lines and exit code
  python infra/pod.py status POD | stop POD | terminate POD | cost POD

The GPU is M0_GPU (default H100 SXM; "NVIDIA H200" is the fallback when no data
center has H100 stock, but its timing is not comparable to the paper's).

The pod gets R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY from Runpod secrets of those
names (`{{ RUNPOD_SECRET_<name> }}`, substituted at boot), and R2_ACCOUNT_ID and
R2_BUCKET from this environment. exec and run also forward WANDB_*, R2_* and
RUNPOD_API_KEY (plus RUNPOD_POD_ID, for m0.sh all's self-termination) from this
environment to that one command. No secret value is stored in the pod's
configuration or on its volume.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.runpod.io/v2"
GPU = os.environ.get("M0_GPU", "NVIDIA H100 80GB HBM3")
CANDIDATES = ("NVIDIA H100 80GB HBM3", "NVIDIA H200")
IN_STOCK = ("LOW", "MEDIUM", "HIGH")
VOLUME_NAME = os.environ.get("M0_VOLUME", "supermimic")
VOLUME_GB = int(os.environ.get("M0_VOLUME_GB", "150"))
# A bare CUDA userspace; bootstrap.sh installs git, uv and rclone. torch 2.15's
# wheels bundle CUDA 13.2, so the host driver must be CUDA >= 13.0.
IMAGE = os.environ.get("M0_IMAGE", "nvidia/cuda:13.0.2-base-ubuntu24.04")
MIN_CUDA = os.environ.get("M0_MIN_CUDA", "13.0")
FORWARD = (
    "WANDB_API_KEY",
    "WANDB_ENTITY",
    "R2_ACCOUNT_ID",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
    "R2_BUCKET",
    "RUNPOD_API_KEY",
)
JOBS = "/workspace/jobs"
POD_SECRETS = ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")


def call(method: str, path: str, body: dict | None = None, query: dict | None = None):
    url = API + path + ("?" + urllib.parse.urlencode(query) if query else "")
    req = urllib.request.Request(
        url,
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": f"Bearer {os.environ['RUNPOD_API_KEY']}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        sys.exit(f"{method} {path}: HTTP {e.code}: {e.read().decode(errors='replace')[:2000]}")
    return json.loads(raw) if raw else {}


def stock() -> dict[str, dict[str, str]]:
    """{gpu id: {data center: availability}} for secure-cloud pods, as of now."""
    out = call(
        "GET",
        "/catalog/gpus",
        query={"include": "AVAILABILITY", "product": "POD", "cloud": "SECURE"},
    )
    return {
        g["id"]: {d["id"]: d.get("availability") for d in g.get("dataCenters", [])}
        for g in out.get("gpus", [])
        if g["id"] in CANDIDATES
    }


def in_stock(dcs: dict[str, str]) -> list[str]:
    return sorted(dc for dc, level in dcs.items() if level in IN_STOCK)


def gpus(_):
    for gpu, dcs in stock().items():
        print(f"{gpu}: in stock in {', '.join(in_stock(dcs)) or 'no data center'}")


def volumes() -> list[dict]:
    out = call("GET", "/network-volumes")
    return out.get("networkVolumes", out.get("items", [])) if isinstance(out, dict) else out


def volume(a):
    for v in volumes():
        if v.get("name") == VOLUME_NAME:
            print(json.dumps(v))
            return
    if not a.dc:
        sys.exit("no volume yet: pass --dc, a data center that has the GPU in stock (see gpus)")
    if a.dc not in in_stock(stock().get(GPU, {})):
        sys.exit(f"{a.dc} has no {GPU} in stock right now; pick one from gpus")
    body = {"name": VOLUME_NAME, "size": VOLUME_GB, "dataCenter": a.dc}
    print(json.dumps(call("POST", "/network-volumes", body)))


def pod_body(name: str, volume_id: str) -> dict:
    return {
        "name": name,
        "cloud": "SECURE",
        "image": IMAGE,
        "entrypoint": ["/bin/bash", "-c"],
        "cmd": ["sleep infinity"],
        "disk": 40,
        "gpu": {"id": GPU, "count": 1, "minCudaVersion": MIN_CUDA},
        "mounts": {"network": [{"volumeId": volume_id, "path": "/workspace"}]},
        "env": pod_env(),
    }


def pod_env(environ=os.environ) -> dict[str, str]:
    """The pod's own env: R2 keys as references to Runpod secrets of the same name
    (substituted at boot; never in the pod config), plus the bucket and account."""
    env = {k: "{{ RUNPOD_SECRET_%s }}" % k for k in POD_SECRETS}
    env.update({k: environ[k] for k in ("R2_ACCOUNT_ID", "R2_BUCKET") if environ.get(k)})
    return env


def up(a):
    print(json.dumps(call("POST", "/pods", pod_body(a.name, a.volume))))


def forwarded_env(pod: str, environ=os.environ) -> dict[str, str]:
    env = {k: environ[k] for k in FORWARD if environ.get(k)}
    env["RUNPOD_POD_ID"] = pod
    return env


def _exec(pod: str, cmd: str, timeout: int = 25) -> dict:
    body = {"command": ["bash", "-lc", cmd], "timeoutSeconds": timeout, "env": forwarded_env(pod)}
    return call("POST", f"/pods/{pod}/exec", body)


def detached(job: str, cmd: str) -> str:
    """A shell line that starts CMD in its own session and returns at once."""
    log = f"{JOBS}/{job}"
    inner = shlex.quote(f"( {cmd} ); echo $? > {log}.rc")
    return (
        f"mkdir -p {JOBS} && rm -f {log}.rc && "
        f"setsid nohup bash -lc {inner} > {log}.log 2>&1 < /dev/null & echo started"
    )


def exec_(a):
    out = _exec(a.pod, a.cmd, a.timeout)
    sys.stdout.write(out.get("stdout", ""))
    sys.stderr.write(out.get("stderr", ""))
    if out.get("timedOut"):
        sys.exit("[pod] exec stopped waiting; the command may still run")
    sys.exit(out.get("exitCode") or 0)


def run(a):
    out = _exec(a.pod, detached(a.job, a.cmd))
    print(out.get("stdout", "").strip(), out.get("stderr", "").strip())


def tail(a):
    log = f"{JOBS}/{a.job}"
    out = _exec(a.pod, f"tail -n {a.n} {log}.log; echo; echo rc=$(cat {log}.rc 2>/dev/null || echo running)")
    print(out.get("stdout", ""), out.get("stderr", ""))


def status(a):
    print(json.dumps(call("GET", f"/pods/{a.pod}"), indent=1))


def action(name):
    return lambda a: print(json.dumps(call("POST", f"/pods/{a.pod}/action", {"action": name})))


def cost(a):
    print(json.dumps(call("GET", "/billing/pods", query={"podId": a.pod}), indent=1))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    sub.add_parser("gpus").set_defaults(f=gpus)
    v = sub.add_parser("volume")
    v.add_argument("--dc")
    v.set_defaults(f=volume)
    u = sub.add_parser("up")
    u.add_argument("--volume", required=True)
    u.add_argument("--name", default="supermimic-m0")
    u.set_defaults(f=up)
    e = sub.add_parser("exec")
    e.add_argument("pod")
    e.add_argument("cmd")
    e.add_argument("--timeout", type=int, default=25)
    e.set_defaults(f=exec_)
    r = sub.add_parser("run")
    r.add_argument("pod")
    r.add_argument("job")
    r.add_argument("cmd")
    r.set_defaults(f=run)
    t = sub.add_parser("tail")
    t.add_argument("pod")
    t.add_argument("job")
    t.add_argument("-n", type=int, default=40)
    t.set_defaults(f=tail)
    for name, f in [
        ("status", status),
        ("stop", action("stop")),
        ("terminate", action("terminate")),
        ("cost", cost),
    ]:
        s = sub.add_parser(name)
        s.add_argument("pod")
        s.set_defaults(f=f)
    a = p.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
