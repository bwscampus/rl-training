import subprocess

import pod
import pytest


def test_detached_job_returns_at_once_and_records_its_exit_code(tmp_path, monkeypatch):
    monkeypatch.setattr(pod, "JOBS", str(tmp_path))
    line = pod.detached("job", "echo 'it ran'; sleep 0.2; exit 3")
    out = subprocess.run(["bash", "-c", line], capture_output=True, text=True, timeout=5).stdout
    assert out.strip() == "started"
    subprocess.run(["bash", "-c", f"while [ ! -f {tmp_path}/job.rc ]; do sleep 0.05; done"], timeout=5)
    assert (tmp_path / "job.log").read_text().strip() == "it ran"
    assert (tmp_path / "job.rc").read_text().strip() == "3"


def test_only_set_secrets_are_forwarded_with_the_pod_id():
    env = pod.forwarded_env(
        "pod1", {"R2_BUCKET": "b", "WANDB_API_KEY": "k", "HOME": "/root", "R2_ACCOUNT_ID": ""}
    )
    assert env == {"R2_BUCKET": "b", "WANDB_API_KEY": "k", "RUNPOD_POD_ID": "pod1"}


def test_pod_mounts_the_volume_at_workspace_on_one_gpu():
    body = pod.pod_body("m0", "vol1")
    assert body["mounts"] == {"network": [{"volumeId": "vol1", "path": "/workspace"}]}
    assert body["gpu"]["count"] == 1 and body["gpu"]["id"] == pod.GPU
    assert body["env"]["R2_SECRET_ACCESS_KEY"] == "{{ RUNPOD_SECRET_R2_SECRET_ACCESS_KEY }}"


def test_pod_env_references_secrets_and_never_holds_their_values():
    env = pod.pod_env({"R2_BUCKET": "b", "R2_ACCOUNT_ID": "a", "R2_SECRET_ACCESS_KEY": "real"})
    assert env == {
        "R2_ACCESS_KEY_ID": "{{ RUNPOD_SECRET_R2_ACCESS_KEY_ID }}",
        "R2_SECRET_ACCESS_KEY": "{{ RUNPOD_SECRET_R2_SECRET_ACCESS_KEY }}",
        "R2_ACCOUNT_ID": "a",
        "R2_BUCKET": "b",
    }


def test_volume_is_refused_in_a_data_center_without_stock(monkeypatch):
    calls = []

    def fake(method, path, body=None, query=None):
        calls.append((method, path))
        if path == "/network-volumes" and method == "GET":
            return {"networkVolumes": []}
        if path == "/catalog/gpus":
            return {
                "gpus": [
                    {
                        "id": pod.GPU,
                        "dataCenters": [
                            {"id": "A", "availability": "NONE"},
                            {"id": "B", "availability": "LOW"},
                        ],
                    }
                ]
            }
        return {"id": "vol"}

    monkeypatch.setattr(pod, "call", fake)
    with pytest.raises(SystemExit, match="no .* in stock"):
        pod.volume(type("A", (), {"dc": "A"}))
    assert ("POST", "/network-volumes") not in calls
    pod.volume(type("A", (), {"dc": "B"}))
    assert ("POST", "/network-volumes") in calls
