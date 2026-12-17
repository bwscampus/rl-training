from datetime import datetime, timedelta

import pytest
from run_name import LEGACY, run_name


@pytest.mark.parametrize(
    "start, seconds, gpu, expected",
    [
        ("2026-12-17T01:30:00Z", 2890, "NVIDIA H100 80GB HBM3", "lafan1-20261217-0.80h-h100-sxm"),
        ("2026-12-14T19:07:00Z", 7200, "NVIDIA H100 SXM", "lafan1-20261214-2.00h-h100-sxm"),
        ("2026-12-31T23:59:55Z", 3599, "NVIDIA H200", "lafan1-20261231-1.00h-h200"),
        ("2026-12-31T23:59:55Z", 18, "NVIDIA H100 PCIe", "lafan1-20261231-0.01h-h100-pcie"),
        ("2026-12-31T23:59:55Z", 17, "NVIDIA H100 NVL", "lafan1-20261231-0.00h-h100-nvl"),
    ],
)
def test_name_uses_utc_start_and_elapsed_trainer_seconds(tmp_path, start, seconds, gpu, expected):
    end = datetime.fromisoformat(start) + timedelta(seconds=seconds)
    (tmp_path / "started").write_text(start)
    (tmp_path / "finished").write_text(end.strftime("%FT%TZ\n"))
    (tmp_path / "gpu.txt").write_text(gpu + "\n")
    (tmp_path / "command.txt").write_text("limit=3300s\n")
    assert run_name(tmp_path) == expected


@pytest.mark.parametrize(
    "key,value",
    [
        ("gpu.txt", ""),
        ("gpu.txt", "NVIDIA H100 SXM\nNVIDIA H100 SXM"),
        ("gpu.txt", "NVIDIA H100"),
        ("started", "2026-12-14T19:07:00"),
        ("finished", "2026-12-14T19:07:00Z"),
        ("finished", "2026-12-13T19:07:00Z"),
        ("finished", None),
    ],
)
def test_ambiguous_or_incomplete_records_do_not_get_a_name(tmp_path, key, value):
    records = {
        "gpu.txt": "NVIDIA H100 SXM",
        "started": "2026-12-14T19:07:00Z",
        "finished": "2026-12-14T21:07:00Z",
    }
    records[key] = value
    for name, text in records.items():
        if text is not None:
            (tmp_path / name).write_text(text)
    with pytest.raises(SystemExit):
        run_name(tmp_path)


def test_known_readable_names():
    assert LEGACY["m0-full-20261214-1907"] == "lafan1-20261214-2.00h-h100-sxm"
    assert LEGACY["lafan1-20261217-0130-packed"] == "lafan1-20261217-0.80h-h100-sxm"
