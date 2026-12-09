import curve

BLOCK = """{bar}
                       Learning iteration {it}/32000
                       Total steps: 1000
                    Mean reward: {reward}
            Mean episode length: {length}
                     Loss/state: {wm}
                   Time elapsed: {elapsed}
"""


def log(*rows):
    return "".join(
        BLOCK.format(bar="#" * 80, it=i, reward=r, length=n, wm=w, elapsed=e)
        for i, (r, n, w, e) in enumerate(rows)
    )


def test_return_is_the_episode_sum_over_the_largest_possible_sum():
    rows = curve.parse(log((10.0, 250.0, 0.05, "00:30:00"), (45.0, 480.0, 0.01, "01:12:00")))
    assert curve.MAX_RETURN == 50.0
    assert [r["return"] for r in rows] == [0.2, 0.9]
    assert [r["hours"] for r in rows] == [0.5, 1.2]
    assert rows[1]["per_step"] == round(45.0 / (0.1 * 480.0), 4)
    assert rows[1]["wm_loss"] == 0.01


def test_blocks_before_the_first_finished_episode_are_skipped():
    text = (
        "#" * 80 + "\n Learning iteration 0/10\n Time elapsed: 00:00:01\n" + log((1.0, 10.0, 1.0, "00:00:02"))
    )
    assert len(curve.parse(text)) == 1


def test_target_hit_is_reported(tmp_path, capsys, monkeypatch):
    (tmp_path / "train.log").write_text(log((40.0, 500.0, 0.02, "00:50:00"), (42.0, 500.0, 0.01, "01:06:00")))
    monkeypatch.setattr("sys.argv", ["curve.py", str(tmp_path)])
    curve.main()
    out = capsys.readouterr().out
    assert "return >= 0.82: at 1.10 h" in out
    assert (tmp_path / "curve.csv").read_text().startswith("log_it,hours,mean_reward")
