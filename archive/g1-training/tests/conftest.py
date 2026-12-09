import pytest


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch, tmp_path):
    """Tests never read the developer's real .env (g1-lab's)."""
    from g1 import vlm
    monkeypatch.setattr(vlm, "DOTENV", tmp_path / "no.env")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture(autouse=True)
def no_code_snapshot(monkeypatch):
    """Tests never write refs/g1-runs/* into the developer's g1-lab checkout."""
    from g1.agent import task
    monkeypatch.setattr(task, "code_snapshot", lambda root=None: {"head": "test", "snapshot": "test", "ref": None})
