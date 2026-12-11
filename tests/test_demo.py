"""Agent-inbox queue order: High first, then the human queue, then input order."""
from src import demo


def test_batch_queue_order(monkeypatch):
    fake = {"a": ("Normal", False), "b": ("High", False), "c": ("High", True), "d": ("Normal", True)}

    def call(text, with_reply):
        prio, human = fake[text]
        return {"priority": prio, "needs_human": human, "teams": ["CS/Logistics"], "hitl_reasons": []}

    monkeypatch.setattr(demo, "call", call)
    table, stats, order = demo.run_batch("a\nb\n\nc\nd\n")
    assert order == ["c", "b", "d", "a"]
    assert [r[0] for r in table] == [3, 2, 4, 1]          # input numbering is kept
    assert "4 ticket" in stats and "**2 tự động xử lý**" in stats
