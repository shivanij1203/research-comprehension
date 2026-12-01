"""Follow-up questions are rewritten to stand alone; first questions cost nothing extra."""

from __future__ import annotations

from test_docqa import _Resp

from docqa.followup import MAX_TURNS, standalone_question


class Echo:
    def __init__(self, reply: str):
        self.reply, self.users = reply, []

    def call(self, model, system, user, max_tokens=1024, temperature=0.0):
        self.users.append(user)
        return _Resp(self.reply)


def test_no_history_means_no_call():
    llm = Echo("unused")
    assert standalone_question("What is it?", [], llm) == ("What is it?", 0.0)
    assert llm.users == []


def test_rewrite_is_cleaned_of_quotes_and_spacing():
    llm = Echo('  "What does the second report   conclude?"\n')
    q, cost = standalone_question("And the second one?", [{"question": "Compare the reports", "answer": "Two reports..."}], llm)
    assert q == "What does the second report conclude?" and cost > 0


def test_only_recent_turns_are_sent():
    llm = Echo("ok question")
    history = [{"question": f"question {i}", "answer": f"answer {i}"} for i in range(5)]
    standalone_question("and then?", history, llm)
    assert "question 4" in llm.users[0] and "question 0" not in llm.users[0]
    assert llm.users[0].count("Question:") == MAX_TURNS


def test_unusable_rewrite_falls_back_to_the_original():
    assert standalone_question("why?", [{"question": "q", "answer": "a"}], Echo(""))[0] == "why?"
    assert standalone_question("why?", [{"question": "q", "answer": "a"}], Echo("x" * 600))[0] == "why?"
