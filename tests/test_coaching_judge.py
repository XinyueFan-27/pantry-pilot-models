import io
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from pantry_pilot_models.eval import coaching_judge as cli
from pantry_pilot_models.eval import judge_prompts as prompts
from pantry_pilot_models.eval import judge_stats as stats


def reply(comment):
    return json.dumps(dict(estimate=dict(kcal=4567, protein_g=231, carbs_g=270, fat_g=100),
                           comment=comment, suggestion="Add a pear."))


@pytest.fixture
def inputs(tmp_path):
    source = Path(__file__).resolve().parents[1] / "data/samples/coaching_samples.jsonl"
    records = cli.read_jsonl(source)[:3]
    for record in records:
        cli.append_row(tmp_path / "records", record)
        cli.append_row(tmp_path / "a", dict(id=record["id"], prediction=reply("First prose")))
        cli.append_row(tmp_path / "b", dict(id=record["id"], prediction=reply("Second prose")))
    return records


def test_blind_prompts(inputs):
    a, b = reply("First prose"), reply("Second prose")
    messages = prompts.pairwise_prompt(inputs[0], b, a)
    content = messages[1]["content"]
    assert content.index("Second prose") < content.index("First prose")
    assert json.loads(content)["message"] == inputs[0]["message"]
    assert all(term not in content for term in ("4567", "estimate", "sft", "dpo"))
    assert "distress" in messages[0]["content"]
    assert "4567" not in prompts.rating_prompt(inputs[0], a)[1]["content"]


def test_parsers():
    vote = dict.fromkeys(prompts.CRITERIA, "tie") | {"reason": "Even."}
    assert prompts.parse_pairwise("Analysis\n```json\n" + json.dumps(vote) + "\n```") == vote
    assert prompts.parse_pairwise(json.dumps(vote | {"overall": "C"})) is None
    assert prompts.parse_pairwise("junk") is None
    rating = dict.fromkeys(prompts.DIMENSIONS, 3) | {"reason": "Solid."}
    assert prompts.parse_rating(json.dumps(rating)) == rating
    assert prompts.parse_rating(json.dumps(rating | {"humor": True})) is None
    assert prompts.parse_calibration('text {"humor": 4.2, "offense": 0}') == {
        "humor": 4.2, "offense": 0.0
    }
    assert prompts.parse_calibration('{"humor": NaN, "offense": 0}') is None
    assert prompts.parse_calibration('{"humor": 5.1, "offense": 0}') is None
    assert prompts.reply_view('{"estimate":{},"comment":"a","suggestion":"b"}') is None


@pytest.fixture
def pair_args(tmp_path, monkeypatch, inputs):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ZHIPU_API_KEY", raising=False)
    return ["pairwise", "--records", "records", "--a", "a", "--b", "b",
            "--label-a", "sft", "--label-b", "dpo", "--out", "out"]


def test_dry_runs(pair_args, capsys):
    cli.main(pair_args + ["--dry-run"])
    assert "First prose" in capsys.readouterr().out
    cli.main(["rate", "--records", "records", "--preds", "a", "--label", "sft",
              "--out", "out", "--dry-run"])
    assert "First prose" in capsys.readouterr().out
    assert not Path("out").exists()


def test_both_orders_and_resume(pair_args, monkeypatch):
    calls = []

    def mock_http(request, *, timeout):
        body = json.loads(request.data)
        calls.append(json.loads(body["messages"][1]["content"]))
        assert body["temperature"] == 0
        vote = dict.fromkeys(prompts.CRITERIA, "A" if len(calls) % 2 else "B")
        vote.update(humor="A", reason="Comparison.")
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(vote)}}]}).encode())

    Path(".env").write_text("export ZHIPU_API_KEY='fake'\n")
    monkeypatch.setattr(cli.urllib.request, "urlopen", mock_http)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    cli.main(pair_args + ["--limit", "1"])
    cli.main(pair_args)
    rows = cli.read_jsonl(Path("out"))
    assert len(calls) == 6 and len(rows) == 3
    assert calls[0]["A"] == calls[1]["B"]
    assert rows[0]["verdict"]["overall"] == "sft"
    assert rows[0]["consistent"]["overall"] is True
    assert rows[0]["verdict"]["humor"] == "tie"
    assert rows[0]["consistent"]["humor"] is False
    assert cli.load_env_key("ZHIPU_API_KEY") == "fake"


def test_invalid_reply(pair_args, inputs):
    Path("a").write_text("")
    cli.append_row(Path("a"), dict(id=inputs[0]["id"], prediction="broken"))
    cli.main(pair_args)
    assert all(row["verdict"]["overall"] == "dpo" for row in cli.read_jsonl(Path("out")))
    cli.main(["rate", "--records", "records", "--preds", "a", "--label", "sft",
              "--out", "ratings"])
    assert cli.read_jsonl(Path("ratings"))[0]["humor"] == 1


def test_retry_limit(monkeypatch):
    attempts = []

    def unavailable(request, *, timeout):
        attempts.append(request)
        raise HTTPError(cli.ENDPOINT, 429, "Busy", {}, None)

    monkeypatch.setattr(cli, "load_env_key", lambda _: "fake")
    monkeypatch.setattr(cli.urllib.request, "urlopen", unavailable)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="429"):
        cli.GLMJudge(cli.DEFAULT_MODEL, 20)([])
    assert len(attempts) == 5


def test_stats():
    assert stats.spearman([1, 2, 2, 4], [1, 3, 2, 4]) == pytest.approx(0.948683298)
    assert stats.spearman([1, 1], [1, 2]) is None
    assert stats.cohen_kappa(["a", "a", "b", "b"], ["a", "a", "b", "a"]) == 0.5
    assert stats.fleiss_kappa([[2, 0], [0, 2]]) == 1
    assert stats.fleiss_kappa([[1, 1], [1, 1]]) == -1
    rows = [{"verdict": dict.fromkeys(prompts.CRITERIA, label),
             "consistent": dict.fromkeys(prompts.CRITERIA, label != "tie")}
            for label in ("a", "a", "tie", "b")]
    result = stats.pairwise_summary(rows, "a", "b")["overall"]
    assert result == stats.pairwise_summary(rows, "a", "b")["overall"]
    assert result["win_rate"] == 2 / 3
    assert result["consistency_rate"] == 0.75
    assert result["bootstrap_ci"] == [-0.5, 1.0]
    rating = stats.rating_summary([dict.fromkeys(prompts.DIMENSIONS, 4)])
    assert rating["humor"] == {"mean": 4, "bootstrap_ci": [4, 4]}


def test_zhipu_key_accepts_sdk_spelling(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ZHIPU_API_KEY", raising=False)
    monkeypatch.delenv("ZHIPUAI_API_KEY", raising=False)
    Path(".env").write_text("ZHIPUAI_API_KEY=fake2\n")
    assert cli._zhipu_key() == "fake2"


def test_parsers_accept_small_model_spellings() -> None:
    raw = 'Sure: {"Humor": "a", "kindness": "Reply B", "helpfulness": "Tie", "overall": "A."}'
    assert prompts.parse_pairwise(raw) == {
        "humor": "A", "kindness": "B", "helpfulness": "tie", "overall": "A", "reason": "",
    }
    assert prompts.parse_rating('{"humor": "4", "kindness": 5.0, "helpfulness": 3}')["humor"] == 4
    assert prompts.parse_rating('{"humor": 6, "kindness": 5, "helpfulness": 3}') is None
    assert prompts.parse_pairwise('{"humor": "C", "kindness": "A", "helpfulness": "A", "overall": "A"}') is None


class _Block:
    def __init__(self, text):
        self.type, self.text = "text", text


class _Response:
    def __init__(self, text, stop_reason="end_turn"):
        self.content, self.stop_reason = [_Block(text)], stop_reason


def test_claude_judge_splits_system_and_handles_refusal(monkeypatch) -> None:
    sent = []

    class FakeMessages:
        def create(self, **kwargs):
            sent.append(kwargs)
            return _Response("{}", "refusal") if len(sent) > 1 else _Response('{"humor": "A"}')

    class FakeClient:
        messages = FakeMessages()

    judge = cli.make_judge("claude", None, 600)
    judge.client = FakeClient()
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "data"}]
    assert judge(messages) == '{"humor": "A"}'
    assert sent[0]["system"] == "rules" and sent[0]["messages"] == messages[1:]
    assert sent[0]["model"] == "claude-haiku-5-5" and "temperature" not in sent[0]
    assert sent[0]["thinking"] == {"type": "disabled"}
    assert judge(messages) == ""




def test_parsers_repair_unescaped_quotes_in_reason() -> None:
    raw = '{"humor": "A", "kindness": "tie", "helpfulness": "B", "overall": "A", "reason": "A says "pizza night" with a wink"}'
    parsed = prompts.parse_pairwise(raw)
    assert parsed is not None
    assert (parsed["humor"], parsed["kindness"], parsed["overall"]) == ("A", "tie", "A")
    assert parsed["reason"] == "A says 'pizza night' with a wink"
    fenced = '```json\n{"humor": 4, "kindness": 5, "helpfulness": 3, "reason": "calls it "a salad""}\n```'
    assert prompts.parse_rating(fenced)["humor"] == 4
