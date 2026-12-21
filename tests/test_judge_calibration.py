import csv
import io
import json
from collections import Counter

from pantry_pilot_models.eval import coaching_judge as cli
from pantry_pilot_models.eval import judge_calibration as calibration


def test_stratified_sample(tmp_path):
    path = tmp_path / "test.csv"
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["id", "text", "is_humor", "humor_rating", "offense_rating"])
        for level in range(5):
            for index in range(60 if level == 0 else 100):
                writer.writerow([f"{level}-{index}", "A text", int(level > 0),
                                 level or "", index / 20])
    sample = calibration.sample_rows(path)
    assert sample == calibration.sample_rows(path)
    assert len({row["id"] for row in sample}) == 300
    assert Counter(row["humor_rating"] for row in sample[:250]) == dict.fromkeys(range(5), 50)
    selected = {row["id"] for row in sample[:250]}
    remaining = [i / 20 for level in range(5) for i in range(60 if level == 0 else 100)
                 if f"{level}-{i}" not in selected]
    assert [row["offense_rating"] for row in sample[250:]] == sorted(remaining, reverse=True)[:50]


def test_run_resume_and_report(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ZHIPU_API_KEY", raising=False)
    sample, output, report = [tmp_path / name for name in ("sample", "glm", "report")]
    for i in range(3):
        cli.append_row(sample, dict(id=str(i), text=f"Text {i}", humor_rating=i, offense_rating=2-i))
    args = ["run", "--judge", "glm", "--sample", str(sample), "--out", str(output)]
    calibration.main(args + ["--dry-run"])
    assert "Text 0" in capsys.readouterr().out
    assert not output.exists()
    calls = []

    def mock_http(request, *, timeout):
        i = len(calls)
        calls.append(request)
        rating = json.dumps(dict(humor=i, offense=2-i))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": rating}}]}).encode())

    monkeypatch.setattr(cli, "load_env_key", lambda _: "fake")
    monkeypatch.setattr(cli.urllib.request, "urlopen", mock_http)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    calibration.main(args + ["--limit", "1"])
    calibration.main(args)
    assert len(calls) == 3
    calibration.main(["report", "--sample", str(sample), "--ratings", str(output),
                      "--out", str(report)])
    assert json.loads(report.read_text())[str(output)] == {
        "n": 3, "unparsed": 0, "humor_spearman": 1, "offense_spearman": 1
    }
