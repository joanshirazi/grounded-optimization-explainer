import json

import highspy
import pytest

from grounded_explainer.__main__ import main
from grounded_explainer.conversation import ask_conversation
from grounded_explainer.pipeline import run_pipeline, verify_run


@pytest.mark.parametrize("file_format", ["lp", "mps"])
def test_new_input_with_no_provider_or_download(tmp_path, monkeypatch, file_format):
    monkeypatch.setenv("GROUNDED_EXPLAINER_RETRIEVAL", "tokens")
    monkeypatch.setattr("grounded_explainer.retrieval.SentenceTransformerEmbedder",
                        lambda: pytest.fail("The offline index must not load a model"))
    monkeypatch.setattr("grounded_explainer.llm_runtime.StructuredClient.parse",
                        lambda *args, **kwargs: pytest.fail("Manual mode must not call a provider"))
    model = tmp_path / "new_case.lp"
    model.write_text("Minimize\n cost: 5 boxes + reserve\nSubject To\n demand: boxes + reserve >= 4\n"
                     "Bounds\n 0 <= boxes <= 4\n 0 <= reserve <= 2\nGenerals\n boxes\nEnd\n",
                     encoding="utf-8")
    if file_format == "mps":
        highs = highspy.Highs()
        highs.setOptionValue("output_flag", False)
        assert highs.readModel(str(model)) == highspy.HighsStatus.kOk
        model = model.with_suffix(".mps")
        assert highs.writeModel(str(model)) == highspy.HighsStatus.kOk
    result_path = tmp_path / "result.json"
    assert main(["capture-solution", "--model", str(model), "--output", str(result_path)]) == 0
    verification = tmp_path / "validation.yaml"
    verification.write_text("schema_version: 1\nassertions:\n  - id: expected\n    type: objective_interval\n"
                            "    minimum: 12\n    maximum: 12\n    source: Hand calculation\n"
                            "    description: Minimum cost for four units of demand\n",
                            encoding="utf-8")
    root = tmp_path / "runs #1"
    report = run_pipeline(model_path=model, external_results_path=result_path, validation_path=verification,
                          runs_root=root, mode="deterministic", build_retrieval_index=True)
    evidence = json.loads((report / "evidence.json").read_text(encoding="utf-8"))
    assert evidence["supplied_solution"]["status"] == "accepted"
    assert evidence["validation_assessments"][0]["status"] == "verified"
    assert verify_run(report, root)["verified"]
    chat = ask_conversation(report, "What if we set boxes to 1?", mode="deterministic", runs_root=root)
    scenario = json.loads((chat / "evidence.json").read_text(encoding="utf-8"))["counterfactual_analyses"][0]
    assert scenario["classification"] == "infeasible"
    assert verify_run(chat, root)["verified"]
