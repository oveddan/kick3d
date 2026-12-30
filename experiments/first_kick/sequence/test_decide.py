"""decide.py against the documentation's own example responses (https://openrouter.ai/docs/api-reference/decisions.md). No network.
uv run -q python experiments/first_kick/sequence/test_decide.py"""
import json
import decide

DOC_QUICKSTART_OUTPUT = json.loads('{"model":"typesafe/jev-1.14-20261014","answers":{"is_churn_risk":{"type":"noul","noul":0.05},"department":{"type":"choice","choice":"billing","probabilities":{"billing":1,"technical_support":0,"sales":0},"confidence":1},"urgency":{"type":"score","score":1.89,"legend":{"0":"Low priority: general inquiry or cosmetic issue","1":"Medium priority: normal workflow blocked but workaround exists","2":"High priority: critical revenue or account access blocked"},"probabilities":{"0":0,"1":0.11,"2":0.89},"confidence":0.84}},"usage":{"input_tokens":475,"output_tokens":74,"cost":0.00001995,"is_byok":false,"cost_details":{"upstream_inference_cost":0.00001995,"upstream_inference_prompt_cost":0.00001995,"upstream_inference_completions_cost":0}},"id":"gen-dec-1794949771-iWXP1RIeHMn8bYKopLhP","provider":"TypeSafe"}')
DOC_RESPONSE_EXAMPLE = json.loads('{"id":"gen-dec-1791209504-cXRBLHSCBmsjQX93jkWe","model":"typesafe/jev-1.14","provider":"TypeSafe","answers":{"is_churn_risk":{"type":"noul","noul":0.0412,"confidence":0.9588},"department":{"type":"choice","choice":"billing","probabilities":{"billing":0.9821,"technical_support":0.0142,"sales":0.0037},"confidence":0.9821},"urgency":{"type":"score","score":1.84,"probabilities":{"0":0.01,"1":0.14,"2":0.85},"confidence":0.85}},"usage":{"input_tokens":128,"output_tokens":0,"cost":0.0000384,"input_tokens_details":{"cached_tokens":0}}}')
DOC_BOX = json.loads('{"damage_area":{"type":"box","box":{"top":0.42,"bottom":0.68,"left":0.15,"right":0.48},"confidence":0.941}}')

# documented fields are read as documented
for r in (DOC_QUICKSTART_OUTPUT, DOC_RESPONSE_EXAMPLE):
    a = r["answers"]
    assert decide.prob_true(a["is_churn_risk"]) in (0.05, 0.0412)
    assert decide.prob_true(a["department"]) is None and decide.prob_true({"type": "refusal"}) is None   # wrong type or refusal is "not answered", never a guess
    assert decide.prob_true({"type": "noul", "probability": 0.9}) is None                                   # an undocumented field name is not accepted
# a response shaped like ours, built from the documented answer types
resp = {"answers": {"player_present": DOC_QUICKSTART_OUTPUT["answers"]["is_churn_risk"],
                    "leg_kick_hip": DOC_QUICKSTART_OUTPUT["answers"]["department"] | {"choice": "visible", "probabilities": {"visible": .7, "hidden": .2, "out_of_frame": .1}},
                    "usable": DOC_RESPONSE_EXAMPLE["answers"]["urgency"] | {"probabilities": {"0": .0, "1": .1, "2": .2, "3": .3, "4": .4}},
                    "player_box": DOC_BOX["damage_area"], "defender_covers_hips": {"type": "refusal"}}}
s = decide.summarise(resp)
assert s["noul"]["player_present"] == 0.05 and "defender_covers_hips" not in s["noul"]
assert s["leg"]["kick_hip"]["hidden"] == .2 and abs(s["usable"] - 3.0) < 1e-9 and s["box"] == {"top": .42, "bottom": .68, "left": .15, "right": .48}
assert s["unexpected"] == ["defender_covers_hips: refusal"], s["unexpected"]
assert abs(decide.summarise(resp, rev=True)["usable"] - 1.0) < 1e-9     # reversed level order maps back
# request shapes
q = decide.questions(); b = decide.box_questions()
assert {v["type"] for v in q.values()} == {"noul", "choice", "score"} and list(b) == ["player_box"] and b["player_box"]["type"] == "box" and "criteria" not in b["player_box"]
assert all(isinstance(v["criteria"], dict) and set(v["criteria"]) == {"visible", "hidden", "out_of_frame"} for k, v in q.items() if k.startswith("leg_"))
assert isinstance(q["usable"]["criteria"], list) and len(q["usable"]["criteria"]) == 5
print("decide.py parses the documentation's example responses; request shapes as documented. OK")
