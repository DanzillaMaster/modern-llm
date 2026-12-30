from report import summarize


def record(tokens, seconds, calls, proposed=0, accepted=0, draft_calls=0):
    run = lambda s: {"seconds": s, "same_tokens": True, "target_calls": calls, "draft_calls": draft_calls,
                     "proposed": proposed, "accepted": accepted, "accepted_per_call": []}
    return {"index": 0, "gold": "1", "prediction": "1", "tokens": tokens, "runs": [run(s) for s in seconds]}


def test_summary_uses_per_repeat_totals():
    part = {
        "records": {
            "greedy": [record([1, 2, 3, 4], [4.0, 6.0], 4), record([5, 6], [2.0, 2.0], 2)],
            "k2": [record([1, 2, 3, 4], [2.0, 2.0], 2, 4, 3, 4), record([5, 7], [1.0, 2.0], 1, 2, 1, 2)],
        },
        "peak_bytes": {"greedy": [1, 2], "k2": [3, 4]},
    }
    s = summarize([part], "k2")
    # repeat totals: greedy 6 and 8 s, k2 3 and 4 s
    assert s["speedup"][0] == 2.0 and s["speedup"][1] == 0.0
    assert s["tokens_per_s"][0] == (6 / 3 + 6 / 4) / 2
    assert s["acceptance"] == 4 / 6
    assert s["tokens_per_target_call"] == 6 / 3
    assert s["match_greedy"] == 1
    assert s["peak_gb"] == 4 / 2**30
