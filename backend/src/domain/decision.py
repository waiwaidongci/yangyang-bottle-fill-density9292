"""Handoff criterion for 饮料灌装头工况密度."""


RULE = {"metric": 'holdout_inside_grid', "operator": '>=', "threshold": 0.75,
        "success_action": 'publish_filling_reference_grid', "fallback_action": 'recollect_filling_reference'}


def handoff(result):
    value = result["metrics"][RULE["metric"]]
    eligible = value >= RULE["threshold"]
    return {
        **RULE, "observed": value, "eligible": eligible,
        "action": RULE["success_action"] if eligible else RULE["fallback_action"],
        "review_ids": [row["id"] for row in result["records"] if row["review"]],
    }
