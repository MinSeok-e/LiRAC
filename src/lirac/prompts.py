"""One joint ranking/cutoff response, F1 boundary instruction + one example."""

PROMPT_VERSION = "raw20-joint-ranking-cutoff-same-f1-one-example-v1"
MODEL = "gpt-5-mini-2025-08-07"
REASONING_EFFORT = "medium"
SYSTEM = (
    "You rank candidates semantically and select a single SAME/DIFFERENT prefix "
    "boundary under the supplied task criterion. Use only the supplied texts. "
    "Candidate IDs are opaque."
)
RANKING = (
    "Rank all candidates from most to least likely to express the same "
    "task-specific latent category as the anchor. The ranking must contain "
    "every candidate ID exactly once. Inspect the entire ranked list, then "
    "choose one integer cutoff c from 0 through 20. "
)
# Same content as the saved cutoff-only instruction, except that the ranking
# is now produced in this request rather than supplied as an already fixed list.
BOUNDARY = (
    "Ranks 1 through c will be classified as SAME; ranks c+1 through 20 "
    "will be classified as DIFFERENT. Choose the boundary expected to give the "
    "best SAME-class F1: retain as many truly SAME candidates as possible "
    "without including too many DIFFERENT candidates. Do not stop merely "
    "because one early candidate is ambiguous; the ranking can contain "
    "occasional local errors, so judge the whole list before choosing the best "
    "overall prefix boundary. Do not prefer a small cutoff by default. A cutoff "
    "of 0 is valid when none are SAME, and 20 is valid when all are SAME. "
    "Shared broad vocabulary or domain alone is insufficient when the "
    "task-relevant action, object, operational state, constraint, intent, "
    "emotion, or category differs. Return only the requested structured output."
)
EXAMPLE = (
    "Illustrative cutoff example (a hypothetical 8-candidate ranking, not labels "
    "for the actual candidates): if the relationships in rank order are "
    "SAME, SAME, DIFFERENT, SAME, SAME, SAME, SAME, DIFFERENT, choose cutoff "
    "c=7 rather than c=2. This includes one DIFFERENT candidate but retains all "
    "six SAME candidates, giving higher SAME-class F1 than stopping at the "
    "first DIFFERENT candidate."
)
INSTRUCTION = RANKING + BOUNDARY + "\n\n" + EXAMPLE

# Exact dataset criteria from the KSC experiment.
CRITERIA = {
    "bank77": "Identify online-banking customer-support intents. Distinguish the action, financial object, and operational state, such as pending, declined, reversed, missing, or unrecognized.",
    "clinic": "Identify the user's underlying assistant intent or requested information. Preserve fine-grained differences between semantically adjacent requests.",
    "goemo": "Identify the expressed emotion category or closely related emotional state rather than the literal event being discussed.",
    "massive_D": "Identify the broad virtual-assistant task domain represented by each utterance, such as media, transport, communication, or device control.",
    "massive_I": "Identify the specific virtual-assistant intent, including the requested action, object, and relevant state or constraint.",
}


def response_format(ids):
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "anchor_candidate_ranking_and_cutoff",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "ranking": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(ids)},
                        "minItems": len(ids),
                        "maxItems": len(ids),
                    },
                    "same_topic_cutoff": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": len(ids),
                    },
                },
                "required": ["ranking", "same_topic_cutoff"],
                "additionalProperties": False,
            },
        },
    }


def messages(documents, anchor, ordered_candidates, criterion):
    import json

    if len(ordered_candidates) != 20:
        raise ValueError("The archived KSC prompt requires exactly 20 candidates")
    candidates = [
        {"candidate_id": f"C{position:03d}", "seed_text": documents[int(index)]["text"]}
        for position, index in enumerate(ordered_candidates, 1)
    ]
    anchor_text = {"anchor_id": "ANCHOR", "seed_text": documents[anchor]["text"]}
    suffix = (
        "\n\nTask criterion:\n"
        + criterion
        + "\n\nAnchor:\n"
        + json.dumps(anchor_text, ensure_ascii=False, separators=(",", ":"))
        + "\n\nCandidates:\n"
        + json.dumps(candidates, ensure_ascii=False, separators=(",", ":"))
    )
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": INSTRUCTION + suffix},
    ]


def parse_response(text, ordered_candidates):
    import json

    obj = json.loads(text)
    if not isinstance(obj, dict) or set(obj) != {"ranking", "same_topic_cutoff"}:
        raise ValueError("Response must contain only ranking and same_topic_cutoff")
    ids = {f"C{i:03d}": int(j) for i, j in enumerate(ordered_candidates, 1)}
    ranking, cutoff = obj["ranking"], obj["same_topic_cutoff"]
    if (
        not isinstance(ranking, list)
        or any(not isinstance(x, str) for x in ranking)
        or len(ranking) != len(ids)
        or set(ranking) != set(ids)
    ):
        raise ValueError("ranking must contain every candidate ID exactly once")
    if type(cutoff) is not int or not 0 <= cutoff <= len(ids):
        raise ValueError("same_topic_cutoff must be an integer between 0 and 20")
    return {"ranking_indices": [ids[x] for x in ranking], "same_topic_cutoff": cutoff}


def candidate_order(candidates, anchor, fingerprint):
    """Label-free SHA256 ordering from the historical geo10 namespace."""
    from .io import stable_hash

    base = {
        "version": "anchor-candidate-content-sha256-shuffle-label-free-v2",
        "content_fingerprint": fingerprint,
        "policy_name": "geo10",
        "anchor_index": int(anchor),
        "candidate_set": sorted(map(int, candidates)),
    }
    return sorted(
        map(int, candidates),
        key=lambda c: (stable_hash({**base, "candidate_index": c}), c),
    )
