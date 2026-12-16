"""`episodes` extraction mode: the deterministic parts (parsing, splitting, labels) and the pipeline with a fake LLM."""

import json

import pytest

from hindsight_api.engine.retain import episodes as ep


def _session(n: int) -> str:
    return "\n".join(
        json.dumps({"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"}) for i in range(n)
    )


def test_parse_turns_drops_repeated_boilerplate_after_first_and_reads_non_jsonl_as_one_turn():
    rules = "RULES: reply in JSON"
    content = "\n".join(json.dumps({"role": "user", "content": f"q{i}\n{rules}"}) for i in range(6))
    turns = ep.parse_turns(content)
    assert [t.text for t in turns][:2] == [f"q0\n{rules}", "q1"]
    assert ep.parse_turns("plain prose, not a conversation") == [ep.Turn("document", "plain prose, not a conversation")]
    dated = ep.parse_turns(json.dumps({"role": "user", "content": "hi", "timestamp": "2023-05-08T13:56:00Z"}))
    assert dated[0].at == "2023-05-08T13:56:00Z" and "at 2023-05-08T13:56:00Z" in ep.render_turns(dated, [0])


def test_pieces_cover_every_turn_once_and_join_tiny_tails():
    turns = ep.parse_turns(_session(12))
    # a start at 10 leaves a 2-turn tail (a verdict cut off its task): it joins the piece before
    assert ep.pieces_from_starts(turns, [0, 5, 10, 99, -1]) == [list(range(0, 5)), list(range(5, 12))]
    # a header turn split off alone joins the piece after it
    assert ep.pieces_from_starts(turns, [1]) == [list(range(0, 12))]
    # a short piece in the middle joins the piece before it
    assert ep.pieces_from_starts(turns, [4, 6]) == [list(range(0, 6)), list(range(6, 12))]


def test_lesson_is_confirmed_only_when_a_cited_episode_was_judged_right():
    def episode(outcome: str) -> ep.Episode:
        return ep.Episode(
            task="t", steps=[], outcome=outcome, observed=[], agent_explanations=[], leads=[], world=[], entities=[]
        )

    wrong, right = episode("WRONG, correct 21.99"), episode("RIGHT")
    assert ep.render_lesson(ep.Lesson(lesson="x", evidence=[0], may_explain=[]), [wrong]).startswith("Lesson (lead)")
    assert ep.render_lesson(ep.Lesson(lesson="x", evidence=[0, 1], may_explain=[]), [wrong, right]).startswith(
        "Lesson (confirmed)"
    )


@pytest.mark.asyncio
async def test_pipeline_splits_extracts_and_links_with_a_fake_llm():
    calls: list[str] = []

    async def ask(prompt, model, scope):
        calls.append(scope)
        if model is ep.Split:
            return ep.Split(starts=[0, 6])
        if model is ep.Episodes:
            first = "#0 " in prompt
            return ep.Episodes(
                episodes=[
                    ep.Episode(
                        task="q1" if first else "q2",
                        steps=["SELECT 1 -> 1"],
                        outcome="RIGHT" if first else "WRONG, correct 2",
                        observed=["col x is NULL in 90% of rows"],
                        agent_explanations=["maybe table y"],
                        leads=[],
                        world=["db is sqlite"] if first else [],
                        entities=["x"],
                    )
                ]
            )
        return ep.Lessons(lessons=[ep.Lesson(lesson="check NULLs", evidence=[0], may_explain=[1])])

    facts = await ep.extract_episodes(_session(12), "", ask)
    assert calls == [
        "retain_rlm_split",
        "retain_episodes_extract",
        "retain_episodes_extract",
        "retain_episodes_link",
    ]
    texts = [f.text for f in facts]
    assert "Outcome: WRONG, correct 2" in texts[1] and "The agent guessed (unverified): maybe table y" in texts[1]
    assert texts[2] == "db is sqlite"
    assert (
        texts[3].startswith("Lesson (confirmed): check NULLs")
        and "May explain (unverified) the failures of: q2" in texts[3]
    )


def test_episode_fields_keep_nested_objects_as_text():
    e = ep.Episode.model_validate(
        {
            "task": "t",
            "steps": [],
            "outcome": "o",
            "observed": [],
            "agent_explanations": [],
            "leads": [],
            "world": [{"tables": ["items_g2"]}],
            "entities": ["x"],
        }
    )
    assert e.world == ['{"tables": ["items_g2"]}']


@pytest.mark.asyncio
async def test_rlm_piece_texts_keep_the_documents_own_lines():
    content = "\n".join(
        json.dumps({"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}", "timestamp": f"t{i}"})
        for i in range(12)
    )

    async def ask(prompt, model, scope):
        return ep.Split(starts=[0, 6])

    pieces = await ep.piece_texts(content, ask)
    lines = content.splitlines()
    assert pieces == ["\n".join(lines[:6]), "\n".join(lines[6:])]
    assert await ep.piece_texts("plain prose", ask) == ["plain prose"]
