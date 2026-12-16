"""`episodes` extraction mode (experimental): read a whole agent session, keep one memory per piece of work.

The default modes cut a document into ~3k-char chunks and extract facts from each chunk alone, so an attempt,
its result and its verdict land in different facts, and the agent's own guess at a cause reads like a fact.
This mode sees the whole document and runs three steps, all on the retain LLM:

  1. split    one call reads a compact outline (one line per turn) and returns where each piece of work starts
  2. extract  one call per piece, in parallel, fills fixed fields: task, steps, outcome, observed, the agent's
              unverified explanations, leads. Rendered as ONE experience fact (+ world facts)
  3. link     when a document holds 2+ episodes, one call writes lessons across them, each citing its episodes

What the code decides rather than the model: pieces cannot overlap or leave gaps (the split returns only start
turns), a piece under 3 turns joins the one before it (a verdict cut off from its task), and a lesson is labelled
"confirmed" only when an episode it cites was judged right.

Input: a conversation as JSON lines ({"role", "content"}), as the coding-agent integration retains it. Anything
else is read as a single turn.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel, Field, field_validator

PIECE_CHAR_CAP = 40_000  # one extract call never reads more than this; a longer piece is cut
OUTLINE_HEAD_CHARS = 160  # how much of each turn the split call sees
REPEATED_LINE_TURNS = 5  # a line in this many turns is boilerplate (rules, schemas re-sent every turn)
MIN_PIECE_TURNS = 3
EXTRACT_CONCURRENCY = 8  # extract calls in flight per document

M = TypeVar("M", bound=BaseModel)
AskFn = Callable[[str, type[M], str], Awaitable[M]]


@dataclass
class Turn:
    role: str
    text: str
    at: str = ""  # the turn's timestamp when the transcript carries one: dates must survive into the episode


@dataclass
class EpisodeFact:
    text: str
    fact_type: str  # "experience" | "world"
    entities: list[str]


def parse_turns(content: str) -> list[Turn]:
    """JSON-lines turns, minus lines repeated across many turns after their first appearance, runs of spaces
    collapsed (padded result tables). Not a conversation: the whole text is one turn."""
    raw: list[Turn] = []
    for line in content.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return [Turn("document", content)]
        if not isinstance(obj, dict) or "content" not in obj:
            return [Turn("document", content)]
        raw.append(Turn(str(obj.get("role", "unknown")), str(obj["content"]), str(obj.get("timestamp") or "")))
    seen_in = Counter(ln for t in raw for ln in set(t.text.splitlines()) if ln.strip())
    shown: set[str] = set()
    turns = []
    for t in raw:
        keep = []
        for ln in t.text.splitlines():
            if seen_in[ln] >= REPEATED_LINE_TURNS:
                if ln in shown:
                    continue
                shown.add(ln)
            if ln.strip():
                keep.append(re.sub(r" {2,}", " ", ln).rstrip())
        turns.append(Turn(t.role, "\n".join(keep), t.at))
    return turns or [Turn("document", content)]


def outline(turns: list[Turn]) -> str:
    return "\n".join(
        f"#{i} {t.role[:1].upper()}{f' {t.at[:16]}' if t.at else ''} {len(t.text)}c | "
        f"{' '.join(t.text.split())[:OUTLINE_HEAD_CHARS]}"
        for i, t in enumerate(turns)
    )


def pieces_from_starts(turns: list[Turn], starts: list[int]) -> list[list[int]]:
    """Consecutive pieces from the split's start turns: no gaps, no overlap, tiny tails joined to the piece
    before them, and any piece over PIECE_CHAR_CAP cut so one call never reads too much."""
    n = len(turns)
    bounds = sorted({0, *(i for i in starts if 0 < i < n)}) + [n]
    # A piece under MIN_PIECE_TURNS joins the piece before it: it is almost always a verdict/reflection tail cut off
    # its task. The first piece has none before it, so it joins the next: a session's header line (the REF-ID turn
    # the sessions API writes) split off alone left a piece with nothing to extract.
    while len(bounds) > 2:
        short = next((k for k in range(len(bounds) - 1) if bounds[k + 1] - bounds[k] < MIN_PIECE_TURNS), None)
        if short is None:
            break
        del bounds[1 if short == 0 else short]
    pieces: list[list[int]] = []
    for a, b in zip(bounds, bounds[1:]):
        cur: list[int] = []
        size = 0
        for i in range(a, b):
            if cur and size + len(turns[i].text) > PIECE_CHAR_CAP:
                pieces.append(cur)
                cur, size = [], 0
            cur.append(i)
            size += len(turns[i].text)
        if cur:
            pieces.append(cur)
    return pieces


def render_turns(turns: list[Turn], ids: list[int]) -> str:
    return "\n\n".join(
        f"#{i} {turns[i].role}{f' at {turns[i].at}' if turns[i].at else ''}:\n{turns[i].text[:PIECE_CHAR_CAP]}"
        for i in ids
    )


class Split(BaseModel):
    starts: list[int] = Field(description="the turn id where each piece of work begins, in order")


class Episode(BaseModel):
    task: str = Field(description="what was asked, with the systems involved")
    steps: list[str] = Field(
        description="each step that mattered: the exact command/query/file/value -> what it produced"
    )
    outcome: str = Field(
        description="final answer or state; the verdict as stated in these turns (RIGHT/WRONG/FAILED), with the "
        "correct result when given; NOT JUDGED if no turn here judges it"
    )
    observed: list[str] = Field(
        description="what the steps themselves showed that matters later or looks odd, with exact numbers"
    )
    agent_explanations: list[str] = Field(
        description="explanations or causes the agent stated that the session never verifies"
    )
    leads: list[str] = Field(
        description="YOUR reading of the observed numbers that could explain the outcome; never the agent's words"
    )
    world: list[str] = Field(
        description="stable facts about the environment or the user that the steps SHOWED; never from the agent's explanations"
    )
    entities: list[str] = Field(description="tables, columns, files, commands and values a later task would search by")

    @field_validator("steps", "observed", "agent_explanations", "leads", "world", "entities", mode="before")
    @classmethod
    def _items_as_text(cls, v: object) -> object:
        """Smaller models (gemma-4 on a 900k-char session) sometimes nest an object where a line of text belongs:
        keep it as its JSON text rather than failing the whole retain."""
        if isinstance(v, list):
            return [x if isinstance(x, str) else json.dumps(x, ensure_ascii=False) for x in v]
        return v


class Episodes(BaseModel):
    episodes: list[Episode]


class Lesson(BaseModel):
    lesson: str = Field(description="what a future agent should know or do, with exact names")
    evidence: list[int] = Field(description="numbers of the episodes that show it")
    may_explain: list[int] = Field(description="numbers of failed episodes it may explain")


class Lessons(BaseModel):
    lessons: list[Lesson]


SPLIT_PROMPT = """Below is the outline of an AI agent's work session: one line per turn (id, role, size, opening). \
Split it into consecutive pieces of work. A piece of work is one task the agent took on, from the request through \
every attempt to its verdict or feedback and the agent's reflection on it: a piece never ends before the turn that \
judges its outcome. Return the turn id where each piece starts. Do not merge separate tasks; do not split one task.

OUTLINE ({n} turns):
{outline}"""

EXTRACT_PROMPT = """You turn part of an AI agent's work session into memory. Fill one episode per task in these \
turns (usually one). A later agent will read each episode alone, with no transcript, so use exact names, numbers, \
commands, queries, tables, columns and files. Keep the fields apart: what the session SHOWS goes in steps / \
observed / world; what the agent only SAID about why goes in agent_explanations; your own reading of the numbers \
goes in leads. Nothing here is a confirmed cause. Keep the dates the turns carry ("at ...") with the steps and \
outcome they belong to, as absolute dates. Skip rules repeated every turn and bookkeeping.
{context}
TURNS:
{turns}"""

LINK_PROMPT = """These are the episodes of one AI agent work session. Write the session-level lessons: knowledge \
about the environment and approaches that hold across tasks, and recurring mistakes. Rules:
- Every lesson cites the episodes whose steps, observed facts or RIGHT outcomes show it.
- "The agent guessed" lines and leads are never evidence.
- may_explain lists failed episodes the lesson could explain. That is a lead, never a cause.

EPISODES:
{episodes}"""

_RIGHT = re.compile(r"^\W*(RIGHT|CORRECT)\b", re.I)


def render_episode(e: Episode) -> str:
    out = [f"Task: {e.task}", "Did:", *[f" - {x}" for x in e.steps], f"Outcome: {e.outcome}"]
    out += [f"Observed: {x}" for x in e.observed] + [f"Lead (unverified): {x}" for x in e.leads]
    out += [f"The agent guessed (unverified): {x}" for x in e.agent_explanations]
    return "\n".join(out)


def render_lesson(lesson: Lesson, episodes: list[Episode]) -> str:
    def tasks(ids: list[int]) -> list[Episode]:
        return [episodes[i] for i in ids if 0 <= i < len(episodes)]

    shown = tasks(lesson.evidence)
    label = "confirmed" if any(_RIGHT.search(e.outcome) for e in shown) else "lead"
    text = f"Lesson ({label}): {lesson.lesson}\nShown by: " + "; ".join(e.task[:100] for e in shown)
    if lesson.may_explain:
        text += "\nMay explain (unverified) the failures of: " + "; ".join(
            e.task[:100] for e in tasks(lesson.may_explain)
        )
    return text


def reads_whole_document(config: object) -> bool:
    """Whether retain must hand extraction the whole document rather than retain_chunk_size chunks: the rlm reader
    splits it itself, and the episodes writer always reads that way."""
    return (
        getattr(config, "retain_extraction_mode", None) == "episodes" or getattr(config, "retain_reader", None) == "rlm"
    )


async def split_pieces(turns: list[Turn], ask: AskFn) -> list[list[int]]:
    """The rlm reader: one call reads the outline and says where each piece of work starts; the code turns that
    into consecutive pieces. Shared by every writer (episodes, or the ordinary fact extraction per piece)."""
    if len(turns) < 2 * MIN_PIECE_TURNS:
        return [list(range(len(turns)))]
    split = await ask(SPLIT_PROMPT.format(n=len(turns), outline=outline(turns)), Split, "retain_rlm_split")
    return pieces_from_starts(turns, split.starts)


async def piece_texts(content: str, ask: AskFn) -> list[str]:
    """The rlm reader for writers that take plain text: each piece is the document's own lines for its turns
    (unchanged, timestamps and all). A document that is not a JSON-lines conversation is one piece."""
    lines = [ln for ln in content.splitlines() if ln.strip()]
    turns = parse_turns(content)
    if len(turns) != len(lines) or turns[0].role == "document":
        return [content]
    return ["\n".join(lines[i] for i in p) for p in await split_pieces(turns, ask)]


async def extract_episodes(content: str, context: str, ask: AskFn) -> list[EpisodeFact]:
    """The whole pipeline for one document. `ask(prompt, response_model, scope)` makes one LLM call."""
    turns = parse_turns(content)
    pieces = await split_pieces(turns, ask)
    ctx = f"\nWhat this document is: {context}\n" if context else ""
    # A long session has dozens of pieces: firing them all at once got the shared gateway's 429s (CL-Bench,
    # 900k chars). Created here, per call, so it binds to the running loop.
    gate = asyncio.Semaphore(EXTRACT_CONCURRENCY)

    async def extract(p: list[int]) -> Episodes:
        async with gate:
            prompt = EXTRACT_PROMPT.format(context=ctx, turns=render_turns(turns, p))
            return await ask(prompt, Episodes, "retain_episodes_extract")

    results = await asyncio.gather(*(extract(p) for p in pieces))
    episodes = [e for r in results for e in r.episodes]
    facts = [EpisodeFact(render_episode(e), "experience", e.entities) for e in episodes]
    facts += [EpisodeFact(w, "world", e.entities) for e in episodes for w in e.world]
    if len(episodes) >= 2:
        listing = "\n\n".join(f"Episode {i}:\n{render_episode(e)}" for i, e in enumerate(episodes))
        lessons = await ask(LINK_PROMPT.format(episodes=listing), Lessons, "retain_episodes_link")
        facts += [EpisodeFact(render_lesson(lesson, episodes), "world", []) for lesson in lessons.lessons]
    return facts
