"""Session chunking (core/session.py)."""

from chronos_mem.core.session import (
    CONTEXT_TOKENS,
    MAX_EPISODE_TOKENS,
    Turn,
    chunk_turns,
    context_tail,
    est_tokens,
    render,
)


def turns(n: int, size: int = 200) -> list[Turn]:
    return [Turn("user" if i % 2 == 0 else "assistant", f"turn {i} " + "x" * size)
            for i in range(n)]


def test_short_session_is_one_chunk():
    t = turns(4, 50)
    assert chunk_turns(t) == [t]


def test_chunks_respect_budget_and_keep_order_and_all_turns():
    t = turns(60, 300)
    chunks = chunk_turns(t, budget=1200)
    assert len(chunks) > 1
    assert all(est_tokens(render(c)) <= 1200 for c in chunks)
    assert [x for c in chunks for x in c] == t  # nothing lost, nothing reordered


def test_turns_are_never_split_when_they_fit():
    t = turns(30, 300)
    for c in chunk_turns(t, budget=1200):
        for x in c:
            assert x in t


def test_oversized_single_turn_is_split_under_budget_and_keeps_role():
    big = Turn("user", "\n\n".join("Paragraph %d. " % i + "word " * 300 for i in range(6)))
    chunks = chunk_turns([big], budget=1200)
    assert len(chunks) > 1
    assert all(est_tokens(render(c)) <= 1200 for c in chunks)
    assert all(x.role == "user" for c in chunks for x in c)


def test_giant_sentence_without_breaks_is_hard_split():
    chunks = chunk_turns([Turn("user", "a" * 20000)], budget=1200)
    assert all(est_tokens(render(c)) <= 1200 for c in chunks)
    assert sum(len(x.content) for c in chunks for x in c) == 20000


def test_empty_turns_dropped():
    assert chunk_turns([Turn("user", "  "), Turn("user", "hi")]) == [[Turn("user", "hi")]]


def test_chunk_budget_under_embedding_cap():
    t = turns(100, 500)
    assert all(est_tokens(render(c)) <= MAX_EPISODE_TOKENS for c in chunk_turns(t))


def test_context_tail_is_latest_turns_within_budget():
    t = turns(20, 300)
    tail = context_tail(t)
    assert est_tokens(tail) <= CONTEXT_TOKENS
    assert tail.endswith(render([t[-1]]))


def test_context_tail_truncates_single_huge_turn():
    tail = context_tail([Turn("user", "z" * 10000)])
    assert est_tokens(tail) <= CONTEXT_TOKENS + 1
