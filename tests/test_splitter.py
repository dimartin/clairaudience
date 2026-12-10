from splitter import MAX_CHARS, MERGE_SLACK, MIN_CHARS, _close, _merge_short, split


def words(n, word="word"):
    return " ".join([word] * n)


def sentence(chars):
    """A sentence of about `chars` characters ending in a full stop."""
    return (words(chars // 5)[: chars - 1]).rstrip() + "."


def test_short_text_is_one_piece_unchanged():
    assert split("Yes!") == ["Yes!"]
    assert split("  Hello there.  ") == ["Hello there."]
    assert split("") == []


def test_whole_short_segment_is_never_merged_or_punctuated():
    # A one-word reply is short, but it is the whole segment: nothing to merge it into.
    assert split("Well") == ["Well"]


def test_sentences_pack_up_to_the_limit():
    text = " ".join(sentence(150) for _ in range(5))       # ~750 chars
    pieces = split(text)
    assert len(pieces) > 1
    assert all(len(p) <= MAX_CHARS for p in pieces)
    assert " ".join(pieces) == text


def test_short_tail_is_merged_into_its_neighbour():
    # The old splitter made a 390-char piece plus a lone ~40-char tail.
    text = sentence(390) + " " + sentence(40)
    pieces = split(text)
    assert pieces == [text]
    assert len(text) <= MAX_CHARS * MERGE_SLACK


def test_short_piece_merges_into_the_smaller_neighbour():
    # Driven on _merge_short directly: through split(), plain packing absorbs most short pieces
    # before the merge runs.
    short = ("s" * 60, False)
    big, small = ("b" * 390, False), ("m" * 300, False)
    assert _merge_short([big, short, small], 400, MIN_CHARS) == [big, ("s" * 60 + " " + "m" * 300, False)]
    assert _merge_short([small, short, big], 400, MIN_CHARS) == [("m" * 300 + " " + "s" * 60, False), big]


def test_merged_piece_keeps_the_end_flag_of_the_text_it_ends_with():
    head, tail = ("h" * 300, True), ("t" * 50, False)
    assert _merge_short([head, tail], 400, MIN_CHARS) == [("h" * 300 + " " + "t" * 50, False)]
    assert _merge_short([tail, head], 400, MIN_CHARS) == [("t" * 50 + " " + "h" * 300, True)]


def test_merge_stops_short_of_the_cap_so_the_comma_still_fits():
    cap = int(400 * MERGE_SLACK)
    exact = [("a" * (cap - 51), True), ("b" * 50, True)]          # joined: exactly cap chars
    assert _merge_short(exact, 400, MIN_CHARS) == exact             # one too many with a comma
    fits = [("a" * (cap - 52), True), ("b" * 50, True)]
    merged = _merge_short(fits, 400, MIN_CHARS)
    assert len(merged) == 1 and len(_close(merged[0][0])) == cap


def test_long_sentence_is_cut_at_a_clause_break_and_marked():
    clause = words(30)                                     # 149 chars
    text = f"{clause}, {clause}, {clause}, {clause} and that was all."
    pieces = split(text)
    assert all(len(p) <= MAX_CHARS * MERGE_SLACK for p in pieces)
    assert len(pieces) > 1
    # Every cut lands just after a comma, so every piece but the last ends with one.
    assert all(p.endswith(",") for p in pieces[:-1])
    assert pieces[-1].endswith("was all.")
    assert " ".join(pieces) == text


def test_dash_stays_with_the_words_before_the_cut():
    clause = words(55)                                      # 274 chars
    text = f"{clause} — {clause}."
    first, *rest = split(text)
    assert first.endswith("—")
    assert rest and not rest[0].startswith("—")


def test_long_sentence_without_breaks_is_cut_between_words_and_gets_a_comma():
    text = words(200) + "."                                 # 999 chars, no clause break
    pieces = split(text)
    assert len(pieces) > 1
    assert all(len(p) <= MAX_CHARS * MERGE_SLACK for p in pieces)
    for p in pieces[:-1]:
        assert p.endswith("word,")                          # cut between words
    assert pieces[-1].endswith("word.")


def test_an_early_space_is_still_a_word_boundary():
    text = "Ah " + words(120, "longer") + "."                    # one sentence, first space at 2
    for p in split(text):
        assert all(w in ("Ah", "longer", "longer.", "longer,") for w in p.split())


def test_only_a_run_with_no_space_is_cut_mid_word():
    text = "x" * 1000
    pieces = split(text)
    assert "".join(p.rstrip(",") for p in pieces) == text
    assert all(len(p) <= MAX_CHARS * MERGE_SLACK for p in pieces)


def test_sentence_end_pieces_are_not_given_an_extra_comma():
    text = " ".join(sentence(150) for _ in range(5))
    assert all(p.endswith(".") for p in split(text))


def test_close_treats_a_mark_inside_a_closing_quote_as_an_ending():
    assert _close("he said “stop!”") == "he said “stop!”"
    assert _close("(as he did.)") == "(as he did.)"
    assert _close("the end of a clause”") == "the end of a clause”,"
    assert _close("plain words") == "plain words,"


def test_en_dash_is_a_clause_break_too():
    clause = words(55)
    first, *rest = split(f"{clause} – {clause}.")
    assert first.endswith("–")
    assert rest
