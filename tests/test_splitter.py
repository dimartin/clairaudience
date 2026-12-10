from splitter import MAX_CHARS, MERGE_SLACK, MIN_CHARS, split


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
    big, small, mid = sentence(395), sentence(60), sentence(300)
    assert split(f"{big} {small} {mid}") == [big, f"{small} {mid}"]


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
        assert p.endswith("word,")                          # never mid-word
    assert pieces[-1].endswith("word.")


def test_cut_with_no_spaces_falls_back_to_a_hard_cut_and_terminates():
    text = "x" * 1000
    pieces = split(text)
    assert "".join(p.rstrip(",") for p in pieces) == text
    assert all(len(p) <= MAX_CHARS * MERGE_SLACK + 1 for p in pieces)


def test_sentence_end_pieces_are_not_given_an_extra_comma():
    text = " ".join(sentence(150) for _ in range(5))
    assert all(p.endswith(".") for p in split(text))


def test_quote_closers_count_as_ending_marks():
    clause = words(50)
    text = f"“{clause}!” {clause}, {clause}, {clause}."
    for p in split(text):
        assert not p.endswith("”,")
