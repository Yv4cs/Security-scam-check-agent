from scamcheck.dataset import (
    Example,
    apply_labels,
    assign_splits,
    dedupe,
    example_id,
    parse_review,
    read_labels,
    template_key,
    write_labels,
)


def ex(text: str, label: str = "scam", source: str = "t") -> Example:
    return Example(id=example_id(source, text), text=text, label=label, source=source)


def test_template_key_ignores_numbers_and_punctuation():
    a = "URGENT! You have won a £2000 prize. Call 09058094507 now"
    b = "URGENT you have won a £900 prize, call 09061701939 now!"
    assert template_key(a) == template_key(b)


def test_dedupe_drops_copies_and_conflicting_labels():
    rows = [
        ex("Hello there"),
        ex("hello   there"),
        ex("Same text", "scam"),
        ex("same text", "legit"),
        ex("Other"),
    ]
    kept, dropped = dedupe(rows)
    assert [e.text for e in kept] == ["Hello there", "Other"]
    assert dropped == 3


def test_split_is_deterministic_and_keeps_templates_together():
    rows = [ex(f"You have won {i} dollars, call 04{i:08d}") for i in range(50)]
    rows += [ex(f"Message number {w}", "legit") for w in ("alpha", "bravo", "charlie", "delta", "echo") * 1]
    rows += [ex(f"Distinct legit text {chr(97 + i)} {chr(98 + i)}", "legit") for i in range(20)]
    first = assign_splits(rows)
    assert first == assign_splits(list(reversed(rows)))
    # The 50 "you have won" messages share one template, so they share one split.
    assert len({first[r.id] for r in rows[:50]}) == 1


def test_split_shares_are_roughly_60_20_20():
    rows = [ex(f"unique legit message {a} {b}", "legit") for a in "abcdefghij" for b in "klmnopqrst"]
    counts = {"train": 0, "dev": 0, "test": 0}
    for split in assign_splits(rows).values():
        counts[split] += 1
    assert counts == {"train": 60, "dev": 20, "test": 20}


def test_human_labels_win_and_model_labels_stay_in_train():
    a, b, c = ex("prize a", "spam"), ex("prize b", "spam"), ex("prize c", "spam")
    splits = {a.id: "train", b.id: "dev", c.id: "train"}
    human = {c.id: "spam"}
    model = {a.id: "scam", b.id: "scam", c.id: "scam"}
    out = {e.id: e for e in apply_labels([a, b, c], splits, human, model)}
    assert (out[a.id].label, out[a.id].label_by) == ("scam", "model")
    assert (out[b.id].label, out[b.id].label_by) == ("spam", "source")  # dev: model label ignored
    assert (out[c.id].label, out[c.id].label_by) == ("spam", "human")


def test_labels_round_trip_without_text(tmp_path):
    path = tmp_path / "labels.jsonl"
    write_labels(path, {"b": "scam", "a": "legit"})
    assert path.read_text().splitlines() == ['{"id": "a", "label": "legit"}', '{"id": "b", "label": "scam"}']
    assert read_labels(path) == {"a": "legit", "b": "scam"}
    assert read_labels(tmp_path / "missing.jsonl") == {}


def test_review_sheet_skips_blanks_and_reports_bad_values():
    rows = [
        ex("You won a prize, call now", "spam"),
        ex("Cheap ringtones weekly", "spam"),
        ex("Hi mum", "spam"),
    ]
    sheet = (
        "id,split,text,model_label,model_reason,human_label\n"
        f"{rows[0].id},dev,You won a prize,scam,x, Scam \n"
        f"{rows[1].id},dev,Cheap ringtones,spam,x,\n"
        f"{rows[2].id},dev,Hi mum,legit,x,maybe\n"
    )
    review = parse_review(sheet, rows)
    assert review.labels == {rows[0].id: "scam"}
    assert review.blank == 1
    assert review.problems == ["line 4: 'maybe' is not one of scam, spam, legit"]


def test_review_sheet_recovers_ids_a_spreadsheet_turned_into_numbers():
    row = ex("Claim your reward at 0906 now", "spam")
    # Saved by a spreadsheet: semicolons, and the id became a number.
    sheet = "id;text;human_label\n5.5E+57;CLAIM your reward at 0906 now;scam\n"
    review = parse_review(sheet, [row])
    assert review.labels == {row.id: "scam"}
    assert review.recovered == 1
    assert review.problems == []


def test_review_sheet_reports_unknown_rows_and_missing_columns():
    assert parse_review("id,text,human_label\nzzz,not in the data,scam\n", []).problems == [
        "line 2: neither the id nor the text matches a known message"
    ]
    assert parse_review("id,text\n", []).problems == ["missing column(s): human_label"]


def test_dedupe_prefers_the_more_trusted_source_when_labels_disagree():
    rank = {"uci": 0, "mishra": 1}.get
    rows = [
        ex("You won a prize, call now", "spam", "uci"),
        ex("you won a prize,  call now", "scam", "mishra"),
        ex("Weekly ringtones", "spam", "uci"),
        ex("weekly ringtones", "spam", "mishra"),
    ]
    kept, dropped = dedupe(rows, rank=rank)
    assert [(e.source, e.label) for e in kept] == [
        ("mishra", "scam"),
        ("uci", "spam"),
    ]  # agreement keeps first
    assert dropped == 2


def test_dedupe_drops_text_the_trusted_source_labels_both_ways():
    rank = {"uci": 0, "mishra": 1}.get
    rows = [
        ex("Claim now", "spam", "uci"),
        ex("claim now", "scam", "mishra"),
        ex("CLAIM NOW", "spam", "mishra"),
    ]
    assert dedupe(rows, rank=rank) == ([], 3)
