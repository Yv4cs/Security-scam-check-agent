from scamcheck.dataset import Example, assign_splits, dedupe, example_id, template_key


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
