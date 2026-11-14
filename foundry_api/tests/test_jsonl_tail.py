from foundry_api.jsonl_tail import JsonlTail


def test_returns_only_new_complete_lines(tmp_path):
    log = tmp_path / "job.log.jsonl"
    tail = JsonlTail(log)
    assert tail.read_new_lines() == []  # file missing

    log.write_text('{"a":1}\n{"a":2}\n{"a":')
    assert tail.read_new_lines() == ['{"a":1}\n', '{"a":2}\n']  # partial held back
    assert tail.read_new_lines() == []

    with log.open("a") as f:
        f.write('3}\n{"a":4}\n')
    assert tail.read_new_lines() == ['{"a":3}\n', '{"a":4}\n']


def test_reads_each_byte_once(tmp_path, monkeypatch):
    log = tmp_path / "x.jsonl"
    log.write_text("one\n" * 1000)
    tail = JsonlTail(log)
    assert len(tail.read_new_lines()) == 1000
    with log.open("a") as f:
        f.write("two\n")
    assert tail.read_new_lines() == ["two\n"]


def test_restarts_when_file_is_recreated(tmp_path):
    log = tmp_path / "x.jsonl"
    log.write_text("aaaa\nbbbb\n")
    tail = JsonlTail(log)
    tail.read_new_lines()
    log.write_text("c\n")
    assert tail.read_new_lines() == ["c\n"]
