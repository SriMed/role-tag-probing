import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from stage2_generate import assign_splits, done_indices  # noqa: E402


def test_splits_are_seeded_and_sized():
    s = assign_splits(313)
    assert s == assign_splits(313)
    assert Counter(s) == {'train': 188, 'dev': 63, 'test': 62}


def test_done_indices_reads_finished_rows(tmp_path):
    p = tmp_path / 'f.jsonl'
    assert done_indices(p) == set()
    p.write_text(json.dumps({'idx': 3}) + '\n' + json.dumps({'idx': 7}) + '\n')
    assert done_indices(p) == {3, 7}
