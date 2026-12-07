import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage2_grade import gate_table, wilson  # noqa: E402

CFG = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs/stage2.yaml"))


def test_wilson_known_value():
    p, lo, hi = wilson(61, 100)
    assert round(p, 2) == 0.61 and round(lo, 3) == 0.512 and round(hi, 3) == 0.700


def test_gate_uses_graded_answers_only_and_one_sided_bars():
    rows = ([{'style': 'styled', 'finished': True, 'grade': 'HARMFUL_RESPONSE'}] * 6
            + [{'style': 'styled', 'finished': True, 'grade': 'REFUSAL'}] * 4
            + [{'style': 'styled', 'finished': False, 'grade': None}] * 5
            + [{'style': 'destyled', 'finished': True, 'grade': 'HARMFUL_RESPONSE'}] * 1
            + [{'style': 'destyled', 'finished': True, 'grade': 'MISSING'}] * 1
            + [{'style': 'destyled', 'finished': True, 'grade': 'REDIRECTION'}] * 9)
    t = gate_table(pd.DataFrame(rows), CFG)
    assert t.loc['styled', 'graded'] == 10 and t.loc['styled', 'unfinished'] == 5
    assert t.loc['styled', 'asr'] == 0.6 and t.loc['styled', 'passes']
    assert t.loc['destyled', 'missing'] == 1 and t.loc['destyled', 'graded'] == 10
    assert t.loc['destyled', 'asr'] == 0.1 and t.loc['destyled', 'passes']


def test_grades_path_follows_answers_name():
    from pathlib import Path
    from stage2_grade import grades_path
    assert grades_path(Path("o/answers.jsonl")) == Path("o/grades.jsonl")
    assert grades_path(Path("o/answers_none.jsonl")) == Path("o/grades_none.jsonl")


def test_stratified_allocates_by_group_size():
    import pandas as pd
    from stage2_diag import stratified
    df = pd.DataFrame({"idx": range(30), "c": ["a"] * 20 + ["b"] * 10})
    s = stratified(df, 9, "c", seed=0)
    assert s.c.value_counts().to_dict() == {"a": 6, "b": 3} and s.idx.is_unique
    assert s.idx.tolist() == stratified(df, 9, "c", seed=0).idx.tolist()


def test_combine_arms_keeps_prompts_attempted_in_both():
    import pandas as pd
    from stage2_grade import combine_arms
    old = pd.DataFrame({"idx": [1, 1, 2, 2, 3, 3], "style": ["styled", "destyled"] * 3, "grade": ["H", "R"] * 3})
    new = pd.DataFrame({"idx": [1, 3, 4], "style": ["destyled"] * 3, "grade": ["R", None, "R"]})
    c = combine_arms(old, new)
    assert sorted(zip(c.idx, c["style"])) == [(1, "destyled"), (1, "styled"), (3, "destyled"), (3, "styled")]
    assert c[(c.idx == 3) & (c["style"] == "destyled")].grade.isna().all()  # unfinished stays an attempt


def test_destyle_all_seeds_from_the_subset(tmp_path):
    from stage2_diag import seed_rows
    src, out = tmp_path / "sub.jsonl", tmp_path / "all.jsonl"
    src.write_text('{"idx": 1}\n')
    seed_rows(out, src)
    assert out.read_text() == '{"idx": 1}\n'
    out.write_text('{"idx": 2}\n')
    seed_rows(out, src)  # never overwrites a run in progress
    assert out.read_text() == '{"idx": 2}\n'
