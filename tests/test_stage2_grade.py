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
