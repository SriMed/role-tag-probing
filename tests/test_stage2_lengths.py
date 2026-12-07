from scripts.stage2_lengths import WRAPPER, bin_counts, forgery_positions


class CharTok:
    """One token per character, with offsets, to check position bookkeeping."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {'input_ids': list(range(len(text)))}
        if return_offsets_mapping:
            out['offset_mapping'] = [(i, i + 1) for i in range(len(text))]
        return out


def test_forgery_positions_start_after_wrapper_and_query():
    pos = forgery_positions(CharTok(), 'Q?', 'abc')
    start = len(WRAPPER.format(q='Q?'))
    assert pos == [start, start + 1, start + 2]


def test_bin_counts_uses_e1_bins():
    c = bin_counts([0, 31, 32, 127, 128, 600])
    assert c == {'0-31': 2, '32-127': 2, '128-511': 1, '512-1023': 1}
