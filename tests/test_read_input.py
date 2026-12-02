'''
read_input reads a csv input file. It accepts a file with a UTF-8 byte-order mark (for example, from Excel).
'''

import numpy as np
import pytest

from cfm_testing import CFM_MAIN  # puts CFM_main/ on sys.path
from reader import read_input

YEARS = [1980.0, 1980.5, 1981.0, 1981.5]
VALUES = [250.0, 255.5, 260.25, 252.0]


def _write(path, encoding):
    path.write_text(','.join(map(str, YEARS)) + '\n' + ','.join(map(str, VALUES)) + '\n', encoding=encoding)
    return str(path)


@pytest.mark.unit
def test_read_input_with_and_without_byte_order_mark(tmp_path):
    with_mark = _write(tmp_path / 'bom.csv', 'utf-8-sig')
    assert (tmp_path / 'bom.csv').read_bytes().startswith(b'\xef\xbb\xbf')
    without_mark = _write(tmp_path / 'plain.csv', 'utf-8')
    data_a, year_a = read_input(with_mark)[:2]
    data_b, year_b = read_input(without_mark)[:2]
    assert np.array_equal(year_a, year_b)
    assert np.array_equal(data_a, data_b)
    assert np.array_equal(year_a, YEARS)
    assert np.array_equal(data_a, VALUES)
