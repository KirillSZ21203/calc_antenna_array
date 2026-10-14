import pytest

from antarray.ml.common.txtfile_load_and_parse import extract_coord_from_filename_round1el


def test_extract_coord_from_filename_round1el_valid():
    assert extract_coord_from_filename_round1el('00_00_000.txt') == (0, 0, 0)
    assert extract_coord_from_filename_round1el('25_21_090.txt') == (25, 21, 90)
    assert extract_coord_from_filename_round1el('04_05_045.txt') == (4, 5, 45)


def test_extract_coord_from_filename_round1el_invalid():
    with pytest.raises(ValueError):
        extract_coord_from_filename_round1el('some_bad_name.txt')


@pytest.mark.parametrize('filename, expected', [
    ('-12.6_33.4_000.txt', (-12.6, 33.4, 0)),
    ('12.6_-33.4_090.txt', (12.6, -33.4, 90)),
    ('-03_-01_045.txt', (-3, -1, 45)),
])
def test_round_filename_signed_coordinates(filename, expected):
    assert extract_coord_from_filename_round1el(filename) == expected
