import pytest

import read_csv


def values(text):
    units, notes = read_csv.read(text.encode() if isinstance(text, str) else text)
    return {f"{d:%Y-%m-%d}": v for d, v in units.items()}, notes


def test_plain_file():
    assert values("date,units\n2024-01-01,5\n2024-01-02,6.5\n") == (
        {"2024-01-01": 5, "2024-01-02": 6.5}, [])


@pytest.mark.parametrize("text", [
    "\ufeffOrder_Date;Store;Qty\n01/02/2024;A;5\n01/03/2024;A;6\n",         # Excel, US dates
    "Sales\tDay\n5\t2024-01-02 09:30\n6\t2024-01-03T10:00:00\n",            # tabs, times
    "day,value\n1/2/2024,$5\n1/3/2024, 6 \n\n",                              # money, blank line
])
def test_common_variations(text):
    assert values(text)[0] == {"2024-01-02": 5, "2024-01-03": 6}


def test_day_first_dates_are_recognised():
    rows = "".join(f"{d:02d}/03/2024,{d}\n" for d in range(1, 13))  # each could be month/day too
    days = list(values("date,units\n" + rows)[0])
    assert days[0] == "2024-03-01" and days[-1] == "2024-03-12" and len(days) == 12


def test_thousands_repeats_and_gaps():
    out, notes = values('date,units\n2024-01-01,"1,234"\n2024-01-01,6\n2024-01-04,1\n')
    assert out == {"2024-01-01": 1240, "2024-01-02": 0, "2024-01-03": 0, "2024-01-04": 1}
    assert "3 rows were added up into 2 days" in notes[0] and notes[1].startswith("2 days were not")


@pytest.mark.parametrize("text, message", [
    ("", "no rows"),
    ("date,units\n", "no rows"),
    ("when,units\n2024-01-01,5\n", "which column holds the date"),
    ("date,sales,quantity\n2024-01-01,5,5\n", "which column holds the units"),
    ("date,units\n2024-01-01,5\nsoon,5\n", "'soon' in row 3"),
    ("date,units\n2024-01-01,5\n2024-01-02,many\n", "'many' in row 3"),
    ("date,units\n2024-01-01,\n", "row 2"),
    ("date,units\n2024-01-01,inf\n", "row 2"),
    ("date,units\n2024-01-01,-5\n", "below zero"),
    ("date,units\n2024-01-01,5\n2024-01-02\n", "Row 3"),
    ("date,units\n1024-01-01,5\n2024-01-02,5\n", "50 years|every date"),
    (b"\x89PNG\r\n\x1a\n\x00\x00\xff", "no rows|csv|column"),
])
def test_bad_files_get_a_useful_message(text, message):
    with pytest.raises(ValueError, match=message):
        values(text)
