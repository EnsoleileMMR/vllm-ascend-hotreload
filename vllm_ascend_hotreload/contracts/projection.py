"""Trivial value projections shared by sealed report readers."""


def read_cost():
    return dict(requests=0, extra_requests=0, admission_closed_ns=0)


def pick(row, *keys):
    return {key: row[key] for key in keys if key in row}
