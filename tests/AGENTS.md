# tests/ — agent guidance

- Use real implementations; the only test double is python-chess as an
  independent oracle (`test_differential.py`).
- Mark anything over a few seconds `slow`; the fast suite must stay under a
  minute so CI stays cheap.
- Assertions on agent behaviour state what is being checked (a tactic, a
  limit, a regression bound) and cite the measured value they guard.
