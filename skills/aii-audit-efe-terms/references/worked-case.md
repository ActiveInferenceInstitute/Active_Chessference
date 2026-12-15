# Worked case for audit expected-free-energy terms

Use a constructed score calculated as pragmatic cost plus ambiguity minus a declared information value. Policy A contributes (1.2, 0.1, 0.8); B contributes (0.7, 0.1, 0.1). Choose the lower score.

Disabling the information term reverses the winner. Flipping its sign yields a different numeric result from disabling it, even when both cases choose B.

```pycon
>>> from fractions import Fraction as Q
>>> terms = {"A": (Q(12, 10), Q(1, 10), Q(8, 10)), "B": (Q(7, 10), Q(1, 10), Q(1, 10))}
>>> def scores(information_weight):
...     return {
...         name: cost + ambiguity - information_weight * info
...         for name, (cost, ambiguity, info) in terms.items()
...     }
>>> before, ablated, flipped = scores(1), scores(0), scores(-1)
>>> (min(before, key=before.get), min(ablated, key=ablated.get), min(flipped, key=flipped.get))
('A', 'B', 'B')
>>> before["A"], ablated["A"], flipped["A"]
(Fraction(1, 2), Fraction(13, 10), Fraction(21, 10))

```

This is an original, synthetic exercise. The [pinned public entry point](https://github.com/ActiveInferenceInstitute/Active_Chessference/blob/3c19fe9d064980dacaff1fcbcc83cdec0c03f479/docs/theory.md) supplies project context for the method. Execute a native path separately if a claim depends on that path.
