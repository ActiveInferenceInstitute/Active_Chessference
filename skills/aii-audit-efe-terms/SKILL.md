---
name: aii-audit-efe-terms
description: "Reconstruct a policy score from its signed expected-free-energy components and test an ablation without changing predictions or the action set."
---


# Audit expected-free-energy terms

Reconstruct a policy score from its signed expected-free-energy components and test an ablation without changing predictions or the action set.

## Procedure

1. Identify the exact scorer, reduction convention and choice direction at the pinned revision. Locate alternatives that use a different outcome cost.
2. Reconcile the terms on the frozen trace. Record whether each value enters the score, even if the value is zero.
3. Disable one declared term while keeping predictions, preference values, policy prior and candidate actions fixed. Compare winners and retain ties.

## Stop condition

Stop comparison if a scorer configuration changes the candidate set, predictions, objective or score units outside the declared intervention.

## Worked case

Use the [worked case](references/worked-case.md) to check a known input and see how the result changes under the negative control.

## Inputs

- Frozen candidate actions and their predictions
- Signed scoring equation and before-and-after component values

## Expected outputs

- Per-policy reconciliation with the documented score and a ranking change under a named ablation
- An explicit record of disabled, zero-valued and unavailable terms

## Sources

- <https://github.com/ActiveInferenceInstitute/Active_Chessference/blob/3c19fe9d064980dacaff1fcbcc83cdec0c03f479/docs/theory.md>
