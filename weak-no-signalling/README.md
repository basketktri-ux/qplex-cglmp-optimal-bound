# No-signalling for the performed measurements only

This folder holds the certificate and verifier for Theorem 14 of the paper (Section 7).

## Statement

The Gupta–Pienaar model gives both of Alice's settings the same prior, `Σ_a μ^x_a u^x_a = s`. That equality of
vectors enforces no-signalling for every measurement Bob could perform. Here it is replaced by the weaker condition

> `p(b | x=0, y) = p(b | x=1, y)` for Bob's two measurements `y = 0, 1` only.

All other conditions of the model stay in place. The bound does not change: **I₃ ≤ 2 + 2/√3**. It is attained by the
Gupta–Pienaar example, and equality forces uniform weights on Alice's side for both settings.

The new statement does not follow from Theorem 11 by projecting Alice's vectors onto the span of Bob's. The projection
can violate the germ condition between two of Alice's vectors. The paper gives a rational example where the inner
product drops from 1/12 to 5/72.

## Verify

Python 3.9 or newer, standard library only, about 4 seconds. Run from the root of the repository:

```bash
python3 weak-no-signalling/verify_weak_ns.py
```

The run should end with `ALL 5 EXACT-ARITHMETIC CHECKS PASSED`. The checks are `assert` statements, so do not use `python3 -O`.

| Check | What is established in exact arithmetic |
|---|---|
| 1 | The 858 outer and 16 inner boxes cover the whole weight domain |
| 2 | 937 rational dual witnesses bound the outer boxes by 3.1546940…, about 6.5·10⁻⁶ below 2 + 2/√3 |
| 3 | The multipliers at the uniform point are dual feasible and give exactly 2 + 2/√3 |
| 4 | A quadratic family of multipliers covers the ball of radius 1/125 around the uniform point |
| 5 | The Gupta–Pienaar vectors form a germ, satisfy no-signalling and reach 2 + 2/√3 |

The verifier checks the finite certificate. The reduction from the qplex model to the 13 × 13 Gram matrix and weak duality
are proved by hand in Sections 6 and 7 of the paper.

## Files

| File | Contents |
|---|---|
| `verify_weak_ns.py` | Verifier. It imports nothing from `certificate/` and reads only `boxes.json` from there |
| `outer.json` | Rational witnesses for the 937 outer leaves and the multipliers at the uniform point |
| `local.json` | The quadratic family, with entries in ℚ(√3) |
| `search/` | The programs that found the certificate. They need the packages in `discovery/requirements.txt` and overwrite the two JSON files when run in full |

## What is not proved

At some weights the weaker relaxation has a larger optimal value than the original one. Two solvers put the difference at
about 0.053 for μ⁰ ≈ (0.0738, 0.6728, 0.2533), μ¹ ≈ (0.2374, 0.4612, 0.3013), where both values are below 2.94. This is a
numerical observation without an exact certificate. The theorem does not use it.

## Who did what

OpenAI Codex (GPT-6.2 Sol) computed the certificate. Claude Opus 5.5 wrote the analytical argument. Gemini 4 Neon wrote the
verifier. GPT-6.2 Astra refereed the whole chain. No human expert has checked it yet.
