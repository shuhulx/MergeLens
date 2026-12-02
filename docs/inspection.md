# Inspection budgets and matched affine controls

Use the experimental commands below to compare module rankings or inspect a pair of affine interventions. From the root of a v3.0.0 source checkout, generate the example inputs and reports. The ranking example uses three modules with measured effects of 1, 2 and 4. The affine example uses two orthogonal projectors whose order changes the result.

```sh
python examples/inspection/generate.py inspection-inputs
mergelens inspection rank inspection-inputs/plan.json inspection-inputs/outcomes.json --json yield.json --report yield.html
mergelens inspection affine inspection-inputs/affine.json --json geometry.json --report geometry.html
```

In Python, import `evaluate_rankings` and `analyze_operators` from `mergelens.inspection` and pass the same input paths. Both return the full versioned result.

**Ranking inputs.** Declare a candidate universe, unit, condition roles, descending metrics, integer inspection costs, increasing budgets, shuffle groups and seed. Supply an outcome for every candidate, measured independently of the ranking, in a second file bound to the plan's SHA-256. The verifier checks the complete compound condition/module roster. A digest does not establish preregistration or independence. A held-out claim requires a justified split and frozen choices before observing outcomes.

At each budget, follow the metric’s order, taking each item if it fits. Ties break by module ID. Zero total effect makes the recovered fraction unavailable. Each budget reports the spent cost, captured effect, share and IDs. The depth baseline visits median depths of successively divided intervals. For equal costs the uniform baseline has exact expected share equal to the inspected proportion. For unequal costs it averages 256 seeded uniform permutations under the same budget rule. Shuffled controls permute outcomes only within each declared group and condition. Rank correlations average tied ranks and return unavailable for a constant metric. Cross-condition correlations require identical candidate IDs. Monte Carlo design controls and finite-roster correlations have different meanings from population confidence intervals.

**Operator inputs.** Supply model and hook identities, unique sample IDs, finite row vectors, a control and an intervention. Each map applies a square matrix and offset to a column vector. The result records singular values, the number of expanding/contracting modes at the reported tolerance, sample displacement, between-map differences, order effects and the spectral norm of the linear commutator. With two zero-offset orthogonal projectors, a stacked null-space SVD gives the projector onto the intersection of their ranges. Sequential projections may differ from that joint projection. The fixture's linear commutator has norm 0.5. Nonzero offsets can produce order dependence even for commuting linear components.

Each operator hash is SHA-256 of the UTF-8 compact sorted JSON object containing its input matrix and offset. An optional lowercase model weight SHA-256 can link this record to a separately measured behavioural outcome. The file digest also binds the original geometry inputs. Singular values describe the supplied operator and coordinates. Geometry alone cannot establish a behavioural mechanism. The implementation caps input bytes, sample count and ambient dimension before its dense factorizations.

## Pythia restoration experiment

At a budget of two out of six MLP modules in a held-out restoration condition, leading-mode energy recovered 26.55% of the total measured effect. Normalized L2 recovered 32.97%. Uniform selection recovered 33.33% in expectation. These six modules provide no evidence of a ranking advantage in this experiment.
