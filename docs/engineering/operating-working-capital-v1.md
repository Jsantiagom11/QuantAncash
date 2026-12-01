# Operating working capital v1

**Contract ID** `operating_working_capital/v1`

The contract certifies both ends of the revenue-defined TTM window before calculating
`(closing operating assets − closing operating liabilities) − (opening operating assets − opening operating liabilities)`.
A positive change is a cash use in the existing FCFF convention.

## Integration

Pass a reviewed `OWCPolicy` as `working_capital_policy` to
`evaluate_sec_canonical_gate` or `promote_sec_accounting_evidence`. This is an
explicit opt-in for verified accounting evidence. The existing accounting
registry still owns the four promoted metric IDs. The certified balances replace
those four promotions as a group, and snapshot normalization checks that the
four balances still match the certificate. The invested-capital component pass
reuses already-promoted balances.

An OWC policy is a reviewed declaration of economic coverage. The caller is
responsible for reviewing a company's disclosures and any native XBRL
presentation, calculation and dimensional evidence before declaring a policy.
The validator checks references to the verified input facts. It does not infer
economic meaning from XBRL tag names or interpret a narrative note automatically.
A `basis` for a non-obvious classification cites the exact note, table or
relationship reviewed. The witness anchors that review to a resolved observation
in the same filing. An issuer subtotal also needs reviewed `SemanticEvidence`
with matching presentation and positive calculation arcs to the current total
and from the subtotal to its complete, disjoint set of approved operating children.
Passing a label or an ID alone cannot authorize a subtotal. No issuer-specific policy is shipped by this change.

A successful snapshot exposes the certificate and
`working_capital_version == "operating_working_capital/v1"`. The certificate
keeps the policy, the original accession, source identity and fact identifiers,
checksums of the supporting relationships, and the four promoted balances. Existing callers remain on `legacy`. Their
historical results are preserved with that label.

## Evidence and coverage

| State | Required evidence |
|---|---|
| `REPORTED` | An eligible observation, including explicit reported zero. |
| `INCLUDED` | A reviewed basis and source witness for aggregate coverage. Count the aggregate once. |
| `NOT_APPLICABLE` | Requires specific non-monetary evidence. The current monetary fact contract cannot establish it, so it yields GAP, or BLOCKED when eligible positive observations contradict it. A reported zero remains `REPORTED`. |
| `MISSING` | Gap. |
| `CONTRADICTORY` | Fail-closed conflict. |

Use the same economic component keys and classifications at both endpoints.
Each classification is OPERATING, FINANCING, NON_OPERATING, MIXED or UNRESOLVED.
Only operating coverage enters the certified sum. A mixed or unresolved
component must be resolved into adequately evidenced, disjoint components.
Inventory needs explicit coverage, with a verified subtotal when an independent inventory fact is unavailable.
A generic current total cannot certify inventory inapplicability.

- A **direct** representation sums disjoint, authorized current operating lines.
  It must reconcile to the current total when there are no exclusions, or to
  a residual with documented exclusions.
- A **subtotal** is a direct representation using a single line with reviewed
  coverage for each component it contains.
- A **residual** subtracts disjoint, exhaustively declared exclusions from
  the standard reported current-assets or current-liabilities total. Known
  financial observations at the endpoint may not be silently absorbed.
  Operating classifications need a disjoint set of eligible witnesses with
  monetary reconciliation. Unverified borrowing overlaps and material mixed
  lines leave a gap.
- Multiple full representations must have a common interval at documented XBRL
  precision. A reported fact with integer `decimals = d` contributes half the
  applicable unit of rounding. Missing precision grants no tolerance. The
  narrowest representation with an observed amount in the common interval
  supplies the result, with a deterministic amount tie-breaker. The result is taken from a representation with retained lineage.
- Restricted assets, insurance reserves and lease amounts requiring a paired
  accounting determination fail closed in this version. This release grants no
  new lease or collateral treatment in EBIT, FCFF or invested capital.

Selected facts must resolve to the specified accession and source identity,
match the exact endpoint and currency, use a consolidated non-dimensional
instant context and be available by the research cutoff. The resolver
reconciles eligible duplicates for that concept and context, retaining the
precise source if its amount is compatible with the other representations. Conflicting
observations, duplicate selected facts or coverage and unsupported residuals
cannot enter a certificate. Typed gate diagnostics carry the requirement, target
date and reason detail. A failed v1 request cannot fall back to a historical
calculation.

## Verification

`tests/test_operating_working_capital.py` covers concordant direct and residual
inputs with an exact change, a reviewed subtotal, documented rounding,
reported zero and unsupported inventory inapplicability, gate integration and fail-closed cases.
The archived UBER regression uses both verified original 10-Q filings and
cutoff-filtered Company Facts. It remains in GAP on opening inventory coverage
and returns no snapshot. Diamond regressions are separate from OWC
certification and use the September and November sealed baselines.
