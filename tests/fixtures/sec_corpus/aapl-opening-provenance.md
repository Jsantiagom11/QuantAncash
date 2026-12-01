# AAPL opening iXBRL test fixture

The fixture derives from the public [Apple Form 10-Q][filing], accession
`0000320193-25-000073`, filed 2025-08-01 for the period ended 2025-06-28.
The [EDGAR index][index] lists the primary iXBRL document as 888,048 bytes.
The [SEC reuse policy][reuse] covers public EDGAR filing content.

| Object | Bytes | SHA-256 |
|---|---:|---|
| Archived response from EDGAR | 888160 | `a982c66fba487044249da6ea672fd998f617b03a4c2010898ec54b9e5f6f57d0` |
| Sanitized iXBRL | 888048 | `ec86034c4029ea892d587f95cf5c9c2e3a08228929fbabf269dec3c1cb26d768` |
| Versioned gzip fixture | 48663 | `09a7128d59b872e5e033a6afd519987df2e3474ae2439eb7942a42f50f4b977f` |

The archived response remains in the local evidence package. Starting from
the response with the recorded SHA-256, remove the single 112-byte
`<script>` element at zero-based byte offset 888033, directly before
`</body>`. The element has an empty body and a relative external source.
Preserve every other byte and compress the result with `gzip -n -9 -c`.
This fixture is a derived copy. The test manifest and the extracted debt
facts use the sanitized iXBRL hash as their source identity.

The test parser uses the opening filing's native contexts and XBRL
`decimals` for offline debt reconciliation. Comparing both XML trees after
excluding the script from the response confirms that the remaining document
is identical. The closing source is unaffected.

[filing]: https://www.sec.gov/Archives/edgar/data/320193/000032019325000073/aapl-20250628.htm
[index]: https://www.sec.gov/Archives/edgar/data/320193/000032019325000073/0000320193-25-000073-index.htm
[reuse]: https://www.sec.gov/about/webmaster-frequently-asked-questions
