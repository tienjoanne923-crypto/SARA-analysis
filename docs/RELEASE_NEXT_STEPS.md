# Verifying the published archive

The [Zenodo version DOI](https://doi.org/10.5281/zenodo.23789183) resolves to record [23789183](https://zenodo.org/records/23789183). The record and the [GitHub release](https://github.com/tienjoanne923-crypto/SARA-analysis/releases/tag/v1.0.0-rc2) distribute the same source ZIP.

1. Download `SARA_analysis_package_v1.0.0-rc2_20261029.zip` from the Zenodo record.
2. Verify that its size is 1,961,877 bytes and its SHA-256 is `4b9b15cdb14fc8f410c449c8c59e869d3ba1f1bb15110aa61aee6cdec70b8837`.
3. Resolve the tag with `git rev-parse refs/tags/v1.0.0-rc2^{commit}`. The expected source commit is `1890b78e9e8870d44947d2e4ca458955ed6ad8e5`.
4. Cite the version DOI in the software citation. See `declarations/CURRENT_STATUS.txt` for the corresponding availability statement.

The scientific snapshot dates to October 18, 2026. The manuscript's Additional file 2 describes and supplies the later first-revision analyses.
