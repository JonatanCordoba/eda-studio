# Scoped static declarations

The `sklearn/` files describe the subset of the public scikit-learn 1.9.1 API used
by this repository. They are static declarations only: `typings` is not added to
Python's runtime import path or packaged in the wheel. These are deliberately
narrow rather than a substitute for a complete upstream stub distribution.

The public contracts for the two previously mis-inferred functions are documented
at:

- https://scikit-learn.org/1.9/modules/generated/sklearn.feature_selection.mutual_info_classif.html
- https://scikit-learn.org/1.9/modules/generated/sklearn.feature_selection.mutual_info_regression.html
- https://scikit-learn.org/1.9/modules/generated/sklearn.model_selection.cross_validate.html
- https://scikit-learn.org/1.9/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html

The constructor declarations include only the parameters the project uses;
additional keyword arguments must be documented and added explicitly before use.
Update and validate these declarations whenever the runtime scikit-learn version
or the subset of API used changes. Existing analytical and benchmark tests
exercise the actual runtime, not these declarations.

Heterogeneous pandas columns have explicit `Series[Any]` annotations at the
pandas boundary: pandas can contain arbitrary scalar/object values and uses a
scalar type parameter rather than a dtype parameter. `column_series`,
`require_series`, `require_frame`, and `numeric_series` validate container
identity; callers perform task-appropriate numeric or string validation. This
is not permission to propagate untyped values into unrelated application logic.
