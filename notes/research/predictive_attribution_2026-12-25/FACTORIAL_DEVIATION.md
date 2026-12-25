# 25 December 2026 execution correction

The first execution stopped before writing a metrics result. Its signed attribution rows with no crossing returned an empty dictionary for the pivotal counts. The summary tried to index that dictionary. The correction defaults absent counts to zero via `.get(kind, 0)`. The factorial estimands, input pins, results grouping, bootstrap seed and statistical calculation are unchanged. The pre-execution manifest is `factorial_design.sha256`. The corrected script digest is `4d1bb8e82c2e7a1f8f2cf6ddb021a2b7f54c7b6ac112931f0c730a66c01ba23d`.
