# MIT reporting correction after the first archival run

## Finding and scope

The original implementation returned an unsigned magnitude under the name directional consistency. The signed definition appears in MIT_PROTOCOL_REVIEW.md at line 51, with the binding denominator floor in MIT_PLAN.md at line 185. The correction affects only the descriptive consistency sign wherever the signed mean is negative and the magnitude clears the margin. Cancellation retains its unsigned value. No plan, analytical decision, uncertainty rule, gate, input, plotting code or sealed output changed here.

For signed observations $x$, the corrected quantities apply only above the existing margin $m$.

$$
C=\frac{\operatorname{mean}(x)}{\operatorname{mean}(|x|)},\qquad
F=1-|C|,\qquad \operatorname{mean}(|x|)>m.
$$

At or below the margin both quantities are null, with the same reason and retained raw components.

## Tests

The new test on observations $(-3,1)$ reproduced the sign defect before the fix. The old implementation returned $+0.5$ instead of $-0.5$. All four new floor cases passed before the change. After the fix all 34 tests passed in 3.79 seconds. Coverage includes reversal, complete negative agreement, zero, below-margin and both signs at the exact threshold. The scoped git diff check passed.

From a checkout with the pinned Python dependencies, run the following command. Local command paths were made portable for publication; numerical content is unchanged.

```sh
python -m pytest -q notes/research/program_audit_2026-12-23/tests/test_mit_audit.py --tb=short
```

## Next steps

The independent results reviewer confirmed the exact two-line correction and five added cases before the corrected rerun. The final numerical review records the comparison of both runs. Root owns the commit and fresh analysis in MIT_analysis_v2 after review. The implementation author did not rerun the archive or modify MIT_analysis. Compare both versions after rerun. The expected data differences are the negative consistency signs and derived provenance and checksums. Verify cancellation, all 204 interval slots and screening decisions independently.

## SHA-256

```text
27913bdd6b231bc1574c6afeebd58c0cb3babaeaa5f300fc5cd8576aab52ca7e  code/mit_stats.py
11c65627dc1773e2503e0ba83f5354ae79b52862e687d43ebfa6200f82e687d3  tests/test_mit_audit.py
```

## Exact diff from 2403d960bbb4d8b94fdd75a48cbaf3e45dd06bb1

```diff
diff --git a/notes/research/program_audit_2026-12-23/code/mit_stats.py b/notes/research/program_audit_2026-12-23/code/mit_stats.py
index 4e88ec2..84492cd 100644
--- a/notes/research/program_audit_2026-12-23/code/mit_stats.py
+++ b/notes/research/program_audit_2026-12-23/code/mit_stats.py
@@ -20,12 +20,12 @@ def distribution(x, margin):
     pos, neg = np.maximum(x, 0).mean(), np.maximum(-x, 0).mean()
     require(abs(mean - pos + neg) <= EPS and abs(absolute - pos - neg) <= EPS, "contribution identity")
     low, median, high = np.quantile(x, [0.1, 0.5, 0.9], method="linear")
-    consistency = abs(mean) / absolute if absolute > margin else None
+    consistency = mean / absolute if absolute > margin else None
     return dict(n=x.size, mean=mean, absolute=absolute, rms=np.sqrt((x*x).mean()), positive_part=pos,
                 negative_magnitude=neg, negative_contribution=-neg, p10=low, median=median, p90=high,
                 above_margin=(abs(x) > margin).mean(), positive=(x > 0).mean(), negative=(x < 0).mean(),
                 unchanged=(x == 0).mean(), consistency=consistency,
-                cancellation_fraction=None if consistency is None else 1 - consistency,
+                cancellation_fraction=None if consistency is None else 1 - abs(consistency),
                 unavailable_reason="magnitude at or below margin" if consistency is None else None)
 
 
diff --git a/notes/research/program_audit_2026-12-23/tests/test_mit_audit.py b/notes/research/program_audit_2026-12-23/tests/test_mit_audit.py
index f697d04..4513fe3 100644
--- a/notes/research/program_audit_2026-12-23/tests/test_mit_audit.py
+++ b/notes/research/program_audit_2026-12-23/tests/test_mit_audit.py
@@ -38,6 +38,25 @@ def planted(p="ls", failure=True, n=24):
     return c, raw, items
 
 
+def test_signed_consistency_and_cancellation_under_reversal():
+    x = np.array([-3., 1.])
+    negative, positive = distribution(x, .1), distribution(-x, .1)
+    assert negative["consistency"] == -.5
+    assert positive["consistency"] == .5
+    assert negative["cancellation_fraction"] == positive["cancellation_fraction"] == .5
+    one_direction = distribution(np.array([-2., -1.]), .1)
+    assert one_direction["consistency"] == -1.
+    assert one_direction["cancellation_fraction"] == 0.
+
+
+@pytest.mark.parametrize("value", [0., -.05, -.1, .1])
+def test_directional_consistency_floor(value):
+    summary = distribution(np.array([value]), .1)
+    assert summary["consistency"] is None and summary["cancellation_fraction"] is None
+    assert summary["unavailable_reason"] == "magnitude at or below margin"
+    assert summary["mean"] == value and summary["absolute"] == abs(value)
+
+
 def test_sign_flip_and_zero_uncertainty():
     c, raw, items = planted()
     d = inp.differences(raw["ordinary"])
```
