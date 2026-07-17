# Project Status: NCW Failure Analysis

## 1. Executive Summary

We investigated whether our current datasets contain valid "Failure" signatures. Our analysis indicates that **many datasets appear to be truncated**, meaning they cut off *before* the failure event occurs. This makes it impossible for our models to learn the true indicators of failure.

## 2. Methodology: Within-Gasifier Pairwise Comparison

To ensure our findings weren't just differences in operating ranges between machines, we performed a strict **Pairwise Comparison**:

* **The Logic:** We compared every single "Failure" run against every single "Non-Failure" run *from the same gasifier*.
* **How it works:**
* If a gasifier had 1 Failure run (`X`) and 2 Non-Failure runs (`Y`, `Z`), we performed two distinct comparisons: `X vs Y` and `X vs Z`.
* If a gasifier had 2 Failure runs (`X`, `Y`) and 1 Non-Failure run (`Z`), we performed: `X vs Z` and `Y vs Z`.


* **The Result:** This guaranteed that any signal we found was a genuine failure signature, not just a baseline performance difference between different gasifiers.

## 3. Folder Guide

| Folder Name | Focus | Purpose |
| --- | --- | --- |
| **`NF_vs_F_v1`** | Standard Sensors | Baseline check for differences using the 7 original causal sensors. |
| **`NF_vs_F_v2`** | NCW Parameters Only | Focus exclusively on the NCW (Nozzle Cooling Water) jacket sensors. |
| **`Targeted_NCW_Check`** | Raw Inspection | Visual, non-smoothed inspection of NCW flows/temps. |

## 4. Key Findings

* **Statistical Proof:** The data distribution *fundamentally shifts* (from right-skewed to left-skewed) during a true failure event.
* **The "Truncation" Evidence:**
* **Signal Captured (e.g., G5_R21):** Shows a clear thermal spike and flow drop at the very end of the data.
* **Signal Missing (e.g., G5_R19, G9_R24):** The sensor readings flatline at the end.


* **Conclusion:** Because Failure and Non-Failure runs are statistically identical for most gasifiers, the provided CSVs clearly cut off *before* the failure sequence begins.

## 5. Next Steps

1. **Client Sync:** Present the `NCW_TRUNCATION_VERDICT.txt` files to the client as evidence that their data exports are incomplete.
2. **Request:** Specifically request the raw, untruncated data logs for the runs that flatlined.
