# mumo-engine 2.0.0

mumo-engine is a dependency-free Python library for descriptive boundary
statistics. It compares a chosen group of values with the rest of a dataset,
then produces upper, lower, balance, centre and spread summaries.

It is designed for exploration and comparison. It is not a forecast, a
probability model or a confidence interval.

## Browser calculator

Use the public [mumo-engine browser calculator](./calculator.html) to paste
values or upload a CSV and calculate the results locally in your browser.

## Worked example

```python
import mumo

data = [1, 3, 4, 5, 6, 7, 7, 8, 9, 9, 9, 9, 18, 19]
result = mumo.analyze_all(data, k=3, alpha=0.5, gamma=0.5)

print(result.metrics["MPU"])     # 10.7576
print(result.metrics["MPD"])     # 6.1515
print(result.metrics["GMA"])     # 8.4545
print(result.metrics["P-MPU"])   # 10.7576
print(result.metrics["P-MPD"])   # 6.1515
print(result.metrics["P-GMA"])   # 8.4545
print(result.metrics["MBV"])     # 4.6061
print(result.metrics["P-GMCSI"]) # 7.9697
print(result.metrics["MAEI"])    # 8.2121
print(result.executive_summary())
```

The alpha argument remains available. `p = 2*alpha`; `p=1` gives equal trust
to the chosen group and the remainder.

When `mumo-engine analyze` runs in an interactive terminal without `--alpha`,
it asks for alpha. Press Enter for the data-derived default, or enter a value
from 0 to 1. JSON mode and non-terminal input do not prompt.

## Limitations

- These are descriptive summaries, not forecasts or probabilities.
- They are not outlier-proof. One extreme value can change a slice-based result.
- MBV does not replace standard deviation; it measures a different kind of
  spread.
- MBV is a valid width only when `p >= 2*k/n`.
- Stability checks are evidence about a particular dataset and seed. They do
  not prove that one method is universally better.

## How to cite

Use the metadata in [CITATION.cff](../CITATION.cff). The software is:

> Mumo Framework Author. mumo-engine 2.0.0. 2026-12-26.

The Zenodo DOI is not included here because the exact existing DOI/link has
not been supplied.
