# Anomaly patterns in the training data

The synthetic data engine uses the ten labels below. Sampling weights are proposal probabilities before eligibility and non-overlap constraints, so they are not empirical corpus frequencies. The PDFs are deterministic conceptual illustrations rather than benchmark samples or model outputs. Each panel contains only one curve, with no axes, grid, border, fill, label, legend, or annotation.

| Pattern | Description | Base weight | Duration (points) | Example |
|---|---|---:|---:|---|
| `spike` | A brief upward impulse followed by a return toward the local baseline. | 0.15 | 1--10 | [PDF](figures/01_spike.pdf) |
| `dip` | A brief downward impulse followed by a return toward the local baseline. | 0.15 | 1--10 | [PDF](figures/02_dip.pdf) |
| `multi_spike` | A compact interval containing two to five upward impulses. | 0.10 | 10--50 | [PDF](figures/03_multi_spike.pdf) |
| `multi_dip` | A compact interval containing two to five downward impulses. | 0.10 | 10--50 | [PDF](figures/04_multi_dip.pdf) |
| `sudden_increase` | A rapid shift to a higher level within the injected interval. | 0.12 | 10--50 | [PDF](figures/05_sudden_increase.pdf) |
| `sudden_decrease` | A rapid shift to a lower level within the injected interval. | 0.12 | 10--50 | [PDF](figures/06_sudden_decrease.pdf) |
| `periodic_pattern_break_by_point` | One point violates the value expected from the surrounding periodic phase. | 0.05 | 1 | [PDF](figures/07_periodic_pattern_break_by_point.pdf) |
| `periodic_pattern_break_by_sequence` | A contiguous interval disrupts the surrounding periodic structure. | 0.05 | 5--50 | [PDF](figures/08_periodic_pattern_break_by_sequence.pdf) |
| `periodic_pattern_break_by_frequency` | Only the local frequency becomes faster or slower; level, amplitude, and noise are retained. | 0.04 | 5--300 | [PDF](figures/09_periodic_pattern_break_by_frequency.pdf) |
| `zero_values` | A normally non-zero signal becomes zero for an anomalous interval. | 0.12 | 1--50 | [PDF](figures/10_zero_values.pdf) |

Periodic breaks are eligible only for low-noise periodic bases showing more than two cycles. A series contains zero to five non-overlapping anomaly intervals and at most four different labels. Amplitude is derived from local baseline variation, constrained by the sampled value range, and stored in original value units.

Regenerate the vector panels from the package root:

```bash
python code/scripts/plot_patterns.py
```
