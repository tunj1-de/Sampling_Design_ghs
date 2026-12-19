# Sampling Designs on Real Nigerian Household Survey Data

A Monte Carlo study comparing three survey sampling designs using the Nigeria General Household Survey Panel (GHS-Panel). The survey households serve as a finite population with a known true mean, so each design can be judged against the truth.

## Question

If you can interview about 500 households, which sampling design estimates average food spending most precisely, and can you trust the 95% confidence intervals each design produces?

## Data

- **Source:** National Bureau of Statistics (NBS) Nigeria and World Bank, *General Household Survey, Panel 2010-2019 (Uniform Panel Data)*, from the [World Bank Microdata Library](https://microdata.worldbank.org/catalog/5835). Free after registration and acceptance of the data confidentiality declaration.
- **Not included in this repository.** The microdata may not be redistributed. Download it yourself from the link above.
- **Population used:** wave 4, post-planting visit. 5,046 households in 547 enumeration areas.
- **Variable:** weekly food purchases per person (NGN). It is the household's total value of food items bought in the last 7 days (column `hq_10` of the food module, `nup_pp_mod_q`; in waves 1-3 the same quantity sits in `hq_04`), divided by household size from the roster (`nup_pp_mod_a_b`).
- **Strata:** zone x urban/rural sector (12 strata).
- **Clusters:** enumeration areas (about 9.2 households each).

| Population fact | Value |
|---|---|
| True mean | NGN 1,783 per person per week |
| Median | NGN 1,091 |
| Households with zero purchases | 2.7% |
| 99th percentile / maximum | NGN 10,690 / NGN 134,093 |
| Intra-area correlation (rho) | 0.145 |

## Method

1. Draw 5,000 samples of about 500 households under each design.
2. For every sample compute the estimated mean and its standard error using the design-based formula.
3. Compare bias, standard error, design effect, interval width and how often the 95% interval contains the true mean (coverage).
4. Repeat for sample sizes from 100 to 1,000 (1,500 samples each).

Designs:
- **SRS:** 500 households chosen at random.
- **Proportional stratified:** 500 households allocated to the 12 zone-sector strata in proportion to their size, random within each.
- **One-stage cluster:** whole enumeration areas chosen at random (about 54 areas, roughly 500 households), with a ratio estimator because cluster sizes differ. Intervals use both the normal and the t distribution (degrees of freedom = clusters - 1).

## Results (n about 500, 5,000 samples)

| Design | Avg. n | Bias | Std. error | Design effect | 95% CI coverage | Avg. CI width |
|---|---|---|---|---|---|---|
| SRS | 500 | 2.3 | 128.5 | 1.00 | 92.2% | 452 |
| Stratified | 500 | 0.8 | 125.5 | 0.95 | 92.3% | 443 |
| Cluster (normal interval) | 498 | -1.8 | 194.7 | 2.30 | 91.9% | 711 |
| Cluster (t interval) | 498 | -1.8 | 194.7 | 2.30 | 92.3% | 728 |

![Sampling distributions](results_ghs/chart_sampling_distributions.png)

Standard error by sample size:

| n | SRS | Stratified | Cluster |
|---|---|---|---|
| 100 | 314 | 291 | 431 |
| 200 | 207 | 189 | 324 |
| 400 | 140 | 141 | 220 |
| 600 | 112 | 110 | 176 |
| 800 | 95 | 97 | 147 |
| 1000 | 85 | 84 | 129 |

![Precision vs sample size](results_ghs/chart_precision_vs_n.png)
![Coverage](results_ghs/chart_ci_coverage.png)

## Findings

- **All designs are essentially unbiased.** Biases are a few naira against standard errors above 125, so the comparison is about precision.
- **Stratifying by zone and sector helped only slightly** (design effect 0.95, about 5% less variance). Zones and sectors explain little of the variation in per-person food spending. Differences between SRS and stratified at larger sample sizes are within simulation noise (about 2% on a standard error).
- **Cluster sampling was clearly less precise** (design effect 2.30). Households in the same area spend alike (rho = 0.145), so 498 clustered households carry about the information of 217 independent ones. This matches the theoretical value 1 + (mean cluster size - 1) x rho = 2.19.
- **Cluster sampling only pays off if it is cheap enough.** Interviewing in clusters must cost less than about 1/2.3 (43%) as much per household as random sampling to break even.
- **The 95% intervals covered only about 92% of the time, for every design, including SRS.** The likely cause is the heavy right tail of spending (maximum NGN 134,093 against a median of NGN 1,091): samples that miss the few very large households underestimate both the mean and its variance. This explanation was not tested here.
- **The t correction barely mattered** (92.3% against 91.9%), because about 54 clusters give about 53 degrees of freedom.

## Limitations

- The survey households are treated as the whole population, and survey weights are ignored. This is a study of sampling designs, not an estimate of national food spending.
- The variable counts food **purchases** only. Home-produced and gifted food are excluded, so it understates total food consumption.
- One wave and one 7-day recall period. Spending is per person, not per adult equivalent.
- Cost is not modelled, which is the main reason cluster sampling is used in practice.
- Column meanings were identified from the data layout. They should be confirmed against the official NBS questionnaire.

## Possible extensions

- Test heavy-tail fixes: log-scale estimation, trimmed means or bootstrap intervals, and recheck coverage.
- Add Neyman (optimal) allocation and two-stage cluster sampling.
- Add a cost model and compare designs for the same budget.
- Repeat for other waves and other variables, such as household size.

## How to run

```bash
pip install numpy pandas matplotlib
python ghs_sampling_study.py "path/to/NGA_2010-2019_NUPD_v01_M_CSV"
```

Results (charts, summary tables and diagnostics) are written to `results_ghs/`. Only aggregate results are saved, never household-level data.
