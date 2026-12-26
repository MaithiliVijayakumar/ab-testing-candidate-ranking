# A/B Testing & Experiment Analysis: Candidate Ranking Experiment

End-to-end analysis of a simulated A/B test for a talent marketplace that tests a new candidate-ranking algorithm against the current one. All data is **synthetic** (fixed random seed 42).

## What it covers
- **Experiment design:** power analysis (alpha 0.05, power 80%, MDE +1.2pp) gives 10,323 users per group
- **Integrity check:** sample ratio mismatch (SRM) test
- **Primary metric:** interview-booking rate, two-proportion z-test, 95% CI, Cohen's h
- **Secondary metric:** response time, Welch t-test (log scale) and bootstrap CI
- **Guardrail metric:** complaint rate
- **Multiple testing:** Holm correction across the three metrics
- **Segment analysis:** lift by device (mobile vs desktop)

## Key results
- Booking rate: 10.04% control vs 11.23% variant, +1.19pp (11.9% relative), p = 0.003, 95% CI 0.41 to 1.97pp
- Response time down about 0.45 hours (bootstrap 95% CI -0.57 to -0.34)
- Complaint rate: no significant change (p = 0.47)
- Lift driven by mobile users (+1.63pp, p = 0.002); not significant on desktop

## Run
```
pip install numpy pandas scipy statsmodels matplotlib
python ab_test_analysis.py
```
