# Verification log

Commands and their output, pasted verbatim. Each run was made from the repository root with Python 3.12.13 on Windows 11 (PowerShell, `$env:PYTHONPATH="."`).

## Part A (run on 2026-12-05)

```
> python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

These match the dataset facts in the brief exactly: 12,400 rows, 400 duplicates, cancellation rate 0.0653, 19,694 interactions, sparsity about 0.918. Running the generator a second time gave a byte-identical `data/orders.csv` (same file hash).

```
> python scripts/partA_clean_and_audit.py
[A] cleaned row count: 11,960
[A] step raw: rows=12,400  missing_cells=1,245
[A] step   1: rows=12,000  missing_cells=1,200
[A] step   2: rows=12,000  missing_cells=1,440
[A] step   3: rows=12,000  missing_cells=1,440
[A] step   4: rows=11,960  missing_cells=1,437
[A] split: train=9,568 test=2,392  cancel rate train=0.0654 test=0.0656
[A] IQR fences on train: [-589.0, 2059.0]  outliers flagged train=124 test=30
[A] imputation values (train only): {'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0, 'weather': 'clear'}
[A] missing after imputation: train=0 test=0
[A] merge: rows=9,568 left_only restaurant=0 customer=0
[A] NumPy vs pandas max abs diff: per-city %>60 = 0.00e+00, 5x3 mean matrix = 1.42e-14
[A] top-3 correlates of delivery_time_min: distance_km r=0.797, prep_time_min r=0.376, weather_heavy_rain r=0.239
[A] skewness raw->log: delivery_time_min 0.717->-0.089; order_value_inr 10.578->0.667
[A] Shapiro p clear=2.17e-09 rain=9.23e-06 -> Mann-Whitney U test: U=160871.50, p=4e-15
[A] city comparison (Kruskal-Wallis H test): H=2.994, p=0.559 (ANOVA F=0.662, p=0.618)
[A] chi-square payment_mode x cancelled: chi2=182.22, dof=3, p=2.92e-39
[A] 95% CI mean delivery_time_min: 53.917 +/- 0.292 = [53.625, 54.208] (n=9568)
[A] report written: reports/partA_data_audit.md
[A] DONE - cleaned rows 11,960; train 9,568; test 2,392
```

All post-cleaning assertions passed: the script would stop with an `AssertionError` otherwise. The cleaning log matches the reference run exactly (rows 12,400 / 12,000 / 12,000 / 12,000 / 11,960; missing cells 1,245 / 1,200 / 1,440 / 1,440 / 1,437).
