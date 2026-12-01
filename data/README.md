# Benchmark data

The IEEE European Low Voltage Test Feeder is intentionally not committed here.

Run:

```bash
python scripts/fetch_ieee_lv_feeder.py
```

This creates:

```text
data/European_LV_Test_Feeder/
```

from the public OpenDSS test-case mirror at:

`https://github.com/tshort/OpenDSS/tree/master/Distrib/IEEETestCases/LVTestCase`

Keeping third-party benchmark files out of the repository makes their provenance and licensing separate from this project's original code.
