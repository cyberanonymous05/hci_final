"""Process-wide test setup.

The only job here is an import-order guard. lightgbm and torch each ship their
own libomp; whichever loads first registers the OpenMP runtime for the process.
If torch wins, unpickling a LightGBM Booster segfaults inside
Booster.__setstate__ (lightgbm/basic.py). Collection order across the test suite
is not stable enough to rely on individual modules importing in the right order,
so lightgbm is imported here, before pytest collects anything.
"""

import lightgbm  # noqa: F401  isort:skip  -- must precede any torch import
