# Battery life

`train.py` trains a network that predicts how long a battery cell lasts, with an uncertainty (`sigma`) for every cell.
Here it runs on a small sample in a few seconds. The real run takes a week.

Columns of `x`: 0 temperature in degrees Celsius (15 to 45), 1 mean voltage (3.2 to 4.1), 2 current in ampere (0 to 5),
3 to 7 other sensor readings, standardized. `y` is the log of the remaining life, standardized.

`train.py` calls `monitor.py` while it trains. See the docstrings there for what it gets.
