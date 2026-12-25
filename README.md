# coverage-check

**Do your 95% intervals really contain the truth 95% of the time?**

You can only find out when you know the true answer. So this tool simulates data with a known value, fits it many times, and counts how often the interval contains that value.

![Coverage of the Wald and Wilson intervals](examples/coin.png)

The example is a coin that lands heads 5% of the time. With 20 flips you get zero heads about 36% of the time. The textbook (Wald) interval is then exactly (0, 0): fully certain, and wrong. The Wilson interval uses the same data and gives about (0, 0.16).

## Install and run

```bash
git clone https://github.com/saadabdisalam137-svg/coverage-check.git
cd coverage-check
pip install -e ".[test]"
python examples/coin.py
pytest
```

## Use it on your own model

```python
from coverage_check import coverage

coverage(simulate, fit, true_value)
```

- `simulate(rng)` returns one simulated dataset
- `fit(data)` returns `(low, high)`

## Limits

- It tests the settings you choose. Good coverage for one true value does not guarantee it for others.
- The result has its own error. Use `monte_carlo_error` to see how large it is.

## Planned

- Q-learning on a two-armed bandit
- Poisson GLM fitted with nemos

## How this was built

Built with help from Claude, which drafted the tests, README, setup and Wilson example. I reviewed and tested all of the code.
