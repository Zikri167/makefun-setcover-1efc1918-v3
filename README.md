# makefun-setcover-1efc1918-v3

[![make.fun · u-luna-dev-exact-set-cover-benchmark-python-1efc1918](https://make.fun/badge/u-luna-dev-exact-set-cover-benchmark-python-1efc1918.svg)](https://make.fun/bounty/u-luna-dev-exact-set-cover-benchmark-python-1efc1918?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-exact-set-cover-benchmark-python-1efc1918)
[![rank](https://make.fun/badge/u-luna-dev-exact-set-cover-benchmark-python-1efc1918/Zikri167/makefun-setcover-1efc1918-v3/rank.svg)](https://make.fun/bounty/u-luna-dev-exact-set-cover-benchmark-python-1efc1918/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-exact-set-cover-benchmark-python-1efc1918)
[![reward](https://make.fun/badge/u-luna-dev-exact-set-cover-benchmark-python-1efc1918/Zikri167/makefun-setcover-1efc1918-v3/reward.svg)](https://make.fun/bounty/u-luna-dev-exact-set-cover-benchmark-python-1efc1918?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-exact-set-cover-benchmark-python-1efc1918)


Exact minimum set cover in pure Python, built for speed. Dominated
subsets are dropped first. A short primal-dual hybrid gradient run on
the covering LP relaxation produces near-optimal dual weights; both
matrix products of each iteration are evaluated for every row at once
by packing 16-bit fields into big integers. The averaged duals are
rescaled to integers and polished into a maximal feasible dual
solution, which gives a lower bound and drives greedy upper bounds.
A decision search then proves whether K subsets can cover, for K
rising from the lower bound, using SWAR feasibility tests on packed
subset gains, forced moves, exclusion branching and memoised states.
Every answer is exact.

Entered on [make.fun](https://make.fun/bounty/u-luna-dev-exact-set-cover-benchmark-python-1efc1918).
