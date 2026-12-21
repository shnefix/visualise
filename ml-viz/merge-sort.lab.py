"""Merge sort: the lab for the merge-sort explainer (ml-viz/merge-sort.html).

Run:  python3 merge-sort.lab.py
Part 1 re-implements both sorts from scratch and counts comparisons on the player's eight scores.
Part 2 checks the counting against Python's own sorted() (Timsort), with a comparison-counting key.
Part 3 runs the experiments: every one of the 8! input orders, the recurrence and its closed form, growth to a million.
Every number the player or the study notes state is printed as a CHECK line (checked by scripts/companion.mjs).
"""
from decimal import Decimal, ROUND_HALF_UP
from functools import cmp_to_key
from itertools import permutations
from math import ceil, factorial, log2


def check(name, value, decimals=0):
    # round like the player's JavaScript toFixed (ties away from zero)
    q = Decimal(float(value)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    print(f"CHECK {name} {q:f}")


scores = [38, 27, 43, 3, 9, 82, 10, 55]     # in the order the papers were handed in
n = len(scores)

# ---------------------------------------------------------------- Part 1: both sorts, from scratch
def selection_sort(a, log=None):
    a, c = a[:], 0
    for p in range(len(a) - 1):
        m = p
        for j in range(p + 1, len(a)):
            c += 1
            if log is not None:
                log.append((p, frozenset((a[j], a[m]))))
            if a[j] < a[m]:
                m = j
        a[p], a[m] = a[m], a[p]
    return a, c


def merge(left, right):
    out, i, j, c = [], 0, 0, 0
    while i < len(left) and j < len(right):
        c += 1                                    # compare the two fronts
        if left[i] <= right[j]:                   # ties take from the left: stable
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    return out + left[i:] + right[j:], c          # one pile is empty: the rest is free  #? one pile is empty: what goes at the end, and what is the count?


def merge_sort(a):
    if len(a) <= 1:
        return a, 0
    mid = len(a) // 2  #? where to split
    left, c1 = merge_sort(a[:mid])
    right, c2 = merge_sort(a[mid:])
    out, c3 = merge(left, right)  #? both halves are sorted: combine them and count
    return out, c1 + c2 + c3  #? the sorted list, and the comparisons of all three calls


def rounds(a):
    """Bottom-up, as the player draws it: the comparisons of each merge, round by round."""
    piles, out = [[x] for x in a], []
    while len(piles) > 1:
        costs, nxt = [], []
        for k in range(0, len(piles), 2):
            m, c = merge(piles[k], piles[k + 1]); nxt.append(m); costs.append(c)
        out.append(costs); piles = nxt
    return out


log = []
s_sorted, s_count = selection_sort(scores, log)
assert s_sorted == sorted(scores)
check("sel_first_pass", n - 1)                    # 7: the first scan compares the 38 with every other score
check("sel_total", s_count)                       # 28 = 7 + 6 + ... + 1
assert s_count == n * (n - 1) // 2
# the player's claim: the second pass compares 27 with 38 again, though the first pass already did
assert (0, frozenset((27, 38))) in log and (1, frozenset((27, 38))) in log

left, right = sorted(scores[:4]), sorted(scores[4:])
merged, two = merge(left, right)
check("two_pile_merge", two)                      # 6 comparisons for 8 cards (at most 7)
assert merged == sorted(scores) and two <= n - 1

ms_sorted, ms_count = merge_sort(scores)
assert ms_sorted == sorted(scores)
check("merge_sort_total", ms_count)               # 16
R = rounds(scores)
assert sum(map(sum, R)) == ms_count               # bottom-up and recursive merges cost the same here
check("round1", sum(R[0]))                        # 4 merges of 1
check("round2_each", R[1][0])                     # 3 and 3: the most four cards can need
check("round3", R[2][0])                          # 6: the two-pile merge again
check("x_round2", sum(R[1]))

# ---------------------------------------------------------------- Part 2: against Python's sorted()
counter = {"c": 0}
def counted(a, b):
    counter["c"] += 1
    return (a > b) - (a < b)

assert sorted(scores, key=cmp_to_key(counted)) == ms_sorted
counter["c"] = 0; sorted(sorted(scores), key=cmp_to_key(counted))
check("x_timsort_sorted_input", counter["c"])     # 7 = n - 1: Timsort finds the one sorted run and stops
pupils = [("Ana", 82), ("Ben", 43), ("Cy", 82)]
assert sorted(pupils, key=lambda p: p[1]) == [("Ben", 43), ("Ana", 82), ("Cy", 82)]   # stable: Ana before Cy
print("TORCH n/a (merge sort has no tensors; Python's own sorted() is the reference implementation here)")

# ---------------------------------------------------------------- Part 3: experiments
# already sorted, and reversed
check("best_sorted", merge_sort(sorted(scores))[1])             # 12: every merge stops when the left pile runs out
check("x_reversed", merge_sort(sorted(scores)[::-1])[1])        # 12 as well: now the right pile runs out first
assert [sum(r) for r in rounds(sorted(scores))] == [4, 4, 4]

# every one of the 8! orders: the cost always lies between 12 and 17
counts = [merge_sort(list(p))[1] for p in permutations(scores)]
check("orders", factorial(n))                     # 40,320
check("min_any_order", min(counts))               # 12
check("max_any_order", max(counts))               # 17
check("x_mean_any_order", sum(counts) / len(counts), 2)

# the recurrence, its closed form, and the mistake
def T(m):
    return 0 if m <= 1 else 2 * T(m // 2) + m - 1  #? the recurrence: two halves plus one merge, and 0 for a single item

def wrong(m):
    return 0 if m <= 1 else wrong(m // 2) + m - 1

check("T4", T(4)); check("T8", T(8)); check("T16", T(16))       # 5, 17, 49
for m in (2, 4, 8, 16, 32, 1024):
    assert T(m) == m * log2(m) - m + 1
check("wrong_T8", wrong(8))                      # 11: below the lower bound, so impossible
check("lower_bound_8", ceil(log2(factorial(n)))) # 16: log2(8!) = 15.3, rounded up
check("x_log2_8_fact", log2(factorial(n)), 1)
check("bound_nlogn_8", n * log2(n))              # 24: the n log2 n bound
check("T16_over_T8", T(16) / T(8), 1)            # 2.9
check("sel_16", 16 * 15 // 2)                    # 120
check("sel_64", 64 * 63 // 2)                    # 2,016
check("closed_64", 64 * log2(64) - 64 + 1)       # 321
check("x_16_rounds", 15 + 14 + 12 + 8)           # 49 by rows

# a million items
N = 1_000_000
sel_big, ms_big = N * (N - 1) / 2, N * log2(N)
check("x_sel_big", sel_big)
check("x_ms_big", ms_big)
check("x_ratio_big", sel_big / ms_big, 1)        # ~25,086: the player rounds to 25,000
check("doubling_ratio", (2 * N * log2(2 * N)) / ms_big, 1)   # 2.1
check("minutes_slow", sel_big / 1e9 / 60)        # 8 minutes at 1e9 comparisons a second
check("seconds_fast", ms_big / 1e9, 2)           # 0.02 s
