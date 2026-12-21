# Merge sort: study notes

**Player:** `merge-sort.html` · **Lab:** `python3 merge-sort.lab.py` · **Cards:** import `merge-sort.anki.txt` into Anki (File → Import)

## Core idea

Two lists that are already sorted can be combined cheaply: the smallest remaining item is always at the front of one of them, so one comparison of the two fronts places one item. Merging n items therefore costs at most n − 1 comparisons. Merge sort gets sorted lists for free by splitting the input in half again and again until every piece holds one item (which is sorted by definition), then merging the pieces back together round by round. Each round touches every item once, so it costs at most n comparisons, and halving reaches single items after log₂ n rounds. That is the whole reason it needs about n log₂ n comparisons where the scan-for-the-smallest method needs about n²/2.

## Before you start

**Logarithm base 2.** log₂ n answers "how many times can I halve n before reaching 1?" For n = 8: 8 → 4 → 2 → 1 is three halvings, so log₂ 8 = 3. Doubling n adds exactly one halving: log₂ 16 = 4. A million is about 2²⁰, so log₂ of a million is about 20.

**Recursion.** A function that solves a problem by calling itself on smaller versions of it, plus a base case that stops the calls. Here: to sort 8, sort 4 and 4 (each by the same function), then merge; a list of one is the base case.

## The central equation

$$ T(n) = 2\,T(n/2) + (n - 1), \qquad T(1) = 0 $$

**Meaning.** T(n) is the largest number of comparisons merge sort can need for n items (the worst case), counted in comparisons. The rule builds it from smaller versions of the same problem: sort both halves, 2T(n/2), then merge them, at most n − 1.

**Where each part comes from.**
- 2T(n/2): both halves must be sorted before they can be merged. Each half is the same problem at half the size, so it costs T(n/2).
- n − 1: merging places one item per comparison and the last item needs none.
- T(1) = 0: one item is already sorted.

**Derivation, for n = 8** (each line follows from the one above by substitution):
1. T(8) = 2T(4) + 7
2. T(4) = 2T(2) + 3 and T(2) = 2T(1) + 1 = 1
3. So T(4) = 2 + 3 = 5, and T(8) = 10 + 7 = 17.

**The hard step: reading n log₂ n off the rule.** Draw the calls as a tree. Round d (counting from the top, d = 0) has 2ᵈ merges, each of n/2ᵈ items, each costing at most n/2ᵈ − 1. So round d costs n − 2ᵈ: just under n. There are log₂ n rounds. Summing, T(n) = n log₂ n − (1 + 2 + … + 2^(log₂ n − 1)) = n log₂ n − n + 1. For n = 8: 24 − 8 + 1 = 17.

**Rebuild it:** "merge costs at most n − 1; both halves are the same problem; one item costs nothing; under n per round, log₂ n rounds."

## Symbols

| Symbol | Meaning | Shape | In the example |
|---|---|---|---|
| n | number of items to sort | integer | 8 scores |
| T(n) | worst-case comparisons for n items | integer | T(8) = 17 |
| T(n/2) | the same cost for one half | integer | T(4) = 5 |
| n − 1 | worst-case comparisons to merge n items | integer | 7 for the last merge |
| log₂ n | number of rounds of merging | integer here | 3 |

## Shapes

Scalars only: everything here is a count. The data is a list of n comparable items; merge sort needs a second list of n slots to merge into (its extra memory).

## Worked numbers

The eight scores, in the order handed in: 38, 27, 43, 3, 9, 82, 10, 55.

- **Selection sort** (scan the rest for the smallest, swap it in): 7 comparisons in the first pass, then 6, 5, … 1, so 28 in total. That is n(n − 1)/2, and it is the same for every input order.
- **Merging two sorted piles**: the left half sorted is 3, 27, 38, 43 and the right half is 9, 10, 55, 82. Comparing fronts: 3 < 9, 9 < 27, 10 < 27, 27 < 55, 38 < 55, 43 < 55. That is 6 comparisons; then the left pile is empty and 55 and 82 move down free.
- **Merge sort on the scores**: round 1 merges eight piles of one into four piles of two with 4 comparisons; round 2 merges into two piles of four with 3 + 3; round 3 is the merge above, 6. Total 16, one under the worst case T(8) = 17.
- **Already sorted input**: every merge stops as soon as the left pile runs out, so each round costs 4: 12 in total. Reversed input also costs 12 (now the right pile runs out first).
- **Every order**: across all 40,320 orders of these eight scores the cost ranges from 12 to 17, with a mean of 15.73.

## Mental model

A row of piles that halves in number each round, where each round walks once along the whole row. Cost = (one walk ≤ n comparisons) × (number of rounds = log₂ n). Selection sort instead walks the unsorted part once per item.

## Misconceptions

- **"Sorting needs every pair compared, so about n² is unavoidable."** Merging two sorted piles compares only the two fronts: 6 comparisons for 8 cards in the player. Sorted piles carry information that a fresh scan throws away.
- **"The recursion sorts one half: T(n) = T(n/2) + n − 1."** Both halves must be sorted before merging. The wrong rule gives T(8) = 11, which is impossible: eight items can arrive in 40,320 orders, each comparison at best halves the possibilities, so some order needs at least 16 comparisons (log₂ 8! ≈ 15.3, rounded up).
- **"n log n is always faster."** At n = 8 merge sort saved only 12 comparisons, and each of its steps has more bookkeeping (index juggling, copying into the buffer) than a plain scan. Real libraries hand short stretches to a simple sort.
- **"O(n log n) means exactly n log₂ n comparisons."** On eight items, n log₂ n is 24, the worst case is 17, our input took 16 and sorted input takes 12. Big-O hides constants and lower-order terms.
- **"Merge sort costs nothing but comparisons."** Each merge writes into a second row of n slots: extra memory that grows with n.

## Transfer and limits

**Changed scenario: the input is already sorted.** Merge sort makes 12 comparisons, not 0: plain merge sort doesn't notice order, it just finds that each merge ends early. Python's sorted() (Timsort) does notice: on sorted input it makes 7 comparisons, n − 1, because it scans for runs that are already in order first.

**Doubling the input.** From a million to two million items the comparisons grow by about 2.1×: twice the items and one more round. Selection sort would grow 4×. From 8 to 16 items the worst case goes from 17 to 49 (about 2.9×), and selection sort from 28 to 120.

**Limits.** Extra memory proportional to n; little or no gain on tiny inputs; comparisons are not the whole cost (memory traffic matters on real machines). Comparison sorting cannot beat about n log₂ n in the worst case (the counting argument above), so merge sort is within a constant factor of the best possible.

## What the picture simplifies

- n is a power of two, so every split is exactly even. With other n the halves differ by one and the cost is still about n log₂ n.
- Cost is counted in comparisons only; moves, copies and cache effects are left out.
- The player draws the merges round by round (bottom-up). The recursive code performs the same merges in a different order (it finishes the whole left half first); the comparison count is the same.

## In real systems

- **Python** `sorted()` and `list.sort()` are built on Timsort: a merge sort that first finds runs already in order, extends short runs with a simple insertion sort, and merges runs. It is stable, which is why you can sort by one key and then another.
- **Java** sorts arrays of objects with Timsort for the same reason (stability); arrays of primitives use a quicksort variant.
- **External sorting**: data too big for memory is sorted in chunks that fit, then the sorted chunks are merged from disk, the same merge as in the player.

## Code

Run `python3 merge-sort.lab.py`. Part 1 implements selection sort and merge sort from scratch and counts comparisons on the eight scores, checking the player's claims (including that the second selection pass repeats a comparison). Part 2 checks the result against Python's own sorted() with a comparison-counting key. Part 3 runs every one of the 8! input orders, checks the recurrence against its closed form, and computes the million-item figures.

## Active recall

1. Explain why merging two sorted lists of total length n needs at most n − 1 comparisons.
   <details><summary>Answer</summary>Each comparison of the two fronts places exactly one item into the output. After n − 1 placements only one item is left, and it needs no comparison.</details>
2. Reconstruct the recurrence for merge sort's worst case, and say what each term means.
   <details><summary>Answer</summary>T(n) = 2T(n/2) + (n − 1), T(1) = 0. Two halves, each the same problem at half size; one merge of n items; one item is already sorted.</details>
3. Compute T(8) by unrolling, then by adding the tree row by row.
   <details><summary>Answer</summary>T(2) = 1, T(4) = 2·1 + 3 = 5, T(8) = 2·5 + 7 = 17. By rows: 7 + (3 + 3) + (1 + 1 + 1 + 1) = 17.</details>
4. Justify why the closed form contains log₂ n.
   <details><summary>Answer</summary>Each round of merging halves the number of piles, so it takes log₂ n rounds to go from n piles of one to a single pile, and each round costs under n.</details>
5. Predict: the scores arrive already sorted. How many comparisons does this merge sort make on 8 items, and why?
   <details><summary>Answer</summary>12. In every merge the whole left pile is smaller than the right pile, so comparing stops when the left pile is empty: 4 per round, 3 rounds.</details>
6. Find the mistake: T(n) = T(n/2) + (n − 1). What does it give for n = 8, and how do you know that is impossible?
   <details><summary>Answer</summary>11. It sorts only one half. Any comparison sort needs at least ⌈log₂ 8!⌉ = 16 comparisons for some order, because each comparison at best halves the 40,320 possible orders.</details>
7. Transfer: an input grows from one million to two million items. Roughly how much more work does merge sort do, and selection sort?
   <details><summary>Answer</summary>Merge sort about 2.1× (twice the items plus one more round); selection sort 4×.</details>
8. Limit: name two reasons a library might not use plain merge sort for everything.
   <details><summary>Answer</summary>It needs n extra slots of memory, and on short inputs its bookkeeping costs more than a simple sort; libraries hand short runs to insertion sort (Timsort).</details>
9. Connect: what other algorithms share the recurrence T(n) = 2T(n/2) + O(n)?
   <details><summary>Answer</summary>The radix-2 FFT, and quicksort when its partitions are balanced. All are divide and conquer: split, solve halves, combine in linear time.</details>

## Revision schedule

| When | Activity |
|---|---|
| Immediately | Merge 2, 7, 11 with 4, 5, 20 by hand, counting comparisons; answer questions 1–3 |
| Day 1 | Redo the Anki cards; rewrite T(n) and unroll T(16) without looking |
| Day 3 | Write merge_sort from memory in Python and check it counts 16 on the eight scores |
| Day 7 | Questions 5–9; explain the n log₂ n argument aloud in under a minute |
| Day 14 | Implement a bottom-up (iterative) merge sort and compare its count with the recursive one |

## Sources

- John von Neumann described merge sort in 1945; see Donald E. Knuth, *The Art of Computer Programming, Vol. 3: Sorting and Searching* (2nd ed., Addison-Wesley, 1998), section 5.2.4.
- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest, Clifford Stein, *Introduction to Algorithms* (MIT Press), section 2.3 (merge sort and its recurrence) and section 8.1 (lower bounds for comparison sorting).
- Tim Peters, `listsort.txt` in the CPython source tree: the design notes for Timsort.
