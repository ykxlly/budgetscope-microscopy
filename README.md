# BudgetScope — accuracy per measurement, accuracy per human fix

**ML for Microscopy Hackathon 3** · Challenges 1.2 *Learning the Scan* and 3.19 *Know When to Stop*
Hiroto Yokoyama (Kansai University, Faculty of Business Data Science)

## The idea

Most microscopy ML is scored by accuracy at full measurement. Real instruments
and real experts do not have full measurement: scan time, dose, and expert
attention are budgets. BudgetScope evaluates and operates a microscope agent
under two explicit budgets:

1. **Measurement budget** — how many points the instrument may measure.
2. **Human-review budget** — how many tiles an expert may inspect and correct.

The agent proposes each batch of measurements and each human review with a
reason, waits for approval, and writes every proposal, approval, and budget
state to an append-only ledger (`agent.py`, `--require-approval` for human
approval; demo mode records auto-approvals so a session can be replayed and
audited from the ledger alone). This is the Orin pattern — *an agent that
does not act without approval, with evidence* — applied to a microscope,
combined with FixBudget: *fix the human-correction budget, then compare
accuracy*.

## What we measured

Sparse-scan simulation on two real microscopy images from scikit-image
(`data.cell()`, `data.immunohistochemistry()`), block-averaged to an 80×80
measurement grid. A Gaussian process (fixed RBF kernel) reconstructs the full
field from a measured subset. Five point-selection strategies are compared at
identical budgets (64–800 points, 3 seeds, common jittered-grid start,
batches of 32): random, grid/farthest-point, naive uncertainty (top-k GP
std), uncertainty + diversity discount (ours), and a naive oracle that picks
the largest true errors. Segmentation is Otsu thresholding of the
reconstruction vs. Otsu of the ground truth (F1 reported because the positive
class is 4.9% of the cell image).

Then, at a fixed scan budget of 256 points, the field is split into 100
tiles and a human corrects tiles to ground truth. Routing policies
(uncertainty, oracle, random over 20 seeds) are compared by accuracy and F1
per human review.

## Findings (measured, see `results.json`)

- **Naive uncertainty is a trap.** At 256 points on the cell image, top-k
  uncertainty sampling has *worse* reconstruction RMSE than random
  (0.122 vs 0.074, means over 3 seeds), because the batch clusters in one
  uncertain region and leaves the rest unmeasured. Even the naive oracle
  (largest true errors, batched) is worse than random. Batch selection
  without diversity collapses — this holds on both images.
- **Diversity discounting fixes it.** Uncertainty with a proximity penalty
  reaches the lowest RMSE on the cell image (0.036 at 256 points, vs grid
  0.039 and random 0.074) and matches grid on the harder IHC image
  (0.138 vs grid 0.139, random 0.294). Same model, same budget: the order
  and spacing of measurements change error by 2–5×.
- **Human reviews are worth routing.** On the cell image at 256 measured
  points, uncertainty-routed tile review raises segmentation F1 from 0.924
  to 0.995 with 5 reviews and 1.000 with 10. Random routing reaches only
  0.951 after 40 reviews. Expert attention, spent where the model is
  unsure, is roughly an order of magnitude more efficient than unrouted
  attention in this setting.
- **Knowing when to stop is a budget curve, not a threshold.** The
  budget–accuracy curves (`figs/`) show where extra measurements stop
  buying accuracy (e.g. cell F1 saturates near 0.97 beyond ~512 points for
  the best strategies), which is the input a stopping rule needs.

## Honest limitations

- Simulation on two public images, block-averaged; no physical instrument,
  no challenge dataset, no dose or drift model. Measurement is noiseless.
- GP with a fixed kernel; no learned inpainting model. A learned model would
  raise all curves — the claim here is about *selection and routing under a
  fixed budget*, which is orthogonal to the reconstruction model.
- Human correction is modeled as perfect tile correction. Real experts are
  noisy; the routing advantage should be re-measured with real reviewers.
- 3 seeds for scan strategies; random routing uses 20 seeds.

## Run it

```bash
pip install numpy scipy scikit-learn scikit-image matplotlib
python experiment.py     # budget curves -> results.json, snapshots.npz (~7 min)
python make_figs.py      # figures -> figs/
python agent.py --measure-budget 256 --review-budget 10            # demo ledger
python agent.py --measure-budget 256 --review-budget 10 --require-approval
```

## Why this framing

The same budget protocol is what I use in acoustic sensing (rare-event
detection in poultry houses) and elder-care monitoring (measure only when
needed, route uncertainty to a human). Microscopy is the cleanest testbed
for it: the instrument, the model, and the expert each have a budget, and
the system should be scored on what it achieves *per unit of each*.
