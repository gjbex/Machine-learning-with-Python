# Gaussian processes

You have measured the conductivity of four samples prepared at different
annealing temperatures.  Which temperature should you try next?  What if
you can also change the pressure?  The answer
depends on whether you want to predict conductivity across the entire
temperature range or find the temperature that gives the highest conductivity.


## What is it?

1. [`gaussian_processes.ipynb`](gaussian_processes.ipynb) introduces Gaussian
   process regression through a simulated experiment.  It illustrates how
   the kernel's length scale affects the curves drawn from the prior, then
   shows how each noisy measurement updates the predicted mean and
   uncertainty.  With a budget of 12 runs, it compares three ways to choose
   the next temperature, based on local uncertainty, average variance
   reduction and an upper confidence bound.  It evaluates each strategy
   on both prediction accuracy and the conductivity of the recommended sample.
1. [`multidimensional_gaussian_processes.ipynb`](multidimensional_gaussian_processes.ipynb)
   adds pressure as a second control.  It illustrates how unequal length
   scales change the region influenced by a reading.  Two 50-run campaigns
   use integrated variance reduction to choose settings.  One keeps the
   length scales fixed, while the other periodically estimates them from
   the readings by maximising the log marginal likelihood.  Both are
   evaluated at the same 1,000 unseen settings.

Both notebooks require only NumPy and Matplotlib, available in the
repository's standard [CPU environment](../../environment.yml).  Run each
notebook independently from top to bottom.  Both use fixed random seeds
and require no external data.

The [adaptive sampling notebook](../reinforcement-learning/adaptive_sampling.ipynb)
extends the experiment to multiple controls and compares a learned policy
with several experimental designs.


## References

* Carl Edward Rasmussen and Christopher K. I. Williams,
  [Gaussian Processes for Machine Learning, Chapter 2, Regression](https://gaussianprocess.org/gpml/chapters/RW2.pdf),
  MIT Press, 2006.
* Carl Edward Rasmussen and Christopher K. I. Williams,
  [Gaussian Processes for Machine Learning, Chapter 5, Model Selection and Adaptation](https://gaussianprocess.org/gpml/chapters/RW5.pdf),
  MIT Press, 2006.
