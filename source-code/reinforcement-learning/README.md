# Reinforcement learning

In reinforcement learning, an agent learns to choose actions based on the
rewards it receives.  These examples explore how to steer a microswimmer
through a flow and how to choose which experiment to run next.


## What is it?

1. [`microswimmer_policy_search.ipynb`](microswimmer_policy_search.ipynb):
   Jupyter notebook illustrating how to learn a steering policy using the
   cross-entropy method.  It compares the learned policy with swimming
   straight up and a physics-based surfing rule, first from unseen starting
   positions and then in flows with different speeds and vortex sizes.
1. [`adaptive_sampling.ipynb`](adaptive_sampling.ipynb): Jupyter notebook
   using proximal policy optimization (PPO) to select experimental settings
   for 50 noisy runs.  It compares six designs on unseen settings, varies
   the number of controls from 2 to 10 and explores what happens when
   only two controls influence the response.
   For background, start with the
   [introduction to Gaussian processes](../gaussian-processes/gaussian_processes.ipynb)
   to see how each reading updates the model.  Then explore
   [Gaussian processes with two experimental controls](../gaussian-processes/multidimensional_gaussian_processes.ipynb)
   to see how learning separate length scales for temperature and pressure
   can change which experiment to run next.
1. [`sampling_env.py`](sampling_env.py): synthetic experiments and sequential
   Gaussian process updates for a finite set of candidate settings.  The
   `Design` class can also accept measurements from an external experiment.
1. [`test_sampling_env.py`](test_sampling_env.py): numerical and data
   separation checks.  Run `python -m unittest -v` in this directory.

Both notebooks run in the repository's standard [CPU environment](../../environment.yml)
with NumPy and Matplotlib.  Adaptive sampling also uses PyTorch.  Open the
notebooks in this directory and run all cells in order to regenerate the
included plots and results.
