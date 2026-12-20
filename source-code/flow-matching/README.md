# Flow matching

Flow matching is a generative modeling technique in which a time-dependent
velocity field is learned to transport samples from a simple source
distribution to a target distribution.  Riemannian flow matching extends
this idea to distributions on manifolds, where the velocity field is tangent
to the manifold.


## What is it?

1. [`spherical_flow_matching.ipynb`](spherical_flow_matching.ipynb): Jupyter
   notebook illustrating Riemannian flow matching on the unit sphere.  It
   learns a flow from a uniform distribution to a target distribution with
   90% of its probability mass in the northern hemisphere.  The notebook
   fits a polynomial velocity field to velocities along great circles
   using ridge regression, rather than training a neural network.
   It compares the learned height distribution with the exact target
   distribution and compares great-circle integration with ordinary
   Euler integration to illustrate how the choice of integrator affects
   preservation of the sphere constraint.

The notebook requires only NumPy and Matplotlib, both available in the
repository's standard [CPU environment](../../environment.yml).  No GPU
or external data is required.  Open the notebook and run all cells in
order to regenerate the results and the plot `spherical_flow_matching.png`.
The notebook uses a fixed random seed and checks the fraction of samples
in the northern hemisphere and the numerical drift from the unit sphere.


## References

* Ricky T. Q. Chen and Yaron Lipman,
  [Flow Matching on General Geometries](https://arxiv.org/abs/2302.03660),
  ICLR 2024.
