"""
## Recreating the toy sine example from https://arxiv.org/pdf/1506.09024.pdf

Toy sine example for getting my head around pypolychord.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pypolychord
from pypolychord.settings import PolyChordSettings
# from pymultinest.solve import solve

# from fgivenx import plot_contours, samples_from_getdist_chains
from flexknot import FlexKnot, AdaptiveKnot, FlexKnotPrior, AdaptiveKnotPrior, FlexKnotLikelihood

try:
    from mpi4py import MPI
except ImportError:
    pass

from constants import (
    amplitude,
    sigma_x,
    sigma_y,
    wavelength,
)
from data import get_data
from paramnames import paramnames_file
from area_clustering import AreaCluster
from clustering import AreaMetric, Metric, MetricCluster




def toy_sine(
    line_or_sine,
    N,
    x_errors,
    read_resume=False,
    adaptive=False,
    repeat_num=None,
    use_multinest=False,
    use_xmeans=False,
):
    """
    Runs polychord on the line or sine data.

    fits a linf to either the line or sine data.
    """

    filename = line_or_sine

    if adaptive:
        filename += "_adaptive"

    if x_errors:
        filename += "_x_errors"

    x_data, y_data = get_data(line_or_sine, x_errors)

    if x_errors:
        sigma = np.array([sigma_x, sigma_y])
    else:
        sigma = sigma_y

    likelihood = FlexKnotLikelihood(0, wavelength, x_data, y_data, sigma, adaptive)

    # area_cluster = AreaCluster(0, wavelength, -1.5 * amplitude, 1.5 * amplitude, adaptive, 1, N)
    area_metric = AreaMetric(0, wavelength, -1.5 * amplitude, 1.5 * amplitude, adaptive, 1, N)
    params = np.arange(0, 2*N-2+adaptive)
    print(params)
    metric = Metric([area_metric], [params])
    area_cluster = MetricCluster(metric)

    print("N = %i" % N)
    n_x_nodes = max(N - 2, 0)
    n_y_nodes = N
    nDims = int(n_x_nodes + n_y_nodes)
    if adaptive:
        nDims += 1

    nDerived = 0

    # Define the prior (sorted uniform in x, uniform in y)

    if adaptive:

        prior = AdaptiveKnotPrior(
            0, wavelength, -1.5 * amplitude, 1.5 * amplitude, 1, N
        )

    else:

        prior = FlexKnotPrior(0, wavelength, -1.5 * amplitude, 1.5 * amplitude)

    def dumper(live, dead, logweights, logZ, logZerr):
        print("Last dead points:", dead[-1])

    # print(prior(np.array([0.5, 0.5, 0.5, 0.5, 0.5])))
    print("ooooooooooooo")
    # settings
    settings = PolyChordSettings(nDims, nDerived)
    settings.file_root = filename + f"_{N}"
    if use_xmeans:
        settings.file_root += "_area"
    if repeat_num is not None:
        settings.file_root += f"_{repeat_num}"
    settings.nlive = 25 * nDims
    settings.do_clustering = True
    settings.read_resume = read_resume
    # settings.num_repeats = 5 * nDims
    if use_multinest:
        multihood = lambda theta: likelihood(theta)[0]
        solve(
            LogLikelihood=multihood,
            Prior=prior,
            n_dims=nDims,
            outputfiles_basename="multinest_chains/" + settings.file_root,
            resume=read_resume,
            verbose=True,
            n_live_points=25 * nDims,
        )
    else:
        # run PolyChord
        if use_xmeans:
            output = pypolychord.run_polychord(
                likelihood,
                nDims,
                nDerived,
                settings,
                prior,
                dumper,
                area_cluster,
            )
        else:
            output = pypolychord.run_polychord(
                likelihood,
                nDims,
                nDerived,
                settings,
                prior,
                dumper,
            )

    # | Create a paramnames file

    paramnames = []
    if adaptive:
        paramnames += [("N", "N")]

    if n_y_nodes > 1:
        paramnames += [("y0", "y_0")]
    for ii in range(n_x_nodes):
        paramnames += [(f"x{ii+1}", f"x_{ii+1}")]
        paramnames += [(f"y{ii+1}", f"y_{ii+1}")]
    paramnames += [(f"y{N-1}", f"y_{N-1}")]

    if use_multinest:
        paramnames_file("multinest_chains/" + settings.file_root, paramnames)
    else:
        output.make_paramnames_files(paramnames)

    return


if __name__ == "__main__":
    toy_sine("line", 4, False, use_xmeans=True)
    # toy_sine("line", 9, True, use_xmeans=True, adaptive=True)
    # toy_sine("line", 9, False, use_xmeans=True)
    # toy_sine("line", 9, False, use_xmeans=True, adaptive=True)
