# %%
import numpy as np
import matplotlib.pyplot as plt
import anesthetic
from constants import wavelength, sigma_x, sigma_y
from data import get_data
from fgivenx import plot_contours
from linf import AdaptiveLinf, Linf

ax_scaling_kwargs = {"ylim": (-2.15, 2.15)}


repeat_num = 0
x_input = np.linspace(0, wavelength)


# # %%
# ## Vanilla
# for line_or_sine in ["line", "sine", "flat"]:
#     for x_errors in [False, True]:
#         xs, ys = get_data(line_or_sine, x_errors)
#         fig, axs = plt.subplots(
#             3,
#             3,
#             figsize=(14, 11),
#             sharex=True,
#             sharey=True,
#             gridspec_kw={"hspace": 0, "wspace": 0},
#         )
#         for i, ax in enumerate(axs.flatten()):
#             N = i + 1
#             num_x_nodes = max(0, N - 2)
#             num_y_nodes = N
#             params = [" "] * (num_x_nodes + num_y_nodes)
#             params[0] = "y0"
#             params[-1] = f"y{num_y_nodes-1}"
#             params[1:-1:2] = [f"x{ii+1}" for ii in range(num_x_nodes)]
#             params[2::2] = [f"y{ii+1}" for ii in range(num_x_nodes)]

#             print(params)

#             if x_errors:
#                 root = f"chains/{line_or_sine}_x_errors_{N}_{repeat_num}"
#             else:
#                 root = f"chains/{line_or_sine}_{N}_{repeat_num}"
#             print(root)
#             samples = anesthetic.NestedSamples(root=root)
#             # samples.plot_2d(anesthetic.make_2d_axes(params)[1])

#             cbar = plot_contours(
#                 Linf(0, 1),
#                 x_input,
#                 samples[params],
#                 weights=samples.weights,
#                 ax=ax,
#                 colors=plt.cm.Greens_r,
#             )
#             # ax.tick_params(bottom=True, top=True, left=True, right=True)
#             if 3 <= i < 6:
#                 ax.tick_params(which="major", top=True, bottom=True)
#                 ax.tick_params(which="minor", top=True, bottom=True)
#             elif i < 3:
#                 ax.tick_params(which="major", top=False, bottom=True)
#                 ax.tick_params(which="minor", top=False, bottom=True)
#             else:
#                 ax.tick_params(which="major", top=True, bottom=True)
#                 ax.tick_params(which="minor", top=True, bottom=True)
#             title = f"{i+1} node"
#             if i > 0:
#                 title += "s"
#             ax.text(
#                 0.5,
#                 0.9,
#                 title,
#                 horizontalalignment="center",
#                 verticalalignment="center",
#                 transform=ax.transAxes,
#                 fontsize="x-large",
#             )
#             if x_errors:
#                 ax.errorbar(
#                     xs,
#                     ys,
#                     label="data",
#                     xerr=sigma_x,
#                     yerr=sigma_y,
#                     linestyle="None",
#                     marker="+",
#                     linewidth=0.75,
#                     color="k",
#                 )
#             else:
#                 ax.errorbar(
#                     xs,
#                     ys,
#                     label="data",
#                     yerr=sigma_y,
#                     linestyle="None",
#                     marker="+",
#                     linewidth=0.75,
#                     color="k",
#                 )
#             # plt.setp(ax.get_xticklabels(), visible=True)
#             ax.set(**ax_scaling_kwargs)

#         cbar = fig.colorbar(
#             cbar, ticks=[0, 1, 2, 3], ax=axs.flatten(), location="right"
#         )
#         cbar.set_ticklabels(["", r"$1\sigma$", r"$2\sigma$", r"$3\sigma$"])
#         # fig.tight_layout()
#         fig.savefig("vanilla_100.eps")
#         plt.show()


# %%
## Adaptive

N = 9
num_x_nodes = N - 2
num_y_nodes = N
fig, axs = plt.subplots(
    3,
    2,
    figsize=(14, 11),
    # sharex=True,
    # sharey=True,
    gridspec_kw={"hspace": 0, "wspace": 0},
)
fig2, axs2 = plt.subplots(
    3,
    2,
    figsize=(10, 7),
    gridspec_kw={"hspace": 0, "wspace": 0},
)
axs = axs.T.flatten()
axs2 = axs2.T.flatten()
for ii, x_errors in enumerate([False, True]):
    for i, line_or_sine in enumerate(["sine", "line", "flat"]):
        # for i, line_or_sine in enumerate(["line"]):
        ax = axs[i + ii * 3]
        ax2 = axs2[i + ii * 3]
        xs, ys = get_data(line_or_sine, x_errors)
        if x_errors:
            root = f"chains/{line_or_sine}_adaptive_x_errors_{N}_{repeat_num}"
            title = line_or_sine + " with x errors"
        else:
            root = f"chains/{line_or_sine}_adaptive_{N}_{repeat_num}"
            title = line_or_sine
        print(root)
        samples = anesthetic.NestedSamples(root=root)

        for g, a in enumerate([ax, ax2]):
            a.text(
                0.5,
                0.9 if g == 0 else 0.85,
                title,
                horizontalalignment="center",
                verticalalignment="center",
                transform=a.transAxes,
                fontsize="x-large",
            )
        params = [" "] * (num_x_nodes + num_y_nodes)
        params[0] = "y0"
        params[-1] = f"y{num_y_nodes-1}"
        params[1:-1:2] = [f"x{ii+1}" for ii in range(num_x_nodes)]
        params[2::2] = [f"y{ii+1}" for ii in range(num_x_nodes)]
        params = ["N"] + params

        # logZs_adaptive = []
        # for g in np.arange(1, 10):
        #     split = samples[samples["N"] >= g]
        #     split = split[split["N"] < g + 1]
        #     split = split.recompute()
        #     logZs_adaptive.append(split.logZ())

        # print(line_or_sine)
        # print(logZs_adaptive)

        # ax2.hist(
        #     logZs_adaptive - max(logZs_adaptive),
        #     bins=np.arange(1, N + 2, 1),
        #     color="#52b355",
        #     edgecolor="black",
        # )
        samples["N"] = np.floor(samples["N"]) - 0.25
        samples.plot(
            ax2,
            "N",
            bins=np.arange(5 / 8, N + 1 / 8, 0.25),
            plot_type="hist",
            # color="#52b355",
            color="m",
            edgecolor="black",
            label="PolyChord",
        )
        print("multinest")
        multinest_root = "multinest_" + root
        multinest_samples = anesthetic.NestedSamples(root=multinest_root)
        multinest_samples["N"] = np.floor(multinest_samples["N"])
        multinest_samples.plot(
            ax2,
            "N",
            bins=np.arange(7 / 8, N + 3 / 8, 0.25),
            plot_type="hist",
            color="c",
            edgecolor="black",
            label="MultiNest",
        )

        if x_errors:
            xmeans_root = (
                f"chains/{line_or_sine}_adaptive_x_errors_{N}_xmeans_{repeat_num}"
            )
        else:
            xmeans_root = f"chains/{line_or_sine}_adaptive_{N}_xmeans_{repeat_num}"
        xmeans_samples = anesthetic.NestedSamples(root=xmeans_root)
        xmeans_samples["N"] = np.floor(xmeans_samples["N"]) + 0.25
        xmeans_samples.plot(
            ax2,
            "N",
            bins=np.arange(9 / 8, N + 5 / 8, 0.25),
            plot_type="hist",
            color="orange",
            edgecolor="black",
            label="PolyChord xmeans",
        )

        cbar = plot_contours(
            AdaptiveLinf(0, 1),
            x_input,
            multinest_samples[params],
            weights=multinest_samples.weights,
            ax=ax,
            colors=plt.cm.Greens_r,
        )

        if x_errors:
            ax.errorbar(
                xs,
                ys,
                label="data",
                xerr=sigma_x,
                yerr=sigma_y,
                linestyle="None",
                marker="+",
                linewidth=0.75,
                color="k",
            )
        else:
            ax.errorbar(
                xs,
                ys,
                label="data",
                yerr=sigma_y,
                linestyle="None",
                marker="+",
                linewidth=0.75,
                color="k",
            )
        for a in (ax, ax2):
            if i == 0:
                a.tick_params(which="major", top=False, bottom=True)
                a.tick_params(which="minor", top=False, bottom=True)
            else:
                a.tick_params(which="major", top=True, bottom=True)
                a.tick_params(which="minor", top=True, bottom=True)

        ax2.set(
            xlim=(0.5, 9.5),
            ylim=(0, 1.29),
            xticks=np.arange(1, 10, 1),
            yticks=np.arange(0, 1.2, 0.2),
        )

        if ii == 1:
            ax.set(xticks=np.arange(0.2, 1.2, 0.2), xlim=(0, 1))
        else:
            ax.set(xticks=np.arange(0.0, 1.0, 0.2), xlim=(0, 1))
        if i == 2:
            ax.set(ylim=(-0.249, 0.249))
            # if ii == 0:
            #     ax.set(xticks=())
        # else:
        #     ax.set(xticks=np.arange(0.2, 1.0, 0.2), xlim=(0, 1))
        else:
            ax.set(**ax_scaling_kwargs)
        for a in (ax, ax2):
            if ii == 1:
                a.yaxis.set_ticklabels([])
            # if i != 2:
            # a.xaxis.set_ticklabels([])
        # ax2.xaxis.set_ticklabels([1, 2, 3, 4, 5, 6, 7, 8, 9])
        ax2.patch.set_alpha(0.0)
        if i + ii * 3 == 5:
            ax2.legend(frameon=False, loc="center right")

# fig.suptitle("Multinest", fontsize="x-large")
# fig2.suptitle("Multinest", fontsize="x-large")

fig2.tight_layout()

fig.text(0.44, 0.08, "$x$", ha="center", fontsize="x-large")
fig.text(0.08, 0.5, "$y$", va="center", rotation="vertical", fontsize="x-large")
cbar = fig.colorbar(cbar, ticks=[0, 1, 2, 3], ax=axs.flatten(), location="right")
cbar.set_ticklabels(["", r"$1\sigma$", r"$2\sigma$", r"$3\sigma$"], fontsize="large")
fig.savefig("toysineadaptive.eps", dpi=1200, bbox_inches="tight")
fig.savefig("toysineadaptive.jpg", dpi=600, bbox_inches="tight")

fig2.text(0.515, -0.0, "$N$", ha="center", fontsize="x-large")
fig2.savefig("toysineN.eps", dpi=1200, bbox_inches="tight")
fig2.savefig("toysineN.jpg", dpi=600, bbox_inches="tight")
# %%
