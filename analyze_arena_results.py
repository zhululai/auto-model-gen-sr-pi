import os
import msm_lib as msm
import matplotlib.pyplot as mpyplot
import math

mpyplot.rcParams["pdf.fonttype"] = 42
mpyplot.rcParams["ps.fonttype"] = 42
mpyplot.rcParams["font.family"] = "serif"
mpyplot.rcParams["font.serif"] = ["Times"]
mpyplot.rcParams["font.size"] = 16
mpyplot.rcParams["text.usetex"] = True
mpyplot.rcParams["text.latex.preamble"] = r"\usepackage{amsmath,amssymb}"


ARENA_INSTANCES = ["arena-serial", "arena-parallel", "arena-cyclic"]
QUEUEING_POLICIES = ["fifo", "lifo", "random"]
ROUTING_POLICIES = ["pattern", "priority", "jsq"]
WIP_LIMITS = [7, 10, 13]
LOG_LENGTHS = [100, 1000, 10000]
NUMBER_OF_REPLICAS = 5
FIGURES_FOLDER = "arena-figures"


# Calculate average times spent on model generation
average_times = dict()
for instance in ARENA_INSTANCES:
    average_times[instance] = dict()
    for length in LOG_LENGTHS:
        average_times[instance][length] = 0.0
        count = 0
        for queueing_policy in QUEUEING_POLICIES:
            for routing_policy in ROUTING_POLICIES:
                if instance == "arena-serial":
                    policy = queueing_policy
                else:
                    policy = queueing_policy + "-" + routing_policy
                for limit in WIP_LIMITS:
                    for replica in range(1, NUMBER_OF_REPLICAS + 1):
                        case = f"wip{limit}-log{length}-{replica}"
                        config_path = os.path.join(instance, policy, case, "config.json")
                        config = msm.load_config(config_path)
                        model = msm.load_model(config)
                        average_times[instance][length] += model.graph["time_spent"]
                        count += 1
                if instance == "arena-serial":
                    break
        average_times[instance][length] /= count


# Draw average times spent on model generation
x_ticks = [(i + 1) for i in range(len(ARENA_INSTANCES))]
x_labels = [instance[instance.find("-") + 1:].title() for instance in ARENA_INSTANCES]
mpyplot.xticks(ticks=x_ticks, labels=x_labels)
mpyplot.xlabel(r"System Instance")
mpyplot.ylim([1.0, 100000.0])
mpyplot.ylabel(r"Average Time Spent (s)")
mpyplot.grid(visible=True, axis="y", linestyle=(0, (1, 5)))
width = 1 / (len(LOG_LENGTHS) + 1)
for l in range(len(LOG_LENGTHS)):
    length = LOG_LENGTHS[l]
    x = [tick - (len(LOG_LENGTHS) - 1) * (width / 2) + l * width for tick in x_ticks]
    y = [average_times[instance][length] for instance in ARENA_INSTANCES]
    bc = mpyplot.bar(x, y, width=width, log=True)
    mpyplot.bar_label(bc, fmt=r"$%.1f$", padding=2.5,
                      bbox=dict(edgecolor="none", facecolor="white", pad=0.0))
legend = [r"$10^{" + str(round(math.log10(length))) + "}$" for length in LOG_LENGTHS]
mpyplot.legend(legend, title="Log Length (cps)", ncols=len(ARENA_INSTANCES),
               framealpha=1.0, handlelength=1.2, handletextpad=0.4,
               labelspacing=0.4, columnspacing=0.8)
for i in range(len(ARENA_INSTANCES)):
    instance = ARENA_INSTANCES[i]
    tick = x_ticks[i]
    x = [tick - (len(LOG_LENGTHS) - 1) * (width / 2) + l * width for l in range(len(LOG_LENGTHS))]
    y = [average_times[instance][length] for length in LOG_LENGTHS]
    mpyplot.plot(x, y, color="black", linestyle="--", marker=".", markersize=8.0)
png_figure_name = "times_spent.png"
png_figure_path = os.path.join(FIGURES_FOLDER, png_figure_name)
mpyplot.savefig(png_figure_path, format="png", bbox_inches="tight")
eps_figure_name = "times_spent.eps"
eps_figure_path = os.path.join(FIGURES_FOLDER, eps_figure_name)
mpyplot.savefig(eps_figure_path, format="eps", bbox_inches="tight")
mpyplot.show(block=True)
mpyplot.clf()


def calculate_error(estimate, reference):
    """Calculate the absolute relative error of an estimate.

    Args:
        estimate (int | float): Estimate.
        reference (int | float): Reference.

    Returns:
        float: Absolute relative error.
    """
    if reference <= 0:
        if estimate <= 0:
            error = 0.0
        else:
            error = float("inf")
    else:
        error = abs((estimate - reference) / reference)
    return error


# Calculate average maximum errors in property determination
average_errors = dict()
for instance in ARENA_INSTANCES:
    average_errors[instance] = dict()
    for limit in WIP_LIMITS:
        average_errors[instance][limit] = dict()
        for length in LOG_LENGTHS:
            average_errors[instance][limit][length] = dict()
            average_errors[instance][limit][length]["buffer_capacity"] = 0.0
            average_errors[instance][limit][length]["machine_capacity"] = 0.0
            average_errors[instance][limit][length]["processing_time"] = dict()
            average_errors[instance][limit][length]["processing_time"]["mean"] = 0.0
            average_errors[instance][limit][length]["processing_time"]["std"] = 0.0
            average_errors[instance][limit][length]["queueing_policy"] = 0.0
            average_errors[instance][limit][length]["routing_policy"] = 0.0
            average_errors[instance][limit][length]["transfer_time"] = dict()
            average_errors[instance][limit][length]["transfer_time"]["mean"] = 0.0
            average_errors[instance][limit][length]["transfer_time"]["std"] = 0.0
            average_errors[instance][limit][length]["wip_limit"] = 0.0
            count = 0

            for queueing_policy in QUEUEING_POLICIES:
                for routing_policy in ROUTING_POLICIES:
                    if instance == "arena-serial":
                        policy = queueing_policy
                    else:
                        policy = queueing_policy + "-" + routing_policy
                    config_path = os.path.join(instance, policy, "config.json")
                    config = msm.load_config(config_path)
                    config["model"]["path"] = "truth.json"
                    truth = msm.load_model(config)

                    for replica in range(1, NUMBER_OF_REPLICAS + 1):
                        case = f"wip{limit}-log{length}-{replica}"
                        config_path = os.path.join(instance, policy, case, "config.json")
                        config = msm.load_config(config_path)
                        model = msm.load_model(config)

                        errors = dict()
                        errors["buffer_capacity"] = 0.0
                        errors["machine_capacity"] = 0.0
                        errors["processing_time"] = dict()
                        errors["processing_time"]["mean"] = 0.0
                        errors["processing_time"]["std"] = 0.0
                        errors["queueing_policy"] = 0.0
                        errors["routing_policy"] = 0.0
                        for station in model.nodes.keys():
                            buffer_capacity_error = calculate_error(model.nodes[station]["buffer_capacity"],
                                                                    truth.nodes[station]["buffer_capacity"])
                            errors["buffer_capacity"] = max(buffer_capacity_error, errors["buffer_capacity"])
                            machine_capacity_error = calculate_error(model.nodes[station]["machine_capacity"],
                                                                     truth.nodes[station]["machine_capacity"])
                            errors["machine_capacity"] = max(machine_capacity_error, errors["machine_capacity"])
                            processing_time_mean_error = calculate_error(model.nodes[station]["processing_time"]["mean"],
                                                                         truth.nodes[station]["processing_time"]["mean"])
                            errors["processing_time"]["mean"] = max(processing_time_mean_error,
                                                                    errors["processing_time"]["mean"])
                            processing_time_std_error = calculate_error(model.nodes[station]["processing_time"]["std"],
                                                                        truth.nodes[station]["processing_time"]["std"])
                            errors["processing_time"]["std"] = max(processing_time_std_error,
                                                                   errors["processing_time"]["std"])
                            queueing_policy_error = float(model.nodes[station]["queueing_policy"]
                                                          != truth.nodes[station]["queueing_policy"])
                            errors["queueing_policy"] = max(queueing_policy_error, errors["queueing_policy"])
                            routing_policy_error = float(model.nodes[station]["routing_policy"]
                                                         != truth.nodes[station]["routing_policy"])
                            if routing_policy_error >= 1.0:
                                model_routing_type = model.nodes[station]["routing_policy"]["type"]
                                truth_routing_type = truth.nodes[station]["routing_policy"]["type"]
                                model_routing_pattern = model.nodes[station]["routing_policy"]["parameters"]
                                truth_routing_pattern = truth.nodes[station]["routing_policy"]["parameters"]
                                if model_routing_type == "PATTERN" and truth_routing_type == "PATTERN" \
                                        and len(model_routing_pattern) == len(truth_routing_pattern):
                                    for s in range(1, len(model_routing_pattern)):
                                        if model_routing_pattern[s:] + model_routing_pattern[0:s] \
                                                == truth_routing_pattern:
                                            routing_policy_error = 0.0
                                            break
                            errors["routing_policy"] = max(routing_policy_error, errors["routing_policy"])

                        errors["transfer_time"] = dict()
                        errors["transfer_time"]["mean"] = 0.0
                        errors["transfer_time"]["std"] = 0.0
                        for connection in model.edges.keys():
                            transfer_time_mean_error = calculate_error(model.edges[connection]["transfer_time"]["mean"],
                                                                       truth.edges[connection]["transfer_time"]["mean"])
                            errors["transfer_time"]["mean"] = max(transfer_time_mean_error,
                                                                  errors["transfer_time"]["mean"])
                            transfer_time_std_error = calculate_error(model.edges[connection]["transfer_time"]["std"],
                                                                      truth.edges[connection]["transfer_time"]["std"])
                            errors["transfer_time"]["std"] = max(transfer_time_std_error,
                                                                 errors["transfer_time"]["std"])

                        errors["wip_limit"] = calculate_error(model.graph["wip_limits"][0], limit)

                        average_errors[instance][limit][length]["buffer_capacity"] += errors["buffer_capacity"]
                        average_errors[instance][limit][length]["machine_capacity"] += errors["machine_capacity"]
                        average_errors[instance][limit][length]["processing_time"]["mean"] += errors["processing_time"]["mean"]
                        average_errors[instance][limit][length]["processing_time"]["std"] += errors["processing_time"]["std"]
                        average_errors[instance][limit][length]["queueing_policy"] += errors["queueing_policy"]
                        average_errors[instance][limit][length]["routing_policy"] += errors["routing_policy"]
                        average_errors[instance][limit][length]["transfer_time"]["mean"] += errors["transfer_time"]["mean"]
                        average_errors[instance][limit][length]["transfer_time"]["std"] += errors["transfer_time"]["std"]
                        average_errors[instance][limit][length]["wip_limit"] += errors["wip_limit"]
                        count += 1

                    if instance == "arena-serial":
                        break

                average_errors[instance][limit][length]["buffer_capacity"] /= count
                average_errors[instance][limit][length]["machine_capacity"] /= count
                average_errors[instance][limit][length]["processing_time"]["mean"] /= count
                average_errors[instance][limit][length]["processing_time"]["std"] /= count
                average_errors[instance][limit][length]["queueing_policy"] /= count
                average_errors[instance][limit][length]["routing_policy"] /= count
                average_errors[instance][limit][length]["transfer_time"]["mean"] /= count
                average_errors[instance][limit][length]["transfer_time"]["std"] /= count
                average_errors[instance][limit][length]["wip_limit"] /= count


# Draw average maximum errors in property determination
has_legend = False
for instance in ARENA_INSTANCES:
    for limit in WIP_LIMITS:
        mpyplot.xlim([LOG_LENGTHS[0], LOG_LENGTHS[-1]])
        mpyplot.xscale("symlog")
        mpyplot.xlabel(r"Log Length (cps)")
        mpyplot.ylim([10.0, 40.0])
        mpyplot.yticks(ticks=[t * 10.0 for t in range(5)])
        mpyplot.ylabel(r"Average Maximum Error (\%)")
        mpyplot.grid(visible=True, linestyle=(0, (1, 5)))
        mpyplot.plot(LOG_LENGTHS,
                     [average_errors[instance][limit][length]["buffer_capacity"] * 100.0 for length in LOG_LENGTHS],
                     clip_on=False, marker="o", markersize=8.0, zorder=3)
        mpyplot.plot(LOG_LENGTHS,
                     [average_errors[instance][limit][length]["machine_capacity"] * 100.0 for length in LOG_LENGTHS],
                     clip_on=False, marker="s", markersize=8.0, zorder=3)
        mpyplot.plot(LOG_LENGTHS,
                     [average_errors[instance][limit][length]["processing_time"]["mean"] * 100.0 for length in LOG_LENGTHS],
                     clip_on=False, marker="^", markersize=8.0, zorder=3)
        mpyplot.plot(LOG_LENGTHS,
                     [average_errors[instance][limit][length]["processing_time"]["std"] * 100.0 for length in LOG_LENGTHS],
                     clip_on=False, marker="D", markersize=8.0, zorder=3)
        mpyplot.plot(LOG_LENGTHS,
                     [average_errors[instance][limit][length]["queueing_policy"] * 100.0 for length in LOG_LENGTHS],
                     clip_on=False, marker="v", markersize=8.0, zorder=3)
        mpyplot.plot(LOG_LENGTHS,
                     [average_errors[instance][limit][length]["routing_policy"] * 100.0 for length in LOG_LENGTHS],
                     clip_on=False, marker="P", markersize=8.0, zorder=3)
        mpyplot.plot(LOG_LENGTHS,
                     [average_errors[instance][limit][length]["transfer_time"]["mean"] * 100.0 for length in LOG_LENGTHS],
                     clip_on=False, marker="X", markersize=8.0, zorder=3)
        mpyplot.plot(LOG_LENGTHS,
                     [average_errors[instance][limit][length]["transfer_time"]["std"] * 100.0 for length in LOG_LENGTHS],
                     clip_on=False, marker="*", markersize=8.0, zorder=3)
        mpyplot.plot(LOG_LENGTHS,
                     [average_errors[instance][limit][length]["wip_limit"] * 100.0 for length in LOG_LENGTHS],
                     clip_on=False, marker="h", markersize=8.0, zorder=3)
        if not has_legend:
            legend = [r"$B_{s}$", r"$M_{s}$", r"$\mathbb{E}(P_{s})$",
                      r"$\text{SD}(P_{s})$", r"$Q_{s}$", r"$R_{s}$",
                      r"$\mathbb{E}(T_{s,s'})$", r"$\text{SD}(T_{s,s'})$",
                      r"$W$"]
            mpyplot.legend(legend, title="Property", ncols=2, framealpha=1.0,
                           handlelength=1.2, handletextpad=0.4,
                           labelspacing=0.4, columnspacing=0.8)
            has_legend = True
        png_figure_name = instance[instance.find("-") + 1:] + "_wip" + str(limit) + "_errors.png"
        png_figure_path = os.path.join(FIGURES_FOLDER, png_figure_name)
        mpyplot.savefig(png_figure_path, format="png", bbox_inches="tight")
        eps_figure_name = instance[instance.find("-") + 1:] + "_wip" + str(limit) + "_errors.eps"
        eps_figure_path = os.path.join(FIGURES_FOLDER, eps_figure_name)
        mpyplot.savefig(eps_figure_path, format="eps", bbox_inches="tight")
        mpyplot.show(block=True)
        mpyplot.clf()
