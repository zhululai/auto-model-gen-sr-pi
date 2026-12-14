import os
import matplotlib.pyplot as mpyplot
import msm_lib as msm
import numpy
import scipy

mpyplot.rcParams["pdf.fonttype"] = 42
mpyplot.rcParams["ps.fonttype"] = 42
mpyplot.rcParams["font.family"] = "serif"
mpyplot.rcParams["font.serif"] = ["Times"]
mpyplot.rcParams["font.size"] = 16
mpyplot.rcParams["text.usetex"] = True
mpyplot.rcParams["text.latex.preamble"] = r"\usepackage{amsmath,amssymb}"


INSTANCE = "lego-factory"
STATIONS = ["S1", "S2", "S3", "S4", "S5"]
TEST_CASES = ["asis", "low-cap", "high-cap", "low-wip", "high-wip", "priority", "jsq"]
TEST_CASE_NAMES = ["As-Is", "LBC", "HBC", "LWL", "HWL", "PrBR", "JSQR"]
FIGURES_FOLDER = "lego-figures"


# Read system throughputs predicted with nominal inputs
nominal_throughputs = [list() for _ in TEST_CASES]
for c in range(len(TEST_CASES)):
    nominal_output_path = os.path.join(INSTANCE, TEST_CASES[c], "nominal_output.txt")
    with open(nominal_output_path, encoding="utf-8") as nominal_output_file:
        for line in nominal_output_file.readlines():
            throughput = float(line.strip().split(",")[1])
            nominal_throughputs[c].append(throughput)


# Read system throughputs predicted with estimated inputs
estimated_throughputs = [list() for _ in TEST_CASES]
for c in range(len(TEST_CASES)):
    estimated_output_path = os.path.join(INSTANCE, TEST_CASES[c], "estimated_output.txt")
    with open(estimated_output_path, encoding="utf-8") as estimated_output_file:
        for line in estimated_output_file.readlines():
            throughput = float(line.strip().split(",")[1])
            estimated_throughputs[c].append(throughput)


# Calculate actual system throughputs from event logs
actual_throughputs = [0.0 for _ in TEST_CASES]
for c in range(len(TEST_CASES)):
    config_path = os.path.join(INSTANCE, "config.json")
    config = msm.load_config(config_path)
    config["data"]["path"] = os.path.join(TEST_CASES[c], "log.csv")
    log = msm.load_log(config)
    count = 0
    start_time = 0.0
    end_time = 0.0
    for e in range(len(log) - 1):
        event = log.loc[e]
        time = event["time"]
        station = event["station"]
        activity = event["activity"]
        if station == STATIONS[-1] and activity == "EXIT":
            count += 1
        if e == 0:
            start_time = time
        if e >= len(log) - 2:
            end_time = time
    if end_time > start_time:
        actual_throughputs[c] = count / (end_time - start_time) * 3600 * 24


# Draw predicted and actual system throughputs
groups = [[g * 2 + 1, 0, g * 2 + 2] for g in range((len(TEST_CASES) - 1) // 2)]
for g in range(len(groups)):
    group = groups[g]
    for i in range(len(group)):
        c = group[i]
        boxplot = mpyplot.boxplot([nominal_throughputs[c], estimated_throughputs[c]],
                                  positions=[i + 0.85, i + 1.15], widths=0.25,
                                  patch_artist=True, medianprops={"color": "black"})
        boxplot["boxes"][0].set_facecolor("tab:blue")
        boxplot["boxes"][1].set_facecolor("tab:orange")
        mpyplot.hlines(y=actual_throughputs[c], xmin=i + 0.5, xmax=i + 1.5,
                       color="tab:green", linestyle="--")
        mpyplot.axvline(x=i + 1.5, color="black")
    mpyplot.xlim([0.5, 3.5])
    mpyplot.xticks(ticks=[1, 2, 3], labels=[TEST_CASE_NAMES[c] for c in group])
    mpyplot.xlabel("Test Case")
    mpyplot.ylim([6000.0, 7600.0])
    mpyplot.yticks(ticks=[6000.0 + t * 200.0 for t in range(9)])
    mpyplot.ylabel("System Throughput (cps/d)")
    mpyplot.grid(visible=True, axis="y", linestyle=(0, (1, 5)))
    if g <= 0:
        legend = ["Pred. w/\nNom. Inputs", "Pred. w/\nEst. Inputs", "Actual"]
        mpyplot.legend(legend, ncol=3, framealpha=1, handlelength=1.2,
                       handletextpad=0.4, labelspacing=0.4, columnspacing=0.8)
    png_figure_name = "_".join([TEST_CASE_NAMES[c].lower().replace("-", "") for c in group]) + "_ths.png"
    png_figure_path = os.path.join(FIGURES_FOLDER, png_figure_name)
    mpyplot.savefig(png_figure_path, format="png", bbox_inches="tight")
    eps_figure_name = "_".join([TEST_CASE_NAMES[c].lower().replace("-", "") for c in group]) + "_ths.eps"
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


# Calculate average errors with nominal inputs
print("Average errors with nominal inputs (%)")
for c in range(len(TEST_CASES)):
    print(TEST_CASE_NAMES[c] + ": ", end="")
    nominal_errors = [0.0 for _ in nominal_throughputs[c]]
    for r in range(len(nominal_throughputs[c])):
        nominal_errors[r] = calculate_error(nominal_throughputs[c][r],
                                            actual_throughputs[c])
    nominal_errors = numpy.asarray(nominal_errors)
    mean = nominal_errors.mean()
    std = nominal_errors.std(ddof=1)
    hw = scipy.stats.t.ppf(0.975, df=len(nominal_errors) - 1) * std \
        / numpy.sqrt(len(nominal_errors))
    print(f"{round(mean * 100.0, 2):.2f} \u00B1 {round(hw * 100.0, 2):.2f}")
print()


# Print average errors with estimated inputs
print("Average errors with estimated inputs (%)")
for c in range(len(TEST_CASES)):
    print(TEST_CASE_NAMES[c] + ": ", end="")
    estimated_errors = [0.0 for _ in estimated_throughputs[c]]
    for r in range(len(estimated_throughputs[c])):
        estimated_errors[r] = calculate_error(estimated_throughputs[c][r],
                                              actual_throughputs[c])
    estimated_errors = numpy.asarray(estimated_errors)
    mean = estimated_errors.mean()
    std = estimated_errors.std(ddof=1)
    hw = scipy.stats.t.ppf(0.95, df=len(estimated_errors) - 1) * std \
        / numpy.sqrt(len(estimated_errors))
    print(f"{round(mean * 100.0, 2):.2f} \u00B1 {round(hw * 100.0, 2):.2f}")
