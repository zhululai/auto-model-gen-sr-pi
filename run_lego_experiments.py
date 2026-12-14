import os
import msm_lib as msm
import shutil
import subprocess


INSTANCE = "lego-factory"
STATIONS = ["S1", "S2", "S3", "S4", "S5"]
CONNECTIONS = [("S1", "S2"), ("S2", "S3"), ("S2", "S4"), ("S3", "S5"),
               ("S4", "S5"), ("S5", "S1")]
TEST_CASES = ["asis", "low-cap", "high-cap", "low-wip", "high-wip", "priority", "jsq"]
TEST_INPUTS = [
    {},
    {
        "capacities": [4, 4, 3, 3, 3],
        "initial_wips": [3, 3, 2, 2, 2]
    },
    {
        "capacities": [6, 6, 5, 5, 5],
        "initial_wips": [3, 3, 2, 2, 2]
    },
    {
        "initial_wips": [2, 2, 2, 1, 2]
    },
    {
        "initial_wips": [4, 3, 2, 3, 3]
    },
    {
        "routing_policy": {
            "type": "PRIORITY",
            "parameters": {"S3": 2, "S4": 1}
        },
        "initial_wips": [3, 2, 3, 2, 2]
    },
    {
        "routing_policy": {
            "type": "JSQ",
            "parameters": None
        },
        "initial_wips": [3, 3, 2, 2, 2]
    },
]
NOMINAL_INPUTS = {
    "capacities": [5, 5, 4, 4, 4],
    "processing_times": [
        "6.814+UNIF(2.0,3.0,SeedId)+(UNIF(0,1,SeedId)<0.2)*WEIB(12.0,1.5,SeedId)",
        "5.191+LOGN(6.496,4.711,SeedId)",
        "6.769+EXPO(14.0,SeedId)",
        "5.166+TRIA(14.0,18.0,22.0,SeedId)",
        "5.208+4.5+(UNIF(0,1,SeedId)<0.1)*WEIB(15.0,2.0,SeedId)"
    ],
    "routing_policy": {
        "type": "PATTERN",
        "parameters": ["S3", "S4"]
    },
    "transfer_times": ["4.721", "14.247", "14.531", "2.829", "3.966", "5.482"],
    "initial_wips": [3, 3, 2, 2, 2]
}
NUMBER_OF_ROUTING_PARAMETERS = 10


# Generate a graph model for the as-is case
config_path = os.path.join(INSTANCE, "config.json")
config = msm.load_config(config_path)
log = msm.load_log(config)
model = msm.generate_model(log, config)
msm.save_model(model, config)


# Create the nominal input file for each test case
for tc in range(len(TEST_CASES)):
    nominal_input_path = os.path.join(INSTANCE, TEST_CASES[tc], "nominal_input.txt")
    with open(nominal_input_path, "w", encoding="utf-8") as nominal_input_file:
        for s in range(len(STATIONS)):
            if "capacities" in TEST_INPUTS[tc].keys():
                capacity = TEST_INPUTS[tc]["capacities"][s]
            else:
                capacity = NOMINAL_INPUTS["capacities"][s]
            nominal_input_file.write(str(capacity) + "\n")

        for s in range(len(STATIONS)):
            processing_time = NOMINAL_INPUTS["processing_times"][s]
            nominal_input_file.write(str(processing_time) + "\n")

        if "routing_policy" in TEST_INPUTS[tc].keys():
            routing_policy = TEST_INPUTS[tc]["routing_policy"]
        else:
            routing_policy = NOMINAL_INPUTS["routing_policy"]
        routing_type = routing_policy["type"]
        if routing_type == "PATTERN":
            routing_parameters = routing_policy["parameters"]
        elif routing_type == "PRIORITY":
            routing_parameters = [item
                                  for pair in routing_policy["parameters"].items()
                                  for item in pair]
        elif routing_type == "JSQ":
            routing_parameters = list()
        else:
            raise RuntimeError("Unknown routing policy type: " + routing_type)
        nominal_input_file.write(routing_type + "\n")
        nominal_input_file.write(str(len(routing_parameters)) + "\n")
        for p in range(NUMBER_OF_ROUTING_PARAMETERS):
            if p < len(routing_parameters):
                parameter = routing_parameters[p]
                nominal_input_file.write(str(parameter) + "\n")
            else:
                nominal_input_file.write("None\n")

        for c in range(len(CONNECTIONS)):
            transfer_time = NOMINAL_INPUTS["transfer_times"][c]
            nominal_input_file.write(str(transfer_time) + "\n")

        for s in range(len(STATIONS)):
            if "initial_wips" in TEST_INPUTS[tc].keys():
                initial_wip = TEST_INPUTS[tc]["initial_wips"][s]
            else:
                initial_wip = NOMINAL_INPUTS["initial_wips"][s]
            nominal_input_file.write(str(initial_wip) + "\n")


# Run the Arena model with nominal inputs for each test case
for case in TEST_CASES:
    nominal_input_path = os.path.join(INSTANCE, case, "nominal_input.txt")
    input_path = os.path.join(INSTANCE, "input.txt")
    model_path = os.path.join(INSTANCE, "model.p")
    shutil.copy(nominal_input_path, input_path)
    code = subprocess.call("siman -B -Q " + model_path)
    if code != 0:
        raise RuntimeError("Simulation failed with code: " + str(code))
    output_path = os.path.join(INSTANCE, "output.txt")
    nominal_output_path = os.path.join(INSTANCE, case, "nominal_output.txt")
    shutil.move(output_path, nominal_output_path)
    os.remove(input_path)


# Create the estimated input file for each test case
for tc in range(len(TEST_CASES)):
    estimated_input_path = os.path.join(INSTANCE, TEST_CASES[tc], "estimated_input.txt")
    with open(estimated_input_path, "w", encoding="utf-8") as estimated_input_file:
        for s in range(len(STATIONS)):
            if "capacities" in TEST_INPUTS[tc].keys():
                capacity = TEST_INPUTS[tc]["capacities"][s]
            else:
                capacity = model.nodes[STATIONS[s]]["buffer_capacity"] \
                           + model.nodes[STATIONS[s]]["machine_capacity"]
            estimated_input_file.write(str(capacity) + "\n")

        for s in range(len(STATIONS)):
            processing_time_cdf = model.nodes[STATIONS[s]]["processing_time"]["cdf"]
            estimated_input_file.write("DISC(")
            for p in range(len(processing_time_cdf)):
                quantile = processing_time_cdf[p][0]
                probability = processing_time_cdf[p][1]
                estimated_input_file.write(f"{probability:.4f}".rstrip("0").rstrip(".") + ",")
                estimated_input_file.write(f"{quantile:.3f}".rstrip("0").rstrip(".") + ",")
            estimated_input_file.write("SeedId)\n")

        if "routing_policy" in TEST_INPUTS[tc].keys():
            routing_policy = TEST_INPUTS[tc]["routing_policy"]
        else:
            routing_policy = model.nodes[STATIONS[1]]["routing_policy"]
        routing_type = routing_policy["type"]
        if routing_type == "PATTERN":
            routing_parameters = routing_policy["parameters"]
        elif routing_type == "PRIORITY":
            routing_parameters = [item
                                  for pair in routing_policy["parameters"].items()
                                  for item in pair]
        elif routing_type == "JSQ":
            routing_parameters = []
        else:
            raise RuntimeError("Unknown routing policy type: " + routing_type)
        estimated_input_file.write(routing_type + "\n")
        estimated_input_file.write(str(len(routing_parameters)) + "\n")
        for p in range(NUMBER_OF_ROUTING_PARAMETERS):
            if p < len(routing_parameters):
                parameter = routing_parameters[p]
                estimated_input_file.write(str(parameter) + "\n")
            else:
                estimated_input_file.write("None\n")

        for c in range(len(CONNECTIONS)):
            transfer_time_cdf = model.edges[CONNECTIONS[c]]["transfer_time"]["cdf"]
            estimated_input_file.write("DISC(")
            for p in range(len(transfer_time_cdf)):
                quantile = transfer_time_cdf[p][0]
                probability = transfer_time_cdf[p][1]
                estimated_input_file.write(f"{probability:.4f}".rstrip("0").rstrip(".") + ",")
                estimated_input_file.write(f"{quantile:.3f}".rstrip("0").rstrip(".") + ",")
            estimated_input_file.write("SeedId)\n")

        for s in range(len(STATIONS)):
            if "initial_wips" in TEST_INPUTS[tc].keys():
                initial_wip = TEST_INPUTS[tc]["initial_wips"][s]
            else:
                initial_wip = log.at[-1, "dense_state"][STATIONS[s]]["B"] \
                              + log.at[-1, "dense_state"][STATIONS[s]]["M"]
            estimated_input_file.write(str(initial_wip) + "\n")


# Run the Arena model with estimated inputs for each test case
for case in TEST_CASES:
    estimated_input_path = os.path.join(INSTANCE, case, "estimated_input.txt")
    input_path = os.path.join(INSTANCE, "input.txt")
    model_path = os.path.join(INSTANCE, "model.p")
    shutil.copy(estimated_input_path, input_path)
    code = subprocess.call("siman -B -Q " + model_path)
    if code != 0:
        raise RuntimeError("Simulation failed with code: " + str(code))
    output_path = os.path.join(INSTANCE, "output.txt")
    estimated_output_path = os.path.join(INSTANCE, case, "estimated_output.txt")
    shutil.move(output_path, estimated_output_path)
    os.remove(input_path)
