import sys
import os
import pandas
import json
import collections as cls
import msm_lib as msm

WIP_LIMITS = [7, 10, 13]
BASE_LENGTH = 1000
LOG_LENGTHS = [100, 1000, 10000]
NUMBER_OF_REPLICAS = 5
DISPLAY_NAMES = {"fifo": "FIFO", "lifo": "LIFO", "random": "Random",
                 "pattern": "Pattern", "priority": "Priority", "jsq": "JSQ"}


instance = "arena-serial"
if len(sys.argv) > 1:
    instance = sys.argv[1]
queueing_policy = "fifo"
if len(sys.argv) > 2:
    queueing_policy = sys.argv[2]
routing_policy = "pattern"
if len(sys.argv) > 3:
    routing_policy = sys.argv[3]
if instance == "arena-serial":
    policy = queueing_policy
else:
    policy = queueing_policy + "-" + routing_policy


# Truncate the event log for each test case
for limit in WIP_LIMITS:
    for length in LOG_LENGTHS:
        raw_length = BASE_LENGTH + length
        for replica in range(1, NUMBER_OF_REPLICAS + 1):
            case = f"wip{limit}-log{length}-{replica}"
            base_path = os.path.join(instance, policy, case, f"log{BASE_LENGTH}.csv")
            raw_path = os.path.join(instance, policy, case, f"log{raw_length}.csv")
            log_path = os.path.join(instance, policy, case, "log.csv")
            base_log = pandas.read_csv(base_path, dtype=str, na_filter=False)
            raw_log = pandas.read_csv(raw_path, dtype=str, na_filter=False)
            log = raw_log.drop(index=base_log.index)
            header = list(log.columns)
            header[-1] = ""
            log.to_csv(log_path, header=header, index=False)


# Create the config file for each test case
source_path = os.path.join(instance, "config.json")
with open(source_path, encoding="utf-8") as source_file:
    config = json.load(source_file, object_pairs_hook=lambda p: cls.OrderedDict(p))
    if instance == "arena-serial":
        config["version"] = DISPLAY_NAMES[queueing_policy]
    else:
        config["version"] = DISPLAY_NAMES[queueing_policy] + " - " + DISPLAY_NAMES[routing_policy]
    config["work_path"] = os.path.join(instance, policy)
    target_path = os.path.join(instance, policy, "config.json")
    with open(target_path, "w", encoding="utf-8") as target_file:
        json.dump(config, target_file, indent=4)

    for limit in WIP_LIMITS:
        for length in LOG_LENGTHS:
            for replica in range(1, NUMBER_OF_REPLICAS + 1):
                case = f"wip{limit}-log{length}-{replica}"
                config["work_path"] = os.path.join(instance, policy, case)
                target_path = os.path.join(instance, policy, case, "config.json")
                with open(target_path, "w", encoding="utf-8") as target_file:
                    json.dump(config, target_file, indent=4)


# Generate a graph model for each test case
for limit in WIP_LIMITS:
    for length in LOG_LENGTHS:
        for replica in range(1, NUMBER_OF_REPLICAS + 1):
            case = f"wip{limit}-log{length}-{replica}"
            config_path = os.path.join(instance, policy, case, "config.json")
            config = msm.load_config(config_path)
            log = msm.load_log(config)
            model = msm.generate_model(log, config)
            msm.save_model(model, config)
