[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD%203--Clause-orange.svg)](https://github.com/zhululai/auto-model-gen-sr/blob/master/LICENSE-CODE)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://github.com/zhululai/auto-model-gen-sr/blob/master/LICENSE-DATA)
![Python: 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)

# Automated Model Generation Through State Reconstruction and Policy Identification

This repository is created to share Python scripts, Arena models and event logs
for reproducing experimental results reported in our paper:

* L. Zhu, G. Lugaresi and A. Matta. **Automated Generation of Digital Models for
Production Lines Through State Reconstruction and Policy Identification**.
Submitted to *International Journal of Production Research*, 2026.

## Guide

The scripts are compatible with Python 3.10 and depend on `pandas`, `networkx`,
`pygraphviz`, `numpy`, `matplotlib`, `scipy` and `scipy-stubs`. Note that
`pygraphviz` may require manual installation (see instructions
[here](https://pygraphviz.github.io/documentation/stable/install.html)). Apart
from the above Python modules, it may be necessary to also install
[Graphviz](https://graphviz.org/download) (make sure that *Add Graphviz to the
system PATH* is checked in the case of Windows).

Once the runtime environment has been set up, you can try to execute

    python run_arena_example.py
    python run_lego_example.py

These scripts exemplify how to generate a graph model for the Arena and LEGO
instances. To evaluate graph models that we generated in the experiments,
execute

    python analyze_arena_results.py
    python analyze_lego_results.py

The following commands allow you to regenerate the graph model for each test
case:

    # instance: arena-serial, arena-parallel or arena-cyclic
    # queueing_policy: fifo, lifo or random
    # routing_policy: pattern, priority or jsq
    python run_arena_experiments.py <instance> <queueing_policy> <routing_policy>
    python run_lego_experiments.py

## License

All the code and data are released under the
[BSD 3-Clause](https://github.com/zhululai/auto-model-gen-sr/blob/master/LICENSE-CODE)
and
[CC BY 4.0](https://github.com/zhululai/auto-model-gen-sr/blob/master/LICENSE-DATA)
licenses respectively.
