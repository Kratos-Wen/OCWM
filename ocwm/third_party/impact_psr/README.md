# Corrected IMPACT step evaluator

Step (procedure step recognition) evaluator of the IMPACT benchmark in its corrected form (Apache License 2.0, `LICENSE`):

* `psr_events.py`: completion events (a component reaching 1 is an installation, reaching 0 a removal; entering -1 is no
  event) and the precedence-graph helpers;
* `psr_metrics.py`: exact procedure order similarity under a prerequisite graph (unrestricted Damerau-Levenshtein);
* `evaluate_psr.py`: step matching, F1 and delay (excerpt of the evaluation script, imports made package-relative);
* `precedence_graph.json`: the dataset-level precedence graph (per direction and event source);
* `component_alias.json`, `component_names.json`: component names of the benchmark.

The two corrections relative to the released v1.1 evaluator are the direction of the step-order graph for disassembly
and the completion-based event definition (the released definition produced no step event for most disassembly
recordings).
