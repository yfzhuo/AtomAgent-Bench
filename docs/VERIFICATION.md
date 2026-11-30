# Verification

`tools/verify_release.py` checks the evaluated manifest, all archived input/reference/final CIF and trajectory hashes, model configurations, visual observations, and figure counts. `tools/recheck_final.py` reassesses saved outputs with the published scorer. Both are offline: they neither call model APIs nor execute archived model-generated code.

The current benchmark has 180 task instances, 1800 configurations and 1809 source-candidate logs; each configuration is counted once. Expected totals are 1156 initial successes, 451 repair-stage successes and 193 failures, with 1607 final successes and 3279 visual observations.

Download the Release and run `tools/prepare_data.py` before the canonical-data tests. `tests/` exercises the CLI, local mock HTTP transport, view conditions, feedback, repair transitions, scoring guards, and repeat initialization. `tools/check_delete_below.py` independently checks the published Delete Below reference implementation and boundary conventions.

The adopted position-error records and input-cluster statistics remain supplied with the analysis scripts. Position errors use the manuscript's adopted matcher measurements; a new scoring run must not silently replace them. Tolerance-sensitivity inputs are read from the Release, with generated detail/cache files kept locally.

Archive consistency and scorer correctness are not execution-isolation guarantees. `run_python` executes unrestricted Python in the host process and is not an OS sandbox. The published historical model configurations distinguish recorded information from parameters not recorded in the original logs.
