# Gate 0 archive-parity failure

30 November 2026

[VERIFIED] The first AutoDL Gate 0 run used an RTX 4080 SUPER and stopped in the HERMES 4K archive-answer validator for sample 449, video ID 132, zero-based question index 2 (490 s). The transcript shows the worker exited nonzero and the parent propagated the failure.

[VERIFIED] The question asks what happens to the tomatoes that fell on the floor. The gold choice and archived HERMES 4K choice are C, “Puts them back in the shelf.” The archived FIFO 4K choice was B. The screenshot does not show the new HERMES choice. [Canonical archive](../../evidence/archives/HERMES_AutoDL_five_stage_evidence.zip)

[VERIFIED] The runner compares the profiling and lean replay choices before writing artifacts. It writes parity.csv and run.json before comparing those choices to the archive. The failing arm's artifacts are under /root/autodl-tmp/gate0_results/449/hermes4k. Under the frozen schedule, 21 preceding clip–arm validations had succeeded and the final clip's two Small arms were not reached. The failing arm's later schema checks did not run. [Runner](../../scripts/profile_streaming_gate0.py)

[HYPOTHESIS] Hardware or software differences and replay differences are possible explanations. The supplied screenshot cannot attribute the failure. Retrieve all five parity rows and the recorded run metadata first. Retain the original outputs and log. The frozen parity rule still applies and Gate 1 remains on hold.
