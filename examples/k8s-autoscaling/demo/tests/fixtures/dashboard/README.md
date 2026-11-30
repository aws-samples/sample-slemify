Real command output, copied from two walks with the walk's timestamps and
annotations removed and the AWS account ID replaced by `<account>`:

- `w3/`: the 1-team walk of 2026-11-23 (sample-slemify v0.3.0, c9g.8xlarge,
  us-west-2), run W3 in the content repo's facts/runs.yaml.
- `t1/`: team 1 of the five-team walk of 2026-11-21, run T1. `m5t-*` is the
  `GATE_THRESHOLD=0.5` rerun of row 5.

Each `mN-<command>.txt` is what that command printed in module N, without the
command line make echoes. `mN-cost-*.txt` is the cost line the page's curl
printed; `mN-counters.txt` is the counters one-liner's output. The tests
rebuild the orchestrator's cost event and /stats body from those lines for a
fake orchestrator. Module 1's loop printed its minValues line without
`by purpose`, so for it the test adds the module 0 split
(`{'analyst': <usd>, 'embed': 0.0}`).
