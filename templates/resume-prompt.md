This unattended autoresearch session (tag `{tag}`) stopped before it was finished and is being
resumed. Nobody is watching: do not ask questions or wait for confirmation.

Re-read `program.md` and `session.toml`, then work out where the session stopped from
`git status`, `git log --oneline`, the results files in `results/` and the plan in `plans/`. If
an experiment was in flight, finish recording it if `run.log` holds its result, otherwise restore
`train.py` from the current best commit and log it as a crash. Then carry on with the loop.

The session must end by {deadline} (UTC). When it is complete, after the final learnings update
is committed, create the empty file `.session/done`.
