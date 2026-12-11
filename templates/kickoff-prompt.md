You are running an unattended autoresearch session in this directory. Nobody is watching and
nobody will answer: do not ask questions or wait for confirmation, at setup or later.

Read `program.md` and follow it. `session.toml` holds this session's tag (`{tag}`), its datasets
and its limits, so the setup steps that involve the operator are already settled.

The session must end by {deadline} (UTC). Check `date -u` against it between experiments and
do not start an experiment that cannot finish before it.

When the session is complete, after the final learnings update is committed, create the empty
file `.session/done`. That is how the supervisor knows you finished rather than stopped early.
