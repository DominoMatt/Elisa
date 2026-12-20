# Elisa: notes for anyone working in this repo (agents included)

## Reading chat transcripts and logged turns

Applies when you read, label, score or write training data from
`FRANKENSTEIN/logs/*/session_*.txt`, `user_test.txt`, `user_train.txt` or
`crisis_flags.txt` (before 2026-12-19 they were written to `PROBE/logs/`).

- **A typed turn may not be meant for ELIZA.** In a test or training session the
  person is often talking to someone else too: a developer, or an AI agent that
  will read the transcript. Example (session 2026-12-17): "that last fix Claude
  did made this much more readable", "no i'm talk to an AI agent that will read
  this talk." These have no true ELIZA intent. Some turns also talk ABOUT the
  program ("the possible crisis system entry").
- **This is not always true, and you cannot tell from one line.** Read the turns
  before and after. A later turn can correct an earlier one: "get this is
  working good here" was a typo for "great", and the next turns said so.
- **So do not treat every line as a clean example of what a user says to
  ELIZA.** Do not turn such a line into a training example, a test label or a
  "model miss" without checking. A typo or an aside that trips a model is not a
  real failure of the model. If you are unsure, flag it in your report instead
  of labelling it.
- The ROADMAP (section 8, "Some training-session turns are addressed to a third
  party") has the full note. It is an observation, not a decision: an `aside`
  label is only an idea.

## Standing rules (from the project history)

- Layers are C89, standard library only. Layers 1 to 6 (`ELIZA/` to `ENCODER/`)
  each stand alone (copies of helpers, never a path into another layer).
- Layers 7 and up (`ROUTER/`, `PROBE/`, `GATE/`, `FRANKENSTEIN/`) share one copy of their common
  code, data and trained files in `shared/`. Only ROUTER trains and scores.
  Never copy a file from there into a layer; change it in `shared/` and run the
  tests of all four. No path into another layer.
- One heavy model in memory at a time; run model commands under
  `flock ../.model.lock`.
- `ROUTER/data_staged/` must never be committed.
