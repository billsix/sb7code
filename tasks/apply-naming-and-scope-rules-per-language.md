# Apply the naming and scope rules, per language

**Completed:** 2026-12-23, by the agent in an overnight batch authorized by William
Emerison Six <billsix@gmail.com>. Created 2026-11-25 (William Emerison Six
<billsix@gmail.com>: "make a task in all of my repos for my projects in /mnt/sda1 to
apply them, per language").

**Source:** github.com/billsix/towersofhanoi
`tasks/apply-naming-and-scope-rules-per-language-across-repositories.md` (the fleet task
that wrote this one). The five rules (inline what is used once, two uses do not
automatically earn a name, declare at the point of use, nest a one-caller helper, shadow
on purpose) are in github.com/billsix/runClaudeInContainer `tasks/reference/`, each
language's standard.

## Scope

`python/`, the maintainer's port. Left out: all C and C++ (`src/`, `include/`, `lib/`,
`extern/`), the upstream book code; `tasks/adhoc/pipify-port/`, a finished one-shot
script; and `entrypoint/*.sh`, done in the fleet pass of 2026-11-26.

## What changed

Locals named once and read once, now written where they are read:

- `csflocking.py` `live_flock` (two functions), `prefixsum.py` `rng`,
  `tesssubdivmodes.py` `prog`, `cullindirect.py` `vp`.
- `sb7/ktx.py` `image_start`, with a comment saying what the offset skips.
- `cullindirect.py` `sub_count` moved down to the loop that reads it.

## What was left alone

- **Locals whose name mirrors the C++** (171 of 247 leads), and `proj`, `mv`, `view_pos`
  and the like, which are its `proj_matrix`, `mv_matrix`, `view_position`: the port
  keeps the C++'s shape so the two can be read side by side
  (`tasks/reference/python-port/c-to-python-rules.md`).
- **One-caller helpers at module level** (17): the KTX steps follow `sb7ktx.cpp`, and
  the GLSL fix-ups in `common.py` are named phases of `compile_shader`.
- **`sb7/window.py`:** the Red Book port has the same file; the two stay identical. So
  does `tools/check_local_annotations.py`, shared by three repositories.
- **Values computed once before a loop** (`n_subs`, `x_scale`), and the constants named
  for a colour or a clear depth (`ones_f`, `sky`).

## Verification

The repository's own image was not on the machine, and its build waited more than twenty
minutes for the lock the batch's builds shared, so **`make image`, `make check`,
`make type-check` and `make format` did not run**. Their commands ran in a throwaway
container of the `superbible4` image with `python/requirements.txt`, `setuptools` and
`ty` installed fresh, on the previous commit's `python/` and on this one:

- Import check: 77 of 77 demos, both. Annotation checker: passes, both.
- `ty` 1.5.0 (not pinned here): it reports 14 diagnostics in `sb7/` and 28 in the demos,
  the same counts before and after, so `make type-check` probably fails in a newly built
  image without this change too.
- `ruff check` and `ruff format --check` on `python/`: clean (the sandbox's ruff
  0.17.6).
- `csflocking`, `cullindirect`, `prefixsum`, `tesssubdivmodes` and `simpletexcoords`
  under Xvfb with software rendering and a fixed clock: the back buffer at the sixth
  frame is byte-identical before and after.
