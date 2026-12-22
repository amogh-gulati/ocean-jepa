# Brief: a language interface to the ocean emulator (exploration, 2026-12-16)

You are the **language-interface agent**. The user wants to ask an ocean emulator questions in plain language, e.g.
"what happens if it heats up more in the Indian Ocean?", using a Qwen model they say is in an RL folder somewhere under
`/scratch/ag11542/`. Work out whether this is sensible and what the smallest honest version looks like. Report to the
user, who will attach to this tmux session (`jepa-lang`). Start with a short plan.

## Goal, in order
1. Find the Qwen model (read-only): which one, size, format, tool-calling support, what it needs to run. If there are
   several candidates, ask the user which.
2. Suggested design to evaluate (a suggestion from the debug agent, not a decision): Qwen does NOT touch the latent. It
   turns the question into a structured experiment (region, forcing channel, size in W/m2, duration, start date); ordinary
   code runs control and perturbed rollouts; Qwen describes the computed numbers. Say if you see a better design.
3. First test whether the emulator can answer such a question at all: add a heat-flux anomaly over the Indian Ocean only,
   compare perturbed minus control. Checks: heat gained vs heat put in, where it goes, sign, and linearity in +/- dF.
   If this fails, say so; a fluent language layer over a wrong response is worse than nothing.
4. Only then propose a small demo. Ask the user before building more than that.

## Facts you need
- Campaign: `/scratch/ag11542/ocean/jepa/campaigns/jepa_v2split_2026-12-08/`. README.md = work log (read the last ~150
  lines). Debug brief with model table: `docs/DEBUG_BRIEF_latent_and_blur_2026-12-16.md`.
- Forcing has 3 channels per frame: 0 tauuo, 1 tauvo, 2 hfds (heat flux, normalized; physical = value * `flux_hfds_std`).
  The uniform version of this perturbation is in `scripts/train.py` `objective()`, the `heat_response` block.
- `results/J2R3_s15/best.pt` is the only JEPA here trained to respond to added heat (gain 0.92), and only for a UNIFORM
  flux change over the whole ocean. A regional change is untested. Other JEPAs do not keep the forced heat trend.
- Helpers to import read-only: `scripts/debug/dbg_common.py` (load, advance, X, FF, masks). Approximate basin masks are in
  `scripts/debug/a3_heat_probes.py` (copy the definition; that file is a script, importing it runs it).
- Limits to state in any answer: this is an ocean-only emulator with prescribed fluxes, so there is no atmosphere
  feedback (no monsoon or rainfall answer, and warm water does not lose extra heat). No perturbed OM4 run is known to us,
  so a regional response can be checked for consistency but not against truth.

## Rules (training jobs and a debug agent are active)
- Do not cancel, modify or submit any Slurm job. If you need a GPU, ask the user first.
- Do not edit existing files in `scripts/` or anything the debug agent owns (`scripts/debug/`, `results/debug/`). New code
  goes in `scripts/lang/`, outputs in `results/lang/`. Treat the RL folder as read-only; an RL job may be using it.
- The debug agent is using this node's 16 cores: use at most 4 threads (note `dbg_common.py` sets 16 on import; call
  `torch.set_num_threads(4)` after it) and do not load a large model on this node without asking.
- Python: `/scratch/ag11542/ocean/replay_buffer/Samudra/.venv/bin/python -I`.
- Append findings to the campaign README.md (append only), prefixed `(language agent)`, with numbers and paths. Separate
  what is measured from what is inferred.
