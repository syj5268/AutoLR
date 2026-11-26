# Running AutoLR on your own formulation

AutoLR needs three things from you:

1. **the MILP as a JuMP model builder** (`model.jl`), written with a few naming conventions;
2. **instance data** as `.npz` files, read by a loader in `model.jl`;
3. a split of the instances into **medium** ones to design on and **hard** ones to test on.

Everything else — the LR engine, Dual AUC, both agents, Phase 2 selection — is
shared with the paper's benchmarks. You also need what the
[installation](../README.md#installation) lists (Julia, a Gurobi license) and,
for the LLM steps, an [API key](#api-keys).

**Contents:** [The short version](#the-short-version) ·
[Walkthrough](#walkthrough) (steps 1–9) · Reference:
[study folders](#study-folders), [choosing the LLM](#choosing-the-llm),
[benchmarks outside the repository](#benchmarks-outside-the-repository),
[scoring a relaxation](#score-a-relaxation-no-llm), [API keys](#api-keys),
[when results look wrong](#when-results-look-wrong)

## The short version

```bash
python tools/new_benchmark.py my_problem --generate      # 1. a working example to edit
#                                                          2. write model.jl
#                                                          3. write the generator, make instances
python tools/check_benchmark.py my_problem               # 4. check the conventions
python tools/autolr.py estimate my_problem               # 5. runs and API cost of each phase
python tools/autolr.py phase1 my_problem                 # 6. relaxation search
python tools/autolr.py phase2 my_problem --write         # 7. select z*
python tools/autolr.py phase3 my_problem                 # 8. generate the primal heuristic P*
python tools/autolr.py apply my_problem x.npz --program <P*>   # 9. use it on a new instance
```

`python tools/autolr.py all my_problem` runs steps 6–8 in one go (it implies
`phase2 --write`).

What the steps cost with the paper's settings (3 medium + 3 hard instances,
m constraint families); `estimate` prints the figures for your benchmark:

| Step | Work | API cost |
|---|---|---|
| 4. check | model checks | — |
| 6. Phase 1 | 9 runs × up to 2m LR evaluations of 120 s, plus a 120 s Gurobi reference per instance | ~\$0.64 per run (\$0.31 at m = 5 to \$1.52 at m = 22) |
| 7. Phase 2 | nothing when a mask has a majority, else up to 9 final masks × 3 instances of LR | — |
| 8. Phase 3 | one program generation, LR captures and hard-instance replays | ~\$7 per program |

**`--quick` for a first look.** `--quick` (= `--reps 1 --trial-sec 30
--search-budget 4`) runs one replicate with 30 s trials and 4 search steps. It
makes Phases 1 and 2 cheap (under \$1 on the example). It does **not** make
Phase 3 cheap: Phase 3 still generates one full program, about \$7 (`--quick`
only shortens its LR captures from 120 s to 30 s). So a
cheap first pass is

```bash
python tools/autolr.py phase1 my_problem --quick
python tools/autolr.py phase2 my_problem --quick
```

and `all --quick` costs about as much as one Phase 3 run. Repeat `--quick` on
every later command of the same study (see [Study folders](#study-folders)).

## Walkthrough

### 1. Create the benchmark folder

```bash
python tools/new_benchmark.py my_problem [--name "My problem"] [--generate]
```

creates `benchmarks/custom/my_problem/` from
[`templates/benchmark/`](../templates/benchmark/): a complete capacitated
facility location example with three constraint families (`demand`,
`capacity`, `open_serve`) that passes every check. `--generate` also writes its
instances, so you can run the pipeline once before you replace anything. They
are smoke-test sizes (Gurobi solves them in seconds): use them with `--quick`,
then replace them.

- **Where.** `benchmarks/custom/` is git-ignored. To keep the benchmark in a
  folder or repository of your own, add `--dir ~/my_benchmarks` (see
  [Benchmarks outside the repository](#benchmarks-outside-the-repository)).
  `--split NAME` uses `benchmarks/NAME/` instead of `custom/`.
- **The id** (`my_problem`) must start with a lower-case letter and use only
  lower-case letters, digits and `_` (never `__`). It becomes part of the Julia
  function names and of every result path.
- **Letter case.** An id that matches an existing benchmark's id, label or
  folder name up to letter case (`p01` next to P01) is refused: their result
  folders would collide on case-insensitive file systems.

The new folder:

```
my_problem/
  model.jl                 npz loader + JuMP builder (step 2)
  generator/generate.py    instance generator (step 3)
  instances/{medium,hard}/ the instances
  benchmark.json           id, name, objective sense, relaxations, optional instance lists
  lr_config.json           one LR run: julia -t auto lr_engine/run_lr.jl <folder>/lr_config.json
  expert_relaxation.json   an optional relaxation you already know (end of step 2)
  README.md                describe your problem here
```

### 2. Write `model.jl`

`model.jl` is read twice: Julia builds the model from it, and **the LLM reads
its source text**. Stage 1 of Phase 1 shows the LLM the objective and, for
every constraint family, the constraint expression and its `for` header,
transcribed verbatim from this file (`relaxation_design/llm/common.py`,
`extract_constraint_algebra`).

```julia
using NPZ

function load_my_problem_npz(path::String)::Dict{String, Any}
    raw = npzread(path)
    # convert arrays to the sets/parameters the builder needs
    return Dict{String, Any}("I" => collect(1:Int(raw["n"])), "c" => Float64.(raw["c"]), ...)
end

function build_my_problem_model(data::Dict{String, Any}; name_constraints::Bool=true, optimizer=nothing)
    model = optimizer === nothing ? Model() : Model(optimizer)
    x = @variable(model, [i in I, j in J], Bin, base_name = name_constraints ? "x" : "")
    @objective(model, Min, sum(c[i, j] * x[i, j] for i in I for j in J))

    assign_refs = Any[]
    for j in J
        cname = name_constraints ? "assign_$(j)" : ""
        ref = @constraint(model, sum(x[i, j] for i in I) == 1, base_name = cname)
        push!(assign_refs, ref)
    end
    # ... one block like this per constraint family ...

    groups = Dict{Symbol, Vector{Any}}(:assign => assign_refs, ...)
    return model, groups
end

register_benchmark!("my_problem", load_my_problem_npz, build_my_problem_model)
```

**The rules** (step 4 checks rules 1–6):

1. **Names carry the id.** Name the two functions `load_<id>_npz` and
   `build_<id>_model`, end the file with `register_benchmark!("<id>", ...)`, and
   prefix helper functions and globals with the id too.
2. **One name prefix per constraint family.** Name every row through
   `base_name` with a prefix plus its indices, `"<prefix>_$(i)_$(j)"`, and put
   each family's rows into one key of `groups`. For a new model, use the key as
   the prefix (`demand_$(j)` in `:demand`).
3. **`@constraint` inside a `for` loop** over the family's index sets, with the
   name assigned on the line just above (or inline). A single-row constraint
   goes outside any loop. No JuMP container syntax
   (`@constraint(model, demand[j in J], ...)`).
4. **Keys and prefixes whose last `_` part is not index-like**: `demand`,
   `flow_balance`, `c3` — not `cap_t1`.
5. **Bounds and integrality on `@variable`; every constraint in a group.**
6. **`"sense"` in `benchmark.json` matches the objective** (`Min` or `Max`).
7. **Meaningful set and parameter names**: `d[j]`, `s[i]`, `sum(... for j in J)`.
8. **Comments, if any, say what a constraint means** — never which ones to
   relax, and never call one "complicating", "linking" or "easy/hard".

Why each rule matters:

| Rule | Why |
|---|---|
| 1 | Every `model.jl` — under `benchmarks/` and in `AUTOLR_BENCHMARK_PATH` — is included into one Julia session ([`benchmarks/registry.jl`](../benchmarks/registry.jl)), where a second definition of a name replaces the first; the registry finds the model by id. `register_benchmark!` refuses a loader or builder already registered under another id (neither benchmark can then be built, and the error names both), and `check_benchmark.py` reports a loader or builder that another `model.jl` also defines or registers, or whose name lacks the id. Clashes of helper functions and globals are not detected. |
| 2 | AutoLR searches over **constraint families**: all rows that share a name prefix (`family_of` strips trailing index tokens, `capacity_3_7` → `capacity`). The **group key** tells the LR engine which rows to dualize. Key and prefix may differ — P04's key `c3` holds the rows `capacity_<m>_<t>`, i.e. family `capacity` — as long as every family has a group (or several) holding only its rows, so that any set of families maps onto group keys. An extra key that combines whole families, like P01's `c6` = `c6_init` + `c6_term`, is fine. |
| 3 | This is what the LLM reads: the expression and the `for` header. A family without a parsable relation is shown only as a row count, and Stage 1 refuses to prompt for it. Container syntax names rows `demand[1]`, `demand[2]`, ..., so every row would become a family of its own. |
| 4 | `cap_t1_5` would be read as family `cap` with indices `t1`, `5`. |
| 5 | Unnamed or ungrouped rows are outside the search space. |
| 6 | Dual AUC normalizes the bound by the reference objective with the right orientation. |
| 7 | The LLM reasons from the algebra: `d[j] * x[i, j] <= s[i] * y[i]` tells it more than `a[k] * v[k] <= b`. |
| 8 | Comments are optional (the paper's 20 `model.jl` files have none). Stage 1 reads the parsed relations (a comment inside a multi-line expression is part of it); the Stage 2 agent reads the whole `model.jl`, comments and docstrings included. Text such as "relax target", "LR target" or "Lagrangian relax" is cut out before any LLM reads the file, together with the lines around it, which can include constraint code; if it cannot be cut out cleanly, the pipeline refuses the file. |

**Group keys and family names.**

- You give relaxations as group keys: in `benchmark.json` (`relaxations.expert`,
  `relaxations.autolr`) and in LR configs (`relaxation.families.names`).
- `check_benchmark.py --relax`, `apply --relaxation` and `score --relaxation`
  take group keys or family names, mixed.
- `check_benchmark.py` lists the group keys with their row counts and, where
  they differ, their families.
- Phase 1 reports masks as family names (Stage 1) or as `family_000k` ids
  (Stage 2), Phase 2's `finals_<id>.json` as family names, and `zstar.json` as
  both (`families`, `groups`); `phase2` prints the mapping.

**Optional: a relaxation you already know.** To compare AutoLR with it, put its
group keys in `benchmark.json` as `relaxations.expert`; `score`, `apply` and
`phase3` then accept `--relaxation expert` (and stop with a one-line error when
it is `null`, as for the held-out benchmarks). `expert_relaxation.json` holds
the same relaxation for LR configs with `"strategy": "expert"` (the paper's
`lr_config.json` files use it): each entry `{"id": "<id>", "reason": "..."}`
names the group key `c<id>` when that key exists (`"3"` → `c3`), else the key
`<id>` itself (`"capacity"`); an id matching neither stops the run with an
error. AutoLR never sees either.

### 3. Make instances

Write `generator/generate.py` so that it saves, with `save_npz` from
`benchmarks/common/instance_io.py`, exactly the arrays your loader reads, to
`instances/medium/` and `instances/hard/` (the template's generator does this;
`--out-dir DIR` writes to `DIR/<level>/` instead).

- **Medium and hard.** Medium instances are what Phases 1–3 design on; hard
  instances (larger, harder) only test $(z^\ast, P^\ast)$. The paper uses three
  of each.
- **Difficulty.** The paper fixed its levels when the instances were
  generated, with Gurobi defaults: medium = MIP gap ≥ 1 % at 60 s and < 3 % at
  120 s, hard = gap ≥ 3 % at 120 s (each benchmark README gives its exact rule).
  Instances that Gurobi solves to a ~0 % gap within seconds are too easy: they
  leave nothing for LR to win. Measure yours with
  `python tools/check_benchmark.py my_problem --gurobi` (all cores, 120 s per
  instance; `--time-limit SECONDS` to change it): it prints each instance's gap
  and solve time, and warns when every instance is that easy.
- **Which files count.** Without an `"instances"` key in `benchmark.json`, the
  instances of a level are every `instances/<level>/*.npz`, sorted by name. With
  one, they are exactly the listed files, in list order, under
  `instances/<level>/` (a listed file that is missing is an error):

  ```json
  "instances": {"medium": ["a.npz", "b.npz", "c.npz"], "hard": ["d.npz", "e.npz", "f.npz"]}
  ```

  The 20 paper benchmarks list theirs, so extra files never enter an
  experiment until you add them to the list; their generators write to
  `generated/<level>/` by default.

### 4. Check

```bash
python tools/check_benchmark.py my_problem [--lr 60 --relax demand] [--gurobi [--time-limit 120]]
```

builds the first medium instance and prints what AutoLR will work with. On the
scaffolded example:

```
== my_problem -- benchmarks/custom/my_problem
[  ok  ] 3 medium instance(s) in instances/medium/
[  ok  ] 3 hard instance(s) in instances/hard/
[  ok  ] register_benchmark!("my_problem", load_my_problem_npz, build_my_problem_model): no other model.jl defines these names
-- building my_problem_30_120_s0.npz with model.jl (Julia)
[  ok  ] built in 1.4s: 3630 variables (30 binary, 0 integer), 3750 constraints, objective: minimize
-- 3 groups, 3 constraint families (name prefixes)
      capacity                       30 rows
      demand                        120 rows
      open_serve                   3600 rows
-- what the LLM reads (Stage 1 prompt, parsed from model.jl; Stage 1 shows each family under an opaque id)
      objective: Min  sum(f[i] * y[i] for i in I) + sum(c[i, j] * x[i, j] for i in I for j in J)
      capacity: sum(d[j] * x[i, j] for j in J) <= s[i] * y[i]   [i in I]
      demand: sum(x[i, j] for i in I) == 1   [j in J]
      open_serve: x[i, j] <= y[i]   [i in I, j in J]
-- search space: m=3 families, k_max=2, |Z|=6, Phase 1 budget: 3 initial + 3 searched (2m-3) masks
== no errors
```

- **What the LLM reads** is the exact Stage 1 text: the objective and one
  relation per family, in full. Vague names or a missing relation here are the
  usual cause of odd proposals.
- **The search space**: m families, $k_{\max} = \lfloor m/2 \rfloor + 1$,
  $|\mathcal Z|$, and the Phase 1 budget of 3 initial + $2m-3$ searched masks.
- **Errors** — `phase1` and `all` refuse to start on any of them:
  - a missing `register_benchmark!` line, or one that registers another id; a
    loader or builder whose name lacks the id, or that another `model.jl` also
    defines or registers (rule 1);
  - unnamed or ungrouped rows (rule 5); JuMP container names, reported once with
    the `for`-loop form to use instead (rule 3);
  - a family that shares a group with another family (rule 2);
  - an objective sense that differs from `benchmark.json` (rule 6);
  - fewer than three candidate masks; a family with no parsable relation;
  - a relaxation-target phrase in `model.jl`, with its line and the lines
    removed with it (rule 8).
- **Warnings** — never block:
  - a group key whose last part looks like an index (rule 4);
  - comment or docstring words that hint at a relaxation ("complicating",
    "linking", "relax…", "Lagrang…", "decompos…", "dualiz…", "hard constraint",
    "easy subproblem"), with the line;
  - a one-row family shown under a `for` header (a single-row constraint placed
    after a loop); rows in more than one group.
- **`--lr SECONDS --relax NAME[,NAME...]`** runs the LR engine once with those
  group keys or families dualized and prints the bound. The names are checked
  against the model before Julia starts the LR run, and an unknown name lists
  the valid keys and families. If the relaxation leaves the first subproblem
  unbounded, `--lr` reports one error that names the unbounded variables (those
  with a nonzero Lagrangian cost and no bound in their improving direction):
  give them bounds in `model.jl`, or relax other constraints.
- **`--gurobi`** is the difficulty check of step 3. Its solves are not kept;
  `autolr.py reference` (step 5) writes the $U_I$ that Phase 1 uses.

The check must end with `== no errors` before Phase 1. `phase1` and `all` run
the same model checks first and refuse to start on an error; `estimate` and the
`phase1`/`all` dry runs print the errors, and the dry run then exits with
status 1.

### 5. Estimate the cost

```bash
python tools/autolr.py estimate my_problem [--quick] [the options you plan to use]
```

prints the runs, the LR evaluations and the API cost of each phase for your
benchmark. On the scaffolded example (m = 3):

```
my_problem: m = 3 constraint families, 3 medium + 3 hard instances; study autolr_my_problem
             API       work
  reference  -         Gurobi 120 s on 6 of 6 instances
  phase 1    ~$1.49    9 runs (policy 4) x <= 6 LR evaluations of 120 s (3 + 3 Stage 2 rounds), --jobs 1
  phase 2    -         majority: nothing to run; else <= 9 final masks x 3 medium instances of 120 s (cached cells are skipped)
  phase 3    ~$7.00    1 generation(s) (lr) + 6 LR captures + hard-instance replays
  total      ~$8.48
```

Run and evaluation counts are upper bounds (the evaluation cache skips
repeated masks); the API costs were measured with Claude Opus 5.5. `phase1`,
`phase3` and `all` also take `--dry-run`: the estimate, the structural errors
and the API key check, with nothing started.

**Gurobi reference (optional).**

```bash
python tools/autolr.py reference my_problem [--level medium] [--seconds 120] [--force]
```

solves every instance with Gurobi for 120 s on all cores and stores
`results/structure/<id>/<level>/<npz stem without "<id>_">/direct_solve.json`.
Its incumbent is the reference $U_I$ that normalizes Dual AUC, and the Phase 3
gaps are measured against it. Phase 1 computes the missing references of the
medium instances itself, and Phase 3 those of the hard ones; running this first
shows you the instance difficulty. Existing references are kept unless
`--force`.

### 6. Phase 1 — relaxation search

```bash
python tools/autolr.py phase1 my_problem [options]
```

runs the Relaxation Design Agent on every medium instance, `--reps` times.
Each run evaluates 3 initial masks and up to $2m-3$ searched masks, each an LR
run of $T$ = 120 s scored by Dual AUC.

| Option | Meaning |
|---|---|
| `--policy 4` (default) | LLM initial pool + LLM search: the Relaxation Design Agent |
| `--policy 3`, `2`, `1` | LLM pool + BO search (one LLM call per run); random pool + BO; random pool + random search. Policies 1 and 2 call no LLM and need no API key |
| `--reps R` | replicates per medium instance (default 3, the paper's) |
| `--trial-sec T` | LR budget of each evaluation, also the Dual AUC horizon (default 120) |
| `--search-budget N` | cap on the searched masks (default $2m-3$) |
| `--quick` | `--reps 1 --trial-sec 30 --search-budget 4` |
| `--jobs N` | runs in parallel; give each enough cores |
| `--llm`, `--model`, `--base-url`, `--reasoning-effort` | the LLM, see [Choosing the LLM](#choosing-the-llm) |
| `--dry-run` | print the estimate and the structural errors, check the API key, start nothing (exit status 1 on an error) |

- **Output**: one folder per run,
  `results/relaxation_design/<study>/p4_llm_llm_<id>__medium__<npz stem>_r<r>/attempt_001/`.
  Its `experiment_state.json` holds every candidate, its families, structural
  preview, Dual AUC and the LLM's rationale ([outputs.md](outputs.md)).
- **Timing.** Each LR evaluation solves the subproblem blocks in parallel, one
  Julia thread per core, Gurobi 1 thread per block. Dual AUC is timed, so run
  nothing else on the machine meanwhile. Measurements are cached per
  (instance, relaxation, budget), so a repeated mask costs nothing.
- **Resuming.** If the command stops (for example at an API error), completed
  runs are kept and the same command runs the rest.
- **Large m.** Add a stall rule to `benchmark.json`,
  `"search": {"stall_patience": 5}`: Stage 2 then also stops after 5
  evaluations in a row that raise the best Dual AUC by less than 1 % (the paper
  uses it on T06–T10, m = 10 to 22).

### 7. Phase 2 — one relaxation for the formulation

```bash
python tools/autolr.py phase2 my_problem [--write] [the study options of phase1]
```

applies the paper's rule
([`relaxation_design/autolr/selection.py`](../relaxation_design/autolr/selection.py))
to the final masks of the Phase 1 runs of `--policy` (default 4), replicates
r1..r`--reps`:

1. no run reaches a positive Dual AUC → no relaxation;
2. a mask ends more than half of the runs → that mask;
3. otherwise every final mask is measured on every medium instance, and the
   highest mean Dual AUC wins.

The selected families are mapped to `model.jl` group keys, printed, and written
to `results/relaxation_design/<study>/zstar.json`
([fields](outputs.md#phase-2-the-selected-relaxation)).

- `--write` also stores the group keys in `benchmark.json` as
  `relaxations.autolr`. `all` implies `--write`.
- For the paper's benchmarks (`validation/`, `heldout/`) this needs
  `--write --force`, which replaces the paper's $z^\ast$; without `--force` the
  command keeps it and says where yours is.

### 8. Phase 3 — primal heuristic

```bash
python tools/autolr.py phase3 my_problem [--generations 1] [--variants lr] [--baselines] [the study options of phase1]
```

- **What runs.** It computes the missing Gurobi references, captures the
  terminal LR state of $z^\ast$ ($T$ = 120 s, 30 s with `--quick`) on every
  medium and hard instance, lets the Primal Heuristic Agent plan three
  strategies, implement them, correct errors (≤ 5 per strategy) and revise the
  best three times on the medium instances, then calls the result once on each
  hard instance (`--recovery-sec`, 30 s). The program is plain Julia that never
  calls a solver; a fixed validator recomputes feasibility and the objective.
- **Cost.** About \$7 per program, with or without `--quick`.
- **Which relaxation.** $z^\ast$ comes from the study's `zstar.json`, else from
  `relaxations.autolr` in `benchmark.json`; the command prints which
  (`Phase 3 relaxation autolr = [...] (from ...)`).
  - `--relaxation expert` uses `relaxations.expert` instead (results in
    `results/primal_heuristic/<study>/<id>/expert/`).
  - `--relaxation` with group keys or family names, e.g. a runner-up mask from
    Phase 2, uses those, with results in
    `results/primal_heuristic/<study>_groups_<keys>/` (`<keys>` = the group keys
    joined by `-`), so they never mix with the $z^\ast$ results.
- **More programs and the paper's comparisons.** `--generations 3` generates
  three independent programs per variant, as the paper does; `--variants
  lr,blind` adds the LR-blind program; `--baselines` adds the $\bar x$-RINS/RENS
  and FJ+$`\bar x`$-RINS baselines.
- **Output.** The program is written to
  `results/primal_heuristic/<study>/<id>/autolr/lr/r<k>/generated_repair_improvement_<timestamp>.jl`
  (`lr` = the LR-aware program), with `summary.md` comparing all methods.
- **$z^\ast$ changed?** If $z^\ast$ changed since an earlier `phase3` of the
  same study, the run stops rather than mix two relaxations: add
  `--regenerate` to generate and evaluate again.

### 9. Use $(z^\ast, P^\ast)$ on new instances

```bash
python tools/autolr.py apply my_problem new_instance.npz \
    --program results/primal_heuristic/autolr_my_problem/my_problem/autolr/lr/r1/generated_repair_improvement_<timestamp>.jl \
    --seconds 120 --recovery-sec 30
```

runs the bundle method with $z^\ast$ for `--seconds`, then calls $P^\ast$ once
on the final LR state, and prints the dual bound, the feasible objective and
the primal–dual gap. Without `--program` it only computes the bound.

- **Relaxation.** `--relaxation` (alias `--relax`) takes `autolr` (the
  default), `expert`, or group keys or family names, e.g. a runner-up mask from
  Phase 2. `autolr` reads `zstar.json` of the study `autolr_<id>`, else
  `relaxations.autolr` in `benchmark.json`; after `--quick`, other study options
  or another LLM, pass the study's folder name, e.g.
  `--study autolr_my_problem_t30_b4`.
- **Output.** `results/apply/<id>/<tag>/<npz stem>[__<program stem>].json`,
  with its LR config next to it (`.config.json`), so runs with another
  relaxation or program never overwrite it. `<tag>` names the relaxation as for
  `score` (below; fields in [`outputs.md`](outputs.md#toolsautolrpy-apply));
  `--output` sets another path.

## Reference

### Study folders

The study options — `--quick`, `--trial-sec`, `--search-budget`, `--reps`,
`--llm` and `--model` — select the *study*: the folder
`results/relaxation_design/<study>/` whose Phase 1 runs `phase2` reads and whose
`zstar.json` `phase3` uses (Phase 3 writes to `results/primal_heuristic/<study>/`).
Quick and full runs, and runs of different LLMs, therefore never mix.

| Options | Study folder |
|---|---|
| none (the paper's protocol) | `autolr_<id>` |
| `--trial-sec T` (T ≠ 120) or `--search-budget N` | `autolr_<id>_t<T>[_b<N>]` ("." in T becomes "p") |
| `--quick` | `autolr_<id>_t30_b4` |
| `--llm gpt` | `..._gpt` appended |
| `--model` other than the default | `..._m-<model>` appended, e.g. `_m-qwen-qwen3-32b` |

- **Repeat the same study options on `phase1`, `phase2` and `phase3`**, and
  the same `--reps` on `phase1` and `phase2` (`phase3` has no `--reps`).
- A mismatch is caught: after `phase1 --quick`, a `phase2` without `--quick`
  finds no runs and stops with one line that lists the existing studies and the
  options that select each.
- `apply` and `score` take a study by folder name: `--study autolr_my_problem_t30_b4`.

### Choosing the LLM

| Option | Meaning |
|---|---|
| `--llm claude` (default) | Anthropic API, model `claude-opus-5-5` (the paper's), key `ANTHROPIC_API_KEY` |
| `--llm gpt` | OpenAI API, model `gpt-5.6-sol`, key `OPENAI_API_KEY` |
| `--model NAME` | another model of that API, e.g. `--model claude-sonnet-5-5` |
| `--base-url URL` | another endpoint. With `--llm gpt`, any OpenAI-compatible server (vLLM, Ollama, LiteLLM, ...), called through Chat Completions; with `--llm claude`, an Anthropic-compatible endpoint |
| `--reasoning-effort LEVEL` | `low`, `medium`, `high` (default, the paper's), `xhigh`, `max`, or `none` to send no reasoning setting, for models without one (Phase 3 on the Anthropic API then uses `low`) |

A self-hosted model, for example:

```bash
export OPENAI_API_KEY=EMPTY      # any non-empty value, for a server without authentication
LLM="--llm gpt --model Qwen/Qwen3-32B --base-url http://localhost:8000/v1 --reasoning-effort none"
python tools/autolr.py phase1 my_problem --quick $LLM
python tools/autolr.py phase2 my_problem --quick $LLM
python tools/autolr.py phase3 my_problem --quick $LLM
```

- The server must support structured output (`response_format` with a JSON
  schema): every agent call asks for one.
- If the LLM does not answer (a wrong `--base-url`, `--model` or key),
  `phase1` says so after the runs, with the error, and lists the run folders to
  delete before you run it again (such runs count as finished and would be
  skipped); when no run got an answer it stops with exit status 1, so `all`
  never reaches Phase 2 and 3.
- A model other than the default gets a study of its own (`_m-<model>`), and
  `llm.json` in the study records the model, endpoint and reasoning effort. Its
  Phase 1 initial pools are its own; LR measurements are shared through the
  evaluation cache.
- The cost figures of `estimate` were measured with Claude Opus 5.5; other
  models cost differently. The paper's results use `claude-opus-5-5`.
- The experiment drivers take the same options:
  `experiments/relaxation_design/run_policies.sh --model ... --base-url ...`
  and `experiments/primal_heuristic/run_split.py --provider openai --model ...
  --base-url ...`.

### Benchmarks outside the repository

```bash
python tools/new_benchmark.py my_problem --dir ~/my_benchmarks --generate
export AUTOLR_BENCHMARK_PATH=~/my_benchmarks       # add this line to your shell profile
python tools/check_benchmark.py my_problem
```

- `AUTOLR_BENCHMARK_PATH` lists folders separated by `:` (`;` on Windows). Each
  is either one benchmark folder (it holds `model.jl`) or a folder of benchmark
  folders.
- The Python tools and the Julia LR engine read the same variable, so such a
  benchmark works with every command. Its split is `external`, and
  `python -m benchmarks.registry` lists it with its folder.
- Ids must be unique over all benchmarks; a duplicate stops every command with
  an error that names both folders.
- Results still go to `results/` of this repository.
- `benchmarks/custom/`, the default of `new_benchmark.py`, is git-ignored, so
  benchmarks created there are never committed by accident.

### Score a relaxation (no LLM)

```bash
python tools/autolr.py score my_problem --relaxation demand,capacity [--level medium] [--instances 1,3] [--seconds 120] [--study NAME]
```

computes the missing Gurobi references, runs LR once per instance with the
benchmark's `lr_config.json` protocol (bundle, zero multipliers, subproblem
blocks solved in parallel with one Julia thread per core and Gurobi 1 thread
per block, $T$ = `--seconds`), and prints the Dual AUC of each instance and the
mean, with the final bound, $U_I$, the time of the first bound and the
termination reason.

- `--relaxation` takes `expert`, `autolr` or group keys / family names, as in
  `apply`.
- An instance whose LR run fails (no result; no bound, e.g. an unbounded first
  subproblem) scores 0 and counts in the mean, as in Phase 1; `score` marks it,
  says why, and goes on with the other instances.
- Results: `results/score/<id>/<tag>/<level>_<T>s[_i<positions>]/`, one folder
  per instance (`config.json`, `result.json`, `run.log`) and `summary.json`
  (fields in [`outputs.md`](outputs.md#toolsautolrpy-score)). `<tag>` is
  `expert`, `autolr__<keys>` ($z^\ast$ of `benchmark.json`), `<study>__<keys>`
  (a study's `zstar.json`) or `groups__<keys>` (`<keys>` = the group keys joined
  by `-`, e.g. `groups__capacity-demand` for the command above), and `_i1-3`
  marks a run with `--instances 1,3` on part of the level.
- Dual AUC is time-integrated, so numbers vary slightly with machine speed and
  load.

### API keys

The LLM steps — Phase 1 with policy 3 or 4, and Phase 3 — read
`ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` with `--llm gpt`, from the
environment, then from the `.env` file at the repository root (`KEY=...` or
`export KEY=...`), then from `~/.config/autolr/<provider>_api_key`
(`anthropic_api_key`, `openai_api_key`). `check_benchmark.py`, `estimate`,
`reference`, `score`, `apply` and policies 1 and 2 need no key.

### When results look wrong

- **Dual AUC 0 for many candidates.** No finite bound arrived within $T$: an
  unbounded first subproblem (the relaxation removed every bound on some
  variables; Phase 1's `errors` show it as `subproblem_failure`) or a retained
  subproblem too slow for $T$. `check_benchmark.py --lr 30 --relax <families>`
  or `score --relaxation <families>` shows which: an unbounded subproblem is
  reported with the variables that lack a bound, a slow one by
  `termination_reason` and the time of the first bound.
- **`phase1` or `all` refuses to start.** The structural checks found an error;
  `check_benchmark.py` explains it (step 4).
- **The LLM proposes something odd.** Look at what it read
  (`check_benchmark.py`): vague names or missing relations are the usual cause.
- **A medium-selected relaxation stalls on hard instances.** The paper sees
  this on P08 and T06: subproblem time grows faster than the instance. Try the
  runner-up masks from Phase 2 (`compositions` in
  `results/relaxation_design/<study>/_finals/finals_<id>.json`, as family names)
  on the hard instances with `score --level hard --relaxation <families>` or
  `apply --relaxation <families>`, and generate a program for one with
  `phase3 --relaxation <families>` (results in `<study>_groups_<keys>/`).
- **Scope.** AutoLR selects whole constraint families. Row-level relaxations,
  variable splitting and specialized subproblem algorithms are outside it.

Where every output file goes and what its fields mean: [`outputs.md`](outputs.md).
