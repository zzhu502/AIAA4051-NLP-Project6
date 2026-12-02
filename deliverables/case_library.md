# AIAA 4051 P6 — Verified Full-Chain Failure & Rescue Case Library

> **Selection & Verification Integrity**: Every case below is selected **deterministically** (lexicographically smallest `sample_id` matching each diagnostic archetype; zero cherry-picking) directly from frozen Stage 5 (`run_formal_v22`) and Stage 6.2 Gate 2 (`tier2_stage6_innovations_gate2`) predictions, and re-verified by `p6_core.execute()` on CPU.

| Case | Split | `sample_id` | Archetype | Key Lesson |
| :--- | :--- | :--- | :--- | :--- |
| **Case 1** | `test_id` | `p6v22_test_id_generate_00001` | Official Archetype 1 — Verifier False-Accept on Collision (Coords-M3 & Grid-Only M3) | Both coordinate-list and 2D ASCII-grid 77M verifiers trace straight through the obstacle cell and parse cleanl... |
| **Case 2** | `test_ood` | `p6v22_test_ood_repair_00001` | Official Archetype 2 — Wrong Failure Step & Reason Localization (ST-CoT Misdiagnosis) | Gold first failure is step=3 (collision), but ST-CoT misses the obstacle at step 3 and instead blames step=5 (... |
| **Case 3** | `test_ood` | `p6v22_test_ood_repair_00034` | Official Archetype 3 — Partial Repair of Double Error at K=1, Completed at K=2 | Double-error input fails first at step=1 (out_of_bounds); K=1 eliminates that failure and shifts first error t... |
| **Case 4** | `test_ood` | `p6v22_test_ood_generate_00009` | Official Archetype 4a — Repair Introduces New Failure (`test_ood` CPAT K1→K2 Feasible Drop 54→49) | Early-stop protects `valid=True` routes (0 valid regressions), NOT `feasible=True, valid=False` (`goal_not_rea... |
| **Case 5** | `test_ood` | `p6v22_test_ood_repair_00020` | Official Archetype 4b — Repair Introduces a New Obstacle Collision (Stage 5 Ctrl E+) | Fixing the initial `out_of_bounds` at step=1 leads the 77M repairer to step directly into an obstacle at step=... |
| **Case 6** | `dev` | `p6v22_dev_repair_00060` | Official Archetype 5 — Valid & Feasible but Unnecessarily Long (Non-Optimal) Path | Whereas Greedy E+ repeats the premature `goal_not_reached` input verbatim, CPAT bans premature EOS in R1 and t... |
| **Case 7** | `test_ood` | `p6v22_test_ood_generate_00006` | Flagship CPAT E2E Rescue — Prefix-Edge Tabu Beats Both Greedy E+ and WholePath-Ban E+ (`test_ood`) | Greedy E+ suffers fixed-point collapse (repeats exact failed G route); WholePath-Ban only forbids terminating ... |
| **Case 8** | `test_ood` | `p6v22_test_ood_repair_00002` | Flagship CPAT Controlled Repair — 2-Round Cumulative Tabu Rescues Double Error (`test_ood`) | Illustrates CPAT's strongest empirical regime (+20.00pp over WholePath-Ban, +21.43pp over Greedy at K=2 on `te... |
| **Case 9** | `test_id` | `p6v22_test_id_repair_00019` | Flagship Executor-Free `S+` Rescue — Exact ST-CoT Boundary Localization & K=1 Repair (`test_id`) | Contrasts sharply with Case 1: for boundary arithmetic (`out_of_bounds`, 100% localization on `test_ood`) and ... |
| **Case 10** | `test_id` | `p6v22_test_id_generate_00003` | Innovation B Contrast — `Coords-M3 G` Succeeds While `Grid-Only M3 G` Fails (`test_id`) | Illustrates Innovation B's negative result on `test_id` (Coords G 58.3% vs Grid-Only G 48.3%, -10.00pp): expan... |

---
## Case 1: `p6v22_test_id_generate_00001` (`test_id` · Official Archetype 1 — Verifier False-Accept on Collision (Coords-M3 & Grid-Only M3))

- **Provenance**: Stage 5 sealed (`run_formal_v22`) + Stage 6.2 Gate 2 Cross-Verifier (`tier2_stage6_innovations_gate2`)
- **Selection Rule**: Lexicographically first `test_id` Stage 5 `G` collision failure falsely accepted (`valid=True`) by BOTH Coords-M3 `S+` R1 and Grid-Only M3 cross-verifier.
- **Identifiers**: `env_hash=07a3474b5e88b522...`, `task_hash=b1bcbd7cbd15151e...`, `candidate_kind=e2e_generate`
- **Task Spec**: Grid `6×6`, `start=[1, 4]`, `goal=[2, 1]`, `obstacles=[[2, 4], [2, 5], [3, 0], [3, 2], [5, 1]]`, `L*=4`, `ref=left down left left`
- **Edit Log**: `none (original E2E generate task)`

```text
    0 1 2 3 4 5
r=0 . . . . . .
r=1 . . . . S .
r=2 . G . . # #
r=3 # . # . . .
r=4 . . . . . .
r=5 . # . . . .
```

- **Input Candidate Route**: `down left left left` → `valid=False`, `feasible=False`, `step=1`, `reason=collision`, `last_safe=[1, 4]`, `attempted=[2, 4]`  
  Trace: `[1,4]`
- **Stage 5 `Coords-M3` `S+` R1 Verifier Output**: `0:1,4 1:2,4 2:2,3 3:2,2 4:2,1=G || valid`
- **Stage 6.2 `Grid-Only M3` Cross-Verifier Output**: `0:1,4 1:2,4 2:2,3 3:2,2 4:2,1=G || valid` (parsed: `{'parse_ok': True, 'valid': True, 'step': None, 'reason': None, 'strict_parse_ok': True}`)
- **Stage 5 `S+` Final Route**: `down left left left` → `valid=False`, `reason=collision` (early-stopped due to false-accept!)
- **Diagnostic Takeaway**: Both coordinate-list and 2D ASCII-grid 77M verifiers trace straight through the obstacle cell and parse cleanly as `valid=True` (0 parse errors), showing that under this 77M encoder-decoder, frozen training recipe, and 2D ASCII serialization, rewriting obstacle format does not resolve collision blindness.

---
## Case 2: `p6v22_test_ood_repair_00001` (`test_ood` · Official Archetype 2 — Wrong Failure Step & Reason Localization (ST-CoT Misdiagnosis))

- **Provenance**: Stage 5 sealed (`run_formal_v22/eval/flan_t5_small/M3/test_ood/pred_ctrl_S+_k2.jsonl`)
- **Selection Rule**: Lexicographically first `test_ood` Controlled Repair `M3 S+` sample where ST-CoT detects `invalid` with wrong step and fails repair.
- **Identifiers**: `env_hash=b4973c1bf836d532...`, `task_hash=de5026a06b14243f...`, `candidate_kind=double_error`
- **Task Spec**: Grid `6×6`, `start=[3, 3]`, `goal=[0, 4]`, `obstacles=[[0, 3], [2, 3], [3, 5], [4, 2]]`, `L*=4`, `ref=right up up up`
- **Edit Log**: `substitute@4(['up']->['left'], req=collision); substitute@1(['right']->['down'], req=collision)`

```text
    0 1 2 3 4 5
r=0 . . . # G .
r=1 . . . . . .
r=2 . . . # . .
r=3 . . . S . #
r=4 . . # . . .
r=5 . . . . . .
```

- **Input Candidate Route**: `down up up left` → `valid=False`, `feasible=False`, `step=3`, `reason=collision`, `last_safe=[3, 3]`, `attempted=[2, 3]`  
  Trace: `[3,3] -> [4,3] -> [3,3]`
- **Round-1 ST-CoT Verifier Output**: `0:3,3 1:4,3 2:3,3 3:2,3 4:2,2 5:END! || invalid | step=5 | reason=goal_not_reached`
- **Round-1 Feedback (`self` / `state`, `coords_usable=True`)**: `invalid | step=5 | reason=goal_not_reached | failed_action=END | last_safe_position=[2,2] | attempted_position=null`
- **Round-1 Repaired Route**: `up up up up right` → `valid=False`, `feasible=False`, `step=1`, `reason=collision`  
  Trace: `[3,3]`
- **Final Route**: `up up up right` → **`valid=False`, `feasible=False`**, `step=1`, `reason=collision`, `len=4` (`L*=4`)  
  Trace: `[3,3]`
- **Diagnostic Takeaway**: Gold first failure is step=3 (collision), but ST-CoT misses the obstacle at step 3 and instead blames step=5 (goal_not_reached), misguiding repair.

---
## Case 3: `p6v22_test_ood_repair_00034` (`test_ood` · Official Archetype 3 — Partial Repair of Double Error at K=1, Completed at K=2)

- **Provenance**: Stage 5 sealed (`run_formal_v22/eval/flan_t5_small/M3/test_ood/pred_ctrl_E+_k2.jsonl`)
- **Selection Rule**: Lexicographically first `test_ood` double-error Controlled Repair `M3 E+` sample where K=1 shifts the error step (partial repair) and K=2 rescues to `valid=True`.
- **Identifiers**: `env_hash=b321da88589068a0...`, `task_hash=e9aaad7f76ab3b72...`, `candidate_kind=double_error`
- **Task Spec**: Grid `6×6`, `start=[5, 5]`, `goal=[5, 0]`, `obstacles=[[1, 2], [3, 1], [3, 4], [4, 1], [4, 3]]`, `L*=5`, `ref=left left left left left`
- **Edit Log**: `truncate@4(['left', 'left']->[], req=out_of_bounds); insert@1([]->['right'], req=out_of_bounds)`

```text
    0 1 2 3 4 5
r=0 . . . . . .
r=1 . . # . . .
r=2 . . . . . .
r=3 . # . . # .
r=4 . # . # . .
r=5 G . . . . S
```

- **Input Candidate Route**: `right left left left` → `valid=False`, `feasible=False`, `step=1`, `reason=out_of_bounds`, `last_safe=[5, 5]`, `attempted=[5, 6]`  
  Trace: `[5,5]`
- **Round-1 Feedback (`executor` / `state`, `coords_usable=True`)**: `invalid | step=1 | reason=out_of_bounds | failed_action=right | last_safe_position=[5,5] | attempted_position=[5,6]`
- **Round-1 Repaired Route**: `left left left left` → `valid=False`, `feasible=True`, `step=5`, `reason=goal_not_reached`  
  Trace: `[5,5] -> [5,4] -> [5,3] -> [5,2] -> [5,1]`
- **Round-2 Feedback (`executor` / `state`)**: `invalid | step=5 | reason=goal_not_reached | failed_action=END | last_safe_position=[5,1] | attempted_position=null`
- **Final Route**: `left left left left left` → **`valid=True`, `feasible=True`**, `step=None`, `reason=None`, `len=5` (`L*=5`)  
  Trace: `[5,5] -> [5,4] -> [5,3] -> [5,2] -> [5,1] -> [5,0]`
- **Diagnostic Takeaway**: Double-error input fails first at step=1 (out_of_bounds); K=1 eliminates that failure and shifts first error to step=5 (goal_not_reached); K=2 executor feedback resolves the second error into a valid optimal plan (len=5, L*=5).

---
## Case 4: `p6v22_test_ood_generate_00009` (`test_ood` · Official Archetype 4a — Repair Introduces New Failure (`test_ood` CPAT K1→K2 Feasible Drop 54→49))

- **Provenance**: Stage 6.2 Gate 2 Post-Diagnostic (`tier2_stage6_innovations_gate2/cpat_coords_m3/test_ood/pred_e2e_arm3_cpat_E+.jsonl`)
- **Selection Rule**: Lexicographically first `test_ood` `Coords-M3 CPAT E+` sample that is `feasible=True, valid=False` at K=1 and becomes `feasible=False` at K=2.
- **Identifiers**: `env_hash=12042d876b3f969a...`, `task_hash=517eeed0bb893919...`, `candidate_kind=e2e_generate`
- **Task Spec**: Grid `6×6`, `start=[1, 0]`, `goal=[5, 2]`, `obstacles=[[3, 5]]`, `L*=6`, `ref=down down down down right right`
- **Edit Log**: `none (original E2E generate task)`

```text
    0 1 2 3 4 5
r=0 . . . . . .
r=1 S . . . . .
r=2 . . . . . .
r=3 . . . . . #
r=4 . . . . . .
r=5 . . G . . .
```

- **Input Candidate Route**: `down down down down right right right` → `valid=False`, `feasible=True`, `step=8`, `reason=goal_not_reached`, `last_safe=[5, 3]`, `attempted=None`  
  Trace: `[1,0] -> [2,0] -> [3,0] -> [4,0] -> [5,0] -> [5,1] -> [5,2] -> [5,3]`
- **Round-1 Feedback (`executor` / `state`, `coords_usable=True`)**: `invalid | step=8 | reason=goal_not_reached | failed_action=END | last_safe_position=[5,3] | attempted_position=null`
- **Round-1 CPAT Hard-Ban Edge**: `{'prefix': ['down', 'down', 'down', 'down', 'right', 'right', 'right'], 'banned_action': 'EOS'}`
- **Round-1 Repaired Route**: `down down down down right right right right` → `valid=False`, `feasible=True`, `step=9`, `reason=goal_not_reached`  
  Trace: `[1,0] -> [2,0] -> [3,0] -> [4,0] -> [5,0] -> [5,1] -> [5,2] -> [5,3] -> [5,4]`
- **Round-2 Feedback (`executor` / `state`)**: `invalid | step=9 | reason=goal_not_reached | failed_action=END | last_safe_position=[5,4] | attempted_position=null`
- **Round-2 CPAT Hard-Ban Edge**: `{'prefix': ['down', 'down', 'down', 'down', 'right', 'right', 'right', 'right'], 'banned_action': 'EOS'}`
- **Final Route**: `down down down down right right right right down` → **`valid=False`, `feasible=False`**, `step=9`, `reason=out_of_bounds`, `len=9` (`L*=6`)  
  Trace: `[1,0] -> [2,0] -> [3,0] -> [4,0] -> [5,0] -> [5,1] -> [5,2] -> [5,3] -> [5,4]`
- **Diagnostic Takeaway**: Early-stop protects `valid=True` routes (0 valid regressions), NOT `feasible=True, valid=False` (`goal_not_reached`). Banning EOS at the K=1 prefix forbids terminating at that prefix in K=2; the model chooses a step-9 extension (`down`) that fails with `out_of_bounds` — concretely explaining why `test_ood` Feasible moves 54→49 (-7 lost, +2 gained) while Valid strictly rises 35→37.

---
## Case 5: `p6v22_test_ood_repair_00020` (`test_ood` · Official Archetype 4b — Repair Introduces a New Obstacle Collision (Stage 5 Ctrl E+))

- **Provenance**: Stage 5 sealed (`run_formal_v22/eval/flan_t5_small/M3/test_ood/pred_ctrl_E+_k2.jsonl`)
- **Selection Rule**: Lexicographically first `test_ood` Stage 5 `M3 E+` Controlled Repair sample whose input failed with a non-collision reason but whose K=1 repair introduces a new `collision`.
- **Identifiers**: `env_hash=b122728f94392056...`, `task_hash=55d84df2f41345cf...`, `candidate_kind=double_error`
- **Task Spec**: Grid `6×6`, `start=[1, 0]`, `goal=[3, 4]`, `obstacles=[[2, 0], [2, 1], [3, 5], [5, 5]]`, `L*=6`, `ref=right right down down right right`
- **Edit Log**: `insert@4([]->['left'], req=out_of_bounds); substitute@1(['right']->['left'], req=out_of_bounds)`

```text
    0 1 2 3 4 5
r=0 . . . . . .
r=1 S . . . . .
r=2 # # . . . .
r=3 . . . . G #
r=4 . . . . . .
r=5 . . . . . #
```

- **Input Candidate Route**: `left right down left down right right` → `valid=False`, `feasible=False`, `step=1`, `reason=out_of_bounds`, `last_safe=[1, 0]`, `attempted=[1, -1]`  
  Trace: `[1,0]`
- **Round-1 Feedback (`executor` / `state`, `coords_usable=True`)**: `invalid | step=1 | reason=out_of_bounds | failed_action=left | last_safe_position=[1,0] | attempted_position=[1,-1]`
- **Round-1 Repaired Route**: `right right down right down right right` → `valid=False`, `feasible=False`, `step=7`, `reason=collision`  
  Trace: `[1,0] -> [1,1] -> [1,2] -> [2,2] -> [2,3] -> [3,3] -> [3,4]`
- **Final Route**: `right right down right down right right` → **`valid=False`, `feasible=False`**, `step=7`, `reason=collision`, `len=7` (`L*=6`)  
  Trace: `[1,0] -> [1,1] -> [1,2] -> [2,2] -> [2,3] -> [3,3] -> [3,4]`
- **Diagnostic Takeaway**: Fixing the initial `out_of_bounds` at step=1 leads the 77M repairer to step directly into an obstacle at step=7 (`attempted=[3, 5]`).

---
## Case 6: `p6v22_dev_repair_00060` (`dev` · Official Archetype 5 — Valid & Feasible but Unnecessarily Long (Non-Optimal) Path)

- **Provenance**: Stage 6.2 Gate 2 Post-Diagnostic (`tier2_stage6_innovations_gate2/cpat_coords_m3/dev/pred_ctrl_arm3_cpat_E+.jsonl`)
- **Selection Rule**: Lexicographically first `valid=True, len > L*` path in the `Coords-M3` `dev` Controlled Repair CPAT panel (`cpat_coords_m3/dev/pred_ctrl_arm3_cpat_E+.jsonl`); all Stage 5 `M0/M3` valid outputs achieved 100% `Opt-Given-Success`, while `Grid-Only M3 + CPAT` also produces an earlier E2E non-optimal route (`p6v22_dev_generate_00027`, len=6, L*=4).
- **Identifiers**: `env_hash=5407fe8c858fcbfb...`, `task_hash=db6e767af87b265b...`, `candidate_kind=single_error`
- **Task Spec**: Grid `6×6`, `start=[1, 4]`, `goal=[5, 4]`, `obstacles=[[3, 5], [5, 2]]`, `L*=4`, `ref=down down down down`
- **Edit Log**: `insert@1([]->['left'], req=goal_not_reached)`

```text
    0 1 2 3 4 5
r=0 . . . . . .
r=1 . . . . S .
r=2 . . . . . .
r=3 . . . . . #
r=4 . . . . . .
r=5 . . # . G .
```

- **Input Candidate Route**: `left down down down down` → `valid=False`, `feasible=True`, `step=6`, `reason=goal_not_reached`, `last_safe=[5, 3]`, `attempted=None`  
  Trace: `[1,4] -> [1,3] -> [2,3] -> [3,3] -> [4,3] -> [5,3]`
- **`Greedy E+` (Arm 0, K=2) Final**: `left down down down down` → `valid=False`, `feasible=True`, `step=6`, `reason=goal_not_reached`
- **CPAT Round 1**: fb=`invalid | step=6 | reason=goal_not_reached | failed_action=END | last_safe_position=[5,3] | attempted_position=null` | hard_ban=`{'prefix': ['left', 'down', 'down', 'down', 'down'], 'banned_action': 'EOS'}` | out=`left down down down down down`
- **CPAT Round 2**: fb=`invalid | step=6 | reason=out_of_bounds | failed_action=down | last_safe_position=[5,3] | attempted_position=[6,3]` | hard_ban=`{'prefix': ['left', 'down', 'down', 'down', 'down'], 'banned_action': 'down'}` | out=`left down down down down right`
- **Final Route**: `left down down down down right` → **`valid=True`, `feasible=True`**, `step=None`, `reason=None`, `len=6` (`L*=4`)  
  Trace: `[1,4] -> [1,3] -> [2,3] -> [3,3] -> [4,3] -> [5,3] -> [5,4]`
- **Diagnostic Takeaway**: Whereas Greedy E+ repeats the premature `goal_not_reached` input verbatim, CPAT bans premature EOS in R1 and the resulting `out_of_bounds` step `down` in R2, escaping via a valid 6-step path (len=6, L*=4, overhead=+2) — trading strict optimality for validity.

---
## Case 7: `p6v22_test_ood_generate_00006` (`test_ood` · Flagship CPAT E2E Rescue — Prefix-Edge Tabu Beats Both Greedy E+ and WholePath-Ban E+ (`test_ood`))

- **Provenance**: Stage 6.2 Gate 2 Post-Diagnostic (`tier2_stage6_innovations_gate2/cpat_coords_m3/test_ood/pred_e2e_arm{0,2,3}_*.jsonl`)
- **Selection Rule**: Lexicographically first `test_ood` E2E sample where Row-First Manhattan fails (`RF-fail` obstacle map), `G` / `Greedy E+` / `WholePath-Ban E+` all fail through K=2, and `CPAT E+` rescues.
- **Identifiers**: `env_hash=08b51d3d5072e87a...`, `task_hash=96caabad91924dcc...`, `candidate_kind=e2e_generate`
- **Task Spec**: Grid `6×6`, `start=[4, 0]`, `goal=[5, 2]`, `obstacles=[[0, 0], [4, 3], [5, 0], [5, 1]]`, `L*=3`, `ref=right right down`
- **Edit Log**: `none (original E2E generate task)`

```text
    0 1 2 3 4 5
r=0 # . . . . .
r=1 . . . . . .
r=2 . . . . . .
r=3 . . . . . .
r=4 S . . # . .
r=5 # # G . . .
```

- **Shared `G` Route**: `right right right` → `valid=False`, `step=3`, `reason=collision`, `attempted=[4, 3]`
- **`Greedy E+` (Arm 0, K=2) Final**: `right right right` → `valid=False`, `feasible=False`, `step=3`, `reason=collision`
- **`WholePath-Ban E+` (Arm 2, K=2) Final**: `right right right down down` → `valid=False`, `feasible=False`, `step=3`, `reason=collision` (R1=`right right right down`, step=3, collision)
- **CPAT Round 1**: fb=`invalid | step=3 | reason=collision | failed_action=right | last_safe_position=[4,2] | attempted_position=[4,3]` | hard_ban=`{'prefix': ['right', 'right'], 'banned_action': 'right'}` | out=`right right down`
- **CPAT Round 2**: `stop_reason=executor_valid_early_stop` (early stop on valid route)
- **`CPAT E+` (Arm 3, K=2) Final**: `right right down` → **`valid=True`, `feasible=True`**, `len=3` (`L*=3`)  
  Trace: `[4,0] -> [4,1] -> [4,2] -> [5,2]`
- **Diagnostic Takeaway**: Greedy E+ suffers fixed-point collapse (repeats exact failed G route); WholePath-Ban only forbids terminating identically so it still preserves the colliding prefix and crashes at the same obstacle; CPAT forbids the exact diagnostic prefix-action edge and diverts around the obstacle to the goal.

---
## Case 8: `p6v22_test_ood_repair_00002` (`test_ood` · Flagship CPAT Controlled Repair — 2-Round Cumulative Tabu Rescues Double Error (`test_ood`))

- **Provenance**: Stage 6.2 Gate 2 Post-Diagnostic (`tier2_stage6_innovations_gate2/cpat_coords_m3/test_ood/pred_ctrl_arm{0,2,3}_*.jsonl`)
- **Selection Rule**: Lexicographically first `test_ood` double-error Controlled Repair sample where both `Greedy E+` and `WholePath-Ban E+` fail through K=2, while `CPAT E+` accumulates two diagnostic hard-ban edges across K=1→K=2 and rescues.
- **Identifiers**: `env_hash=b662033ba79ab8d0...`, `task_hash=d13575e4559b413d...`, `candidate_kind=double_error`
- **Task Spec**: Grid `6×6`, `start=[3, 2]`, `goal=[4, 5]`, `obstacles=[[0, 2], [1, 5], [3, 1], [3, 3], [3, 4]]`, `L*=4`, `ref=down right right right`
- **Edit Log**: `truncate@4(['right']->[], req=collision); substitute@1(['down']->['left'], req=collision)`

```text
    0 1 2 3 4 5
r=0 . . # . . .
r=1 . . . . . #
r=2 . . . . . .
r=3 . # S # # .
r=4 . . . . . G
r=5 . . . . . .
```

- **Input Candidate Route**: `left right right` → `valid=False`, `feasible=False`, `step=1`, `reason=collision`, `last_safe=[3, 2]`, `attempted=[3, 1]`  
  Trace: `[3,2]`
- **`Greedy E+` (Arm 0, K=2) Final**: `right right right` → `valid=False`, `feasible=False`, `step=1`, `reason=collision`
- **`WholePath-Ban E+` (Arm 2, K=2) Final**: `right right right right` → `valid=False`, `feasible=False`, `step=1`, `reason=collision`
- **CPAT Round 1**: fb=`invalid | step=1 | reason=collision | failed_action=left | last_safe_position=[3,2] | attempted_position=[3,1]` | hard_ban=`{'prefix': [], 'banned_action': 'left'}` | out=`right right right`
- **CPAT Round 2**: fb=`invalid | step=1 | reason=collision | failed_action=right | last_safe_position=[3,2] | attempted_position=[3,3]` | hard_ban=`{'prefix': [], 'banned_action': 'right'}` | out=`down right right right`
- **`CPAT E+` (Arm 3, K=2) Final**: `down right right right` → **`valid=True`, `feasible=True`**, `len=4` (`L*=4`)  
  Trace: `[3,2] -> [4,2] -> [4,3] -> [4,4] -> [4,5]`
- **Diagnostic Takeaway**: Illustrates CPAT's strongest empirical regime (+20.00pp over WholePath-Ban, +21.43pp over Greedy at K=2 on `test_ood` double-error repair): cumulative prefix-action bans prune both failure branches cleanly in 2 rounds.

---
## Case 9: `p6v22_test_id_repair_00019` (`test_id` · Flagship Executor-Free `S+` Rescue — Exact ST-CoT Boundary Localization & K=1 Repair (`test_id`))

- **Provenance**: Stage 5 sealed (`run_formal_v22/eval/flan_t5_small/M3/test_id/pred_ctrl_S+_k2.jsonl`)
- **Selection Rule**: Lexicographically first `test_id` Controlled Repair `M3 S+` sample where ST-CoT passes all 5 self-consistency gates (`coords_usable=True`), localizes `out_of_bounds` exactly, and rescues at K=1 with 0 online executor calls.
- **Identifiers**: `env_hash=97dd9c2497cf23d1...`, `task_hash=7adaec5b887c3beb...`, `candidate_kind=single_error`
- **Task Spec**: Grid `6×6`, `start=[0, 2]`, `goal=[1, 0]`, `obstacles=[[2, 4], [4, 5]]`, `L*=3`, `ref=down left left`
- **Edit Log**: `substitute@1(['down']->['up'], req=out_of_bounds)`

```text
    0 1 2 3 4 5
r=0 . . S . . .
r=1 G . . . . .
r=2 . . . . # .
r=3 . . . . . .
r=4 . . . . . #
r=5 . . . . . .
```

- **Input Candidate Route**: `up left left` → `valid=False`, `feasible=False`, `step=1`, `reason=out_of_bounds`, `last_safe=[0, 2]`, `attempted=[-1, 2]`  
  Trace: `[0,2]`
- **Round-1 ST-CoT Verifier Output**: `0:0,2 1:-1,2! || invalid | step=1 | reason=out_of_bounds`
- **Round-1 Feedback (`self` / `state`, `coords_usable=True`)**: `invalid | step=1 | reason=out_of_bounds | failed_action=up | last_safe_position=[0,2] | attempted_position=[-1,2]`
- **Final Route**: `down left left` → **`valid=True`, `feasible=True`**, `step=None`, `reason=None`, `len=3` (`L*=3`)  
  Trace: `[0,2] -> [1,2] -> [1,1] -> [1,0]`
- **Diagnostic Takeaway**: Contrasts sharply with Case 1: for boundary arithmetic (`out_of_bounds`, 100% localization on `test_ood`) and `illegal_action` (100%), ST-CoT's state trace passes all 5 gates and drives zero-executor self-repair to an optimal solution.

---
## Case 10: `p6v22_test_id_generate_00003` (`test_id` · Innovation B Contrast — `Coords-M3 G` Succeeds While `Grid-Only M3 G` Fails (`test_id`))

- **Provenance**: Stage 5 sealed (`run_formal_v22`) vs Stage 6.2 Gate 2 (`tier2_stage6_innovations_gate2/eval/grid_only/.../test_id/pred_e2e_G.jsonl`)
- **Selection Rule**: Lexicographically first `test_id` E2E sample solved directly by `Coords-M3 G` (35/60) where `Grid-Only M3 G` (29/60) fails.
- **Identifiers**: `env_hash=1305d200bc3eebe6...`, `task_hash=8f9a7f66ee012909...`, `candidate_kind=e2e_generate`
- **Task Spec**: Grid `6×6`, `start=[5, 5]`, `goal=[4, 1]`, `obstacles=[[0, 1], [4, 0]]`, `L*=5`, `ref=up left left left left`
- **Edit Log**: `none (original E2E generate task)`

```text
    0 1 2 3 4 5
r=0 . # . . . .
r=1 . . . . . .
r=2 . . . . . .
r=3 . . . . . .
r=4 # G . . . .
r=5 . . . . . S
```

- **`Coords-M3 G`**: `up left left left left` → **`valid=True`**, `len=5` (`L*=5`)
- **`Grid-Only M3 G`**: `left left left left` → **`valid=False`**, `feasible=True`, `step=5`, `reason=goal_not_reached`
- **Diagnostic Takeaway**: Illustrates Innovation B's negative result on `test_id` (Coords G 58.3% vs Grid-Only G 48.3%, -10.00pp): expanding input prompts from ~165 to ~261 tokens via 2D ASCII rows increases sequence burden on the 77M encoder without granting obstacle-avoidance capability.
