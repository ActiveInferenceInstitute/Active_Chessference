# Evidence across the chess experiments and model families {#sec:results}

This map connects model claims to their evidence. Exact enumeration and
differential rule checks establish properties of an implementation.
Seeded synthetic experiments test declared likelihoods and objectives
under controlled assumptions. Pool-level comparisons measure rating,
search cost, or score under the recorded schedule. Each row states which
kind of conclusion its evidence supports. Measured tokens draw from the
experiment or archived-analysis receipt; the principal receipt is
`output/results.json`, which records for each experiment the command,
commit, interpreter, NumPy version, platform, date and wall time;
`docs/results.md` renders it in full. The runs are small and seeded.

| Key | Question | Model | Section | Measured |
|----|------------------------|--------|-------|-----------------------------|
| V | Are the rules correct? | oracle | @sec:oracle | {{DIFF_MISMATCHES}} mismatches in {{DIFF_PLIES}} plies; {{PERFT_CHECKS}} perft checks |
| M | Do the documents parse and conform? | all | @sec:gnn | {{MODEL_COUNT}} models conform |
| E1 | Does exact EFE reach the solved values? | M0 | @sec:hexapawn | black wins {{E1_BLACK_PERFECT_WINS}} of {{E1_GAMES}} against perfect play |
| E1m | Can the planning recursion run under separately specified Gardner rules? | M1 | @sec:learning | {{E1M_RANDOM_WINS}} of {{E1M_GAMES}} against random |
| TB | Are the tablebases right? | M2–M4 | @sec:endgames | longest mates {{TB_KQK_MATE}} (KQK) and {{TB_KRK_MATE}} (KRK) |
| E2 | KPK result class against the table | M2 | @sec:endgames | {{E2_AGREE}} of {{E2_POSITIONS}} agree |
| E3 | Mate and regret under (mis)specified defenders | M3, M4 | @sec:endgames | KRK {{E3_KRK_OPT_WINS}} vs {{E3_KRK_MISSPEC_WINS}} of {{E3_POSITIONS}} |
| A1 | Which risk objective converts a won position? | M5+M6 | @sec:fullboard-objective | KL {{A1_KL8_MATES}}, cost {{A1_COST8_MATES}}, declared {{A1_DECLARED_MATES}} of {{A1_GAMES}} |
| E5 | Is the opponent's type identified? | M6 | @sec:fullboard-results | tactician mode correct in {{E5_TAC_CORRECT}} of {{E5_GAMES}} |
| B | Legal, sane play against baselines | M5+M6 | @sec:fullboard-results | {{B_ILLEGAL}} illegal in {{B_PLIES}} plies |
| E4 | When is deeper search worth it? | M7 | @sec:cognition | deep queried on {{E4_QUERY_RATE}}% of positions |
| E7 | Does a plan level change play? | M8 | @sec:cognition | {{E7_SWITCHES}} plan switches; same results as flat |
| E11 | Can the agent model a copy of itself? | M11 | @sec:cognition | {{E11_MIRROR_MASS}} posterior on mirror |
| E6 | Does the epistemic term change play? | M6 | @sec:cognition | changed {{E6_CHANGED}}% of {{E6_DECISIONS}} choices |
| E17 | Does probing pay when types are hard to tell apart? | M6 | @sec:probing-distinguishability | strongest-weight posterior benefit {{E17_BENEFIT_POSTERIOR_10_S0_W16_VALUE}} at the declared types, declining as they converge (slope {{E17_TREND_POSTERIOR_10_W16_SLOPE}}) |
| E8 | Can belief-driven attempts find a blind king? | M9 | @sec:hidden | {{E8_EFE_MATES}} vs {{E8_ABL_MATES}} mates of {{E8_GAMES}} without information gain |
| E9 | Do the rules decode noisy perception? | M10 | @sec:hidden | {{E9_MODEL_ACC_HIGH}}% vs {{E9_NAIVE_ACC_HIGH}}% at noise {{E9_NOISE_HIGH}} |
| E10 | Can precision be recovered for labelled synthetic types? | M12 | @sec:learning | ECE {{E10_ECE_LATE}} after fifteen replies under the generating model |
| C1 | What do the models and the planner cost? | all | @sec:complexity | full board 10^{{C1_FB_STATE_LOG10}}^ states; {{C1_PL5_MEAN}} evaluations per move at horizon {{C1_PL5_H}} |
| E12 | How strong is each agent within the pool? | M5–M12 | @sec:ratings-pool | horizon two {{E12_GNN_H2_ELO}}, metareasoning {{E12_GNN_META_ELO}} internal Elo |
| E13 | How does strength scale with compute? | M5+M6 | @sec:ratings-compute | {{E13_DEPTH_PER_DOUBLING}} Elo per doubling; the third ply gains {{E13_STEP_GNN_H3_GAIN}} |
| E14 | Which model dimensions move strength? | M5+M6 | @sec:ratings-dimensions | depth {{E14_DIM_DEPTH_RANGE}} Elo; concave in log cost ({{E14_QUAD_C}}); epistemic weight {{E14_DIM_EPISTEMIC_RANGE}} [{{E14_DIM_EPISTEMIC_RANGE_LOW}}, {{E14_DIM_EPISTEMIC_RANGE_HIGH}}] |
| E15 | Which tested curve best describes internal ratings over observed costs? | M5+M6 | @sec:scaling-form | quadratic in log cost preferred (Akaike weight {{E15_FORM_DEPTH_WIDTH_QUADRATIC_AKAIKE}}); its fitted change per doubling near three plies is {{E15_DW_QPD_H3}} Elo |
| E16 | Do the dimensions interact with depth? | M5+M6 | @sec:interactions | no interaction detected: depth carries {{E16_FIT_EPISTEMIC_DEPTH_SHARE}}% of the variance; additivity $p$ = {{E16_FIT_EPISTEMIC_P}} ($\omega$), {{E16_FIT_PRAGMATIC_P}} ($\lambda$) |

: Experiments, the question each answers, and where it is reported.
{#tbl:evidence}

Across these experiments, win counts describe play against the recorded
opponents. The seeded schedules support reproducibility and controlled
comparisons within the evaluated settings. Declarations record modelling
assumptions, while the M7 calibration and synthetic recovery studies
identify where values are estimated from data.
