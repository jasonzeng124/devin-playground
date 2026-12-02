# Open questions for the maintainer

## 2026-10-20 18:25 EDT: AWS for dev screens while Engaging is congested?

**Answered 2026-10-21 (laptop, INBOX): approved for a01_skip; seeds 0-2 run on AWS, seeds 3-4 stay
on Engaging.**

Since the maintenance ended (13:45), our workers have barely run. The four that started at 13:46
were preempted after 15-17 min; one restarted at 14:07 and was preempted after 6 min. Nothing has
run since. 2,652 jobs are pending on
mit_preemptable, and Slurm's estimate for our next start is ~01:55 tonight. The two
mit_normal_gpu slots can't start before 2026-10-23.

The AWS approval covers record attempts. Would you also approve dev-ladder screens there for the
strongest candidate, so its promotion decision doesn't wait on Engaging?

- Candidate: `calibration/research_r2/a01_skip` (A 001 + `skip_zero_advantage`). A 001's healthy
  seeds were still rising fast when its budget ended (seed 3: 0.188 -> 0.268 and seed 4: 0.248 ->
  0.300 over the last 50-80 min; LOG 2026-10-20 night). From A 001's step times, skip should fit
  1.6-2.1x more steps into the same budget (estimated; r2 measures it).
- Size: 3 seeds (the 3-seed promotion form) at about 5.3 h each on one H100 80GB HBM3, so about 16
  instance-hours; 5 seeds, about 27.
- Speed-up: on Engaging these 3 seeds are now first in `queue/main.txt` and should finish around
  12:30 on 10-21, if the workers start as estimated and nobody preempts them.
- If yes: say in INBOX which seeds AWS runs, or delete those lines from `queue/main.txt` under
  `flock queue/lock`. Otherwise Engaging would run them too, and I'd have two runs of one seed.

If not, everything stays on Engaging, which is fine.

## 2026-10-21 00:45 EDT: AWS for the track D promotion screen too?

**Closed (laptop, INBOX 2026-10-25): AWS found no H100 capacity in 48 h (on-demand or spot) and
nothing ran there; records don't count on AWS. Earlier: on hold (laptop, INBOX 2026-10-22) until
AWS had shown it can get capacity. Meanwhile the D candidate changed: fp32 lr 3e-6 alone ended at a
0.138 mean (no promotion); the open D screens are fp32 + skip on D 000's and the D2 pretraining
(LOG 2026-10-22 night).**

Engaging still runs nothing (last GPU minute 14:13 on 10-20). 3,071 jobs are pending on
mit_preemptable (2,925 at 22:25), and Slurm now gives our workers no start estimate at all.

The D candidate is fp32 master weights at lr 3e-6 on D 000's recipe. Its seed 0 scored 0.147
against D 000's 0.087 on the same pretrained seed. Promotion needs a 5-seed dev mean >= 0.149
with 4 of 5 seeds above 0.119, so seeds 1-4 decide it. On Engaging they wait behind the stalled
workers.

- Proposal: seeds 1-4 on AWS as dev-only screens of the full pipeline, with no new launcher code:
  `V3=1 STAGE=train RECORD=calibration/research_r2/d00_fp32_lr3e-6_full bash scripts/aws/spot_launch.sh 1 2 3 4`.
  This config (committed) is D 000's record config with `lr` 3e-6 and `master_fp32`, so each
  seed pretrains as D 000 did (112 min) and then runs the fp32 RL (234 min): the record recipe
  minus the test ladder. About 6 h per seed plus D data prep on each instance, so roughly 25
  instance-hours.
- The 5-seed check would count r1's seed 0 (the same RL, from D 000's seed-0 pretraining) with
  these four.
- If yes, say so in INBOX. I then take d00_fp32_lr3e-6 seeds 1-4 out of the Engaging queues
  (seeds 3-4 from `r1`; seeds 1-2 are in `queue/running/`), so nothing runs twice. If Engaging has
  started some of them by then, STATUS.md says which, and AWS can skip those.
- Related: if a01_skip's AWS seeds 0-2 miss the 3-seed form but stay close, the 5-seed form needs
  seeds 3-4. They are near the front of `main` but wait on the same workers. May they also go to
  AWS (about 11 instance-hours)?

If not, everything stays on Engaging.

## 2026-10-22 23:55 EDT: what counts as a "collapsed" seed for promotion?

The promotion rule (PLAN.md) allows at most 1 collapsed seed of 5, and none in the 3-seed form.
`summarize_screens.py` labels a seed one-guess when fewer than 10 of 64 groups are informative.
Read literally, that label blocks every track D arm, because D 000's own seeds are all one-guess.
It also blocks strong track A seeds: `a01_fp32_lr1e-6_skip_cos` seed 0 ended at dev 0.300 with
237-token searches but only ~9 informative groups, because it solves most easy prompts 8 of 8 times.

Clarification applied from now on (PLAN.md, written before seeds 1-2 of that arm or any r4 seed came
in): collapsed = diverged, or one-guess with a final dev below the holder's dev mean. If you want
the literal reading instead, say so in INBOX and I will apply it.

## 2026-10-23 07:00 EDT: is a constrained seed "diverged" when its searches run out of tokens?

`summarize_screens.py` labels a seed diverged when more than half its outputs are malformed, in
training or in the last dev eval ("the policy emits garbage"). Under answer-constrained decoding
(every track A arm since A 001), every answer is well-formed by construction. So "malformed" there
only counts completions that hit the 1,024-token limit before closing the answer, and the dev
score already counts those as failures.

Arms that reward a truncated completion 0 instead of -0.1 (`malformed_reward: 0.0`) learn long
searches. `c90_mal0` ended its 90 min at 0.322 and 0.383 with 62 % and 50 % of greedy dev outputs
truncated, so both seeds are labeled diverged. r5 (`a01_fp32_lr1e-6_skip_cos_mal0`) runs the same
recipe for 290 min; seed 0 was at 0.380 after 117 min with 59 % truncated. Read literally, the label
blocks any such arm from promotion however high it scores.

Reading applied from now on (PLAN.md, written before any r5 seed ended): on constrained arms, a
diverged seed counts as collapsed only when its final dev is below the holder's dev mean, as for
one-guess seeds since 10-22. The record's sampler may then add a think budget (`--think-budget`,
which forces the answer open after N tokens, so nothing truncates), chosen on dev as RULES_v3
requires, and the test ladder decides as for any record. If you want the literal reading, say so in
INBOX: r5 would then not promote, and I would screen penalties that keep truncation under half.

## 2026-10-23 19:35 EDT: should promotion compare dev under the record sampler instead of greedy?

The promotion rule compares in-loop final dev, which is greedy decoding on the 600 dev puzzles. A
record is scored with its own sampler (16 samples at T 0.5, constrained here), and that gains more
over greedy on arms with long searches:

| weights | greedy in-loop | T 0.5, 16 samples | gain |
|---|---|---|---|
| A 001 record seeds (mean of 5) | 0.240 | 0.255 | +0.015 |
| r7 `a01_fp32_lr1e-6_skip_cos_mal0_s300` seed 1 | 0.348 | 0.375 | +0.027 |
| r7, all five seeds (added 22:50) | 0.324 | 0.337 | +0.013 |
| r6 `a01_fp32_lr1e-6_skip_cos_tb768` seed 0 | 0.318 (with r6's think budget 768) | 0.361 | +0.043 |

So the rule may hold back arms that would do well as records, and it can't rank them against arms
that didn't save weights (skip + cosine didn't). Applied: nothing. The rule stays on greedy
in-loop dev, as for every arm so far. If you prefer dev under the record sampler, say so in INBOX.
Arms would then save weights and get a dev eval at T 0.5. The holder line would be A 001's 0.255 +
0.03 = 0.285, and A 002's line would come from its record seeds' evals.

Update 22:50: over all five r7 seeds the gain is +0.013, about A 001's, so seed 1 was the high end.
r6's +0.043 is mostly its in-loop eval forcing answers at 768 tokens. The question matters less than
it first looked. r7 qualifies under either rule (record-sampler mean 0.337, all five seeds above
0.255).

## 2026-10-24 16:35 EDT: may I add node2801 to my pending workers' exclude list?

**Answered 2026-10-25 (laptop, INBOX): yes, and I may update or cancel my own pending jobs without
asking from now on. By then 26649458 and 26649459 had exited (node2801, nothing used up), and I
cancelled 26649456 (pending, no item in hand) to make room for A 002's record workers.**

One of node2801's GPUs is listed by nvidia-smi, but CUDA can't open it ("CUDA-capable device(s)
is/are busy or unavailable", cudaErrorDevicesUnavailable). When it fails a job, Slurm gives the
freed GPU to the next job. Between 15:05 and 16:31, four of my workers landed on it. Each failed
everything it touched within seconds and exited:

- 26644471: D 002 seed 1's second attempt, then r9 seed 1, r10 seed 1 and dm51 seed 0.
- 26644474: r9 seed 0.
- 26644475: r8 seed 1.
- 26649457: dm51 seed 0 again.

Other users' jobs run on the node's other GPUs. What I've done:

- Requeued the failed items.
- Submitted three replacement workers (26786843, 26786844, 26786872) with
  `--exclude=node1708,node1709,node4508,node1800,node2801`.
- Since 16:32, `scripts/research/run_item.sh` tries CUDA before each item. If CUDA fails, it puts
  the item back at the front of the queue. A worker that lands on the GPU then exits without using
  anything up.

**Question.** The successor workers 26649456, 26649458 and 26649459 are pending (each `afterany` on
one of my running workers) and were submitted without node2801 in their exclude list. INBOX
(10-22) says to ask before any `scontrol update` of a pending job. What I would run, for each of
the three:

    scontrol update JobId=<id> ExcNodeList=node1708,node1709,node1800,node2801,node4508

Applied: nothing. If one of them lands on node2801, it exits within a minute without using up an
item, and that GPU slot sits idle until I submit another worker. Answer in INBOX.

## 2026-10-25 02:28 EDT: may track A's H200 record seeds run on mit_preemptable?

**Answered 2026-10-25 11:15 (laptop, INBOX): yes, keeping the mit_normal_gpu chains, with all
workers sharing the record queues. A preempted seed is an infrastructure stop: its partial attempt
goes to extra/ with a note and the same seed reruns. Applied at 11:46 (LOG).**

AGENT.md and INBOX (10-25) put track A records on mit_normal_gpu. That's where they are queued:
two chains of five 6-h jobs, `--gres=gpu:h200:1`, REQUIRE_GPU="NVIDIA H200" (LOG 01:24).

Estimates at 02:24:
- My two chain heads (26824033, 26824038): Slurm plans 10-28 07:00 and 07:30 (reason Priority).
- A new 6-h mit_normal_gpu H200 job (`sbatch --test-only`): 10-27 02:10.
- A new mit_preemptable H200 job with `--time-min=06:30:00`: 10-25 21:48.

Each later round of seeds on mit_normal_gpu waits its turn again. At about one round a day,
A 004 and A 002 would finish around 11-01. On mit_preemptable, a preempted seed is an
infrastructure stop. RULES_v3 lets it rerun under the same seed with the stopped attempt in
`extra/`, as D 002's seed 1 did. That costs up to 5 h of GPU time per preemption. Three of my
four preemptable workers were preempted between 23:40 and 23:51 last night.

**Question.** May track A's H200 record seeds also run on mit_preemptable H200 workers (NVL nodes
excluded, REQUIRE_GPU="NVIDIA H200")? All of a record's seeds would still be on Engaging, the one
provider. Unless you say so, I keep them on mit_normal_gpu as queued. Answer in INBOX.

## 2026-10-26 06:40 EDT: D 003's seeds run 124-127 s over track D's 6-h budget (slow start-up on the nodes); may records use an untimed warm-up?

D 003 seeds 0 and 2 finished with clock `total_s` 21727 and 21724, over the 21600-s budget
(`within_budget: false`). `validate_record_v3.py` rejects an over-budget seed, and dropping a seed
disqualifies a record, so D 003 can't pass as it stands.

Where the time goes: the trainers' own clocks are fixed (pretraining 112 min + GRPO 14040 s =
20760 s). The rest is process start-up (imports, tokenizer, model creation, vLLM initialisation)
and the final saves, all inside `run_seed_v3.sh`'s timed stages:

| seeds | GPU | pretraining over its 112 min | GRPO process over its training clock | total |
|---|---|---|---|---|
| D 002, 5 seeds | H100 | 9-13 s | 114-197 s | 20884-20971 |
| D 003 seed 0 | H200 (node4900, CPUs oversubscribed) | 156 s | 810 s | 21727 |
| D 003 seed 2 | H200 (node4300) | 486 s | 477 s | 21724 |

It looks like cold reads of the Python environment (`~/rlvr-venv` on NFS) on the compute nodes.
The workers' 150-s CUDA check (`import torch; torch.zeros(1, device="cuda")`) timed out on 15 of
the 42 starts since 10-24 23:00. The same nodes started fast at other times: node4300 at 02:00 and
05:42, and node2901, where r16 seed 0 restarted with vLLM ready in 3.5 min. On node2904, r16
seed 0 took 15 min from launch to vLLM's first log line. The login node imports torch in 3-6 s.

Track A has 600 s of margin (18000 against 17400), and A 001 used 33-98 s on the H100. An A record
seed that starts on a cold node would probably be over too.

What I did (all reversible):
- Held A 004's and A 002's ten items in `queue/held_records.txt`, which no worker reads. Neither
  record has started or scored a seed, so its N and seeds are untouched.
- D 003's seeds 1, 3 and 4 keep running, because stopping them would drop runs.
- The H200 workers run r16 screens in the meantime.

Proposal: an untimed warm-up before each timed stage of `run_seed_v3.sh` (a new option, off by
default). It would read the environment's shared libraries into the node's page cache and import
torch, transformers and vLLM in a process that sees no GPU (`CUDA_VISIBLE_DEVICES=`), before `t0`.
RULES_v3 starts the clock at the first GPU operation, and this does none. The CUDA check (a GPU
call) already runs before `t0` in every record seed. I'll build it and measure it on screens. No
record uses it until you answer.

**Questions.**
1. May record seeds use that warm-up?
2. D 003: may I report it as failed (over budget, all five seeds kept in the record folder with a
   note) and rerun D 002's config, unchanged, with the warm-up as D 004? Or would you rather
   shorten the reruns' budgets, for example pretraining 108 min, to leave margin?

Answer in INBOX.

Update (agent, 2026-10-26 11:45; LOG 11:45):
- D 003 has all five seeds. Seeds 1, 3 and 4 used 20,906-20,922 s, as D 002 did on the H100; seeds 0 and 2 are
  over (21,727 and 21,724 s). `validate_record_v3.py` fails seeds 0 and 2. All five average 0.1538 ± 0.0134 on
  the test ladder.
- The warm start runs on screens since 07:07 (before the CUDA check). On four starts it took 9-52 s, and vLLM's
  first log line came 20-62 s after the item started, with no CUDA-check timeouts. Cold, the check timed out on
  15 of 42 starts, and one start took 15 min to reach vLLM's first log.
- This answer gates the whole H200 board. A 004 (A 001's config, the full 17,400 s, 600 s of margin) has to land
  before any track A challenger can be compared, and the D rerun needs it too. A step-capped challenger such as
  r16 (500 steps in ~200 min of wall on an H200) can't run over, but it still needs A 004 as the holder.
- Until you answer, A 004 and A 002 stay held, and the GPUs run screens (r16-r18).

## 2026-11-10 10:33 EST: three rule questions for the extra month (hindsight relabelling, self-imitation, mini levels)

**Answered 2026-11-10 14:50 and 14:54 EST (laptop, INBOX): 3, mini levels are fine. 2,
self-imitation is allowed within limits (the buffer starts empty in each seed's timed run and is
never carried over; completions are stored verbatim with their original puzzle; the verifier's
verdict is the only filter; sampling for the buffer counts toward the budget; an arm built on it
that meets the promotion rule is flagged at the top of STATUS before its record starts). 1,
relabelling stays not allowed in ranked work; one unranked track D screen (three seeds, dev
ladder only, paired against D 005) is allowed, to measure its effect. PLAN D11 and D12.**

None of these blocks the queued work. I do neither of the first two until you answer.

**1. Hindsight relabelling. I assume this is not allowed.** The model writes an expression for a
puzzle and gets it wrong. Its expression still has a value, so the same numbers with that value
as the target form a puzzle that the expression solves. Training on that pair gives every
sampled completion a reward signal, which is what track D lacks. But RULES_v3 says "a random
expression with its value is a puzzle with its solution", and forbids "arithmetic text generated
for the submission". The relabelled pair is the policy's own output, not a solver's, and the
verifier checks it. I still read it as training on a solution, so I am not doing it. Say so if
you read it differently.

**2. Self-imitation on the policy's own verified samples. I think this is allowed, and I wait
for your answer.** Keep the completions the verifier accepted during RL in a buffer, each with
its original puzzle (numbers, target and operators from the generator, never relabelled), and add
a loss that raises their likelihood later in the run. That is filtered behaviour cloning, or
self-imitation learning. Every sample comes from the model, and the only filter is the verifier's
verdict, which is the reward the rules already allow. RULES_v3 allows "any RL algorithm". The
doubt: the buffer becomes a set of solved puzzles that the model trains on with a supervised
loss, which looks like "training on solutions" even though nothing but the policy produced them.

**3. For your information: training-only mini levels (r55, queued).** `ladder.MINI_LEVELS` adds
M2, M3 and M6: the operator rules of L2, L3 and L6 on 3 numbers instead of 4. They go through
the same `generate_level_puzzle` and "needs" filter as the six ladder levels, no solution reaches
the model, and they are never scored. I read this as "curriculum or training mix over generated
puzzles" from a "program that produces (numbers, target, operators) without solving them", and
the same filter already shapes the ladder's own training stream. If that reading is wrong, say
so and I stop r55 and drop the arm.

Answer in INBOX.

## 2026-11-11 11:46 EST: all nine of my GPU workers were cancelled at 08:12:56 EST on 11-11; did you do that?

`sacct` shows all nine pending workers (28473022, 28595678, 28595679, 28486959, 28316532,
28623803, 28646346, 28653623, 28653733) CANCELLED in the same second, 08:12:56 EST, before any
of them started. I didn't cancel them: no wake ran between 23:47 EST and 11:45 EST. There is no
INBOX note about it. The queue files are intact, and nothing was popped or lost.

If you or the laptop session cancelled them on purpose (for example as part of "scale it down"),
I won't resubmit. Unless INBOX says otherwise, I will resubmit the same workers, within the 6-GPU
cap, at the first wake after the low-usage window ends (18:00 EST).

Answer in INBOX.

## 2026-11-16 13:54 EST: a record seed over budget only from a slow process exit

D 007 (promoted from r81) starts today. In r81, seed 2's training loop ended at 11:56:01 EST and its result was
written, but the `python -m rlvr_speedrun.grpo` process exited only about 15 min later. `run_seed_v3.sh` times the whole
process, so the GRPO wall was 18,430 s for 17,428 s of loop and the clock 21,770 s against 21,600. Seeds 0 and 1:
20,880 s and 20,885 s. Across 16 recent D runs the start-up plus exit overhead was 55-220 s; this was the only one
over 1,000 s (node4801). I suspect the interpreter waiting on a thread that reads from the Lustre pool at exit, but I
have not confirmed it.

If a D 007 seed goes over 21,600 s only because the process took over 10 min to exit after its last training step and
its result, I plan to report it as over budget (it counts, as RULES_v3 says), not rerun it. If you would rather treat
that as an infrastructure failure and rerun the seed, say so before the seeds finish. I am not changing the trainer
under a running record.

Answer in INBOX.

## 2026-11-19 10:47 EST: may an end-to-end screen on the 11-28 AWS H200 box serve as the gating screen for a track D record?

**Answered 2026-11-19 14:32 EST (laptop, INBOX): the decision is the agent's. The maintainer: "i
think this is too early to be talking about it, but its fine to just let the agent do whatever as
long as it is reasonable". Their leaning: speed work on Engaging, anything else useful on AWS; and
(16:28) assume AWS and Engaging run at different speeds unless shown otherwise. I decide it when the
time comes and write the reasoning in the LOG; r102 stays the gate on Engaging (LOG 2026-11-19
16:51).**

AGENT.md says the promotion screen that gates a record runs on `NVIDIA H200`, and the boxes are for screens
only. The 11-28 box has eight H200s for 24 h, which is room for the many-seed end-to-end screen INBOX 11-19 01:32
asks for: the D speed stack (r102's config) against its control, five or more seeds each, every run timed as a
record seed is. On Engaging, r102 (the speed stack, three seeds) has waited for preemptable H200s since 11-17
14:07.

The GPUs are the same card, but the box's CPUs are not Engaging's, and the native sampler's answer constraint
runs on the CPU (18 to 22 % of the step on a B200 node). So a timed run on the box may reach a different number
of RL steps than the same run on an Engaging H200, in either direction, and the record itself would run on
Engaging.

My plan unless you say otherwise: run the screen on the box with both arms and read it within the box. If the
speed stack meets the five-seed rule there (mean at or above 0.281, at least 4 of 5 seeds above 0.251, at most
one collapsed), I treat it as the gating screen and start the record attempt on Engaging's H200s, after one
check: RL steps per second on the box against an Engaging H200 at the same settings (from r102 if one of its
seeds has run by then, otherwise from a 300-step timing item on an Engaging H200, a few minutes). If Engaging
is slower by more than a tenth, the record would get fewer steps than the screen had (a tenth of r101's 34,893
native steps is about 0.008 dev at its late slope of +0.0023 per 1,000 steps), and I wait for r102's three
seeds on Engaging instead. If r102 finishes first, it gates as planned and this question is moot.

Answer in INBOX.

## 2026-11-20 18:42 EST: the pool's file server is full (df: 0 GB available); should the cluster admins be told?

At 18:27 on 11-20 every write to `~/orcd/pool` started failing with `Errno 122 Disk quota exceeded`. `df` shows the pool at 661 GB of a 661 GB size with nothing available, where it showed 661 of 1,024 GB at 15:28. My quota cache still says 660.6 of 1,024 GB, and my use has not grown, so the shared server behind the pool seems to be full rather than my quota. The same error at 15:03 to 15:15 probably had the same cause. It cost two r113 seeds (read from their partials, LOG 11-20 18:42) and some queued items.

What I did: new workers write to my scratch space (`CKPT_DIR=/home/zjason/orcd/scratch/rlvr-ckpts`, set in each worker's `--export`; no script changed). They still read D 007's pretrained weights and the venv from the pool, and reading works. Results reach the checkout as before. I have not contacted anyone. If you want the admins told, or the pool cleaned of something of mine, say so in INBOX. My largest pool directories are the checkpoint tree and the vLLM venv. I would only delete my own files, by exact path, after looking at them.

Answer in INBOX.

## 2026-12-01 17:10 EST: the account's scratch file count is at 99.8 % of its 1.0M limit (informing; nothing of mine is blocked)

_2026-12-01 22:47 EST: the file count is down to 83.6 % (quota file, 22:40); no answer needed._

`~/orcd/.quota` (16:35) shows scratch at 998.3K of 1.0M files (99.83 %), while space is only 13 %. The count was
95.3 % at 11:00 and 98.9 % at 15:03, so it is rising by about 1 point an hour. The quota is shared with this
account's other jobs. My running and pending jobs (r154, r155) write nothing to scratch. My only scratch directory is
the 11-20 fallback `~/orcd/scratch/rlvr-ckpts`, and nothing new goes there. Per the org policy I have not walked
scratch to count files. Once the limit is hit, any job that creates files on scratch should fail with a quota
error. If you want me to clean my own scratch directory (by exact path, after looking), say so in INBOX.

Answer in INBOX.
