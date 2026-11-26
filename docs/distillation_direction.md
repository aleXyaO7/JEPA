# Distilling a Student World Model from a Teacher

## Goal

Distill a small **student** world model from a larger **teacher**, and study three ways the student might fail:

1. It loses **velocity and acceleration** information over long context windows.
2. It reacts badly to **external actions**.
3. Its **embedding space collapses**.

## Choosing the teacher

The teacher decides whether all three failure modes can be tested.

| Option | Teacher | Student | Consequence |
|---|---|---|---|
| A | **V-JEPA 2 ViT-L** (300M parameters, already downloaded) | LeWM-sized (~15M parameters, 192-dimensional embeddings) | Learned from video only, without actions. A student that ignores actions would just be inheriting this. |
| **B (recommended)** | **DINO-WM** (frozen DINOv2 encoder + learned predictor) | LeWM-sized | Takes actions as input, so all three failure modes are testable. We have official checkpoints for 3 environments (PushT, Wall, PointMaze). |
| C | V-JEPA 2-AC (Meta's action-conditioned V-JEPA 2) | LeWM-sized | Takes actions, but was trained on real robot footage that doesn't match our simulated environments. |

**Recommendation:** use DINO-WM as the main teacher, and add V-JEPA 2 as a second teacher. Comparing the two separates weaknesses inherited from a video-only teacher from weaknesses caused by distillation itself.

## Failure mode 1: losing velocity and acceleration

This is the most promising of the three.

- **Why it's plausible:** LeWM and DINO-WM both see only **3 past frames**, spaced 5 environment steps apart. That is enough to estimate velocity but barely enough for acceleration, so over longer predictions the motion information has to be carried inside the latent.
- **Existing evidence:** our failure trajectories already look like motion-tracking errors.
  - The Reacher fingertip reaches the goal around step 15, then drifts away.
  - LeWM spins the PushT block past its goal pose.
- **How to test:** train small linear probes that try to read **position, velocity and acceleration** from the model's latent at each prediction step, and compare teacher with student. If the hypothesis holds, the student's velocity and acceleration readouts degrade faster than the teacher's while position stays readable.
- **Data:** ground-truth velocities are already logged in our traces: PushT agent velocity, and joint velocities for Reacher and Cube. The DMC pendulum, cartpole and acrobot models now training depend almost entirely on velocity, which makes them ideal test cases.

## Failure mode 2: sensitivity to external actions

This needs a sharper definition first. "Sensitive" can mean two different things:

- **The student over-reacts:** small changes in action produce large changes in its prediction. This is a stability problem.
- **The student under-reacts:** it ignores actions and predicts the most likely future regardless of what the agent does. With a video-only teacher, this is exactly what we'd expect.

**How to test:**
- Perturb the actions and measure how far the predicted latent moves.
- Check whether the model ranks candidate action sequences in the same order the simulator does. This ranking measure matters most for planning, because a planner only works if the model can tell good actions from bad ones.

**Related finding (possible fourth failure mode):** our variation tests showed sensitivity to **appearance**, not actions. Changing the TwoRoom background colour dropped LeWM's success from **86% to 22%**, even though the task was unchanged.

## Failure mode 3: embedding-space collapse

This needs care if it is to be a real finding.

- Distilling toward a **fixed teacher** normally prevents *full* collapse, because the targets cannot shrink.
- What can still happen is **partial collapse**: the student uses only a few of its 192 dimensions and squashes information it treats as unimportant.
- **How to test:** count how many dimensions the student's embeddings effectively use across a dataset, per environment, and compare with the teacher.
- **Baseline:** LeWM already includes a regularizer designed to prevent collapse, which makes it a natural point of comparison.

## Proposed plan

1. **Diagnose first.** Before trying any fixes, measure all three failure modes in teacher and student across our existing environments. A failure mode only counts if it shows up in the student and not the teacher.
2. **Connect to planning.** Show that the size of each failure predicts where planning fails, using the trajectory traces and success rates we already collect.
3. **Fix.** Test one targeted remedy per failure mode:
   - a loss that matches velocity and acceleration, or a longer history window
   - a contrastive loss that forces the model to distinguish actions
   - a term that prevents collapse

## What is already in place

- Pretrained teachers: DINO-WM (3 environments), V-JEPA 2 ViT-L
- Pretrained LeWM students: 4 environments (PushT, TwoRoom, Reacher, Cube)
- About 15 more student-scale environments in the training pipeline
- Logged ground-truth states for probing
- Tools that trace trajectories and generate figures

## Open questions

1. Which teacher and student do we intend to use?
2. Does "sensitive to external actions" mean the student **over-reacts** or **under-reacts**?

## Suggested first step

Run the **velocity and acceleration probes** on the four LeWM checkpoints and on DINO-WM. This needs no training.
