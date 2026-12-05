# Week 30: Reinforcement Learning I (Days 203–209)

Week 30 starts reinforcement learning: an agent acts in an environment and learns from rewards rather than from right answers. Day 203 builds the week's two environments from scratch (Sutton and Barto's cliff walk, and CartPole from its equations of motion); Day 204 solves the grid exactly as a Markov decision process; Day 205 learns it from experience with Q-learning; Days 206–208 learn CartPole with a deep Q-network, REINFORCE and an actor-critic, all in NumPy on Day 136's layers; Day 209 compares exploration strategies (epsilon-greedy and UCB) and runs the week's agents once on episode streams no day has used. Days 203–208 each get the full-depth lesson plus a short `dayNN_exercise.py` holding that day's part. Settings are chosen on one stream of episodes (A) and reported on another (R). See [`full_syllabus_days_1_365.md`](../full_syllabus_days_1_365.md) for the week's plan.

## Day 203 — What is reinforcement learning: two real toy environments
[`day203_rl_environments.py`](day203_rl_environments.py) builds the week's two environments from scratch, with the reset/step interface Gym made standard: Sutton and Barto's 4 x 12 cliff walk, and CartPole written from its equations of motion (Barto, Sutton and Anderson 1983). No learning yet: hand-written policies set the bar. Choices are made on one stream of episodes (A) and reported on another (R).

- **The loop:** a random agent on the cliff walk took 9,142 steps and fell 895 times in one episode; the return computed backwards with the recursion G = r + gamma G matched the forward sum (-131.1189 at gamma 0.9).
- **Routes and the discount:** the edge route scores -13 and the safe route -17; at gamma 0.5 they differ by only 0.00023. On a slippery grid (1 move in 10 random) the safe route won, -36.5 against -55.5 over 1,000 episodes.
- **The physics checks out:** a pole tipped by 0.001 rad should grow as cosh(lambda t), lambda = 3.9719 per second; the simulator gave 0.003443 rad after 0.5 s against 0.003712, and 0.003683 with steps ten times smaller (Euler's method, converging).
- **CartPole policies on R (100 episodes):** random 21.4 steps, pushing towards the lean 41.4 (every episode ended with the pole falling), lean plus spin 479.3 (its 14 failures were all the cart leaving the track), and a rule on all four numbers chosen on A reached the 500-step limit in all 100.
- **Noise:** averages of 5 episodes of the same rule ranged from 424.8 to 500.0; of 100, from 467.7 to 489.1. The same rule averaged 488.8 on A and 479.3 on R.

Study guide: [`day203_rl_environments_complete_guide.pdf`](day203_rl_environments_complete_guide.pdf) · Syntax walkthrough: [`day203_syntax_line_by_line.pdf`](day203_syntax_line_by_line.pdf) · [Run output](day203_run_output.txt)

Exercise: [`day203_exercise.py`](day203_exercise.py) holds `GridWorld`, `CLIFF`, `cartpole_deriv`, `CartPole`, `run_episode`, `discounted_returns` and `linear_rule`. Its hand checks: moves into a wall, the cliff and the goal, the returns of [1, 1, 1] with gamma 0.5 (1.75, 1.5, 1), one CartPole push from rest, and the growth rate 3.9719. [Exercise output](day203_exercise_run_output.txt)

![The agent-environment loop](rl_loop_diagram.png)
![Routes, the discount, the random agent, the physics check and CartPole policies](rl_env_results.png)
