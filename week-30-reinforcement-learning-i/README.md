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

## Day 204 — Markov decision processes: solving the grid exactly
[`day204_mdp.py`](day204_mdp.py) writes Day 203's cliff walk down completely as a Markov decision process — a table P[s, a, s'] of next-state chances and R[s, a] of expected rewards, built from the environment's own rules — and then computes, rather than learns: the value of any policy, and the best policy, by policy evaluation, value iteration and policy iteration. Every computed number is checked against the simulator on stream R.

- **The model matches the simulator:** P is 48 x 4 x 48 and every live row sums to 1; on the slippery grid, "right" from cell 25 reaches cell 26 with chance 0.925 (0.9 + 0.1 / 4), and 100,000 simulated steps differed from P by at most 0.0018.
- **The random agent's exact value is -65,375.1.** Day 203 estimated it from 100 episodes as -72,384 — -1.11 standard errors away, ordinary noise; 2,000 new episodes averaged -63,627 (standard error 1,417).
- **Iterative evaluation slows as gamma nears 1:** 31, 198 and 2,034 sweeps for gamma 0.5, 0.9 and 0.99, each matching the one-call linear solve to 1e-6 or better.
- **Value iteration:** 15 sweeps (the largest change was exactly 1 for 14 sweeps, the distance of the farthest cell, then 0) to the edge route, worth -13.0; policy iteration from the random policy took 10 rounds and reached identical values.
- **The slippery grid:** the best route climbs away from the cliff as moves get less reliable (1 row above it with no slip, 2 at slip 0.05 and 0.1, 3 at slip 0.2). At slip 0.1 the computed value is -20.71; 10,000 simulated episodes averaged -20.62 (standard error 0.19). Day 203's hand-written routes scored -55.5 and -36.5 on the same grid.

Study guide: [`day204_mdp_complete_guide.pdf`](day204_mdp_complete_guide.pdf) · Syntax walkthrough: [`day204_syntax_line_by_line.pdf`](day204_syntax_line_by_line.pdf) · [Run output](day204_run_output.txt)

Exercise: [`day204_exercise.py`](day204_exercise.py) holds `mdp_from_grid`, `evaluate_exact`, `evaluate_iter`, `q_values`, `greedy`, `value_iteration` and `policy_iteration`. Its hand checks use a three-cell corridor S . G: best values [-2, -1, 0], -1.9 with gamma 0.9, and the random policy's [-12, -8, 0] solved on paper; plus the slippery chance 0.925 and expected reward -3.475. [Exercise output](day204_exercise_run_output.txt)

![One Bellman backup](mdp_diagram.png)
![Best values and policies, value iteration settling, the random policy simulated against its exact value, the slip, and sweeps against gamma](mdp_results.png)

## Day 205 — Q-learning from scratch: learning the grid without a model
[`day205_q_learning.py`](day205_q_learning.py) gives the agent no model at all — only the reward and next state after each of its own steps — and learns action values Q(s, a) by Q-learning and by its on-policy twin SARSA. Day 204's exact answers are the answer key: Q*, the best values, and exact evaluation of whatever policy was learned. Settings are chosen on one stream of runs (A) and reported on another (R), 10 runs each.

- **Q-learning finds Q\* on the route that matters:** after 500 episodes the largest gap between learned Q and Day 204's Q\* on the 13 steps of the best route was 0.0e+00 (over all 148 state-action pairs, 2.6); the greedy route was the edge route (-13) in all 10 runs.
- **SARSA collects more while learning:** -26.73 per episode over the last 100 episodes against Q-learning's -50.29, because its target includes its own random steps and it learns a route along the top row (-17). Q-learning walks the optimal route but explores right beside the cliff; the exact value of that behaviour is -50.41.
- **The best possible while exploring is computable:** acting at random 1 time in 10 is exactly Day 204's slip-0.1 grid (gap 0.0e+00), whose best value is -20.71; SARSA's behaviour scores -23.56 and its greedy route is still changing (2 to 4 different routes over the last 100 episodes).
- **Step size, chosen on A:** Q-learning's reward hardly depends on alpha (-69.54 to -55.15) but its route settles after 25.1 episodes at alpha 1 against 301.2 at 0.1; SARSA collapses at large alpha (-84.29 at alpha 1, where 10 of 10 final greedy policies loop). Chosen: 0.9 for Q-learning (-54.89 on R), 0.5 for SARSA (-36.55 on R).
- **Slippery grid, scored exactly:** learned policies averaged -22.23 (Q-learning) and -22.19 (SARSA) against the best possible -20.71. All 10 SARSA routes climbed to row 0, and Day 204's model says why: exploring 10% on ground that slips 10% is 19% random moves, where the best route climbs to row 0.

Study guide: [`day205_q_learning_complete_guide.pdf`](day205_q_learning_complete_guide.pdf) · Syntax walkthrough: [`day205_syntax_line_by_line.pdf`](day205_syntax_line_by_line.pdf) · [Run output](day205_run_output.txt)

Exercise: [`day205_exercise.py`](day205_exercise.py) holds `eps_greedy`, `td_control` (Q-learning or SARSA), `greedy_walk` and `eps_policy`. Its hand checks: one Q-learning update on a three-cell corridor (-1.5 becomes -1.75), the corridor's values learned exactly (-2 and -1), epsilon-greedy's action frequencies, and the edge route followed from Day 204's Q\*. [Exercise output](day205_exercise_run_output.txt)

![The Q-learning and SARSA updates](td_update_diagram.png)
![Reward while learning, the learned routes, the greedy route during training, the step size, and the slippery grid scored exactly](q_learning_results.png)

## Day 206 — Deep Q-networks: Q-learning with a neural network, on CartPole
[`day206_dqn.py`](day206_dqn.py) replaces Day 205's table with a 4-64-64-2 network built from Day 136's layers and trained with Day 126's Adam, plus the two additions that make DQN work: a replay memory (learn from a random batch of 64 past steps) and a target network (targets from a frozen copy, refreshed every 500 steps). Every setting is fixed in advance, not tuned; the greedy policy is measured every 2,000 steps on stream A, and reports use 100 episodes of stream R.

- **The gradient is checked through the whole network:** 27 weights by central differences, largest relative error 7.4e-08; the Huber loss caps each step's gradient at 1 (9 of 16 steps at the cap in the test batch).
- **DQN learns, then forgets:** in one 40,000-step run the mean length on A reached 500 at 3 of 20 checks and dropped as low as 115.5 in between. The final network lasted 114.4 steps on R; the snapshot chosen on A (after 28,000 steps) lasted 500.0, reaching 500 in 100 of 100 episodes. Most failures were the cart leaving the track, not the pole falling.
- **The values grow at about one step of look-ahead per target copy:** the start Q was 34.2 at 20,000 steps and 58.3 at 40,000, close to (and a little above) the 32.4 and 54.8 that one backup per copy would give, and far below the 99.3 a 500-step policy is worth.
- **The target network is the part it cannot do without:** over 3 runs each, chosen snapshots lasted 489.4 on R for the full DQN, 448.6 without replay, and 9.4 without the target network, where the start Q climbed to 315,673,282.5. Last snapshots averaged 102.0 (DQN) and 142.7 (no replay).
- **Against Day 203's hand-written rules:** random 21.4, lean-and-spin 479.3, all four numbers 500.0; DQN's chosen snapshots 489.4, from a reward of +1 a step and nothing else.

Study guide: [`day206_dqn_complete_guide.pdf`](day206_dqn_complete_guide.pdf) · Syntax walkthrough: [`day206_syntax_line_by_line.pdf`](day206_syntax_line_by_line.pdf) · [Run output](day206_run_output.txt)

Exercise: [`day206_exercise.py`](day206_exercise.py) holds `qnet`, `copy_params`, `Replay`, `dqn_loss_grad`, `train_dqn`, `evaluate` and `load`. Its hand checks: the ring buffer's slots (0, 1, 2, 0, 1), the targets and Huber loss on a network that always outputs [1, 2] (mean loss 0.25), a capped gradient for an error of 3 (loss 2.50, gradient 1), and the value of lasting 500 steps (99.34). [Exercise output](day206_exercise_run_output.txt)

![The DQN loop](dqn_diagram.png)
![One run measured during training, how it fails, the value it learns, and the replay memory and target network removed](dqn_results.png)

## Day 207 — REINFORCE: learning the policy itself, with and without a baseline
[`day207_reinforce.py`](day207_reinforce.py) trains a 4-32-2 policy network (Day 136's layers, Day 126's Adam) that outputs the probability of each action, updating after every episode so that actions followed by more reward become more likely. A second network, the baseline, learns to guess the return from each state, and only the surprise (return minus guess) drives the update. The policy's step size is chosen on stream A (5 runs) and every version is reported on stream R (10 runs).

- **The gradient is checked through the whole network:** 20 weights by central differences, largest relative error 1.5e-06.
- **The estimator itself, measured:** at three fixed policies, the same 2,000 episodes were weighted four ways. The baseline's average agreed with the plain version's (gaps at most 0.8 times their noise level) while its total variance was 1.9 to 2.3 times smaller (160,019 against 69,388 after 15 updates).
- **The usual REINFORCE code follows a different objective:** dropping gamma^t from the weights changed the average gradient by 5.6 times its noise level once episodes were long (67.3 steps); the textbook gamma^t G_t agreed with the whole-return form (ratios 0.8 or less).
- **Learning on R:** with the baseline, the last 100 training episodes averaged 467.4 steps (runs 431 to 498) and all 10 final policies lasted 500 steps on Day 206's evaluation episodes; plain REINFORCE 387.9 and 8 of 10; the textbook form 263.1 and 4 of 10. Better policies play longer episodes, so the baseline version also used more steps (92,552 against 73,991).
- **Against Day 206:** DQN needed a snapshot chosen on A to reach 489.4 (its last snapshots 102.0); REINFORCE with a baseline ended at 500.0 with no snapshot choice.

Study guide: [`day207_reinforce_complete_guide.pdf`](day207_reinforce_complete_guide.pdf) · Syntax walkthrough: [`day207_syntax_line_by_line.pdf`](day207_syntax_line_by_line.pdf) · [Run output](day207_run_output.txt)

Exercise: [`day207_exercise.py`](day207_exercise.py) holds `policy_net`, `softmax`, `probs`, `sampler`, `play`, `weights`, `score_grads`, `reinforce` and `evaluate`. Its hand checks: softmax of [0, ln 3] is [1/4, 3/4], the four weightings of a 3-step episode at gamma 0.5, a 50/50 policy's bias gradient for a right push of weight 2 ([1, -1]), and the sampler choosing right 0.7510 of the time at p = 0.75. [Exercise output](day207_exercise_run_output.txt)

![One REINFORCE update](reinforce_diagram.png)
![Gradient noise of four estimates, which averages agree, the baseline's fit, the step size, learning on R, and each run's final policy](reinforce_results.png)

## Day 208 — Actor-critic: a critic's guess in place of the rest of the episode
[`day208_actor_critic.py`](day208_actor_critic.py) adds a critic to Day 207's policy network. Every K steps (across episode ends) each step gets a target: the rewards up to the end of the chunk plus the critic's guess for the state reached, nothing after a fall. The critic moves towards the targets and the actor follows the advantage, target minus guess. K = 1 is the one-step TD actor-critic; whole episodes give back Day 207's REINFORCE with a baseline. The actor's step size is chosen on stream A (5 runs) for each K and reported on stream R (10 runs).

- **Checks:** the critic's gradient on 19 weights, largest relative error 1.7e-08; a chunk holding a whole 34-step episode gives exactly Day 203's returns (largest difference 0.0e+00).
- **A new critic's signal:** under random play, 32-step targets favoured the right actions from the first 1,536 steps in all 5 critics (mean +2.059); one-step targets started at +0.028 (3 of 5 the right way round) and all 5 were right only from step 7,681. While a new critic is flat, r + gamma V(s') is the same for every step except a fall.
- **Bias and noise, measured:** at Day 207's three fixed policies and 2,000 episodes each, after 15 updates the one-step advantage had 4.3 times less variance than the whole return (16,216 against 69,388) but its average sat 5.2 noise levels from the true gradient; the gap fell as the look-ahead grew (3.5, 1.4, 0.7 for n = 4, 16, 64).
- **Learning on R:** K = 1 failed (final policies 36.2 steps, 0 of 10 at 500); K = 8 reached 271.1 (0 of 10); K = 32 432.3 (6 of 10); K = 128 400.8 (7 of 10). None beat Day 207's REINFORCE with a baseline (500.0, 10 of 10). Every run got 300 episodes, so better policies also used more steps (K = 1 11,513 on average; K = 128 84,351). Smaller step sizes and a faster critic, tried while building the lesson, did not make one-step learning reliable either.

Study guide: [`day208_actor_critic_complete_guide.pdf`](day208_actor_critic_complete_guide.pdf) — Syntax walkthrough: [`day208_syntax_line_by_line.pdf`](day208_syntax_line_by_line.pdf) — [Run output](day208_run_output.txt)

Exercise: [`day208_exercise.py`](day208_exercise.py) holds `critic_grads`, `kstep_targets`, `actor_critic` and `nstep_advantage`. Its hand checks: the targets of 3-step chunks cut mid-episode ([3.0, 4.0, 6.0] at gamma 0.5) and with a fall inside, a cut by the time limit, n-step advantages for n = 1 and n longer than the episode, and the critic's gradient on a network that outputs 0 (-3.0). [Exercise output](day208_exercise_run_output.txt)

![One actor-critic update](actor_critic_diagram.png)
![New critics' signal, noise and bias by look-ahead, the step size, learning on R, and each run's final policy](actor_critic_results.png)

## Day 209 — Exploration (epsilon-greedy against UCB), and the week's build
[`day209_bandits_and_week_build.py`](day209_bandits_and_week_build.py) studies the cost of exploring on Sutton and Barto's 10-armed testbed (2,000 tasks, true means N(0, 1), rewards N(mean, 1)), then reruns the week's parts, imported unchanged from Days 203–208's exercise files, once on episode streams no day had used. No exercise today.

- **The testbed, checked:** the best lever's expected mean, worked out exactly by integration, is 1.5388; the 2,000 tasks of A average 1.5209 and those of R 1.5441.
- **1,000 steps, chosen on A, reported on R:** UCB (c 0.5) lost 61.7 in total regret against 229.1 for epsilon-greedy (epsilon 0.1) and 502.3 for greedy; on the same tasks the paired difference was 167.4 (standard error 3.5). UCB's reward jumps from 0.049 at step 10 to 1.083 at step 11, the first choice made on evidence.
- **A longer horizon:** epsilon-greedy pays epsilon x 1.5388 per step for ever; with epsilon 0.1 its regret per step over steps 9,001–10,000 was 0.1555 against that floor of 0.1539. Over 10,000 steps epsilon 0.01 lost 888.4 against 1654.5, reversing the choice made at 1,000 steps; UCB lost 257.7.
- **The week's build (training seeds on prefix 9, DQN snapshot choice on prefix 8):** the cliff walk reproduced Day 205 (Q-learning -54.56 per episode against -54.89, SARSA -35.96 against -36.55, routes -13 and -17); Day 203's rule 500.0; DQN's chosen snapshots 500.0 (last snapshots 99.1); REINFORCE with a baseline 478.0, 9 of 10 at 500 (its day, 10 of 10); the actor-critic with K = 32 439.1, 5 of 10 (its day, 6 of 10).

Study guide: [`day209_bandits_and_week_build_complete_guide.pdf`](day209_bandits_and_week_build_complete_guide.pdf) — Syntax walkthrough: [`day209_syntax_line_by_line.pdf`](day209_syntax_line_by_line.pdf) — [Run output](day209_run_output.txt)

![How each method picks a lever](bandit_diagram.png)
![Reward, best-lever rate, the first 30 steps, the choices on A, regret over 10,000 steps, and regret per step against epsilon-greedy's floor](bandit_results.png)
![The week's build: the cliff walk while learning, and each CartPole run's final policy on unseen episodes](week_build.png)
