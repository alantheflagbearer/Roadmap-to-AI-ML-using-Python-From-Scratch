# Week 31: Reinforcement Learning II & RLHF (Days 210–216)

Week 31 continues reinforcement learning from Week 30's parts and ends at the method behind chat models. Day 210 changes what an agent is rewarded for (reward shaping) and checks exactly when that changes what it learns; Day 211 builds PPO's clipped update on CartPole; Day 212 puts bandits to work on real MovieLens ratings; Day 213 builds RLHF in miniature (preferences, a reward model, and a KL-limited policy) where every answer can be computed exactly; Day 214 runs an RLHF-style loop on Week 14's mini-GPT; Day 215 builds a small original game as an environment; Day 216 trains an agent on it end to end. Days 210–215 each get the full-depth lesson plus a short `dayNN_exercise.py` holding that day's part. Settings are chosen on one stream (A) and reported on another (R). See [`full_syllabus_days_1_365.md`](../full_syllabus_days_1_365.md) for the week's plan.

## Day 210 — Reward shaping: extra rewards that help, hurt, or change the task
[`day210_reward_shaping.py`](day210_reward_shaping.py) gives a maze one reward, +1 at a goal 42 steps away (gamma 0.99), then adds six kinds of bonus for progress: three potential-based bonuses, F = gamma Phi(s') - Phi(s), and a plain "+c whenever you get closer by straight line" with c = 0.01 and 0.1. Each is checked exactly with Day 204's value iteration, then learned with Day 205's Q-learning: the step size is chosen on stream A (5 runs) and reported on stream R (10 runs).

- **The hint misleads:** of 83 moves, 42 bring the agent closer by straight line, and 18 of those take it further along the corridor.
- **Exact answers:** every potential kept the 42-step route, and the shaped values matched Q* - Phi to within 2.7e-15 (Ng, Harada and Russell, 1999). The plain +0.1 bonus made going round in circles best (V(start) = 5.11, against 0.662282 for reaching the goal); +0.01 left the route unchanged.
- **Learning on R:** no bonus took 63,021 steps over 200 episodes. Phi = gamma^(true distance - 1), which is V* itself, took 9,493 (settled after a median of 4 episodes). The potential from the misleading straight-line distance took 11,589, and "minus 0.1 x distance" took 210,928. Both plain bonuses reached the goal in 0.0 of 200 episodes.
- **Why:** shaped Q-learning and unshaped Q-learning started from Q = Phi chose the same actions for 3,833 steps (Wiewiora, 2003), so "minus distance" behaves like a pessimistic start. With no bonus, starting every Q at -1 took 242,644 steps and at +1, 12,782.
- **Reward hacking:** the +0.1 agents collected 18752.2 in bonuses per run and 0.0 from the goal; even 0.01 trapped every learner, though it does not change the best route.

Study guide: [`day210_reward_shaping_complete_guide.pdf`](day210_reward_shaping_complete_guide.pdf) · Syntax walkthrough: [`day210_syntax_line_by_line.pdf`](day210_syntax_line_by_line.pdf) · [Run output](day210_run_output.txt)

Exercise: [`day210_exercise.py`](day210_exercise.py) holds the maze, `goal_distance`, `straight_distance`, `task_mdp`, `shaped_rewards`, `potential_bonus`, `closer_bonus`, `Shaped` and `route_length`. Its hand checks: distances on a 3-cell corridor and round a wall (true 4, straight 2), bonus values by hand, a telescoping sum along a path that doubles back (-3.0), and a two-step loop that earns the plain bonus forever. [Exercise output](day210_exercise_run_output.txt)

![Why potential-based bonuses cancel](reward_shaping_diagram.png)
![Distances and best moves, learning on R, each run's cost, starting tables and the plain bonus](reward_shaping_results.png)
