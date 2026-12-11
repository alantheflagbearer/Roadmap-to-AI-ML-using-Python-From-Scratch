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

## Day 211 — PPO: reusing a batch without wrecking the policy
[`day211_ppo.py`](day211_ppo.py) builds proximal policy optimisation on Days 207–208's parts: GAE advantages, several passes over each batch, and the clipped objective, which stops a step's gradient once its ratio pi_new / pi_old has moved more than 0.2 from 1 the helpful way. It runs on CartPole, with and without the clip.

- **Checks:** the clipped objective's gradient on 20 weights, largest relative error 4.4e-09; GAE equals Day 208's advantages at lambda = 1 and lambda = 0 (differences 3.6e-15 and 1.8e-15).
- **One batch, 40 passes:** without the clip, a policy lasting 356.5 steps lost 321.4 on average after 40 passes, while the objective on its batch kept rising; with the clip KL stayed small, but the same policy still lost 42.8. From a random policy, running off helped (+241.5 after 10 passes without the clip).
- **Learning on R** (settings chosen on A, 100,000 steps): PPO's final policies lasted 499.1 steps (8 of 10 at 500); without the clip 328.7 (4 of 10). Day 207's REINFORCE with a baseline reported 500.0 and Day 208's actor-critic 432.3: PPO matched Week 30's best, not beat it.

Study guide: [`day211_ppo_complete_guide.pdf`](day211_ppo_complete_guide.pdf) · Syntax walkthrough: [`day211_syntax_line_by_line.pdf`](day211_syntax_line_by_line.pdf) · [Run output](day211_run_output.txt)

Exercise: [`day211_exercise.py`](day211_exercise.py) holds `gae`, `clipped_weights`, `surrogate`, `collect` and `ppo`. Its hand checks: GAE on a 3-step episode at both ends of lambda and when the batch cuts an episode, the clipping rule on five made-up steps (surrogate 0.16), and short runs of `collect` and `ppo`. [Exercise output](day211_exercise_run_output.txt)

![One PPO cycle](ppo_diagram.png)
![KL, performance and ratios as one batch is reused; settings on A; learning on R; final policies](ppo_results.png)

## Day 212 — Bandits at work: choosing which film to recommend, on real ratings
[`day212_bandits_movielens.py`](day212_bandits_movielens.py) turns Day 209's bandits loose on MovieLens 100K (Week 23's data, on disk): each visitor is shown one of the 50 most-rated films, and their reaction is one of that film's real ratings (liked = 4 or 5 stars). Thompson sampling is new. Settings are chosen on stream A and reported on stream R.

- **The race is close:** like rates run from 0.406 to 0.901, and the best film leads the 2nd by only 0.012.
- **20,000 visitors:** epsilon-greedy (0.01) lost 223.3 likes, UCB (c 0.1) 269.5, Thompson 417.7, but the tuned methods locked onto one film each run: only 5 and 4 of 10 runs ended mostly showing the best film, and their runs ranged from 66 to 455 and 43 to 1029 (Thompson 362 to 477).
- **100,000 visitors, same settings:** Thompson lost the fewest, 518.7, against 963.6 and 800.6.
- **Delayed feedback** (counts updated every 1,000 visitors): 748.4, 1203.2 and 537.4; Thompson coped best.
- **Personalisation:** each group's (sex x age) own best film beat everyone's by +0.0289 in-sample, but by -0.0213 on held-out ratings; one Thompson bandit per group gained -5.6 likes per 1,000 held out (paired se 5.9).

Study guide: [`day212_bandits_movielens_complete_guide.pdf`](day212_bandits_movielens_complete_guide.pdf) · Syntax walkthrough: [`day212_syntax_line_by_line.pdf`](day212_syntax_line_by_line.pdf) · [Run output](day212_run_output.txt)

Exercise: [`day212_exercise.py`](day212_exercise.py) holds `load_users`, `film_arms`, `choose` and `recommend`. Its hand checks: each method's pick on small counts, the Beta posterior's mean (0.667), and greedy play on two made-up films with and without delayed updates (total regret 1.0 and 49.0). [Exercise output](day212_exercise_run_output.txt)

![Thompson sampling for one visitor](bandit_films_diagram.png)
![Like rates, regret on R, best film shown, delayed feedback, and personalisation in-sample against held out](bandit_films_results.png)
