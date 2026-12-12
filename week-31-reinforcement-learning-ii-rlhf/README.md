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

## Day 213 — RLHF in miniature: preferences, a reward model, and a leash
[`day213_rlhf_toy.py`](day213_rlhf_toy.py) builds RLHF where everything can be computed exactly: a "model" that answers one question with one of 60 answers (length, helpfulness, politeness), simulated people who compare pairs by a hidden reward (they like about six sentences), a Bradley–Terry reward model fitted to 1,000 comparisons, and the KL-limited best policy pi_start exp(r / beta) / Z, worked out exactly and reached by policy gradient. Then DPO on the same comparisons.

- **Reward model:** agrees with people on 70.9% of new comparisons (the hidden reward itself: 71.8%), but learned +0.179 per sentence with no limit, because the starting model's answers were almost all too short.
- **Over-optimisation:** as beta falls, the reward model's score climbs to 4.046 while people's reward peaks at beta 0.3 (1.970) and falls to 1.700 with 10-sentence answers.
- **Choosing beta with new comparisons:** beta 0.3, preferred to the start 75.0% of 2,000 times on R; it is also the exact best.
- **Fixes:** a reward model with length squared reached 2.082; 10,000 comparisons 2.008; iterated RLHF shortened the answers too far (people's reward 1.857 by round 5).
- **DPO** at beta 0.3: 1.558 against RLHF's 1.970.

Study guide: [`day213_rlhf_toy_complete_guide.pdf`](day213_rlhf_toy_complete_guide.pdf) · Syntax walkthrough: [`day213_syntax_line_by_line.pdf`](day213_syntax_line_by_line.pdf) · [Run output](day213_run_output.txt)

Exercise: [`day213_exercise.py`](day213_exercise.py) holds `answers`, `people_reward`, `start_policy`, `sigmoid`, `compare`, `rm_loss_grad`, `fit_reward_model`, `kl_optimal`, `kl`, `pg_rlhf` and `dpo`. Its hand checks, on two answers: the Bradley–Terry loss at zero (log 2), the exact optimum e / (e + 1) = 0.7311 and its objective log((e + 1) / 2), policy gradient reaching it, and DPO's answer 0.75 / 0.25. [Exercise output](day213_exercise_run_output.txt)

![The RLHF pipeline and DPO](rlhf_toy_diagram.png)
![People's reward by length, over-optimisation against KL, choosing beta, and iterated RLHF](rlhf_toy_results.png)

## Day 214 — RLHF on a real language model: Week 14's mini-GPT, tuned by comparisons
[`day214_rlhf_mini_gpt.py`](day214_rlhf_mini_gpt.py) runs Day 213's loop on Week 14's character-level GPT (824,129 weights). Simulated people like cheerful words, each counted once, and dislike made-up words. A bag-of-words reward model, fitted to 4,000 comparisons, counts every repeat. The policy is trained by REINFORCE with a leave-one-out baseline and a KL penalty beta, with a key-value cache to make sampling affordable.

- **Checks:** the cached sampler matches the full forward pass to 6.4e-14; the weighted log-probability gradient matches Day 90's to 5.4e-17 and central differences to 8.3e-07.
- **Reward model:** agrees with people on 69.0% of new comparisons (the hidden reward itself: 71.4%), but scores "good" seven times +11.81, where people give +2.0.
- **Without a leash (beta 0)** the policy learned to write "good good good ...": the reward model's score rose to +13.86 while people's reward peaked at +3.21 and fell to +2.00. Beta 0.1 ended the same way; beta 1 barely moved.
- **Beta 0.3** ended best: people +3.34, with 79% of words distinct.
- **Choosing by new comparisons was fragile:** the best checkpoint on A (beta 0, update 60) reached only +1.26 when trained again with other dice; the runner-up (beta 0.3, update 120) reached +2.29.
- **Best-of-16,** with no training: people +1.48 at a KL of at most 1.84. The lowest-KL RLHF checkpoint to beat that was at 7.4.

Study guide: [`day214_rlhf_mini_gpt_complete_guide.pdf`](day214_rlhf_mini_gpt_complete_guide.pdf) · Syntax walkthrough: [`day214_syntax_line_by_line.pdf`](day214_syntax_line_by_line.pdf) · [Run output](day214_run_output.txt)

Exercise: [`day214_exercise.py`](day214_exercise.py) holds `sample_cached`, `seq_logprobs`, `logp_grads`, `words`, `people_reward`, `bow_features`, `fit_bt` and `rlhf`. Its hand checks use a tiny GPT whose next-token probabilities are fixed: the sampler's shares, log-probabilities, the gradient p − onehot, a Bradley–Terry weight of log 3, and RLHF heading for its exact optimum (0.316 against 0.317). [Exercise output](day214_exercise_run_output.txt)

![One RLHF update on the mini-GPT](rlhf_gpt_diagram.png)
![Reward model's score and people's reward against KL, choosing beta, repetition, the reward model's weights, and best-of-n](rlhf_gpt_results.png)

## Day 215 — An original game: the Rain Courier, built and solved exactly
[`day215_rain_courier.py`](day215_rain_courier.py) builds a small game for this course. A courier carries a paper letter from the post office to a house. The town has an open street with two covered doorways, and a dry tunnel that is 8 steps longer. Rain starts with chance 0.1 a step and stops with chance 0.5; every step on open sky in the rain soaks the letter. Delivery pays 20 minus 4 per soaking, and four soakings ruin it (−10). The state is (cell, soakings, rain): 241 states, small enough for Day 204's value iteration to solve exactly, so Day 216's learners can be scored against the true optimum.

- **The model matches the simulator:** over 200,000 random steps, 2,360 outcomes were seen. None was impossible under the model, and 3.9% were beyond 1.96 standard errors (about 5% expected by chance).
- **Solved exactly:** value iteration and policy iteration agree (6.0e-09); V*(start) = 1.2260. Played 100,000 times on stream R, the optimum's mean return was 1.2114 (standard error 0.0183).
- **What the optimum does:**
  - Dry weather: the street.
  - Rain at the start: the tunnel.
  - Rain mid-street: wait in a doorway.
  - Letter soaked twice: the tunnel, even when it is dry.
  - Letter soaked three times and one step out: it pushes on.
- **Against hand-written rules:**

  | Policy | Value |
  |---|---|
  | Optimum | 1.226 |
  | Street, sheltering in rain | 1.187 (the best rule) |
  | Always the street | 0.845 |
  | Always the tunnel | 0.310 |
  | Random | −60.060 |
- **Only a narrow band is interesting:** of five rain chances tried, the optimum beats every rule only at 0.05 and 0.1. With no rain the street is best; from 0.2 the tunnel is.

Study guide: [`day215_rain_courier_complete_guide.pdf`](day215_rain_courier_complete_guide.pdf) · Syntax walkthrough: [`day215_syntax_line_by_line.pdf`](day215_syntax_line_by_line.pdf) · [Run output](day215_run_output.txt)

Exercise: [`day215_exercise.py`](day215_exercise.py) holds `RainCourier`, `courier_mdp`, `policy_map` and `play`. Its hand checks use a three-cell town, P.H:
- the outcomes of single steps;
- V*(start) = 17.4140 against −1 + 0.99 × (0.1 × 15 + 0.9 × 19);
- a no-rain return of 17.81.

[Exercise output](day215_exercise_run_output.txt)

![One step of the Rain Courier](rain_courier_diagram.png)
![The optimal moves, the optimum against hand-written rules, the weather, and random play](rain_courier_results.png)

## Day 216 — Week 31 capstone: agents learn the Rain Courier, scored against the optimum
[`day216_courier_agents.py`](day216_courier_agents.py) trains three learners on Day 215's game from play alone. None sees the rules. Each one's greedy plan is scored exactly with Day 204's `evaluate_exact`, so the score has no noise. Settings are chosen on stream A (3 runs each) and reported on stream R (10 runs of 20,000 deliveries, each cut at 200 steps). The optimum is 1.2260; the best hand-written rule is 1.1871.

| Learner | Mean final value on R (standard error) | Runs beating the best rule | Median first past the rule |
|---|---|---|---|
| Q-learning, fixed step 0.05 | 1.0465 (0.0389) | 10% | never |
| Q-learning, step 1/n^0.8 | 1.2079 (0.0030) | 100% | by 329,335 steps |
| Model-based: count, then plan with value iteration | 1.2105 (0.0045) | 100% | by 94,626 steps |

- **Step sizes matter:** a fixed step never settled, and a plain average (1/n) averaged below 0 on A; 1/n^0.8 came close to the optimum.
- **Planning on a learned model** needed the least experience, by deliveries and by steps. At the end it and the shrinking step were too close to separate.
- **Optimism about untried moves** helped the model-based learner, but one setting without it did as well on A (1.216).
- **What is still lost** splits exactly over states: on their last runs the two good learners lost 0.0108 and 0.0059, each in two rare rainy states with an already soaked letter.

Study guide: [`day216_courier_agents_complete_guide.pdf`](day216_courier_agents_complete_guide.pdf) · Syntax walkthrough: [`day216_syntax_line_by_line.pdf`](day216_syntax_line_by_line.pdf) · [Run output](day216_run_output.txt)

![Three learners, one game, one exact score](courier_agents_diagram.png)
![Learning curves by deliveries and by steps, every run's final plan, and where value is still lost](courier_agents_results.png)
