# Week 32: Graphs & Structured Data (Days 217–223)

Week 32 is about data whose rows are linked to each other. Day 217 stores a graph four ways and builds the week's own real graph: 821 MovieLens films linked by who rated them. Day 218 walks it (breadth-first and depth-first search) for three jobs machine learning needs; Day 219 turns nodes into vectors with random walks (DeepWalk, node2vec); Day 220 builds a graph convolutional network from scratch and names films' genres from a few labels; Day 221 takes message passing apart step by step; Day 222 recommends films with a graph network on the user–film graph; Day 223 stores facts as triples and combines the week. Days 217–222 each get the full-depth lesson plus a short `dayNN_exercise.py` holding that day's part. See [`full_syllabus_days_1_365.md`](../full_syllabus_days_1_365.md) for the week's plan.

## Day 217 — Graph representations: who is connected to whom, stored four ways
[`day217_graph_representations.py`](day217_graph_representations.py) writes one five-node graph as an edge list, an adjacency matrix, adjacency lists and CSR (the lists laid end to end in one array), and builds a small `Graph` class on CSR. It checks the class on Zachary's Karate Club against `networkx`, builds the week's film graph from MovieLens 100K, and measures what each representation costs.

- **Karate Club (34 people, 78 friendships):** powers of the matrix count walks. The 45 triangles from trace(A³)/6 match a check of all 5,984 triples and `networkx`. After the club's split, 67 of the 78 friendships were inside one side.
- **The film graph:** 821 films with exactly one of Drama, Comedy, Action and Horror, each linked to the 10 films with the most similar raters; 6,916 links. Genres are never used to make a link.
- **Linked films share a genre far more than chance:** 60.5% of links, against 32.4% on average when links are shuffled with every film's degree kept (highest of 20: 33.6%). Guessing a film's genre as its neighbours' commonest one is right for 80.0%; always guessing Drama, for 43.6%.
- **Cost:** with about 10 neighbours per node, the matrix takes 22 times the bytes of CSR at 1,000 nodes and 174 times at 8,000. The matrix is faster only for "are these two linked?".
- **Two kinds of node:** in the user–film graph, two-step walks from Star Wars to Return of the Jedi count the 480 people who rated both.

Study guide: [`day217_graph_representations_complete_guide.pdf`](day217_graph_representations_complete_guide.pdf) · Syntax walkthrough: [`day217_syntax_line_by_line.pdf`](day217_syntax_line_by_line.pdf) · [Run output](day217_run_output.txt)

Exercise: [`day217_exercise.py`](day217_exercise.py) holds `Graph`, `karate`, `film_graph` and `homophily`, checked by hand on four nodes. [Exercise output](day217_exercise_run_output.txt)

![One graph, four ways of storing it](graph_representations_diagram.png)
![The Karate Club, both matrices, shared genres against chance, memory and time](graph_representations_results.png)
## Day 218 — Graph traversal, and four jobs it does in machine learning
[`day218_graph_traversal.py`](day218_graph_traversal.py) builds breadth-first and depth-first search on Day 217's `Graph`, checks both against `networkx` on the Karate Club, and puts them to work.

- **Few labels:** naming a film's genre after the nearest labelled films (10 per genre) is right for 54.4% of 410 test films, and for 60.7% averaged over the four genres (always Drama: 43.7% and 25%). Only 52.0% of test films have a labelled neighbour, so a search is needed.
- **What a graph network must read:** at the median a film reaches 14 films within one step, 126 within two, 409 within three and 730 of 821 within four. Sampling at most 5 neighbours per step caps two steps at 31, and the sampled means are unbiased with exactly the spread the textbook formula gives.
- **Near-duplicates and a leak:** ten collections of 1,000 MNIST digits, 40% of them re-saved in chains of slightly moved copies. Only 57.8% of related pairs are linked directly, but connected components recover all 10,000 families exactly.

  | Split | Accuracy on its test part | Same models on 5,000 new digits | Originals only, minus truth |
  |---|---|---|---|
  | by row | 94.6% | 86.5% | +4.8 points (standard error 0.4) |
  | by family | 82.6% | 86.4% | +0.7 points (0.6) |

  The family split first looked 3.8 points too low; the copies had drifted off centre and were harder than the centred new digits.
- **The order backpropagation needs:** for out = h(h + x) with h = x² at x = 3, a reversed depth-first topological order gives the right slope, 135; a breadth-first order gives 81.

Study guide: [`day218_graph_traversal_complete_guide.pdf`](day218_graph_traversal_complete_guide.pdf) · Syntax walkthrough: [`day218_syntax_line_by_line.pdf`](day218_syntax_line_by_line.pdf) · [Run output](day218_run_output.txt)

Exercise: [`day218_exercise.py`](day218_exercise.py) holds `bfs`, `dfs`, `components`, `sample_neighbors`, `label_split` and `topo_order`, checked by hand on six nodes. [Exercise output](day218_exercise_run_output.txt)

![Two orders of visiting, and today's four uses](graph_traversal_diagram.png)
![Rings, nearest labels, how many films a network reads, near-duplicates and the leak](graph_traversal_results.png)
## Day 219 — Node embeddings: reading random walks as sentences
[`day219_node_embeddings.py`](day219_node_embeddings.py) gives every node a list of numbers by training Day 86's skip-gram on random walks (DeepWalk), and adds node2vec's two settings, `p` and `q`.

- **Walks checked:** time spent at each node matches degree / (sum of degrees) to 0.0012; node2vec's next step matches its formula to 0.0042.
- **Skip-gram checked:** gradients against central differences (5.7e-08), and the trained scores against the exact optimum Levy and Goldberg derived (correlation 0.996 over all 1,156 pairs of the Karate Club).
- **Film genres from 10 labels per genre** (20 draws of the labels, 410 test films, settings chosen on validation films):

  | Method | Accuracy | Mean of the four genres |
  |---|---|---|
  | nearest labels (Day 218) | 54.4% | 60.7% |
  | 32 eigenvectors | 54.6% | 60.7% |
  | **DeepWalk (p = q = 1)** | **59.1%** | **68.6%** |
  | node2vec (p = 4, q = 4, best on validation) | 58.8% | 67.8% |

  Six settings of p and q differed by no more than repeated trainings of the same one, and the winner on validation did not win on the test films.
- **Never mix two trainings:** a film's vectors from two trainings have a cosine of -0.14 on average, yet 77% of its ten most similar films stay the same.

Study guide: [`day219_node_embeddings_complete_guide.pdf`](day219_node_embeddings_complete_guide.pdf) · Syntax walkthrough: [`day219_syntax_line_by_line.pdf`](day219_syntax_line_by_line.pdf) · [Run output](day219_run_output.txt)

Exercise: [`day219_exercise.py`](day219_exercise.py) holds `walks`, `skipgram_pairs`, `sgns`, `fit_softmax` and `score`. [Exercise output](day219_exercise_run_output.txt)

![Graph, walks, skip-gram, vectors](node_embeddings_diagram.png)
![node2vec's step, the club in a plane, theory against training, film vectors, settings and test films](node_embeddings_results.png)
## Day 220 — Graph convolutional networks from scratch
[`day220_gcn.py`](day220_gcn.py) builds Kipf and Welling's two-layer network with its own backward pass, checked against central differences (1.3e-07) and PyTorch (8.3e-17).

- **Karate Club, two labels:** 30 or 31 of the other 32 members are placed correctly in every one of 50 trainings. Member 8 is always missed: Zachary's paper gives a reason that no link records.
- **Film genres** (mean of the four genres on 410 test films, 20 draws; 20 settings per network, chosen on validation films):

  | Labels per genre | 5 | 10 | 20 |
  |---|---|---|---|
  | same network, no graph (features) | 48.1% | 53.8% | 57.3% |
  | nearest labels (Day 218) | 56.0% | 60.7% | 64.3% |
  | GCN on features | 58.4% | 64.4% | 67.7% |
  | GCN on identities (links only) | 58.7% | 64.6% | 69.0% |
  | **DeepWalk + classifier (Day 219)** | **62.8%** | **68.6%** | **71.8%** |

  The graph is worth about ten points, but the GCN does not reach yesterday's DeepWalk vectors on this graph.
- **Controls:** with the links shuffled and every degree kept, the links-only network falls to 24.9% (guessing) and the one with features to 36.4%, below using no graph. Films left out of training and added afterwards with their links still reach 62.4%.

Study guide: [`day220_gcn_complete_guide.pdf`](day220_gcn_complete_guide.pdf) · Syntax walkthrough: [`day220_syntax_line_by_line.pdf`](day220_syntax_line_by_line.pdf) · [Run output](day220_run_output.txt)

Exercise: [`day220_exercise.py`](day220_exercise.py) holds `norm_graph`, `film_features`, `forward`, `loss_grads` and `train_gcn`. [Exercise output](day220_exercise_run_output.txt)

![One average over a node and its neighbours, and the two-layer network](gcn_diagram.png)
![The club with two labels, validation curves, test films by number of labels, controls](gcn_results.png)
## Day 221 — Message passing: what graph networks can see, and how deep to go
[`day221_message_passing.py`](day221_message_passing.py) writes the recipe behind Day 220's network as one function, then measures its limits by counting.

- **What each rule remembers:** of all 34 neighbourhoods of 1 to 4 nodes in three colours, sum separates 34, mean 22 and max 7.
- **What such networks can tell apart:** on all 853 connected graphs with 7 nodes, an untrained sum network separates exactly as many as the Weisfeiler-Leman test in every round: 236, 768, 832, 836. Mean and max separate none if all nodes start equal. Giving every node its triangle count separates all 853.
- **Over-smoothing without training:** plain averages of the film features, then a linear classifier (mean of the four genres, 10 labels each):

  | Averages | 0 | 1 | 4 | 16 | 32 | 128 |
  |---|---|---|---|---|---|---|
  | test films | 53.6% | 63.6% | 65.8% | 59.5% | 48.9% | 27.0% |

- **Deep networks: smoothing or training?** A plain 16-layer network gets only 47% of its *own 40 training films* right, and the same network without the graph 59%, so the failure is not mainly smoothing. With skip connections 16 layers fit all 40 and reach 63% on test films, no better than two plain layers.

Study guide: [`day221_message_passing_complete_guide.pdf`](day221_message_passing_complete_guide.pdf) · Syntax walkthrough: [`day221_syntax_line_by_line.pdf`](day221_syntax_line_by_line.pdf) · [Run output](day221_run_output.txt)

Exercise: [`day221_exercise.py`](day221_exercise.py) holds `message_pass`, `union`, `wl_colors`, `signatures`, `random_net`, `deep_grads` and `train_deep`. [Exercise output](day221_exercise_run_output.txt)

![Message, combine, update, repeat](message_passing_diagram.png)
![What sum, mean and max remember, graphs told apart, an inseparable pair, averaging, and depth](message_passing_results.png)
## Day 222 — Recommending on the user-film graph
[`day222_graph_recommender.py`](day222_graph_recommender.py) treats MovieLens as one graph of 943 users and 1,682 films, and recommending as guessing its missing links. It builds LightGCN from scratch and compares it with Week 23's models on the same split.

- **No training at all:** scoring films by all paths of three steps (you, a film, another viewer, their film) gives precision@10 0.318, against 0.195 for the most popular films. Five and seven steps are worse.
- **LightGCN against the same model without the graph**, both tuned on validation ratings and trained five times:

  | Test, 942 users | precision@10 | NDCG@10 |
  |---|---|---|
  | no graph (0 layers) | 0.335 | 0.404 |
  | **LightGCN, 2 layers** | 0.346 | 0.416 |
  | PureSVD (Week 23) | 0.351 | 0.422 |
  | implicit ALS (Week 23) | 0.367 | 0.442 |

  The graph's gain is small but reliable (+0.012 NDCG, 95% interval +0.008 to +0.016). Implicit ALS is still better, by 0.027.
- **Tune the baseline too:** with one shared penalty (0.1) the graph seemed to lift validation precision from 0.092 to 0.131. With each model at its best penalty it is 0.127 to 0.135.
- **Users never seen in training**, described only by the films they watched: LightGCN falls from 0.416 to 0.380 NDCG, implicit ALS only from 0.442 to 0.437.

Study guide: [`day222_graph_recommender_complete_guide.pdf`](day222_graph_recommender_complete_guide.pdf) · Syntax walkthrough: [`day222_syntax_line_by_line.pdf`](day222_syntax_line_by_line.pdf) · [Run output](day222_run_output.txt)

Exercise: [`day222_exercise.py`](day222_exercise.py) holds `half_graph`, `propagate`, `unwatched`, `bpr_grads`, `train_lgn` and `new_users`. [Exercise output](day222_exercise_run_output.txt)

![Paths of three steps](graph_recommender_diagram.png)
![Untrained paths, the search over layers and penalties, test results, users by history, new users](graph_recommender_results.png)
## Day 223 — Knowledge graphs, and the week's build
[`day223_knowledge_graph.py`](day223_knowledge_graph.py) stores MovieLens as 176,402 facts (subject, relation, object) in a small triple store, answers questions with several steps, and lets the week's models fill in missing facts.

- **The store:** three sorted indexes (4.2 MB) answer any pattern. Four multi-step questions give exactly SQLite's answers, and one of them finds 18 titles listed under two film numbers.
- **Rules:** "before" between decades grows from 7 facts to all 28 pairs. The most reliable genre rule (Animation => Children's) is true for only 79% of films.
- **TransE:** theory says a two-way relation gets an arrow of length zero. Trained with wrong objects only it was 1.88, and 0.09 once wrong subjects were used too.
- **The week's build:** half the films' genres are hidden (5 different halves), and a guess becomes a fact only above a confidence chosen on the known films, aiming at 90% right.

  | Model | all guesses right | added | added facts right |
  |---|---|---|---|
  | most common genre | 43.7% | 0% | – |
  | neighbour vote (Day 218) | 75.9% | 25.1% | 90.8% |
  | DeepWalk (Day 219) | 75.8% | 47.0% | 89.8% |
  | GCN (Day 220) | 74.6% | 45.0% | 89.9% |
  | mean of these three | 77.2% | 48.5% | 90.9% |
  | TransE | 80.0% | 48.3% | 90.6% |

  Picking the best-looking model for each half, using its known films only, adds 56.1% of the hidden genres with 89.0% right.
- **What it buys:** questions such as "horror films of the 1990s" find 75.0% of the true answers instead of 50.1%, and 96.0% of the answers are right. Guesses are kept apart from facts and can be taken back.

Study guide: [`day223_knowledge_graph_complete_guide.pdf`](day223_knowledge_graph_complete_guide.pdf) · Syntax walkthrough: [`day223_syntax_line_by_line.pdf`](day223_syntax_line_by_line.pdf) · [Run output](day223_run_output.txt)

![Facts, a question, a missing fact](knowledge_graph_diagram.png)
![Guessing hidden genres, reliability against coverage, questions before and after, TransE's arrows](knowledge_graph_results.png)
