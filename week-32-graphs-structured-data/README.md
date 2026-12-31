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
