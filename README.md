# Roadmap to AI/ML using Python — From Scratch

A daily-practice log following a 52-week (365-day) roadmap from Python fundamentals through classical ML, deep learning, and into applied AI. Most lessons don't just call a library function — they build the underlying idea (gradient descent, backprop, convolution, dropout...) from scratch in NumPy first, then show the framework equivalent. Each day is a self-contained script; from Week 1 onward, most days add a paired study guide (a concept walkthrough and a line-by-line syntax breakdown, both PDF).

**Currently on Day 178** of 365. Full syllabus: [`full_syllabus_days_1_365.md`](full_syllabus_days_1_365.md).

## How this repo is organized

- **One folder per week** (`week-01-python-foundations/` … `week-26-mlops-serving-models/`) — each holds that week's scripts, study-guide PDFs, diagrams, and run outputs, plus its own `README.md` with a day-by-day index. Open a week's `README.md` first; it links to everything inside.
- **`practice-drills/`** — short standalone Python-fundamentals exercises (`pfdsNN.py`), numbered independently of the daily roadmap.
- Root-level `titanic.csv`, `titanic.db`, and `students.csv` are the shared datasets several early weeks use; each is also copied into every week folder whose scripts need it, so any single week folder runs standalone without reaching outside itself.

## Week-by-week index

| Week | Days | Topic | |
|---|---|---|---|
| 1 | 2–5 | Python Foundations | [→ folder](week-01-python-foundations) |
| 2 | 6–14 | NumPy, Pandas, Statistics & SQL | [→ folder](week-02-numpy-pandas-statistics-sql) |
| 3 | 15–20 | Intro to Machine Learning | [→ folder](week-03-intro-to-machine-learning) |
| 4 | 21–27 | Feature Engineering & Boosting | [→ folder](week-04-feature-engineering-boosting) |
| 5 | 28–35 | Interpretability, Tuning & Deployment | [→ folder](week-05-interpretability-tuning-deployment) |
| 6 | 36–41 | Neural Networks from Scratch | [→ folder](week-06-neural-networks-from-scratch) |
| 7 | 42–48 | CNNs I & II | [→ folder](week-07-cnns-i-and-ii) |
| 8 | 49–55 | Classic CNN Architectures + Regularization | [→ folder](week-08-classic-cnn-architectures) |
| 9 | 56–62 | Sequence Data & RNNs I | [→ folder](week-09-sequence-data-rnns-i) |
| 10 | 63–69 | LSTM & GRU | [→ folder](week-10-lstm-gru) |
| 11 | 70–76 | Attention Mechanism | [→ folder](week-11-attention-mechanism) |
| 12 | 77–83 | The Transformer | [→ folder](week-12-the-transformer) |
| 13 | 84–90 | Tokenization & Embeddings | [→ folder](week-13-tokenization-embeddings) |
| 14 | 91–97 | Mini-GPT & Language Modeling | [→ folder](week-14-mini-gpt-language-modeling) |
| 15 | 98–104 | Practical NLP with Pretrained Models | [→ folder](week-15-practical-nlp-pretrained) |
| 16 | 105–111 | Classical ML I — Trees | [→ folder](week-16-classical-ml-trees) |
| 17 | 112–118 | Classical ML II — Kernels & Ensembles | [→ folder](week-17-classical-ml-kernels-ensembles) |
| 18 | 119–125 | Unsupervised Learning I | [→ folder](week-18-unsupervised-learning-i) |
| 19 | 126–132 | Unsupervised Learning II — Autoencoders | [→ folder](week-19-unsupervised-learning-ii) |
| 20 | 133–139 | Generative Models — GANs | [→ folder](week-20-generative-models-gans) |
| 21 | 140–146 | Diffusion Models & Modern Generative AI | [→ folder](week-21-diffusion-models-modern-generative-ai) |
| 22 | 147–153 | Time Series Analysis | [→ folder](week-22-time-series-analysis) |
| 23 | 154–160 | Recommender Systems | [→ folder](week-23-recommender-systems) |
| 24 | 161–167 | Model Evaluation & Statistics | [→ folder](week-24-model-evaluation-statistics) |
| 25 | 168–174 | Hyperparameter Tuning & Experimentation | [→ folder](week-25-hyperparameter-tuning-experimentation) |
| 26 | 175–178 (of 175–181) | MLOps I — Serving Models — in progress | [→ folder](week-26-mlops-serving-models) |

Weeks 27 onward (MLOps II: pipelines and scaling, and much further — see the full syllabus) haven't been built yet. Starting Week 9, weeks whose theme is one major model get built with a new two-track structure: Days 1–6 each add a short, lightweight exercise script alongside the usual full lesson, and Day 7 combines the six exercises into one final trained model.

Starting with Week 6, the same small neural-network library — written entirely in NumPy, no framework — is extended week over week: the `net.forward()` / `net.backward()` core built on Day 36 is still what every later script, all the way through Day 62, trains against; Week 10 starts a new cell, the LSTM.

## Recent visuals

| | |
|---|---|
| ![LeNet-5 vs. baseline](week-07-cnns-i-and-ii/lenet_vs_baseline_loss.png) LeNet-5 vs. this series' baseline — Day 47 | ![Transfer strategies](week-07-cnns-i-and-ii/transfer_strategies_diagram.png) Five transfer-learning strategies compared — Day 48 |
| ![Dropout regularization comparison](week-08-classic-cnn-architectures/dropout_regularization_comparison.png) Dropout ON vs. OFF, fully converged — Day 50 | ![L1/L2 regularization sweep](week-08-classic-cnn-architectures/l1_l2_regularization_sweep.png) L1/L2 weight regularization sweep — Day 51 |
| ![VGGStyle vs. LargeKernel](week-08-classic-cnn-architectures/vgg_vs_large_kernel.png) VGG-style stacked convs vs. one large kernel — Day 52 | ![Plain vs. residual](week-08-classic-cnn-architectures/plain_vs_resnet.png) Plain vs. residual connections, 7 conv layers deep — Day 53 |
| ![Plain vs. BN vs. BN+residual](week-08-classic-cnn-architectures/batchnorm_vs_plain_vs_resnet.png) Batch norm alone beats BN+residual, same failing lr — Day 54 | ![Data loader throughput](week-08-classic-cnn-architectures/data_loader_throughput.png) In-memory vs. lazy-disk vs. prefetch loading — Day 55 |
| ![Sequential data failure modes](week-09-sequence-data-rnns-i/sequential_failure_modes.png) No position invariance (FC) vs. a capped receptive field (Conv1D) — Day 56 | ![RNN long-range sensitivity](week-09-sequence-data-rnns-i/rnn_long_range_sensitivity.png) Does x_0 survive to h_T at long range? — Day 57 |
| ![BPTT training short vs long](week-09-sequence-data-rnns-i/bptt_training_short_vs_long.png) T=40 trains anyway: noise suppressed, spikes latched — Day 58 | ![Exploding gradients during training](week-09-sequence-data-rnns-i/exploding_during_training.png) Gradient spikes as Whh's spectral radius crosses ~2 — Day 59 |
| ![Clipping before and after](week-09-sequence-data-rnns-i/clipping_before_after.png) Unclipped learns then collapses; clipping holds — Day 60 | ![Sentiment RNN readout and word order](week-09-sequence-data-rnns-i/sentiment_readout_and_order.png) Real reviews: the RNN doesn't beat bag-of-words, or use word order — Day 61 |
| ![Week 9 parts diagram](week-09-sequence-data-rnns-i/week9_parts_diagram.png) Six exercise parts, one many-to-many tagger — Day 62 | ![Tagger: memory, gradient probe, clipping](week-09-sequence-data-rnns-i/tagger_memory_and_parts.png) Where memory helps; clipping decisive at hidden 64 — Day 62 |
| ![LSTM cell](week-10-lstm-gru/lstm_cell_diagram.png) One step of an LSTM cell — Day 63 | ![LSTM memory survival](week-10-lstm-gru/lstm_memory_survival.png) Memory survival depends on the forget gate — Day 63 |
| ![LSTM cell state growth](week-10-lstm-gru/lstm_cell_state_growth.png) With f near 1 the cell state adds up and saturates — Day 64 | ![LSTM training by forget bias](week-10-lstm-gru/lstm_training_by_forget_bias.png) First LSTM training: the forget bias decides — Day 65 |
| ![GRU cell](week-10-lstm-gru/gru_cell_diagram.png) The GRU: one state, two gates — Day 66 | ![Where the cells differ](week-10-lstm-gru/cells_where_and_how_far.png) RNN vs LSTM vs GRU on real tagging: every cell looks only a few words back — Day 67 |
| ![Deep bidirectional tagger](week-10-lstm-gru/deep_bidirectional_results.png) Reading both ways: +2 points; a second layer: nothing — Day 68 | ![Seq2seq results](week-10-lstm-gru/seq2seq_results.png) Week 10 build: an encoder-decoder from the exercise parts copies and reverses digits — Day 69 |
| ![Bottleneck results](week-11-attention-mechanism/bottleneck_results.png) One fixed-size state: 4 digits held perfectly, 20 not — Day 70 | ![Attention curves](week-11-attention-mechanism/attention_training_curves.png) Additive attention: Day 70's failing test, now 1.000 at every length — Day 71 |
| ![Attention heatmaps](week-11-attention-mechanism/attention_heatmaps.png) Attention heatmaps: the diagonal, and where it breaks — Day 72 | ![Score functions compared](week-11-attention-mechanism/score_functions_compared.png) Dot, general and additive scores, like for like — Day 73 |
| ![Self-attention tagger](week-11-attention-mechanism/self_attention_tagger.png) Self-attention: order-blind, proved on real data — Day 74 | ![Scaling results](week-11-attention-mechanism/scaling_results.png) Scaled dot-product attention: the benefit is the starting point — Day 75 |
| ![Multi-head results](week-11-attention-mechanism/multi_head_results.png) Week 11 build: one head cannot fetch two things; two heads can — Day 76 | ![Positional encoding results](week-12-the-transformer/positional_encoding_results.png) Positional encoding: strong in the scores, kept out of the word — Day 77 |
| ![Encoder block results](week-12-the-transformer/encoder_block_results.png) Encoder block: the FFN matters; depth did not help under plain SGD — Day 78 | ![LayerNorm vs BatchNorm](week-12-the-transformer/layernorm_vs_batchnorm.png) LayerNorm vs BatchNorm: same accuracy, different independence — Day 79 |
| ![Causal mask results](week-12-the-transformer/causal_mask_results.png) Decoder block: without the causal mask, a model that reads the answer — Day 80 | ![Transformer forward results](week-12-the-transformer/transformer_forward_results.png) The whole Transformer, untrained: every mask holds end to end — Day 81 |
| ![Transformer backward results](week-12-the-transformer/transformer_backward_results.png) The backward pass: every gradient checked, and the check catches a planted bug — Day 82 | ![Tiny Transformer results](week-12-the-transformer/tiny_transformer_results.png) Week 12 build: the Transformer learns COPY fast; REVERSE, not as well as the LSTM — Day 83 |
| ![BPE results](week-13-tokenization-embeddings/bpe_results.png) Byte-pair encoding: lossless, and no more unknown words — Day 84 | ![Embeddings results](week-13-tokenization-embeddings/embeddings_results.png) Word embeddings: a learned table beats one-hot inputs — Day 85 |
| ![Word2Vec results](week-13-tokenization-embeddings/word2vec_results.png) Word2Vec from raw text: word groups right, analogies mostly not — Day 86 | ![Visualization results](week-13-tokenization-embeddings/visualization_results.png) PCA and t-SNE: t-SNE keeps the word groups, not the sizes or gaps — Day 87 |
| ![Subword results](week-13-tokenization-embeddings/subword_results.png) fastText: vectors for unseen words, but shared endings dominate them — Day 88 | ![GloVe results](week-13-tokenization-embeddings/glove_results.png) Pretrained vectors: a clear help with 200 labelled sentences, little with 2,001 — Day 89 |
| ![Tiny GPT results](week-13-tokenization-embeddings/tiny_gpt_results.png) Week 13 build: a tiny GPT writes Shakespeare-shaped text, and ties a 4-character counter — Day 90 | ![Causal LM results](week-14-mini-gpt-language-modeling/causal_lm_results.png) Next-token prediction: a Kneser-Ney counter beats Day 90's GPT — Day 91 |
| ![Training results](week-14-mini-gpt-language-modeling/training_results.png) Training the mini-GPT: level with Kneser-Ney, honestly measured — Day 92 | ![Sampling results](week-14-mini-gpt-language-modeling/sampling_results.png) Sampling: greedy loops, high temperature invents words — Day 93 |
| ![Quality results](week-14-mini-gpt-language-modeling/quality_results.png) Generated text, measured: new, plausible, and still detectable — Day 94 | ![Scaling results](week-14-mini-gpt-language-modeling/scaling_results.png) Scaling: a clean power law in model size, not in data under a fixed budget — Day 95 |
| ![Fine-tuning results](week-14-mini-gpt-language-modeling/fine_tuning_results.png) Fine-tuning on an unseen play: 2.486 to 2.104 bits, replay forgets least — Day 96 | ![Evaluation results](week-14-mini-gpt-language-modeling/evaluation_results.png) Week 14 build: perplexity separates the models, BLEU and ROUGE cannot — Day 97 |
| ![Pretrained model results](week-15-practical-nlp-pretrained/pretrained_results.png) A pretrained DistilBERT: 0.911 on SST-2, overconfident, well ahead of bag of words — Day 98 | ![BERT fine-tuning results](week-15-practical-nlp-pretrained/bert_finetune_results.png) Fine-tuning DistilBERT on a CPU: 0.869 from 4,000 items — Day 99 |
| ![NER results](week-15-practical-nlp-pretrained/ner_results.png) NER on CoNLL-2003: entity F1 0.885, and new names a list cannot find — Day 100 | ![Summarization results](week-15-practical-nlp-pretrained/summarization_results.png) Summarization: lead-3 matches T5 on ROUGE; T5 invents details ROUGE cannot see — Day 101 |
| ![Question answering results](week-15-practical-nlp-pretrained/qa_results.png) Extractive QA on SQuAD: F1 0.873, and a score that knows the wrong paragraph — Day 102 | ![Search results](week-15-practical-nlp-pretrained/search_results.png) Search on SQuAD: BM25 beats embeddings; hybrid is safest — Day 103 |
| ![RAG results](week-15-practical-nlp-pretrained/rag_results.png) Week 15 build: retrieval takes a small model from F1 0.043 to 0.691 — Day 104 | ![Decision tree results](week-16-classical-ml-trees/tree_results.png) Decision trees from scratch: depth, instability, and a readable Titanic tree — Day 105 |
| ![Pruning results](week-16-classical-ml-trees/pruning_results.png) Pruning: real over- and underfitting, and label noise — Day 106 | ![Random forest results](week-16-classical-ml-trees/forest_results.png) Random forests: averaging cuts variance, not bias — Day 107 |
| ![Feature importance results](week-16-classical-ml-trees/importance_results.png) Feature importance: a row number ranks third on MDI — Day 108 | ![Gradient boosting results](week-16-classical-ml-trees/boosting_results.png) Gradient boosting: fits residuals, overfits, and can lose to a line — Day 109 |
| ![XGBoost results](week-16-classical-ml-trees/xgboost_results.png) XGBoost: the same trees, reproduced from scratch; the gain is speed — Day 110 | ![Trees vs neural nets](week-16-classical-ml-trees/trees_vs_nets_results.png) Week 16 build: trees against neural networks, and why each wins — Day 111 |
| ![SVM results](week-17-classical-ml-kernels-ensembles/svm_results.png) SVMs from scratch: the widest margin, decided by a few points — Day 112 | ![Kernel results](week-17-classical-ml-kernels-ensembles/kernel_results.png) The kernel trick: curved boundaries from the same solver — Day 113 |
| ![Naive Bayes results](week-17-classical-ml-kernels-ensembles/naive_bayes_results.png) Naive Bayes: ahead with little data, overconfident always — Day 114 | ![kNN results](week-17-classical-ml-kernels-ensembles/knn_results.png) kNN: the curse of dimensionality, measured — Day 115 |
| ![Stacking results](week-17-classical-ml-kernels-ensembles/stacking_results.png) Stacking: a plain average did as well — Day 116 | ![Imbalanced data results](week-17-classical-ml-kernels-ensembles/imbalance_results.png) Imbalanced data: rebalancing mostly moves the threshold — Day 117 |
| ![Model selection results](week-17-classical-ml-kernels-ensembles/model_selection_results.png) Week 17 build: how the folds are cut decides what CV means — Day 118 | ![k-means results](week-18-unsupervised-learning-i/kmeans_results.png) k-means: the elbow finds 3 twice and misses 10 — Day 119 |
| ![Hierarchical clustering results](week-18-unsupervised-learning-i/hierarchical_results.png) Hierarchical clustering: Ward wins, single linkage chains — Day 120 | ![DBSCAN results](week-18-unsupervised-learning-i/dbscan_results.png) DBSCAN: California's cities from positions alone — Day 121 |
| ![Gaussian mixture results](week-18-unsupervised-learning-i/gmm_results.png) Gaussian mixtures: iris's stretched species found — Day 122 | ![PCA results](week-18-unsupervised-learning-i/pca_results.png) PCA: most variance is not most useful — Day 123 |
| ![SVD results](week-18-unsupervised-learning-i/svd_results.png) The SVD: a photograph at rank 20, half its pixels refilled — Day 124 | ![t-SNE and UMAP results](week-18-unsupervised-learning-i/tsne_umap_results.png) Week 18 build: t-SNE and UMAP from scratch, and the week's clusterers on their maps — Day 125 |
| ![Autoencoder results](week-19-unsupervised-learning-ii/autoencoder_results.png) Autoencoders: linear finds PCA, ReLU beats it — Day 126 | ![Denoising results](week-19-unsupervised-learning-ii/denoising_results.png) Denoising autoencoders: specialists that beat the median filter — Day 127 |
| ![Anomaly detection results](week-19-unsupervised-learning-ii/anomaly_results.png) Anomaly detection: hard to rebuild is not always anomalous — Day 128 | ![VAE trick results](week-19-unsupervised-learning-ii/vae_trick_results.png) The reparameterization trick: unbiased and far less noisy — Day 129 |
| ![VAE latent-space results](week-19-unsupervised-learning-ii/vae_latent_results.png) VAEs: a code space you can sample and map — Day 130 | ![Contrastive learning results](week-19-unsupervised-learning-ii/contrastive_results.png) Contrastive learning: two views, one representation — Day 131 |
| ![Self-supervised build results](week-19-unsupervised-learning-ii/self_supervised_results.png) Week 19 build: a rotation pretext task against every representation of the week — Day 132 | ![Generative vs discriminative results](week-20-generative-models-gans/generative_discriminative_results.png) Generative vs discriminative: Gaussian class models against logistic regression — Day 133 |
| ![GAN results](week-20-generative-models-gans/gan_results.png) A GAN from scratch: the 1-D game, the optimal discriminator, MNIST samples — Day 134 | ![GAN instability results](week-20-generative-models-gans/gan_instability_results.png) GAN instability: mode coverage by loss, seed and balance — Day 135 |
| ![DCGAN results](week-20-generative-models-gans/dcgan_results.png) DCGAN: convolutional players on MNIST, batch normalisation and an exact junction check — Day 136 | ![Conditional GAN results](week-20-generative-models-gans/conditional_gan_results.png) Conditional GAN: one noise vector as all ten digits, and the label checked by the discriminator — Day 137 |
| ![Generative metrics results](week-20-generative-models-gans/generative_metrics_results.png) Evaluating generative models: what IS, FID, precision and recall can see — Day 138 | ![Week 20 build results](week-20-generative-models-gans/week20_build_results.png) Week 20 build: a conditional DCGAN against Gaussian class models, and the forward process — Day 139 |
| ![Reverse diffusion results](week-21-diffusion-models-modern-generative-ai/reverse_diffusion_results.png) Reverse diffusion: exact and learned denoisers on the ring — Day 140 | ![Tiny diffusion model results](week-21-diffusion-models-modern-generative-ai/tiny_diffusion_results.png) A tiny diffusion model on MNIST digits — Day 141 |
| ![Generative model tradeoffs results](week-21-diffusion-models-modern-generative-ai/generative_tradeoffs_results.png) GANs vs VAEs vs diffusion, measured — Day 142 | ![CLIP-style joint embeddings results](week-21-diffusion-models-modern-generative-ai/clip_joint_embeddings_results.png) CLIP-style joint embeddings for digits and captions — Day 143 |
| ![Prompt engineering results](week-21-diffusion-models-modern-generative-ai/prompt_engineering_results.png) Prompt engineering and classifier-free guidance on digits — Day 144 | ![Generative AI ethics results](week-21-diffusion-models-modern-generative-ai/generative_ai_ethics_results.png) Bias, deepfake detection and memorisation, measured on digits — Day 145 |
| ![Week 21 build results](week-21-diffusion-models-modern-generative-ai/text_to_digit_capstone_results.png) Week 21 build: a text-to-digit generator, checked end to end — Day 146 | ![Time-series decomposition results](week-22-time-series-analysis/time_series_decomposition_results.png) CO2 and electrical-equipment orders split into trend, season and residual — Day 147 |
| ![Stationarity and differencing results](week-22-time-series-analysis/stationarity_differencing_results.png) Simulated series, the Dickey-Fuller table, the test's power, and CO2 differenced — Day 148 | ![ARIMA from scratch results](week-22-time-series-analysis/arima_from_scratch_results.png) ARIMA from scratch: model choice, CO2 forecasts, rolling origins and the orders' crash — Day 149 |
| ![Exponential smoothing results](week-22-time-series-analysis/exponential_smoothing_results.png) Exponential smoothing: CO2 forecasts, rolling origins against ARIMA, and the orders' crash — Day 150 | ![Feature engineering results](week-22-time-series-analysis/feature_engineering_results.png) Feature engineering: four leaks, shuffled against time-ordered cross-validation, and regression forecasts — Day 151 |
| ![LSTM forecasting results](week-22-time-series-analysis/lstm_forecasting_results.png) An LSTM forecaster against ARIMA, regression and a no-network control — Day 152 | ![Week 22 build results](week-22-time-series-analysis/prophet_style_results.png) Week 22 build: a Prophet-style forecaster against every model of the week — Day 153 |
| ![Collaborative filtering results](week-23-recommender-systems/collaborative_filtering_results.png) Collaborative filtering on MovieLens: neighbours, a shuffled control and top-10 lists — Day 154 | ![Matrix factorization results](week-23-recommender-systems/matrix_factorization_results.png) Matrix factorization from scratch: SVD routes, ALS and SGD against neighbours — Day 155 |
| ![Content-based filtering results](week-23-recommender-systems/content_based_results.png) Content-based filtering: profiles, a shuffled-content control and the cold start — Day 156 | ![Hybrid recommender results](week-23-recommender-systems/hybrid_recommenders_results.png) Hybrid recommenders: weighted, switching and in-model hybrids with noise and leak checks — Day 157 |
| ![Implicit feedback results](week-23-recommender-systems/implicit_feedback_results.png) Implicit feedback: implicit ALS against popularity, co-occurrence and PureSVD, with new-user cold start — Day 158 | ![Evaluating recommenders results](week-23-recommender-systems/evaluating_recommenders_results.png) Evaluating recommenders: precision, recall, MAP, NDCG, coverage, bootstrap and sampled negatives — Day 159 |
| ![Neural collaborative filtering results](week-23-recommender-systems/neural_cf_results.png) Neural collaborative filtering: GMF, MLP and NeuMF against the week's models — Day 160 | ![Bias-variance results](week-24-model-evaluation-statistics/bias_variance_results.png) Bias and variance: learning curves and a direct decomposition on census data — Day 161 |
| ![Hypothesis testing results](week-24-model-evaluation-statistics/hypothesis_testing_results.png) Hypothesis testing: an A/B test, A/A checks, peeking, power and McNemar — Day 162 | ![Bootstrap results](week-24-model-evaluation-statistics/bootstrap_results.png) Confidence intervals: coverage of Wald, Wilson, percentile and BCa, and model-score intervals — Day 163 |
| ![Multiple comparisons results](week-24-model-evaluation-statistics/multiple_comparisons_results.png) Multiple comparisons: false findings under A/A, Bonferroni, Holm and Benjamini-Hochberg against known truth, and the best of 100 models — Day 164 | ![Calibration results](week-24-model-evaluation-statistics/calibration_results.png) Calibration: reliability diagrams, ECE against its chance floor, Platt and isotonic fixes on held-out rows — Day 165 |
| ![Fairness results](week-24-model-evaluation-statistics/fairness_results.png) Fairness: four rates per group, unawareness and proxies, the identity behind the conflict, per-group thresholds — Day 166 | ![Report card results](week-24-model-evaluation-statistics/report_card_results.png) The report card: SHAP and LIME from scratch, and the week's six tools on one model, scored once on test — Day 167 |
| ![Grid vs random search results](week-25-hyperparameter-tuning-experimentation/grid_random_results.png) Grid against random search: a known-truth benchmark and boosting on Adult — Day 168 | ![Bayesian optimisation results](week-25-hyperparameter-tuning-experimentation/bayes_opt_results.png) Bayesian optimisation from scratch: Hartmann-3, Day 168's pool and new configurations — Day 169 |
| ![Learning-rate finder results](week-25-hyperparameter-tuning-experimentation/lr_finder_results.png) A learning-rate finder from scratch, checked against real training on UCI Adult — Day 170 | ![Early stopping results](week-25-hyperparameter-tuning-experimentation/early_stopping_results.png) Early stopping: over-fitting curves, stopping rules, and how big the stop set must be — Day 171 |
| ![Cross-validation leakage results](week-25-hyperparameter-tuning-experimentation/cv_leakage_results.png) Cross-validation for time series and grouped data: shuffled folds chose the wrong model three times — Day 172 | ![Experiment tracking results](week-25-hyperparameter-tuning-experimentation/tracking_results.png) Experiment tracking from scratch: a crashed study resumed, runs reproduced from their records, and the seed's share of the winner's score — Day 173 |
| ![Reproducibility results](week-25-hyperparameter-tuning-experimentation/reproducibility_results.png) Reproducibility: one tuning study from six parts, rerun to bit-identical results — Day 174 | ![Saving and loading models](week-26-mlops-serving-models/serialization_results.png) Saving and loading models: five formats, one answer, and what a pickle carries — Day 175 |
| ![A REST endpoint](week-26-mlops-serving-models/rest_endpoint_results.png) A REST endpoint from the standard library: exact answers, bad input refused, and one slow client — Day 176 | ![A container for the model server](week-26-mlops-serving-models/container_results.png) A container for the model server: a small image, clean stops, and kernels that change the last bits — Day 177 |
| ![Batch against real-time inference](week-26-mlops-serving-models/batch_realtime_results.png) Batch against real-time inference: cost per row, a batch job, and a load test with and without micro-batching — Day 178 | |

## Featured project: Titanic EDA (Day 13)

Answers one question: what determined who survived the Titanic disaster, and does it hold up across pandas, statistical tests, and raw SQL?

**Dataset:** 891 passengers, 15 columns after cleaning and feature engineering (`FamilySize`, `IsAlone`, `AgeGroup`, `Title` added; age imputed with median, cabin dropped, embarked imputed with mode).

**Key findings:**
- Survivors paid $48.40 avg fare vs. $22.12 for non-survivors (t = 6.84, p = 2.70e-11) — statistically significant.
- Female survival rate 74.2% vs. male 18.9% (χ² = 260.7, p = 1.20e-58) — statistically significant.
- Survival rate by class: 1st 63.0%, 2nd 47.3%, 3rd 24.2% (χ² = 102.9, p = 4.55e-23) — statistically significant.
- Strongest correlate of `Survived` is `Pclass` (r = -0.34) — correlation, not causation: class is a proxy for cabin location and lifeboat access, not a direct cause.

![Titanic EDA dashboard](week-02-numpy-pandas-statistics-sql/day13_dashboard.png)

Six panels: overall survival, survival by sex, survival by class, age distribution, log-scaled fare distribution, and the full correlation matrix.

**SQL cross-check:** the same survival patterns are reproduced with raw SQL (`GROUP BY`, `CASE WHEN` fare-tier bucketing, and a `RANK()` window function for top fares per class) — see [`day13_eda_portfolio.py`](week-02-numpy-pandas-statistics-sql/day13_eda_portfolio.py).

## What's next

Continuing the roadmap day by day toward Week 53 (deep learning frameworks, deployment, and applied AI projects) — see the full syllabus for the complete week-by-week breakdown.
