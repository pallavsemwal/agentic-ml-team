# Recipe card: fine-tuning an embedding model for search

Status: draft. Pallav has not reviewed it yet.

The proposer gets the numbered lines below on every task of this family, and a proposal can cite
them by ID. They are about the method and hold nothing about a campaign of ours. Every source was
opened and checked on 2027-01-01. A line without an outside source says so. Lines at the end are the
first to be left out if the card is longer than `MLTEAM_RECIPE_CHARACTERS`.

- **R1** Drop a mined negative that scores close to the positive, as it is often a passage that
  answers the question and is not marked. A maximum of 95% of the positive's score did best with an
  embedding model as the scorer. The right share depends on the scorer: R4's source used 60% of a
  cross-encoder's. Tuned on test data: the 95% was picked by the average nDCG@10 on the public NQ,
  HotpotQA and FiQA benchmarks, so it is not an independent finding for those.
  Source: NV-Retriever, https://arxiv.org/abs/2407.15831, section 4.3.
- **R2** Read a drop in recall@100 as the sign that the model forgets what it knew before
  training. Look at the learning rate and the number of steps before you try another loss.
  Source: this project's own observation; no outside source was found for it.
- **R3** Use the same maximum length, pooling and normalization in training and in encoding. If they
  differ, the scores say nothing about the idea.
  Source: this project's own observation.
- **R4** A start model that was already trained for search can get worse with a plain contrastive
  loss, also with mined and filtered negatives. Distilling the ranking of a cross-encoder helped
  where the contrastive loss alone hurt. That needs a second model at training time.
  Source: Teaching Dense Retrieval Models to Specialize, https://arxiv.org/abs/2502.19712, section
  4.1 and table 3.
- **R5** A passage of the batch can answer the question too. A guide model that leaves such passages
  out of the in-batch negatives made training less noisy. The start model itself can be the guide.
  Source: GISTEmbed, https://arxiv.org/abs/2402.16829, for the guide; that the start model can serve
  as one is this project's own suggestion and was not tested there.
- **R6** With hard negatives, a soft target is safer than a hard one: a model that learns a
  cross-encoder's score margin between positive and negative is not pushed away from a negative that
  is right. That needs a second model at training time.
  Source: GPL, https://arxiv.org/abs/2112.07577, section 3.
- **R7** At the same GPU memory, a larger batch is the safer way to more negatives: mined hard
  negatives helped on the data of the training set and hurt on other data.
  Source: Back to Basics, https://arxiv.org/abs/2311.09765, section 5.
- **R8** Published fine-tunes with small batches used small learning rates with a warm-up: 5e-6 at a
  batch of 16, and 1e-5 at a batch of 32. Much larger batches went with larger rates: 2e-4 at 4,096.
  Source: GISTEmbed, https://arxiv.org/abs/2402.16829, section 4.4; NV-Retriever,
  https://arxiv.org/abs/2407.15831, table 9; https://arxiv.org/abs/2502.19712, section 3.3.4.
- **R9** The temperature of a contrastive loss is usually from 0.01 to 0.1.
  Source: GISTEmbed, https://arxiv.org/abs/2402.16829, section 2.2.
