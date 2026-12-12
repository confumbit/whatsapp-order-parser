# WhatsApp order parser

**Can a pharmacy filter out unrelated WhatsApp conversations without losing customer requests?** A missed stock inquiry can cost a sale. An unrelated message that gets through takes staff time. I tested three models on messages from previously unseen phone numbers, then simulated sending uncertain cases to an LLM.

[Open the Colab notebook](WhatsApp%20order%20parser%20colab.ipynb)

## Where does one conversation end?

I merged a read-only database export with WhatsApp archives, removed duplicates, and grouped **17,498 messages into 1,131 chats** by verified phone number. Each chat can contain several orders. I split it into episodes whenever the gap between consecutive messages exceeded **both 36 hours and the chat’s mean gap**.

![One anonymous chat splits into three episodes with a 7.6-hour mean gap and two with the 36-hour minimum.](readme-assets/episode-boundaries.png)

Both rows show the same 11 messages. Dots overlap when messages arrive close together. The 36-hour minimum keeps a reply almost a day later in the first episode, while a 49-hour pause starts a new one. Across **434 chats** the minimum changed the boundaries, reducing the dataset from **3,509 to 2,746 episodes**. Each episode gets one prediction.

## Why accuracy can be misleading

I used LLMs to propose labels from message text, sender direction, and attachment descriptions. A stock question counts as an inquiry. A request to pack or send a product can confirm an order. I reviewed flagged cases and model disagreements, logged corrections, and excluded 39 episodes whose order labels remained uncertain. The remaining **2,707 episodes** have silver labels that combine model judgments with targeted human review.

![Episode counts by label. Confirmed and inquiry dominate, with only 95 unrelated episodes and 54 completed episodes.](readme-assets/episode-labels.png)

Calling every episode order-related would score **96.5% accuracy** and filter out nothing. I therefore measured how many unrelated episodes each model caught and how many customer requests it missed. I also measured macro F1 across all six outcomes so that rare stages such as completed count as much as confirmed.

## What the models missed

I kept each phone in a single split and selected thresholds on validation phones with a **99% order-recall target**. The same 543 test episodes were used for all three models. Each row below shows counts and percentages within one reference class.

![Test confusion matrices. The word baseline missed 1 of 530 order-related episodes, the tuned pipeline missed 2, and MuRIL missed 6. They filtered 6, 8, and 5 of 13 unrelated episodes respectively.](readme-assets/routing-errors.png)

The **tuned classical pipeline** caught the most unrelated episodes. Its linear SVM used word and character TF-IDF features for relevance, and logistic regression predicted the order stage. Compared with the word baseline, it filtered two more unrelated episodes at the cost of missing one more customer request.

| Model | Average precision for unrelated episodes | End-to-end macro F1 |
| --- | ---: | ---: |
| Word baseline | 0.588 | 0.484 |
| Tuned classical | **0.703** | **0.587** |
| Joint MuRIL | 0.432 | 0.464 |

Average precision summarizes performance across relevance thresholds. End-to-end macro F1 includes mistakes made by either the relevance filter or the stage classifier. The matrices and scores use the recorded Colab results.

## When would an LLM help?

Because the word baseline missed the fewest requests, I paired it with the tuned stage classifier in a follow-up simulation. I selected both cutoffs on validation phones.

| Decision | Rule | Test episodes | Observed errors |
| --- | --- | ---: | --- |
| Filter as unrelated | Order score below 0.8968 | 7 | 1 missed request |
| Accept order and stage | Order score at least 0.8968 and stage score at least 0.8772 | 218 | 20 incorrect relevance or stage predictions |
| Defer to an LLM | Remaining episodes | 318 | Unevaluated |

The local models handled **225 of 543 episodes**. Deferring the rest would reduce estimated transcript input tokens by **47.4%** compared with sending every episode. I used the MuRIL tokenizer and excluded prompt overhead, output tokens, and pricing. The simulation made no LLM calls, so the accuracy of deferred decisions remains unknown.

## Limits and next test

Only 13 test episodes were unrelated, so one case moves unrelated recall by 7.7 percentage points. I also chose the follow-up model combination after seeing the benchmark and reused the test split. I would next evaluate the fixed pipeline on independently reviewed chats from new phones, scoring each conversation as messages arrive. The current experiment uses complete episodes.

The notebook requires authorized access to the private episode archive. Customer messages, identifiers, and checkpoints are excluded from this repository.
