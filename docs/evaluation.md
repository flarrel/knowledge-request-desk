# Local evaluation

Benchmark and workflow checks ran on 12 December 2026.

The desk indexes 22 sample runbooks. The main test set has 40 questions with expected sources and facts, plus 12 questions the runbooks cannot answer. It includes English and Indonesian questions. A second set adds eight answerable questions and six with no answer in the runbooks.

## Retrieval

A hit means the expected runbook appeared in the results. These were the results on the main set.

- Keyword search found the right runbook in the first five results for 27 of 40 questions, and ranked it first for 25.
- Semantic search found it in the first five for 40 of 40 questions, and ranked it first for 38.
- Hybrid search found it in the first five for 40 of 40 questions, and ranked it first for 35.

The desk uses semantic search. It ranked the correct runbook first more often on this set.

## Answers and refusals

An answer counted as correct when it included the expected fact and cited the expected runbook. The first run found the correct runbooks but often failed to return a usable citation. The next run checked quotes but sometimes returned an excerpt about the wrong topic. The final check used exact quotes, a minimum similarity score of 0.76, and a review path for questions that need live records or private details.

- On the main set, the desk answered 40 of 40 answerable questions correctly and declined all 12 unanswerable questions. This set was reused while adjusting the answer checks.
- On the confirmation set, the desk answered 8 of 8 correctly and declined 5 of 6 unanswerable questions. It cited the MFA replacement runbook for a question about a lost parking card allowance. The passage was authentic and irrelevant to the question.

The confirmation run shows that exact quotations and a similarity threshold can still admit an off-topic passage. The results apply to this sample corpus.

## Workflow checks

The workflow check answered a policy question with a runbook citation, retrieved a release from the public GitHub API, and took an access ticket through team approval. All 32 automated tests passed. They cover team access, invalid tool results, duplicate requests, retries after temporary failures, and OpenAI and Claude adapters tested with fixture responses.

With the local desk running, use these commands to rerun both sets.

```sh
.venv/bin/python -m desk.evaluate
.venv/bin/python -m desk.evaluate --cases data/confirmation.json --output .local/evaluation-confirmation.json
```
