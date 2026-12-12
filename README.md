# Knowledge Request Desk

Knowledge Request Desk helps IT support staff answer questions from team runbooks, check dependency releases, and route incoming requests.

## Run locally

Run these commands on Apple Silicon macOS with Python 3.12.

```sh
sh scripts/setup.sh
sh scripts/run.sh
```

Open [the desk](http://127.0.0.1:38765/) or [the API reference](http://127.0.0.1:38765/docs). The first setup downloads about 2 GB and verifies model and runner checksums. It keeps the model, vector index, SQLite database, and logs in `.local/`.

Try `Log retention` to get a runbook excerpt, `Release lookup` to check a public upstream release, or `Access request` to file a sample ticket. To review that ticket, switch to the Birch approver and open it from the queue. You can also run all three examples with `.venv/bin/python -m desk.demo`.

## How it works

- The local Qwen model chooses a LangChain tool for release lookups and ticket routing. Policy questions search Qdrant with multilingual E5 embeddings. The model selects an authorized source and proposes a quote. The desk checks the quote against that source before showing the answer.
- Release lookups call the public GitHub API for one of two allowed dependencies. The desk displays the release tag and link.
- FastAPI validates the event and demo account. SQLite keeps replayed events tied to one ticket. Software and access tickets wait for an approver from the same team.

The runbooks, demo accounts, and ticket queue are sample data for a local service desk scenario. OpenAI and Claude tool calls are tested against simulated API responses. The running demo uses the local model.

## Checks

```sh
.venv/bin/python -m pytest -q --basetemp .local/test
.venv/bin/python -m desk.evaluate
```

Keep the desk running for the evaluation. The evaluator compares keyword, semantic, and hybrid search, then checks the local agent's answer and citation on the same questions. It also tests questions that the runbooks cannot answer. The machine-readable results go to `.local/evaluation.json`. See the [evaluation results](docs/evaluation.md) for the benchmark and confirmation run.
