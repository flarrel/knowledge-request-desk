# Knowledge Request Desk

Knowledge Request Desk is a local service desk for IT support teams. Staff can look up a policy and read the cited runbook passage, check an upstream software release, or file a ticket. Team approvers can review access and software requests from the queue.

## Run locally

Run these commands on Apple Silicon macOS with Python 3.12.

```sh
sh scripts/setup.sh
sh scripts/run.sh
```

Open [the desk](http://127.0.0.1:38765/) or [the API reference](http://127.0.0.1:38765/docs). The first setup downloads about 2 GB and verifies model and runner checksums. It keeps the model, vector index, SQLite database, and logs in `.local/`.

Select a local account, then ask a question or file a ticket. The request form includes shortcuts for log retention, release lookup, and access requests. To review a Birch access ticket, select the Birch approver account and open the ticket from the team queue. To run all three flows from the terminal, use `.venv/bin/python -m desk.demo`.

## How it works

- The local Qwen model chooses a LangChain tool for release lookups and ticket routing. Policy questions search Qdrant with multilingual E5 embeddings. The model selects an authorized source and proposes a quote. The desk checks the quote against that source before showing the answer.
- Release lookups call the public GitHub API for one of two allowed dependencies. The desk displays the release tag and link.
- FastAPI validates requests and checks team access. SQLite keeps repeat submissions of the same event tied to one ticket. Access and software tickets wait for an approver from the same team.

The local setup includes sample runbooks and preconfigured accounts for the Birch and Cedar teams. The app runs Qwen locally. Provider adapter tests use fixture responses for OpenAI and Claude.

## Checks

```sh
.venv/bin/python -m pytest -q --basetemp .local/test
.venv/bin/python -m desk.evaluate
```

Keep the desk running for the evaluation. The evaluator compares keyword, semantic, and hybrid search, then checks the local agent's answer and citation on the same questions. It also tests questions that the runbooks cannot answer. The machine-readable results go to `.local/evaluation.json`. See the [evaluation results](docs/evaluation.md) for the benchmark and confirmation run.
