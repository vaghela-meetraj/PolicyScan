# LangSmith SmithDB API Migration

This document records the changes made to migrate PolicyScan off deprecated LangSmith v1 run-query endpoints (`POST /api/v1/runs/query` / `client.list_runs()`) onto the SmithDB-backed v2 APIs (`POST /api/v2/runs/query` / `client.runs.query()`).

---

## 1. Why This Migration Was Needed

LangSmith introduced **SmithDB** in May 2026 as its new observability database and deprecated the legacy v1 run-query endpoints:

* **Removal deadline:** `POST /runs/query` (`client.list_runs()`) stops working on **January 31, 2027** on LangSmith Cloud (and with ClickHouse removal / `v0.19` on self-hosted).
* **Active workspace usage:** LangSmith recorded `POST /runs/query` calls from this workspace using `langsmith-py/0.15.x`.
* **Benefits:** Faster run queries on SmithDB and higher rate limits on LangSmith Cloud.

---

## 2. Dependency Upgrade (Before -> After)

| Item | Before | After | Notes |
| :--- | :--- | :--- | :--- |
| **`langsmith` (installed in `virtenv`)** | `0.15.1` (transitive) | `0.16.7` (latest stable) | Meets and exceeds the migration guide minimum (`>=0.10.15`). |
| **`requirements.txt`** | Not explicitly listed | `langsmith==0.16.7` | Added under `## evals` so the minimum SmithDB-compatible SDK version is pinned. |

---

## 3. Code Changes by File (Before -> After)

Only the three evaluation helper scripts under `scripts/` used the deprecated `client.list_runs()` API. The main RAG application, tracing configuration, and live evaluation runner did not call deprecated endpoints.

### Summary Table

| File | Before | After | Key Behavior Adjustments |
| :--- | :--- | :--- | :--- |
| `scripts/check_langsmith.py` | `list(client.list_runs(project_name=latest.name, execution_order=1))` | `asyncio.run(_fetch_root_runs(client, str(latest.id), min_start_time))` calling `client.runs.query(project_ids=[project_id], is_root=True, min_start_time=min_start_time, selects=["ID"])` | Uses project UUID instead of name; replaces `execution_order=1` with `is_root=True`; passes explicit `min_start_time`; requests only `"ID"` since only run count is printed. |
| `scripts/diagnose_failures.py` | `list(client.list_runs(project_name=project.name, execution_order=1))` | `asyncio.run(_fetch_root_runs(client, str(project.id), min_start_time))` calling `client.runs.query(project_ids=[project_id], is_root=True, min_start_time=min_start_time, selects=["ID", "INPUTS", "OUTPUTS"])` | Explicitly selects `"ID"`, `"INPUTS"`, and `"OUTPUTS"` (v2 returns only `"ID"` by default); guards `r.inputs` and `r.outputs` against `None`; guards `r.id` before `list_feedback`. |
| `scripts/evaluate_existing_run.py` | `list(client.list_runs(project_name=experiment_name, execution_order=1))` | `asyncio.run(_fetch_root_runs(client, str(proj.id), min_start_time))` calling `client.runs.query(project_ids=[project_id], is_root=True, min_start_time=min_start_time, selects=["ID", "INPUTS", "OUTPUTS", "REFERENCE_EXAMPLE_ID"])` | Reuses `proj` (already loaded via `client.read_project`) for `proj.id` and `proj.start_time`; explicitly selects `"ID"`, `"INPUTS"`, `"OUTPUTS"`, `"REFERENCE_EXAMPLE_ID"`; guards `run.id` and `run.reference_example_id` against `None`. |

---

## 4. API & Behavior Changes (v1 -> v2)

| Dimension | Legacy v1 (`client.list_runs`) | New v2 (`client.runs.query`) | How PolicyScan Handled It |
| :--- | :--- | :--- | :--- |
| **Execution model** | Synchronous generator | Async method returning an `AsyncPaginator` | Wrapped each script's query in an `async def _fetch_root_runs(...)` helper iterating with `async for` and called once via `asyncio.run(...)`. |
| **Project targeting** | Accepted `project_name="..."` | Requires `project_ids=[...]` (UUID strings) | Passed `str(latest.id)` / `str(project.id)` / `str(proj.id)` from the project object already fetched by each script. |
| **Root-run filtering** | `execution_order=1` (removed in v2) | `is_root=True` | Replaced `execution_order=1` with `is_root=True` across all three scripts. |
| **Time window default** | Returned all historical runs when `start_time` was omitted | `min_start_time` defaults to **1 day ago** when omitted | Passed `project.start_time` (with a 365-day UTC fallback if `start_time` is `None`) so historical experiments still return runs. |
| **Returned fields** | Returned a broad default field set | Returns only `"ID"` unless `selects=[...]` is provided | Explicitly requested only the uppercase fields each script reads (`"ID"`, `"INPUTS"`, `"OUTPUTS"`, `"REFERENCE_EXAMPLE_ID"`). |
| **Nullability** | Attributes typically populated from default select | Unselected or empty fields can be `None` | Added `None` guards for `r.id`, `r.inputs`, `r.outputs`, and `run.reference_example_id`. |

---

## 5. Components Checked & Left Unchanged

* **`insurance_assistant/evaluation.py` (`client.evaluate(...)`)**: Remains supported. Starting with `langsmith >= 0.15.0`, `evaluate()` internally uses `POST /api/v2/runs/query` wherever SmithDB serves queries.
* **`scripts/evaluate_existing_run.py` (`client.create_feedback(...)`)**: Remains synchronous on `Client` and already passes `session_id=proj.id`, which satisfies the SmithDB feedback creation requirement.
* **`insurance_assistant/tracing.py` & main app (`app.py`, `main.py`, `insurance_assistant/pipeline.py`)**: Only configure LangSmith tracing via environment variables; no deprecated run-query methods or direct HTTP calls were present.

---

## 6. Reference Guides

* [Migrate to SmithDB-backed APIs](https://docs.langchain.com/langsmith/smithdb-sdk-migration)
* [Migrate run queries to SmithDB](https://docs.langchain.com/langsmith/smithdb-sdk-migration-query-runs#runs-query)
* [Query runs API reference](https://docs.langchain.com/langsmith/smith-api/runs/query-runs)
