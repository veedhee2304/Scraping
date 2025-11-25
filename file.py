#!/usr/bin/env python3
"""
Apache Jira → JSONL LLM corpus scraper.

Usage:
    python main.py --projects HADOOP KAFKA SPARK --out-dir data/processed
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


JIRA_BASE_URL = "https://issues.apache.org/jira/rest/api/2/search"
DEFAULT_MAX_RESULTS = 50  # Jira default is 50, max 1000 depending on config
STATE_FILE = "scrape_state.json"
LOG_DIR = "logs"


# ---------- Logging ----------

def setup_logging():
    Path(LOG_DIR).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(os.path.join(LOG_DIR, "scraper.log"), encoding="utf-8"),
        ],
    )


# ---------- Simple state store for resuming ----------

class StateStore:
    """
    Keeps track of last startAt per project, so we can resume.
    {
        "HADOOP": {"start_at": 0, "total": 12345},
        "KAFKA":  {"start_at": 150, "total": 999},
    }
    """

    def __init__(self, path: Path):
        self.path = path
        self._state: Dict[str, Dict[str, Any]] = {}
        if path.exists():
            try:
                self._state = json.loads(path.read_text(encoding="utf-8"))
            except Exception as e:
                logging.warning("Failed to read existing state file: %s", e)

    def get_start_at(self, project: str) -> int:
        return int(self._state.get(project, {}).get("start_at", 0))

    def set_progress(self, project: str, start_at: int, total: Optional[int]):
        if project not in self._state:
            self._state[project] = {}
        self._state[project]["start_at"] = start_at
        if total is not None:
            self._state[project]["total"] = total
        self._flush()

    def _flush(self):
        try:
            self.path.write_text(json.dumps(self._state, indent=2), encoding="utf-8")
        except Exception as e:
            logging.error("Failed to write state file: %s", e)


# ---------- HTTP Client with retry & backoff ----------

class JiraClient:
    def __init__(self, base_url: str, max_retries: int = 5, timeout: int = 20):
        self.base_url = base_url
        self.session = requests.Session()
        self.max_retries = max_retries
        self.timeout = timeout

    def _request_with_retry(self, method: str, url: str, **kwargs) -> requests.Response:
        attempt = 0
        backoff = 1.0
        while True:
            attempt += 1
            try:
                resp = self.session.request(method, url, timeout=self.timeout, **kwargs)
            except requests.RequestException as e:
                logging.warning("Network error on attempt %d: %s", attempt, e)
                if attempt >= self.max_retries:
                    raise
                time.sleep(backoff)
                backoff *= 2
                continue

            # Rate limit / server errors
            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                if retry_after is not None:
                    sleep_for = float(retry_after)
                else:
                    sleep_for = backoff
                    backoff = min(backoff * 2, 60)
                logging.warning(
                    "Got %s. Sleeping for %.1fs before retry (%d/%d)...",
                    resp.status_code,
                    sleep_for,
                    attempt,
                    self.max_retries,
                )
                if attempt >= self.max_retries:
                    resp.raise_for_status()
                time.sleep(sleep_for)
                continue

            # For other 4xx, just raise
            if 400 <= resp.status_code < 600:
                logging.error("HTTP %s: %s", resp.status_code, resp.text[:200])
                resp.raise_for_status()

            return resp

    def search_issues(
        self,
        project_key: str,
        start_at: int = 0,
        max_results: int = DEFAULT_MAX_RESULTS,
    ) -> Dict[str, Any]:
        jql = f"project = {project_key} ORDER BY created ASC"
        params = {
            "jql": jql,
            "startAt": start_at,
            "maxResults": max_results,
            # Restrict fields to reduce payload
            "fields": ",".join(
                [
                    "summary",
                    "status",
                    "issuetype",
                    "priority",
                    "reporter",
                    "assignee",
                    "labels",
                    "created",
                    "updated",
                    "description",
                    "comment",
                    "project",
                ]
            ),
        }
        headers = {"Accept": "application/json"}

        resp = self._request_with_retry("GET", self.base_url, params=params, headers=headers)
        try:
            data = resp.json()
        except ValueError as e:
            logging.error("Malformed JSON response: %s", e)
            raise
        return data


# ---------- Transformation logic ----------

def safe_get(field: Dict[str, Any], *keys, default=None):
    cur: Any = field
    for k in keys:
        if cur is None:
            return default
        cur = cur.get(k)
    return cur if cur is not None else default


def issue_to_llm_record(issue: Dict[str, Any]) -> Dict[str, Any]:
    """
    Transform raw Jira issue JSON into a structured JSONL record for LLM training.
    """

    fields = issue.get("fields", {}) or {}
    key = issue.get("key")
    project = safe_get(fields, "project", "key", default=None)
    summary = fields.get("summary") or ""
    description = fields.get("description") or ""
    status = safe_get(fields, "status", "name", default=None)
    issue_type = safe_get(fields, "issuetype", "name", default=None)
    priority = safe_get(fields, "priority", "name", default=None)
    reporter = safe_get(fields, "reporter", "displayName", default=None)
    assignee = safe_get(fields, "assignee", "displayName", default=None)
    labels = fields.get("labels") or []
    created = fields.get("created")
    updated = fields.get("updated")

    comments_block = fields.get("comment") or {}
    comments = comments_block.get("comments", []) or []

    # Normalize comments
    normalized_comments: List[Dict[str, Any]] = []
    for c in comments:
        try:
            normalized_comments.append(
                {
                    "author": safe_get(c, "author", "displayName", default=None),
                    "created": c.get("created"),
                    "updated": c.get("updated"),
                    "body": c.get("body") or "",
                }
            )
        except Exception as e:
            # Handle malformed comment data gracefully
            logging.warning("Skipping malformed comment on %s: %s", key, e)

    # Construct a canonical text for LLM tasks (description + comments)
    discussion_text_parts = [
        f"ISSUE {key}: {summary}",
        f"Description:\n{description or '(no description)'}",
    ]
    if normalized_comments:
        discussion_text_parts.append("Comments:")
        for c in normalized_comments:
            discussion_text_parts.append(
                f"- {c.get('author') or 'Unknown'} ({c.get('created')}): {c.get('body')}"
            )
    full_discussion_text = "\n".join(discussion_text_parts)

    # Derived tasks for LLM training
    tasks = {
        "summarization": {
            "instruction": "Summarize the following software issue and its discussion.",
            "input": full_discussion_text,
            "target": None,
        },
        "classification": {
            "instruction": "Classify the type and priority of this issue.",
            "input": full_discussion_text,
            "labels": {
                "issue_type": issue_type,
                "priority": priority,
            },
        },
        "qa": {
            "instruction": (
                "Answer the user's main problem described in the issue based on the discussion."
            ),
            "context": full_discussion_text,
            "target": normalized_comments[-1]["body"] if normalized_comments else None,
        },
    }

    record: Dict[str, Any] = {
        "id": key,
        "project": project,
        "title": summary,
        "status": status,
        "issue_type": issue_type,
        "priority": priority,
        "reporter": reporter,
        "assignee": assignee,
        "labels": labels,
        "created": created,
        "updated": updated,
        "description": description,
        "comments": normalized_comments,
        "raw": {
            "id": issue.get("id"),
            "self": issue.get("self"),
        },
        "tasks": tasks,
    }

    return record


# ---------- Scraper orchestration ----------

def scrape_project(
    client: JiraClient,
    project_key: str,
    out_dir: Path,
    state_store: StateStore,
    max_results: int = DEFAULT_MAX_RESULTS,
    limit_issues: Optional[int] = None,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{project_key}.jsonl"

    start_at = state_store.get_start_at(project_key)
    logging.info("Starting project %s from startAt=%d", project_key, start_at)

    total_issues_seen = 0
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for _ in f:
                total_issues_seen += 1
        logging.info("Existing output for %s has %d issues", project_key, total_issues_seen)

    with out_path.open("a", encoding="utf-8") as out_file:
        while True:
            if limit_issues is not None and total_issues_seen >= limit_issues:
                logging.info("Hit limit_issues=%d for %s", limit_issues, project_key)
                break

            try:
                data = client.search_issues(project_key, start_at=start_at, max_results=max_results)
            except Exception as e:
                logging.error("Failed to fetch issues for %s at startAt=%d: %s", project_key, start_at, e)
                break

            issues = data.get("issues", []) or []
            total = data.get("total", 0)
            logging.info(
                "Fetched %d issues for %s (startAt=%d / total=%d)",
                len(issues),
                project_key,
                start_at,
                total,
            )

            if not issues:
                logging.info("No more issues for %s at startAt=%d", project_key, start_at)
                break

            for issue in issues:
                try:
                    record = issue_to_llm_record(issue)
                except Exception as e:
                    logging.warning("Skipping malformed issue in %s at startAt=%d: %s", project_key, start_at, e)
                    continue

                out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_issues_seen += 1

                if limit_issues is not None and total_issues_seen >= limit_issues:
                    logging.info("Hit limit_issues=%d for %s", limit_issues, project_key)
                    break

            start_at += len(issues)
            state_store.set_progress(project_key, start_at, total)

            if start_at >= total:
                logging.info("Finished all issues for %s (startAt=%d >= total=%d)", project_key, start_at, total)
                break

            if limit_issues is not None and total_issues_seen >= limit_issues:
                break


# ---------- CLI ----------

def parse_args():
    parser = argparse.ArgumentParser(description="Apache Jira → JSONL scraper for LLM training.")
    parser.add_argument(
        "--projects",
        nargs="+",
        required=True,
        help="Project keys to scrape (e.g. HADOOP KAFKA SPARK).",
    )
    parser.add_argument(
        "--out-dir",
        default="data/processed",
        help="Output directory for JSONL corpus.",
    )
    parser.add_argument(
        "--state-file",
        default=STATE_FILE,
        help="Path to checkpoint state file.",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=DEFAULT_MAX_RESULTS,
        help="Page size for Jira search API (<= Jira max).",
    )
    parser.add_argument(
        "--limit-issues",
        type=int,
        default=None,
        help="Optional cap on number of issues per project (for testing).",
    )
    return parser.parse_args()


def main():
    setup_logging()
    args = parse_args()

    state_store = StateStore(Path(args.state_file))
    client = JiraClient(JIRA_BASE_URL)

    out_dir = Path(args.out_dir)

    for project in args.projects:
        try:
            scrape_project(
                client=client,
                project_key=project,
                out_dir=out_dir,
                state_store=state_store,
                max_results=args.max_results,
                limit_issues=args.limit_issues,
            )
        except Exception as e:
            logging.error("Fatal error while scraping project %s: %s", project, e)

    logging.info("Done.")


if __name__ == "__main__":
    main()
