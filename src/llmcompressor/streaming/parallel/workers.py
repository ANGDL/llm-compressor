"""Run one task per owner on borrowed session workers or a temporary pool."""

from collections.abc import Callable, Mapping
from concurrent.futures import Executor, ThreadPoolExecutor, as_completed, wait
from contextlib import ExitStack
from typing import TypeVar

Owner = TypeVar("Owner")
Task = TypeVar("Task")
Result = TypeVar("Result")


def run_owner_tasks(
    tasks: Mapping[Owner, Task],
    run: Callable[[Task], Result],
    *,
    workers: Mapping[Owner, Executor] | None,
    thread_name_prefix: str,
    max_workers: int | None = None,
) -> dict[Owner, Result]:
    """Drain running tasks before the caller releases the current group."""
    with ExitStack() as stack:
        if workers is None:
            pool = stack.enter_context(
                ThreadPoolExecutor(
                    max_workers=min(max_workers or len(tasks), len(tasks)),
                    thread_name_prefix=thread_name_prefix,
                )
            )
            workers = dict.fromkeys(tasks, pool)
        futures = {}
        try:
            for owner, task in tasks.items():
                futures[workers[owner].submit(run, task)] = owner
            return {
                futures[future]: future.result() for future in as_completed(futures)
            }
        except BaseException:
            for future in futures:
                future.cancel()
            wait(futures)
            raise
