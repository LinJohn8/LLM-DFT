"""Bound the number of queued research jobs and drain in-flight work on stop."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait


def run_jobs(jobs, run, workers, stop_event, *, should_stop=None):
    stopping = should_stop or stop_event.is_set
    if workers == 1:
        for job in jobs:
            if stopping():
                break
            yield job, run(job)
        return

    jobs = iter(jobs)
    pending = {}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="dft") as pool:
        def fill():
            while len(pending) < workers and not stopping():
                try:
                    job = next(jobs)
                except StopIteration:
                    return
                pending[pool.submit(run, job)] = job
        try:
            fill()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    job = pending.pop(future)
                    yield job, future.result()
                fill()
        except BaseException:
            stop_event.set()
            for future in pending:
                future.cancel()
            raise
