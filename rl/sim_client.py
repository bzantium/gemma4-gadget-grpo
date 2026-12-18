"""Client for sim_server.py: the Kinetix simulator in its own process and venv, JSON lines on stdio.

Environments call `score(text, goal_id)` from many threads at once (Tunix runs each env.step in an
executor thread). A batcher thread gathers the calls that arrive within `window_s` of the first
one (up to `max_batch`) and sends them as one request, so the server simulates them in one
compiled batch instead of one design at a time.

With `n_servers` > 1 there are that many server processes, each with its own batcher thread pulling
from the one shared queue, so batches are simulated in parallel. `cpus_per_server` pins each server
to its own block of host cores counted down from the last core (the low cores stay with the trainer).
Each design is simulated independently, so a row does not depend on which server or batch it lands in
(checked by rl/test_sim_parallel.py).
"""
import concurrent.futures
import json
import os
import queue
import subprocess
import threading
import time


class SimServerError(RuntimeError):
  pass


class SimClient:

  def __init__(self, server_py, python="python", goals="", log_path=None, window_s=0.25, max_batch=128,
               env=None, start_timeout_s=600, n_servers=1, cpus_per_server=0):
    cmd = [python, server_py] + (["--goals", goals] if goals else [])
    penv = dict(os.environ if env is None else env)
    penv["JAX_PLATFORMS"] = "cpu"
    # The trainer's XLA/TPU settings must not leak into the simulator's (CPU) JAX.
    for k in ("XLA_FLAGS", "LIBTPU_INIT_ARGS", "TPU_VISIBLE_CHIPS", "PYTHONPATH"):
      penv.pop(k, None)
    self._log = open(log_path, "a") if log_path else subprocess.DEVNULL
    ncpu = os.cpu_count() or 1
    self.procs = []
    for i in range(max(1, n_servers)):
      pre_exec = None
      if cpus_per_server > 0:
        hi = ncpu - i * cpus_per_server
        cpus = set(range(max(0, hi - cpus_per_server), hi))
        pre_exec = (lambda c=cpus: os.sched_setaffinity(0, c)) if cpus else None
      self.procs.append(subprocess.Popen(
          cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, text=True, bufsize=1,
          cwd=os.path.dirname(os.path.abspath(server_py)), env=penv, preexec_fn=pre_exec))
    self.proc = self.procs[0]
    self.window_s, self.max_batch = window_s, max_batch
    self._q = queue.Queue()
    self._io_locks = [threading.Lock() for _ in self.procs]
    self._stats_lock = threading.Lock()
    self._closed = False
    self.reset_stats()
    self.totals = dict(requests=0, texts=0, sim_s=0.0, wall_s=0.0)
    # The server prints its ready line to stderr; a first request waits for the import and compile.
    self._threads = [threading.Thread(target=self._loop, args=(i,), daemon=True, name=f"sim-batcher{i}")
                     for i in range(len(self.procs))]
    for t in self._threads:
      t.start()

  def reset_stats(self):
    """Returns the stats since the last reset and starts a new window."""
    with self._stats_lock:
      old = getattr(self, "_stats", None)
      self._stats = dict(requests=0, texts=0, sim_s=0.0, wall_s=0.0, max_batch=0)
    return old

  def score(self, text, goal_id, timeout=None):
    """One answer; blocks until its batch is simulated. Returns the server's row (dict)."""
    fut = concurrent.futures.Future()
    self._q.put((text, goal_id, fut))
    return fut.result(timeout=timeout)

  def score_batch(self, texts, goal_ids, server=0):
    """A whole batch in one request to one server (no batching window)."""
    return self._request(list(texts), list(goal_ids), server)

  def _request(self, texts, goal_ids, server=0):
    proc = self.procs[server]
    with self._io_locks[server]:
      if proc.poll() is not None:
        raise SimServerError(f"sim_server {server} exited with {proc.returncode}")
      t = time.time()
      proc.stdin.write(json.dumps({"texts": texts, "goals": goal_ids}) + "\n")
      proc.stdin.flush()
      line = proc.stdout.readline()
      if not line:
        raise SimServerError(f"sim_server {server} closed its output (exit {proc.poll()})")
      resp = json.loads(line)
      wall = time.time() - t
    with self._stats_lock:
      for s in (self._stats, self.totals):
        s["requests"] += 1; s["texts"] += len(texts)
        s["sim_s"] += float(resp.get("sim_s", 0.0)); s["wall_s"] += wall
      self._stats["max_batch"] = max(self._stats["max_batch"], len(texts))
    return resp["rows"]

  def _loop(self, server):
    while not self._closed:
      try:
        first = self._q.get(timeout=0.5)
      except queue.Empty:
        continue
      if first is None:
        self._q.put(None)
        break
      batch = [first]
      deadline = time.time() + self.window_s
      while len(batch) < self.max_batch:
        left = deadline - time.time()
        if left <= 0:
          break
        try:
          item = self._q.get(timeout=left)
        except queue.Empty:
          break
        if item is None:
          self._closed = True
          self._q.put(None)  # wake the other batchers
          break
        batch.append(item)
      try:
        rows = self._request([b[0] for b in batch], [b[1] for b in batch], server)
        for (_, _, fut), row in zip(batch, rows):
          fut.set_result(row)
      except Exception as e:  # pylint: disable=broad-except
        for _, _, fut in batch:
          if not fut.done():
            fut.set_exception(e)

  def close(self):
    self._closed = True
    self._q.put(None)
    for proc in self.procs:
      try:
        proc.stdin.close()
        proc.wait(timeout=30)
      except Exception:  # pylint: disable=broad-except
        proc.kill()
    if self._log is not subprocess.DEVNULL:
      self._log.close()
