import os
import queue
import subprocess
import sys
import threading
import unittest

import run_job


SLEEP = "import time; time.sleep(60)"
GATED_ROOT = """
import subprocess
import sys

if input() == "start":
    with subprocess.Popen(
        [sys.executable, "-I", "-c", sys.argv[1]], stdout=subprocess.DEVNULL,
    ) as child:
        print(child.pid, flush=True)
"""


@unittest.skipUnless(os.name == "nt", "requires Windows Job Objects")
class RunJobTests(unittest.TestCase):
    def start_process(self, code, *args, **options):
        process = subprocess.Popen([sys.executable, "-I", "-c", code, *args], **options)
        self.addCleanup(self.stop_process, process)
        return process

    def stop_process(self, process):
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                stream.close()

    def start_gated_root(self):
        return self.start_process(
            GATED_ROOT, SLEEP, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )

    def release_child(self, root):
        output = queue.Queue()
        threading.Thread(target=lambda: output.put(root.stdout.readline()), daemon=True).start()
        root.stdin.write("start\n")
        root.stdin.close()
        child_pid = int(output.get(timeout=5))
        handle = run_job._check(
            run_job._open_process, run_job.PROCESS_TERMINATE | run_job.SYNCHRONIZE, False, child_pid,
        )
        self.addCleanup(self.close_child, handle)
        return handle

    def close_child(self, handle):
        try:
            if run_job._wait(handle, 0) == run_job.WAIT_TIMEOUT:
                terminate = run_job._api("TerminateProcess", run_job._boolean, run_job._handle, run_job._dword)
                run_job._check(terminate, handle, 1)
                self.assertEqual(run_job._wait(handle, 5000), run_job.WAIT_OBJECT_0)
        finally:
            run_job._check(run_job._close, handle)

    def test_rejects_mismatched_timestamp_and_leaves_the_process_alone(self):
        root = self.start_gated_root()
        created = run_job._creation_time(int(root._handle))
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            run_job.RunJob.attach(root.pid, created + 1)
        self.assertIsNone(root.poll())

    def check_tree_shutdown(self, stop):
        sentinel = self.start_process(SLEEP)
        root = self.start_gated_root()
        created = run_job._creation_time(int(root._handle))
        with run_job.RunJob.attach(root.pid, created) as job:
            child = self.release_child(root)
            self.assertEqual(job.active_processes(), 2)
            stop(job)
            root.wait(timeout=5)
            self.assertEqual(run_job._wait(child, 5000), run_job.WAIT_OBJECT_0)
            self.assertIsNone(sentinel.poll())

    def test_terminate_stops_the_tree_and_preserves_an_unrelated_process(self):
        self.check_tree_shutdown(lambda job: job.terminate())

    def test_closing_the_supervisor_handle_stops_the_tree(self):
        self.check_tree_shutdown(lambda job: job.close())


if __name__ == "__main__":
    unittest.main()
