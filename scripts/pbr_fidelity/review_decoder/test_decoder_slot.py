import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from decoder_slot import decoder_slot


class Slot(unittest.TestCase):
    def test_waiter_and_child_share_one_lifetime(self):
        with tempfile.TemporaryDirectory() as d:
            with decoder_slot(d) as fd:
                child=subprocess.Popen([sys.executable,'-c','import sys; sys.stdin.read()'],
                                       pass_fds=(fd,),stdin=subprocess.PIPE)
            try:
                # The launcher has released its own descriptor. The live child
                # is the only holder; an independent nonblocking probe must fail.
                code="""import os,sys,fcntl
fd=os.open(sys.argv[1], os.O_RDWR)
try: fcntl.flock(fd, fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError: sys.exit(7)
"""
                path=next(Path(d).iterdir());args=[sys.executable,'-c',code,str(path)]
                self.assertEqual(subprocess.run(args).returncode,7)
                child.communicate(timeout=5)
                self.assertEqual(subprocess.run(args).returncode,0)
            finally:
                child.kill();child.wait()
