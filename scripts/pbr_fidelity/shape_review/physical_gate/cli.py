"""Physical albedo reviewer. All relative arguments resolve against the caller's cwd."""
import sys
from pathlib import Path
if __package__:
    from .gate import run
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from physical_gate.gate import run
if __name__=='__main__':
    if len(sys.argv)!=4:raise SystemExit('usage: physical-gate PARENT_DIR OFFER_F32 NEW_OUTPUT_F32')
    if not __debug__:raise SystemExit('Safety assertions require Python without -O')
    run(*(Path(v).resolve() for v in sys.argv[1:]))
