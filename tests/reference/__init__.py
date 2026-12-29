"""Reference results that guard the library while its interface changes.

The tests in this folder compare pathpyG with answers that do not come from pathpyG:

- `zoo.py` holds small graphs and temporal graphs as plain data.
- The `oracle_*.py` modules compute the right answer for a zoo entry with networkx, with a
  brute-force enumeration, or by a closed formula. They import nothing from pathpyG.
- `recorded/` holds results of pathpyG itself as plain JSON (lists and numbers, node IDs as
  lists, no pathpyG class or attribute name). `record.py` writes them.
- `adapter.py` and the `adapter_<area>.py` modules are the only modules in this folder that call
  pathpyG. They turn a zoo entry into a pathpyG object and a pathpyG result into plain Python
  values. `test_rules.py` checks that no other module imports pathpyG.

Rules:

1. When the interface of pathpyG changes, only the adapter modules change. The zoo, the oracles,
   the recorded numbers and the assertions stay as they are.
2. A recorded number changes only in a commit of its own whose message names the old value, the
   new value and the reason.
3. A known error of pathpyG is listed in the `KNOWN_FAILURES` of its test module and runs as a
   strict expected failure. The commit that fixes the error removes the entry; if the entry
   stays, the test suite fails, because the test passes unexpectedly.
4. Every expected value has an origin: networkx, brute force, formula, by hand, or recorded.
   A recorded value says what pathpyG returned, not that it is right.
"""
