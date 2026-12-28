---
name: rule-123-hermetic-test-env
description: 'RULE 123: Hermetic Tests & Demo Isolation — MANDATORY'
trigger: always
scope: company
priority: 2
status: active
---

<!-- Generated from rules/rule_123_hermetic_test_env.md — DO NOT EDIT. scope=company priority=2 status=active -->

# RULE 123: Hermetic Tests & Demo Isolation — MANDATORY
## Rule
1. Explicit home override in code. Any app resolving a state dir MUST
honor an explicit env override checked BEFORE the OS lookup
(ex: HELIUM_HOME absolute path wins over dirs::home_dir()).
No override = production path, never test magic inside prod code.
2. Env-mutating tests are serial. Process env is shared by all test
threads: guard every env-mutating test with a process-global static
Mutex (poison-tolerant), restore env before asserting.
3. Hermetic demos. Demo scripts MUST export the override to a mktemp
dir and touch nothing real. Document the working shell: on Windows run
under Git-Bash/PowerShell — WSL interop does not forward custom env to
Windows .exe (verified 2026-10-04).
4. Prove isolation, don't assume it. At least one test must fail if the
override is ignored (ex: quota counting against a known-real state, or
assert the temp dir received the writes).
## Verification
Before any test touching disk/net/process:
  IF no override respected by the code: STOP -> add HELIUM_HOME-style knob
  IF test mutates env without a serial lock: STOP -> add static Mutex
  IF demo writes outside mktemp: STOP -> export override first
After a test session on a dev machine:
  CHECK real state dirs (~/.helium, ~/.kuro) for test-named rows
  IF polluted: STOP -> clean + backup before continuing
## Violation (real, 2026-10-04)
VIOLATION: 3 HTTP tests overriding HOME/USERPROFILE, green locally,
writing kuro:test/kuro:s3 rows into the real market.db.
CORRECT: HELIUM_HOME in identity/market/workload/storage + serial
Mutex + temp dirs; real state cleaned with .bak backups.
Enforcement: MANDATORY
