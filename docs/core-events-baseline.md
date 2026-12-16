# Core event baseline

Measured on Windows x86_64 MSVC with rustc 1.100.1, Criterion 0.5.1 and a
single-thread Tokio runtime. The starting revision is fbae4a0. Run from the
framework root with a quiet machine.

```sh
cargo bench --bench bench -- unsubscribed --warm-up-time 1 --measurement-time 3 --sample-size 50
```

Each sample uses a fresh agent outside the timer. Timed work includes the
scripted provider's JSON decoding, the loop, and any tool dispatch. No network,
hooks, UI channel, persistence or tracing subscriber is installed. The tool
case runs two plain generations with one synchronous mock tool between them.
Intervals are Criterion estimates in microseconds per iteration.

| Scenario | PR 0 estimate | PR 0 interval | PR 1 estimate | PR 1 interval | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain | 1.7193 | 1.6982–1.7518 | 1.7139 | 1.7043–1.7251 | −0.31% |
| Stream | 1.3976 | 1.3882–1.4133 | 1.4231 | 1.4165–1.4302 | +1.82% |
| Tool | 5.5683 | 5.5411–5.6004 | 5.7316 | 5.6972–5.7725 | +2.93% |

## Behavior at PR 0

- Both modes await hooks in registration order. A gated finish hook proves
  success or failure is already queued before finish returns. Done follows
  once. PR 1 delays publication until finish and recorder confirmation.
- The mixed tool fixture requests slow, panic, fast, reject, fail, missing.
  Both UI and memory see reject first, then the remaining submission order.
  PR 2 must separate actual completion from ordered message publication.
- The v1 fixture in the persistence store tests links one assistant call to
  its result. Memory reconstructs the ordered context. Micro replaces a body
  and Macro replaces history with a summary. Saving then loading retains only
  that context. Lost originals cannot be reconstructed from the snapshot.
- A retry increments attempts after backoff. The hook counts usage once and
  infers stop from a text-only response even when the provider truncated it.
  PR 5 will use actual finish metadata and one-based attempts.

## PR 1 comparison

The final measurements use uuid 1.26.1 on the same machine and command.
Percentages compare the two point estimates directly. These small local
samples include scheduler noise and do not predict network latency. Each
invocation now allocates a run UUID. Without consumers the engine skips
event construction, batch IDs and dispatch. Without hooks it also skips the
finish-hook copy of the answer.

The gated test now requires the result to wait for finish hooks. Tests inject
commit failures at start, step and finish, reject mismatched receipts and
isolate observer panics. The four subscription combinations left an empty
working directory unchanged. The recorder in these tests is a local stub.
Durable message history and replay remain outside this stage.

## PR 2 comparison

The same local benchmark and toolchain measured the disabled path after
adding in-process sessions. These measurements exclude writer costs.

| Scenario | PR 2 estimate (µs) | Interval (µs) | Change from PR 1 |
| --- | ---: | ---: | ---: |
| Plain | 1.7947 | 1.7790–1.8145 | +4.71% |
| Stream | 1.4806 | 1.4744–1.4873 | +4.04% |
| Tool | 5.8776 | 5.8336–5.9366 | +2.55% |

The new path confirms user turns, hints, logical model requests and outcomes,
tool intents and results, ordered group publication and run termination.
The mixed parallel fixture now checks completion order separately from
provider order. Replaying truncated prefixes blocks a missing tool result
and repairs a complete group once. The session and recovery tests also run
in an empty working directory with no files created. The store is volatile.
These results do not cover cross-process recovery or context rewriting.
