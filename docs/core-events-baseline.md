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

| Scenario | PR 0 estimate | PR 0 interval |
| --- | ---: | ---: |
| Plain | 1.7193 | 1.6982–1.7518 |
| Stream | 1.3976 | 1.3882–1.4133 |
| Tool | 5.5683 | 5.5411–5.6004 |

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
