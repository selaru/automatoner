# Swarm manager, phase 1: technical design

Status: built on 2026-12-15 in its own repository, `../swarm-manager` beside this one. Tested against an AWS emulator
and `terraform validate`; not yet applied to an AWS account. Where the build departed from this design, the text below
has been updated and says so. This is the detailed design for phase 1 of [swarm-design.md](swarm-design.md),
written against [swarm-protocol.md](swarm-protocol.md), which phase 0 implemented in Automatoner.

## What phase 1 delivers

A separate tool, in its own repository, with three parts:

| Part | What it is | Needed for |
|---|---|---|
| **`automatonctl`** | A command-line tool | Creating swarms, changing modes, pausing, allowing and unblocking clients |
| **Swarm base** | A Terraform module, applied once per account and region | The decision log (`trace`), the roster (`list`, `status`), Slack alerts |
| **Operator policies** | A Terraform module with two IAM policies | Giving people read or control access without hand-written IAM |

Scope is one account at a time. The same CLI can be pointed at several accounts through named profiles, which is
enough to work across the organisation until the hub (phase 2) exists.

`automatonctl` works without the swarm base: everything that only reads and writes parameters does. That is deliberate.
The first thing you can do, before deploying anything of the manager's, is create a swarm and use the kill switch.

## Decisions made here

1. **Python for the CLI and the function**, on boto3, installed with `uv tool install` or `pipx`. It is what
   Automatoner and the automatons are written in.
2. **A small roster table after all.** The earlier draft said the manager would keep no database and would build
   `list` and `status` from the log. That works for a person at a terminal, but not for detecting a silent automaton
   every few minutes, and log queries are slow and billed by volume. One DynamoDB item per automaton, overwritten by
   each heartbeat, makes `list` and `status` instant and silence detection trivial. The log stays the source for `trace`.
3. **One function, not several.** A single Lambda, `swarm-watch`, receives the automatons' events, receives parameter
   changes, and wakes every five minutes to send digests and check for silence.
4. **Who changed a parameter comes from Parameter Store itself.** Its change event does not say who, but its
   history does: every version records the identity that wrote it, and the value before. (The first draft used
   CloudTrail for this; the history makes that dependency unnecessary.)
5. **Slack through an incoming webhook**, stored as a `SecureString` parameter outside the `/automaton/` path, so the
   roles that control swarms cannot read it.

## Swarm base

One Terraform module, applied in each account and region that has swarms. For you that is `eu-west-1` in every
workload account, and `us-east-1` in the accounts that have CloudFront web ACLs.

```mermaid
flowchart LR
  a[Automatons] -- events --> bus[Default event bus]
  ps[/Parameter Store/] -- change events --> bus
  bus -- all automaton.swarm events --> log[(Decision log)]
  bus --> watch[swarm-watch]
  clock((Every 5 minutes)) --> watch
  watch <--> roster[(Roster)]
  watch --> slack((Slack))
  cli[automatonctl] --> ps
  cli --> roster
  cli -- queries --> log
```

### Resources

| Resource | Purpose |
|---|---|
| Event rule: source `automaton.swarm` → log group | Every event, unchanged, into the decision log |
| Log group `/aws/events/automaton-swarm` | The trace. Retention is a variable, default 14 days, because it holds client IP addresses |
| Event rule: source `automaton.swarm` → `swarm-watch` | Keeps the roster current, counts decisions for the digest |
| Event rule: Parameter Store changes to names starting `/automaton/` → `swarm-watch` | Immediate alert on a control change. The function reads who made it, and the previous value, from the parameter's history |
| Schedule: every 5 minutes → `swarm-watch` | Digests, silence and drift checks |
| DynamoDB table `automaton-roster` | One item per automaton |
| Lambda `swarm-watch` | Python, standard library and boto3 only |
| Parameter `/automaton-manager/slack-webhook` (`SecureString`) | The Slack webhook URL. Terraform creates it with a placeholder and then leaves it alone; you put the real value in |

### Module interface

| Variable | Default | Meaning |
|---|---|---|
| `slack_webhook_parameter` | `/automaton-manager/slack-webhook` | Where the webhook URL is. Alerts are skipped, with a log line, while it is absent |
| `environment` | none | A label for Slack messages, for example `prod` |
| `log_retention_days` | 14 | How long the trace is kept. `trace` says so when asked for a longer span, and `doctor` shows the value |
| `digest_minutes` | 5 | How often digests go out |
| `silent_after_minutes` | 5 | Heartbeat silence before an alert |
| `drift_alert` | 1.5 | `feature_shift` above which an automaton's inputs are reported as drifting |
| `surge_factor` | 5 | An automaton acting on this many times its usual number of clients triggers an alert |

Outputs: the roster table's name, the log group's name, the function's name.

### The roster

Key: `swarm` (partition), `automaton` (sort). Written only by `swarm-watch`.

| Attribute | From |
|---|---|
| `last_seen` | The latest heartbeat's time |
| `heartbeat` | The latest heartbeat, whole: ceiling, orders, problems, acting on, inputs, trigger, duration |
| `model` | Job id, model hash, thresholds |
| `since_digest` | Counters since the last digest: added per level, raised, expired, released, held back, spared |
| `last_reason` | The reason of the latest `ActionAdded` or `ActionRaised`, shown in the digest as "Latest" |
| `usual` | A slow moving average of clients acted on, for the surge alert |
| `alerted` | Which alerts are currently raised (silent, drift, problems), so each is sent once and cleared once |
| `expires` | TTL, 30 days after `last_seen`: an automaton that was removed disappears by itself |

An automaton enters the roster with its first heartbeat. Nothing registers it.

### What swarm-watch does

**On an automaton event:**

- `Heartbeat`: overwrite the roster item's `last_seen`, `heartbeat` and `model`. If `problems` went from empty to not
  empty, or the automaton was marked silent and is back, alert immediately.
- `ActionAdded`, `ActionRaised`, `ActionExpired`, `ActionSpared`, `ActionHeldBack`: add to `since_digest`; keep the reason.
- `ModeApplied`: alert immediately ("scraper-v3 is now applying `block`").

**On a parameter change:** read the parameter's history and alert immediately with the new value, the one before,
and who wrote it. Changes under `/automaton/` only.

**Every five minutes:**

- For each automaton with anything in `since_digest`: send one digest line, then reset the counters.
- For each automaton whose `last_seen` is older than `silent_after_minutes`: alert once. `paused` automatons still
  send heartbeats, so silence always means not running.
- For each automaton whose `feature_shift` is above `drift_alert`, or whose `requests` has been 0 for three runs
  while not paused: alert once, and once more when it clears.
- For each automaton acting on more than `surge_factor` times its usual number of clients: alert once.

### Slack messages

One channel per swarm base, so one per account and region; `environment` is in every message.

Digest, one message per swarm with a line per automaton that did something:

> **prod · prod-alb-shop** (ceiling `block`)
> `scraper-v3`: 14 blocked, 6 challenged, 2 held back by its limit. Latest: share_static is 0 (typical 0.667). Now acting on 31.
> `login-abuse-v1`: 3 blocked. Latest: share_sensitive is 1 (typical 0). Now acting on 3.

Immediate:

> **prod · prod-alb-shop**: mode changed to `block` by `ana@example.com` (was `count`).
> **prod · prod-alb-shop**: now permitted to `block`, by `maria@example.com` (was not permitted beyond `challenge`).
> **prod · prod-alb-shop / scraper-v4**: own ceiling changed to `challenge` by `dan@example.com` (was `count`).
> **prod · prod-alb-shop**: override added by `ana@example.com`: allow `203.0.113.9` until 16 Dec 10:00. "customer report".
> **prod · prod-alb-shop / scraper-v3** has been silent for 6 minutes. Last seen 14:02 UTC.
> **prod · prod-alb-shop / scraper-v3** is back.
> **prod · prod-alb-shop / scraper-v3** is reading no requests. Check that its logs are arriving.
> **prod · prod-alb-shop / scraper-v3**: its traffic no longer looks like its training data (shift 2.1). Consider retraining.
> **prod · prod-alb-shop / scraper-v3** is acting on 240 clients, five times its usual 40.
> **prod · prod-alb-shop / scraper-v3** could not read its orders and is counting only.

Slack failures are logged and retried at the next run; they never affect an automaton.

## automatonctl

### Where it points

`automatonctl` uses ordinary AWS credentials. A small file, `~/.config/automatonctl/targets.toml`, lists the places to look:

```toml
[[target]]
name    = "prod-eu"
profile = "prod-admin"     # an AWS CLI profile, for example from IAM Identity Center
region  = "eu-west-1"

[[target]]
name    = "prod-cloudfront"
profile = "prod-admin"
region  = "us-east-1"
```

`list` goes through every target. Commands that name a swarm find its target by looking for
`/automaton/SWARM/mode` in each, and remember the answer. `--target` skips the search. When the hub exists it
replaces this file.

### Commands

| Command | What it does | Needs the base |
|---|---|---|
| `automatonctl create SWARM [--mode count]` | Creates `/automaton/SWARM/mode`. Refuses if it exists. Does not create `max-mode`: the swarm may challenge but not block until `permit` | no |
| `automatonctl permit SWARM MODE` | Sets `/automaton/SWARM/max-mode`: what the swarm is permitted at most. Needs the enforce policy. Asks for confirmation for `block` | no |
| `automatonctl list` | Swarms with their mode; automatons alive and silent | roster for liveness |
| `automatonctl status SWARM` | Each automaton: own ceiling, ceiling applied, last seen, clients at each level, problems, drift, model | roster |
| `automatonctl mode SWARM [AUTOMATON] MODE` | Sets the swarm's mode, or one automaton's. Shows the old value, and says so when `max-mode` will hold the result below what was asked | no |
| `automatonctl pause SWARM` | Sets the swarm's mode to `paused` | no |
| `automatonctl resume SWARM` | Puts back the mode it had before the pause, from Parameter Store's history | no |
| `automatonctl allow SWARM CIDR --why TEXT [--until WHEN]` | Adds an `allow` override | no |
| `automatonctl unblock SWARM IP --why TEXT [--for 24h]` | An `allow` override that expires, 24 hours by default, so it does not linger | no |
| `automatonctl block SWARM CIDR --why TEXT --until WHEN` | Adds a `block` override. An expiry is required | no |
| `automatonctl overrides SWARM [--prune]` | Lists overrides; `--prune` removes expired ones | no |
| `automatonctl allowlist SWARM [add or remove CIDR]` | Shows or edits the permanent allowlist | no |
| `automatonctl trace SWARM IP [--since 7d]` | Every action, override and release for this client, in order, with scores and reasons | log |
| `automatonctl history SWARM` | Who changed which parameter, when, from Parameter Store's history | no |
| `automatonctl doctor` | Checks each target: base deployed, webhook set, permissions, automatons heard from | no |

Every command takes `--json`. Exit codes follow Automatoner's: 0 success, 1 failure, 2 usage.

### Details worth fixing now

- **`who` is filled in for you.** `allow`, `unblock` and `block` record the caller's identity from STS in the
  override, beside the `--why` text, which is required.
- **Editing the overrides parameter is read, change, write.** Parameter Store has no "write only if unchanged", so
  two people editing in the same second would lose one edit. `automatonctl` checks the version number after writing. If
  it moved by more than one, someone else wrote in between and was overwritten; their version is still in the
  parameter's history, so `automatonctl` takes it from there and applies its own change on top. (The first draft only
  retried, which a test showed was too late: the other edit was already gone.)
- **`resume` never guesses.** If the history shows no value before `paused`, it refuses and asks for `mode`.
- **`trace` runs one log query** for events where `detail.client` is the address or `detail.clients` contains it,
  then adds the overrides that cover it today. Output is a timeline:

  ```
  14:03  scraper-v3      ActionAdded     block      score 0.998  share_static is 0 (typical 0.667); distinct_paths is 90
  14:41  (operator ana)  override allow  until 16 Dec 14:41      "customer report"
  14:42  scraper-v3      ActionSpared    released
  ```

- **`permit SWARM block` asks first**, showing how many clients would move from counted or challenged to blocked
  right now if the swarm's mode is already `block`, from the roster. `--yes` skips the question for scripts.
- **`status` explains the ceiling.** Each automaton's heartbeat says which of the three parameters is holding it
  down (`limited_by`), so "why is nothing being blocked?" has a one-line answer.
- **Empty values.** Parameter Store does not store an empty string, so `automatonctl` deletes the allowlist or overrides
  parameter when the last entry goes. The protocol already treats absent as empty.

## Operator policies

A Terraform module that creates three managed policies for you to attach to your own roles or permission sets:

| Policy | Allows | For |
|---|---|---|
| `swarm-read` | Read parameters under `/automaton/` and their history, read the roster, query the decision log | Anyone who needs to see |
| `swarm-control` | Everything in `swarm-read`, plus put and delete parameters under `/automaton/`, **except** any `max-mode` | Operators: pause, cap, allow, unblock |
| `swarm-enforce` | Everything in `swarm-control`, plus put and delete `/automaton/*/max-mode` | The few who may permit blocking |

None of them can read `/automaton-manager/slack-webhook`.

**Why blocking has its own policy.** IAM cannot see a parameter's value, so it cannot allow "set mode to count" while
denying "set mode to block". The permission to block is therefore a parameter of its own, `max-mode`, and automatons
apply the lowest of the swarm's mode, their own and `max-mode`. Without `max-mode` a swarm may challenge but not
block. In practice:

- An operator with `swarm-control` can always make a swarm *less* aggressive: pause it, drop it to count, release a client.
- Only someone with `swarm-enforce` can let it block, once per swarm, with `automatonctl permit SWARM block`.
- After that, operators move the swarm freely between `paused`, `count`, `challenge` and `block`. To take the
  permission back, `automatonctl permit SWARM challenge`.

A change to `max-mode` is alerted in Slack like any other, with who made it.

## Repository

```
swarm-manager/
  automatonctl/              the CLI (Python package)
  watch/                 the swarm-watch function, one file plus tests
  terraform/
    swarm-base/          the module
    operator-policies/   the module
  tests/                 against fake AWS clients, as Automatoner's automaton tests are
  docs/
```

- Tests run against moto, an emulator of Parameter Store and DynamoDB, so the real API calls and update expressions
  are exercised. One test loads the automaton's code from this repository and checks that every combination of
  settings `automatonctl` can write produces the ceiling `automatonctl` says it will.
- `terraform validate` and `terraform fmt -check` run in CI for both modules.
- Releases are git tags. The CLI is installed from the tag; the modules are referenced by it.
- The protocol document is copied from Automatoner at a pinned version, and a test fails if the two drift apart.

## Order of work

Each step is usable by itself.

| Step | What | You can then |
|---|---|---|
| 1 | `automatonctl` with targets, `create`, `permit`, `mode`, `pause`, `resume`, `allow`, `unblock`, `block`, `overrides`, `allowlist`, `history` | Run a swarm from the terminal, with no manager infrastructure |
| 2 | Swarm base: event rule, decision log; `automatonctl trace` | Answer "why was this client blocked?" |
| 3 | Roster and `swarm-watch` event handling; `automatonctl list` and `status` | See every automaton's state at a glance |
| 4 | Slack: digests and immediate alerts | Hear about it without looking |
| 5 | Operator policies; `automatonctl doctor` | Hand access to other people safely |

## Costs

All small and proportional to the number of automatons: one custom event and one function invocation per automaton
per minute, one roster write per heartbeat, and log storage for the events (a heartbeat is under a kilobyte, so about
1.3 GB a year per automaton before compression). `trace` queries are billed by the log volume they scan, which is why
`list` and `status` use the roster instead.

## Open questions

- **Slack.** An incoming webhook needs a Slack app that someone in your workspace creates. If your organisation
  already uses AWS's chat integration for Slack, alerts could go through an SNS topic to that instead, with no
  webhook to keep. Which do you have?

## Settled

- **Profiles.** Operators have a named AWS CLI profile per account, which is what the targets file assumes.
- **Retention.** The decision log is kept 14 days by default and `log_retention_days` changes it.
- **The name.** The command is `automatonctl`. It was first called `swarmctl`, which Docker's SwarmKit already uses
  for its own command and which is registered on PyPI.
