# Swarm protocol, version 1

How an automaton exported by Automatoner ("AWS WAF blocker") takes orders and reports what it does. A swarm manager,
or anything else, can be built against this page. The design behind it is in [swarm-design.md](swarm-design.md).

Everything here is implemented in `automatoner/runtime/waf_blocker.py`, which is copied unchanged into every export.

## Words

- **Automaton**: one exported function with one model. It has a name, unique within its swarm.
- **Swarm**: the automatons acting on one web ACL. A swarm is nothing but a name and a few parameters.
- **Level**: what AWS WAF does to a client. `count`, `challenge` or `block`, weakest first.
- **Mode**: a level, or `paused`. Used for ceilings.
- **Ceiling**: the most an automaton may do.

## Joining a swarm

An automaton is in a swarm when its `SWARM` setting is not empty (Terraform variable `swarm`). Its name is
`AUTOMATON_NAME` (`automaton_name`, defaulting to the function's name). Nothing registers anywhere: the automaton
starts reading the swarm's parameters and its events start carrying the swarm's name.

Applying the export's Terraform with a swarm set creates one parameter, the automaton's own mode, with the value
`count`, and never changes it again.

## Orders: Parameter Store

Read on every run with one `GetParameters` call. All are plain `String` parameters in the automaton's own account
and region.

| Name | Value | Absent means |
|---|---|---|
| `/automaton/SWARM/mode` | `paused`, `count`, `challenge` or `block` | `count`, with a problem reported |
| `/automaton/SWARM/NAME/mode` | the same | no cap of its own |
| `/automaton/SWARM/max-mode` | the same | `challenge`: the swarm may not block |
| `/automaton/SWARM/allowlist` | addresses and CIDR ranges, separated by commas or whitespace | nobody extra is spared |
| `/automaton/SWARM/overrides` | a JSON list, see below | no manual decisions |

**Ceiling** = the lowest of the three. Values are trimmed and lower-cased. A value that is not one of the four
counts as `count` and is reported as a problem.

The three exist so that three different sets of people can hold them:

- `mode` is the swarm's everyday setting, for operators.
- `NAME/mode` caps one automaton, for whoever is rolling it out.
- `max-mode` is what the swarm is **permitted** at most. Give write access to it to fewer people than the other two,
  and blocking then needs their decision: until someone sets `max-mode` to `block`, setting `mode` to `block` gets a
  swarm as far as `challenge` and no further. IAM cannot tell "set to count" from "set to block" on one parameter,
  which is why the permission is a parameter of its own.

**Overrides** is a JSON list of objects:

```json
[
  {"client": "203.0.113.9", "action": "allow", "until": "2027-01-31T00:00:00Z", "who": "ana", "why": "customer report"},
  {"client": "198.51.100.0/24", "action": "block", "until": 1798761600, "who": "dan", "why": "abuse report 4411"}
]
```

- `client`: an address or a CIDR range.
- `action`: `allow` (never acted on) or `block` (acted on at the `block` level, capped by the ceiling like any other action).
- `until`: seconds since 1970 or an ISO 8601 time. Absent means no expiry. Expired entries are ignored.
- `who` and `why` are for people; the automaton does not read them.

A standard parameter holds 4 KB, roughly forty overrides. Use an advanced parameter for more.

**Allowing wins.** A client on the allowlist or under an `allow` override is not acted on, and if it already is, the
automaton releases it at its next run. Private and reserved addresses are never acted on.

**When orders cannot be read** (no permission, Parameter Store unreachable): the automaton uses the last orders this
warm container read, for up to 600 seconds, then applies a ceiling of `count`, its own configured allowlist and no
overrides. It never becomes more permissive because of a failure.

**Alone** (no swarm), the ceiling is the `MODE` setting and the allowlist is the `ALLOWLIST` setting. Nothing is read
from Parameter Store.

## What the automaton does with a ceiling

Each client the model flags in enough windows is **wanted** at a level:

- `block` when the model is sure (its stricter threshold, `block_threshold`; a model without one is sure of every flag);
- `challenge` otherwise.

The level **applied** is the lower of wanted and ceiling. `challenge` becomes `count` when the automaton's
`CHALLENGE` setting is off. `paused` applies nothing.

The automaton keeps three pairs of IP sets (IPv4 and IPv6 per level) equal to the clients at each applied level.
Its rule group has one rule per level. So a change of ceiling moves clients between sets at the next run, and
`paused` empties them all. What the model wanted is remembered until the action expires, so lowering and then
raising a ceiling restores the same clients.

A paused automaton reads no logs. It still expires actions and sends its heartbeat.

## Reports: EventBridge

Sent to the bus named in `EVENT_BUS` (default `default`; empty sends nothing), with:

- `Source`: `automaton.swarm`
- `DetailType`: one of the names below
- `Detail`: a JSON object

Every detail has these fields:

| Field | Meaning |
|---|---|
| `protocol` | `1` |
| `swarm` | The swarm's name, or `null` for an automaton working alone |
| `automaton` | Its name |
| `time` | Seconds since 1970, the run's clock |
| `model` | `job_id`, `model_id`, `sha256` (of the model file), `threshold`, `block_threshold`, `exported_at` |

### Heartbeat

One per run, including paused and dry runs.

| Field | Meaning |
|---|---|
| `ceiling` | The ceiling applied |
| `limited_by` | Which parameter set it: its path, with a note when `max-mode` is absent; `nothing` when all three allow `block`; `its MODE setting` for an automaton working alone |
| `orders` | Where it came from: `settings` (alone), `parameter-store`, `cached` or `fallback` |
| `problems` | List of texts: unreadable orders, bad values. Empty when all is well |
| `trigger` | `scheduled`, `s3_event`, `direct` or `paused` |
| `challenge` | Whether this automaton may challenge |
| `dry_run` | True when it decides without changing anything |
| `requests`, `skipped_lines`, `windows`, `flagged_windows` | What it read and scored |
| `candidates` | Clients flagged in enough windows |
| `new_actions`, `extended`, `raised`, `expired`, `released`, `held_back`, `spared` | Counts for this run |
| `acting_on` | `{"count": n, "challenge": n, "block": n}`: entries in its IP sets after the run |
| `ip_sets` | Which sets changed, with added and removed counts |
| `inputs` | `missing_values`, `unknown_categories`, `feature_shift`: how far the traffic is from the training data |
| `duration_ms` | How long the run took |

An automaton that has sent no heartbeat for several minutes is not running.

### Decisions

| DetailType | When | Extra fields |
|---|---|---|
| `ActionAdded` | A client is acted on for the first time | `client`, `level` (applied), `wanted`, `score`, `windows`, `reason`, `until` |
| `ActionRaised` | The model became sure about a client it was only challenging | the same, plus `from` |
| `ActionExpired` | An action ran out | `client`, `level` (wanted) |
| `ActionSpared` | The allowlist or an override applies | `cause`, `was_active`; and either `client`, `level` (one released client) or `count`, `clients` (flagged but never acted on; at most ten listed) |
| `ActionHeldBack` | A limit stopped new actions | `count`, `cause`, `clients` (at most ten) |
| `ModeApplied` | The ceiling differs from the one applied last run | `from`, `to`, `orders` |

`level` is `null` in `ActionAdded` when the ceiling is `paused` and the event came from a direct invocation.

`reason` is the model's explanation, for example
`share_static is 0 (typical 0.667); distinct_paths is 90 (typical 11)`.

Events are best effort. If the bus cannot be reached the automaton carries on acting and logs a warning. The same
information is always in the function's own log, one JSON line per run under the key `waf_blocker`.

Reserved for later versions, not sent yet: `LabelObserved`, `ActionLowered`.

## State

Each automaton has its own DynamoDB table, key `ip` (string):

- One item per client acted on: `level` (wanted), `expires_at` (also the table's TTL), `blocked_at`, `updated_at`,
  `score`, `windows`, `reason`.
- One item with the key `#automaton`, holding the last ceiling applied.

The automaton deletes an item when its action expires or the client is released. Deleting an item by hand releases
that client at the next run, but the automaton will act again if the client is still flagged; use an `allow`
override to keep it released.

## Permissions an automaton needs in a swarm

Beyond what it needs alone (its logs, its IP sets, its table):

- `ssm:GetParameters` on `parameter/automaton/SWARM/*`
- `events:PutEvents` on the bus

An automaton never writes a parameter.

The export's Terraform and SAM grant both when a swarm and a bus are set.

## Compatibility

- New fields may be added to any event without a version change. Readers must ignore fields they do not know.
- Removing or renaming a field, a parameter or an event, or changing what a value means, increases `protocol`.
