# Automaton swarms for AWS WAF: technical design

Status: draft 5, 2026-12-15. Phase 0 (the automaton's side: the switch, three levels, events) is built in Automatoner
and specified in [swarm-protocol.md](swarm-protocol.md). Phase 1 (the manager: `automatonctl`, the swarm base, operator
policies) is built in `../swarm-manager`. Neither has been applied to an AWS account yet. Phases 2 and later are not built.

Draft 1 had a central "warden" per swarm that combined the automatons' verdicts and was the only writer to WAF. That
is gone from the first version: the automatons are specialists, so there is nothing to combine. See
[When a warden comes back](#when-a-warden-comes-back) for the conditions that would bring it in later.

## Summary

A **swarm** is the set of automatons that act on one AWS WAF web ACL. Each automaton is a Lambda packaged by
Automatoner with one model and one speciality (scraping, login abuse, floods). It reads the request logs, scores
clients, and keeps its own IP sets, as it does today.

What makes them a swarm is three shared things:

1. **A switch.** A few Parameter Store entries that every automaton reads before it acts: the swarm's mode, an
   optional mode per automaton, an allowlist, and manual overrides. This is the kill switch.
2. **A log.** Every automaton sends its decisions and a heartbeat to one event bus, so there is a single trace.
3. **Alerts.** A notifier turns those events into Slack messages.

| Piece | What it is | Where it lives | Built by |
|---|---|---|---|
| **Automaton** | One model, one Lambda, its own IP sets and rule group | The web ACL's account and region | Automatoner (export) |
| **Swarm base** | The parameters, the event bus and log, the Slack notifier, alarms | The web ACL's account and region | The swarm manager (a template) |
| **Hub** | Cross-account roles and a central bus, so one CLI and one Slack integration cover every account. Optional. | One central account | The swarm manager (a template) |

Automatoner trains and packages. The swarm manager is a separate tool in its own repository, and deploying it is
optional: an automaton with no swarm configured behaves exactly as it does today.

## Goals

- See every automaton acting on a web ACL: which model it runs, whether it is alive, what it did in the last run.
- Control them without redeploying: pause, or cap them at counting or challenging, for one automaton or the whole swarm.
- Trace any decision: which automaton acted on a client, with what score and reason, on which model version.
- Respond in steps, not only by blocking: count, then challenge, then block.
- Harvest labels from what happens in production, to retrain in Automatoner.
- Alert people in Slack when automatons act or need attention.
- Fit a multi-account organisation where each environment has several web ACLs.

## Not goals

- Inline blocking in the request path. Reaction time stays in minutes.
- Replacing rate-based rules, managed rule groups or Bot Control. Swarms sit beside them.
- Combining verdicts across automatons (voting, quorum). Not needed while every automaton is a specialist.
- Acting from Slack. Slack is for alerts; control goes through the CLI or the Parameter Store console.
- Training or retraining. That stays in Automatoner.

## Where things run

```mermaid
flowchart LR
  subgraph la["Logging account, same region"]
    logs[(Central WAF log bucket)]
  end
  subgraph wl["Workload account: one environment, one region"]
    direction TB
    params[/Parameter Store: mode, allowlist, overrides/]
    subgraph swarm["Swarm: one web ACL"]
      direction TB
      a1[Automaton: scraping]
      a2[Automaton: login abuse]
      a3[Automaton: new model, counting only]
    end
    acl[Web ACL]
    bus[Event bus]
    trace[(Decision log)]
    notify[Slack notifier]
    logs --> a1 & a2 & a3
    params --> a1 & a2 & a3
    a1 & a2 & a3 -- own IP sets and rule group --> acl
    a1 & a2 & a3 -- decisions, heartbeat --> bus
    bus --> trace
    bus --> notify
  end
  subgraph hub["Central account (optional)"]
    cli[Manager CLI]
    cbus[Central bus and one Slack notifier]
  end
  bus -. forwarded .-> cbus
  cli -. read and control roles .-> params
  notify --> slack((Slack))
```

The rule that shapes everything: **everything an automaton writes stays in the web ACL's account**: its IP sets, its
state, its events. The only thing it may reach across accounts for is reading logs (next section). If the hub is down
or was never deployed, every swarm carries on.

Mapping to the current and planned setup:

- Today, per environment: one swarm for the CloudFront web ACL, entirely in `us-east-1`, and one for the ALB web ACL,
  entirely in `eu-west-1`.
- After the split into web ACLs per service category: one swarm per web ACL, with automatons trained for that category.
- The same trained model can be deployed into several swarms (dev, staging, production). The model has one identity;
  each deployment is a separate automaton.
- Infrastructure is Terraform only. Automatoner's export already includes a `main.tf` beside its SAM template; the
  Terraform is the one that matters here and the one the swarm changes are designed against.
- Web ACLs are attached and configured directly, not through AWS Firewall Manager. Each automaton's rule group is
  added to its web ACL the ordinary way. If Firewall Manager is adopted later, the rule groups move into its policy;
  nothing else in this design changes.

## Logs in the central logging account

Decided: every web ACL logs to the central logging account from the start, using the two buckets that already exist,
one per region:

| Web ACLs | WAF resources | Central log bucket | Automatons run in |
|---|---|---|---|
| CloudFront | `us-east-1` (required by AWS) | `us-east-1` | `us-east-1` |
| Regional (ALB) | `eu-west-1` | `eu-west-1` | `eu-west-1` |

**Each swarm lives entirely in one region**: its logs, its automatons, its IP sets, its switch and its decision log.
Nothing reads or writes across regions. The only thing that crosses a boundary is the automaton reading its logs
from the logging account.

How central delivery is set up (this is AWS WAF configuration, not part of the swarm):

- Each bucket's name starts with `aws-waf-logs-` and its policy lets the log delivery service write from the listed
  source accounts.
- Logging is switched on from the account that owns each web ACL, with the central bucket as the destination. In
  Terraform this is an `aws_wafv2_web_acl_logging_configuration` in the workload account pointing at the bucket's ARN.
- AWS WAF writes under `AWSLogs/ACCOUNT-ID/WAFLogs/REGION/WEB-ACL-NAME/`, so each web ACL keeps its own prefix in the
  shared bucket. That prefix is the automaton's `LogPrefix`.

### Encryption

The buckets use customer-managed KMS keys, which is one of the two kinds AWS WAF supports for log delivery (the other
is S3-managed keys; AWS managed KMS keys are not supported and cannot be shared across accounts). KMS keys are
regional, so each bucket has a key in its own region.

For automatons to read, each key's policy needs one more grant beside the one that lets the log delivery service
write: `kms:Decrypt` for principals in the organisation, limited to use through S3. If S3 Bucket Keys are not already
on, turning them on keeps KMS request costs down now that the logs are read every minute.

### Read access for automatons

- The automaton's role gets `s3:GetObject` and `s3:ListBucket` on its region's central bucket, and `kms:Decrypt` on
  that bucket's key.
- The bucket policy allows it with one statement for the whole organisation: principals in the organisation may read
  only under `AWSLogs/` followed by *their own* account ID. A workload account can then read its own web ACLs' logs
  and nobody else's, with no per-automaton entries to maintain. The key policy's grant is organisation-wide; the
  bucket policy is what confines each account to its own prefix.

Rejected alternative: running automatons in the logging account. They would need cross-account rights to change WAF,
a far more sensitive permission to hand across accounts than reading logs.

### Things to know

- **Two regions to operate.** The switch (Parameter Store), the decision log and the Slack notifier are regional, so
  the swarm base is deployed in both `us-east-1` and `eu-west-1` in every account that has both kinds of web ACL. The
  CLI finds a swarm's region for you; the hub gives one view over both.
- **A shared dependency.** If a central bucket, its policy or its key policy is broken, automatons see no traffic and
  act on nobody; existing actions expire on schedule. The "automaton read no requests" alert covers this.
- **Delivery delay is unchanged**: AWS WAF writes a file every five minutes wherever the bucket is.

## The switch

Standard Parameter Store entries under one path per swarm. Changing one is a console edit or one CLI call, takes
effect at the automatons' next run (within a minute), and Parameter Store keeps the history of every change.

| Parameter | Values | Meaning |
|---|---|---|
| `/automaton/SWARM/mode` | `paused`, `count`, `challenge`, `block` | The most any automaton in the swarm may do |
| `/automaton/SWARM/NAME/mode` | the same four, or absent | The most this one automaton may do |
| `/automaton/SWARM/max-mode` | the same four, or absent | What the swarm is permitted at most. Writable by fewer people. Absent means it may challenge but not block |
| `/automaton/SWARM/allowlist` | addresses and CIDR ranges | Never acted on, by any automaton |
| `/automaton/SWARM/overrides` | client, `allow` or `block`, until when, who, why | Manual decisions with an expiry |

An automaton's **effective ceiling** is the lowest of the three modes. `max-mode` is how blocking gets its own,
more senior permission: IAM cannot distinguish values of one parameter, so the permission to block is a separate
parameter that only some people can write. `paused` is the kill switch: the
automaton empties its IP sets and only sends a heartbeat. A new automaton is deployed with its own mode set to
`count`, so it can be watched before it is trusted.

**If the parameters cannot be read:** the automaton uses the last values this warm container saw for up to ten
minutes, then falls back to `count`. It never becomes more aggressive because the switch is unavailable.

## Three levels of action

| Level | WAF action | For |
|---|---|---|
| `count` | Count | Measuring what would happen. Always safe. |
| `challenge` | CAPTCHA or silent Challenge | Suspects. A person gets through, a script does not. |
| `block` | Block | Clients the model is sure about. |

- Each automaton has **two thresholds**, chosen at training time from the trade-off table Automatoner already
  produces: a looser one for `challenge` and a stricter one for `block`.
- Each automaton's rule group has **three rules over three pairs of IP sets** (IPv4 and IPv6 for each level). The
  automaton decides a level per client, caps it at its effective ceiling, and fills the sets. Changing the mode moves
  clients between sets. No WAF rule is edited at run time.
- **Challenge only works for browsers.** A mobile app or API client cannot solve one and would simply break. So
  `challenge` is a per-automaton option, off by default. With it off, the automaton goes from `count` straight to
  `block`, on the stricter threshold. Splitting web ACLs by service category makes this choice easy: browser-facing
  ones challenge, API ones do not.

Limits and blocks' expiry stay per automaton, as today: most clients acted on at once, most added per run, how long
an action lasts.

## What a client is: address, fingerprint, network range

Bots rotate addresses, so scoring one IP at a time misses them. AWS WAF logs carry TLS fingerprints (JA3 and JA4) for
each request. A fingerprint identifies the client *software*, not a person: every copy of one browser version shares
it, and so does every script built on one HTTP library. That decides how it may be used.

**For detection.** The featurizer gains a second way to group requests: by **fingerprint within a network range**
(by default a /24 for IPv4 and a /64 for IPv6), beside today's grouping by single address. A bot spreading its
requests over forty addresses of one provider then shows up as one busy actor instead of forty quiet ones. When a
request has no fingerprint (ALB logs never do), the group falls back to the network range alone.

**For enforcement**, in order of preference:

| The automaton is sure about | It acts on | How |
|---|---|---|
| One address | That address | IP set, as today |
| A fingerprint within a range | That range, at the level the model supports | IP set holding the CIDR |
| A fingerprint everywhere | Nothing stronger than `challenge` | A rule that matches the fingerprint |

A fingerprint alone is never blocked, because that would block every user of that browser or library.

Acting on a range is still just data in an IP set. Acting on a fingerprint is different: WAF has no "fingerprint set",
so it means editing a rule. That is slower, needs broader permissions, and is the one place where control stops being
pure data. It is deferred to a later phase and built only if measurement shows ranges are not enough.

Range actions affect more people than address actions, so they get their own, stricter threshold and default to
`challenge` where challenge is available.

## Events, the trace and labels

Every automaton sends events to one bus per account and region, with source `automaton.swarm`:

| Event | When |
|---|---|
| `Heartbeat` | Every run: requests read, clients scored, how many at each level, drift numbers, the ceiling applied |
| `ActionAdded`, `ActionRaised`, `ActionLowered`, `ActionExpired` | A client enters, changes or leaves a level |
| `ActionHeldBack` | A limit stopped it |
| `ActionSpared` | The allowlist or an override stopped it |
| `ModeApplied` | The automaton saw a changed mode and applied it |
| `LabelObserved` | Production evidence about a client (below) |

Each carries the swarm, the automaton, the model fingerprint (a hash of the model file) and threshold, the client
or range, the score and the reason. A rule on the bus writes every event to a CloudWatch Logs group. That log group
is the trace: "everything that happened to 203.0.113.9" is one query.

**Labels.** Good labels are the hardest thing to get, and a running swarm produces them:

- **Solved a CAPTCHA.** WAF logs record when a client solved one. The automaton already reads those logs, so it emits
  `LabelObserved: human` for that client and time.
- **Unblocked by an operator.** An `allow` override is a false-positive label.
- **Kept going while blocked.** A client still sending hundreds of requests into a block is a confirmed bot.

The manager exports these as the labels file Automatoner already accepts (`ip, label, start, end`), ready for
`automatoner datasets add --from-logs waf --labels labels.csv`. That closes the loop: deploy, observe, relabel,
retrain, redeploy as a new automaton in `count`.

## Slack alerts

Alerts only; nothing is controlled from Slack.

**Digest, every five minutes, per automaton that did something:**

> **prod-alb-shop / scraper-v3**: 14 clients blocked, 6 challenged, 2 held back by the limit. Top reason: no static
> files, 90 distinct paths a minute. 31 blocked in total.

**Immediately:**

- An automaton has been silent for five minutes, or is running but reading no requests (its logs stopped arriving).
- A mode, the allowlist or an override changed, with who changed it.
- An automaton's input drift crossed its line (the traffic no longer looks like its training data).
- An automaton hit its limit, or acted on far more clients than usual.

How it works: a rule sends events to a queue, a small function drains the queue in five-minute batches and posts to a
Slack incoming webhook, whose URL is kept in Secrets Manager. Silence and drift come from CloudWatch alarms on the
metrics the automatons already emit. Mode changes come from Parameter Store's own change events, so they are reported
even when made in the console. One channel per environment is the suggested default.

## The manager

A separate tool with its own repository. Its command is `automatonctl`. Phase 1 is designed in detail in
[swarm-manager-phase1.md](swarm-manager-phase1.md), which supersedes this section where they differ (it adds a small roster table).

**1. The swarm base**, a Terraform module, applied once per account and region that has swarms: the event bus rule
and log group, the queue and Slack notifier, the alarms. Terraform is the only infrastructure tool in use, so the
manager ships Terraform modules only. Creating a swarm is then just creating its
parameters, which the CLI does.

**2. The CLI.** Works against one account with ordinary credentials, or across accounts through the hub's roles.

```
automatonctl create prod-alb-shop --mode count      # writes the swarm's parameters
automatonctl list                                   # swarms, their mode, automatons alive and silent
automatonctl status prod-alb-shop                   # automatons, ceilings, last runs, clients at each level
automatonctl mode prod-alb-shop challenge           # paused | count | challenge | block
automatonctl mode prod-alb-shop scraper-v3 count    # one automaton
automatonctl pause prod-alb-shop                    # the kill switch
automatonctl allow prod-alb-shop 198.51.100.0/24 --until 2027-01-31 --why "partner crawler"
automatonctl unblock prod-alb-shop 203.0.113.9 --why "customer report"
automatonctl trace prod-alb-shop 203.0.113.9        # every action, override and label for this client, in order
automatonctl labels prod-alb-shop --since 30d --out labels.csv
```

`list` and `status` are built from the parameters and the latest heartbeats in the log. There is no database to keep.

**3. The hub**, optional, in a central account:

- A read role and a control role in each account that has swarms, assumable only from the hub account. The control
  role can write only parameters under `/automaton/`.
- A central bus that the accounts forward events to, limited to the organisation's ID.
- One Slack notifier for the whole organisation, so the webhook lives in one place.

## Permissions

| Role | Can do |
|---|---|
| Automaton | Read its web ACL's logs, in its own account or under its account's prefix in the central bucket. Read parameters under `/automaton/SWARM/`. Update its own IP sets and state table. Put events. |
| Notifier | Read the queue, read the Slack webhook secret. |
| Hub read role | Read parameters under `/automaton/` and the decision log. |
| Hub control role | Write parameters under `/automaton/`. Nothing else. |

Raising a production swarm to `block` is the most consequential action in the system. The control role should be
assumable only by a named group. Parameter Store and CloudTrail both record who made each change.

## What changes in Automatoner

All in the WAF blocker export and the featurizer, and all optional at deployment: with no swarm configured, a package
behaves as it does today.

1. **The switch.** Read the swarm's parameters each run and apply the effective ceiling, the allowlist and overrides.
2. **Three levels.** Two thresholds per model, three rules and three pairs of IP sets in the templates, and a
   per-automaton choice of whether `challenge` is available.
3. **Events.** Heartbeat and decision events to the bus, each with the model fingerprint.
4. **Labels.** Read CAPTCHA outcomes from the logs and emit `LabelObserved`.
5. **Grouping by fingerprint within a range.** A new featurizer option, with fallback to the range alone, and range
   actions with their own threshold.
6. **The protocol, documented.** Parameter names, event shapes and their versions, so the manager is built against a
   written contract.

## Phases

| Phase | Where | What | Result |
|---|---|---|---|
| 0, **built** | Automatoner | The switch, events, three levels | An automaton you can pause and cap from the console, with a trace |
| 1, **built** | Manager | Swarm base Terraform module, Slack notifier, CLI: create, list, status, mode, pause, allow, unblock, trace | One account, fully usable |
| 2 | Automatoner | Label harvesting; manager: `labels` export | The retraining loop |
| 3 | Automatoner | Grouping by fingerprint within a range, range actions | Catches rotating bots |
| 4 | Manager | Hub: roles, central bus, one Slack notifier | The whole organisation from one place |
| 5 | Both | Fingerprint rules, only if phase 3 shows ranges are not enough | |

Phase 0 alone gives you the kill switch for testing and exploring. Phases 0 and 1 together are the smallest version
that feels like a swarm.

## When a warden comes back

A single component per swarm that owns all WAF writes becomes worth building if any of these turns out true:

- **Many automatons in one account and region.** Each uses six IP sets, and AWS allows about a hundred per account
  and region by default. Around a dozen automatons is the point to either raise the quota or share sets through one writer.
- **A swarm-wide budget** is needed: a cap on total clients acted on across all automatons.
- **Generalist models** appear that look for the same thing, so agreement between them becomes useful.
- **WAF update throttling.** WAF limits update calls to about one per second per account and region. A handful of
  automatons with retries is fine; dozens are not.

The events and parameters in this design are what a warden would read, so adding one later does not change the
automatons' contract much: they would report proposed actions instead of writing IP sets.

## Risks and open questions

1. **Fingerprint fields.** The exact field names and coverage of JA3 and JA4 in your WAF logs need checking against a
   real sample before phase 3. CloudFront and ALB web ACLs may differ.
2. **One web ACL, mixed traffic.** While one web ACL still fronts every CloudFront distribution, an automaton sees all
   of them mixed. The featurizer may need a host filter so a model can be scoped to one group of services before the split.
3. **Who may raise a swarm to block.** Decided: whoever may write `/automaton/SWARM/max-mode`, a separate and
   narrower permission than everyday control. Which group that is remains yours to choose.
4. **CloudFront scope.** IP set changes for CloudFront web ACLs propagate globally and can take longer than regional
   ones. Reaction time for those swarms needs measuring.
5. **Several rule groups per web ACL.** Each automaton adds its own rule group, and each uses web ACL capacity. With
   many automatons this adds up; it is another reason a warden may return.
6. **Naming.** Swarm names need a convention before the first one, for example `env-scope-webacl`
   (`prod-alb-shop`, `prod-cf-public`).
