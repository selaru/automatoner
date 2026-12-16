"""WAF blocker: a scheduled Lambda (an "automaton") that reads request logs from S3, scores each client with the model
and keeps AWS WAF IP sets equal to the clients it counts, challenges or blocks. Needs a model trained on a dataset
built from request logs. The package can run alone or join a swarm; see docs/swarm-protocol.md."""
from __future__ import annotations

import gzip
import json
from typing import Any

from ... import __version__, runtime
from ...util import now_iso, slug
from ..base import ExportContext, Exporter, ExportError, copy, describe_files, sha256, write, zip_dir

REQUIREMENTS = "onnxruntime>=1.18\nnumpy>=1.26\n"

TEST_LOCAL = '''"""Run the automaton on the sample logs without touching AWS: it decides and prints, nothing else."""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import featurizer  # noqa: E402
import waf_blocker  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "__SAMPLE__"
with open(path, "rb") as f:
    lines = list(featurizer.iter_lines(f.read()))
# full ceiling, so every level the model would use is shown; DRY_RUN means nothing is changed anywhere
env = {"DRY_RUN": "true", "MODE": os.environ.get("MODE", "block"), "CHALLENGE": os.environ.get("CHALLENGE", "__CHALLENGE__"),
       "MIN_FLAGGED_WINDOWS": os.environ.get("MIN_FLAGGED_WINDOWS", "__MIN_WINDOWS__")}
summary = waf_blocker.run({"lines": lines}, env=env)
levels = collections.Counter(a["level"] for a in summary["new_actions"])
print(f"{summary['requests']} requests, {summary['windows']} client windows, {summary['flagged_windows']} flagged, "
      f"{summary['candidates']} clients would be acted on: {levels.get('block', 0)} blocked, {levels.get('challenge', 0)} challenged, "
      f"{levels.get('count', 0)} counted (ceiling {summary['ceiling']}, challenge {'on' if summary['challenge'] else 'off'})", file=sys.stderr)
'''

BUILD_SH = '''#!/bin/sh
# Builds build/function.zip for main.tf: the code, the model and the Python packages for Lambda on arm64.
set -e
cd "$(dirname "$0")"
rm -rf build && mkdir -p build/pkg
python3 -m pip install --quiet --platform manylinux_2_28_aarch64 --platform manylinux2014_aarch64 --implementation cp --python-version 3.12 --only-binary=:all: \\
  --target build/pkg -r src/requirements.txt
cp src/*.py src/*.json src/model.onnx build/pkg/
(cd build/pkg && zip -qr ../function.zip .)
echo "build/function.zip ready"
'''

TERRAFORM = '''# One automaton: the function, its IP sets and rule group, its state table and its role.
# Run `sh build.sh` first: it makes build/function.zip.
terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.0"
    }
  }
}

variable "name" {
  type        = string
  default     = "__FUNCTION_NAME__"
  description = "Name of the function and prefix of everything else."
}

variable "log_bucket" {
  type        = string
  description = "Bucket that receives the request logs (for AWS WAF its name starts with aws-waf-logs-). It may be in another account."
}

variable "log_prefix" {
  type        = string
  default     = ""
  description = "Key prefix that ends just before the year/month/day/hour folders, with a trailing slash. For AWS WAF: AWSLogs/ACCOUNT-ID/WAFLogs/REGION/WEB-ACL-NAME/"
}

variable "log_kms_key_arn" {
  type        = string
  default     = ""
  description = "ARN of the customer-managed KMS key that encrypts the log bucket, if any. The key's own policy must also allow this account to decrypt."
}

variable "waf_scope" {
  type        = string
  default     = "REGIONAL"
  description = "REGIONAL or CLOUDFRONT. CLOUDFRONT only works in us-east-1."
}

variable "mode" {
  type        = string
  default     = "count"
  description = "The most the automaton may do when it is not in a swarm: paused, count, challenge or block. In a swarm, Parameter Store decides."
  validation {
    condition     = contains(["paused", "count", "challenge", "block"], var.mode)
    error_message = "mode must be paused, count, challenge or block."
  }
}

variable "challenge" {
  type        = bool
  default     = __CHALLENGE__
  description = "Let the automaton challenge clients it flags but is not sure about. Only for web ACLs that serve browsers: API and app clients cannot pass a challenge."
}

variable "challenge_action" {
  type        = string
  default     = "captcha"
  description = "What the challenge rule does: captcha (a puzzle the visitor solves) or challenge (a silent browser check)."
  validation {
    condition     = contains(["captcha", "challenge"], var.challenge_action)
    error_message = "challenge_action must be captcha or challenge."
  }
}

variable "swarm" {
  type        = string
  default     = "__SWARM__"
  description = "Name of the swarm to join, usually one per web ACL. Empty: the automaton works alone and var.mode is its ceiling."
}

variable "automaton_name" {
  type        = string
  default     = ""
  description = "Name of this automaton inside the swarm. Empty uses var.name."
}

variable "event_bus" {
  type        = string
  default     = "default"
  description = "EventBridge bus for the heartbeat and decision events. Empty sends none."
}

variable "delivery_delay_seconds" {
  type        = number
  default     = __DELAY__
  description = "How far behind real time logs reach the bucket. 420 for AWS WAF writing to S3, about 120 through Firehose."
}

variable "min_flagged_windows" {
  type    = number
  default = __MIN_WINDOWS__
}

variable "block_minutes" {
  type        = number
  default     = __BLOCK_MINUTES__
  description = "How long an action on a client lasts."
}

variable "max_blocked" {
  type    = number
  default = 1000
}

variable "max_new_blocks_per_run" {
  type    = number
  default = 50
}

variable "allowlist" {
  type        = string
  default     = ""
  description = "Comma-separated addresses or CIDR ranges that are never acted on."
}

variable "dry_run" {
  type    = bool
  default = false
}

data "aws_partition" "current" {}
data "aws_caller_identity" "current" {}

locals {
  automaton = var.automaton_name != "" ? var.automaton_name : var.name
  levels    = ["count", "challenge", "block"]
  families  = { v4 = "IPV4", v6 = "IPV6" }
  sets = merge([
    for level in local.levels : {
      for family, version in local.families : "${level}-${family}" => { level = level, version = version }
    }
  ]...)
}

# Three levels of action, each with an IPv4 and an IPv6 set. The function owns their contents.
resource "aws_wafv2_ip_set" "level" {
  for_each           = local.sets
  name               = "${var.name}-${each.key}"
  description        = "Clients at level ${each.value.level}. Managed by the automaton; manual edits are overwritten."
  scope              = var.waf_scope
  ip_address_version = each.value.version
  addresses          = []

  lifecycle {
    ignore_changes = [addresses]
  }
}

# Add this rule group to the web ACL. Which rule a client falls under is decided by which IP set the automaton
# puts it in, so changing the mode never edits these rules.
resource "aws_wafv2_rule_group" "this" {
  name     = var.name
  scope    = var.waf_scope
  capacity = 20

  rule {
    name     = "block"
    priority = 0

    action {
      block {}
    }

    statement {
      or_statement {
        statement {
          ip_set_reference_statement {
            arn = aws_wafv2_ip_set.level["block-v4"].arn
          }
        }
        statement {
          ip_set_reference_statement {
            arn = aws_wafv2_ip_set.level["block-v6"].arn
          }
        }
      }
    }

    visibility_config {
      cloudwatch_metrics_enabled = true
      metric_name                = "${var.name}-block"
      sampled_requests_enabled   = true
    }
  }

  rule {
    name     = "challenge"
    priority = 1

    action {
      dynamic "captcha" {
        for_each = var.challenge_action == "captcha" ? [1] : []
        content {}
      }
      dynamic "challenge" {
        for_each = var.challenge_action == "challenge" ? [1] : []
        content {}
      }
    }

    statement {
      or_statement {
        statement {
          ip_set_reference_statement {
            arn = aws_wafv2_ip_set.level["challenge-v4"].arn
          }
        }
        statement {
          ip_set_reference_statement {
            arn = aws_wafv2_ip_set.level["challenge-v6"].arn
          }
        }
      }
    }

    visibility_config {
      cloudwatch_metrics_enabled = true
      metric_name                = "${var.name}-challenge"
      sampled_requests_enabled   = true
    }
  }

  rule {
    name     = "count"
    priority = 2

    action {
      count {}
    }

    statement {
      or_statement {
        statement {
          ip_set_reference_statement {
            arn = aws_wafv2_ip_set.level["count-v4"].arn
          }
        }
        statement {
          ip_set_reference_statement {
            arn = aws_wafv2_ip_set.level["count-v6"].arn
          }
        }
      }
    }

    visibility_config {
      cloudwatch_metrics_enabled = true
      metric_name                = "${var.name}-count"
      sampled_requests_enabled   = true
    }
  }

  visibility_config {
    cloudwatch_metrics_enabled = true
    metric_name                = "${var.name}-group"
    sampled_requests_enabled   = true
  }
}

resource "aws_dynamodb_table" "state" {
  name         = "${var.name}-state"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "ip"

  attribute {
    name = "ip"
    type = "S"
  }

  ttl {
    attribute_name = "expires_at"
    enabled        = true
  }
}

# In a swarm, this automaton's own ceiling. It starts at count, so a new automaton is watched before it is trusted.
# Operators change the value (console, CLI or the swarm manager); Terraform creates it and then leaves it alone.
resource "aws_ssm_parameter" "own_mode" {
  count       = var.swarm != "" ? 1 : 0
  name        = "/automaton/${var.swarm}/${local.automaton}/mode"
  description = "The most this automaton may do: paused, count, challenge or block."
  type        = "String"
  value       = "count"

  lifecycle {
    ignore_changes = [value]
  }
}

resource "aws_iam_role" "fn" {
  name = "${var.name}-role"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "lambda.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy_attachment" "logs" {
  role       = aws_iam_role.fn.name
  policy_arn = "arn:${data.aws_partition.current.partition}:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

data "aws_iam_policy_document" "fn" {
  statement {
    sid       = "ReadItsLogs"
    actions   = ["s3:GetObject"]
    resources = ["arn:${data.aws_partition.current.partition}:s3:::${var.log_bucket}/${var.log_prefix}*"]
  }

  statement {
    sid       = "ListItsLogs"
    actions   = ["s3:ListBucket"]
    resources = ["arn:${data.aws_partition.current.partition}:s3:::${var.log_bucket}"]
  }

  dynamic "statement" {
    for_each = var.log_kms_key_arn != "" ? [1] : []
    content {
      sid       = "DecryptItsLogs"
      actions   = ["kms:Decrypt"]
      resources = [var.log_kms_key_arn]
    }
  }

  statement {
    sid       = "RememberActions"
    actions   = ["dynamodb:Scan", "dynamodb:PutItem", "dynamodb:DeleteItem"]
    resources = [aws_dynamodb_table.state.arn]
  }

  statement {
    sid       = "MaintainItsIpSets"
    actions   = ["wafv2:GetIPSet", "wafv2:UpdateIPSet"]
    resources = [for s in aws_wafv2_ip_set.level : s.arn]
  }

  dynamic "statement" {
    for_each = var.swarm != "" ? [1] : []
    content {
      sid       = "ReadItsOrders"
      actions   = ["ssm:GetParameters"]
      resources = ["arn:${data.aws_partition.current.partition}:ssm:*:${data.aws_caller_identity.current.account_id}:parameter/automaton/${var.swarm}/*"]
    }
  }

  dynamic "statement" {
    for_each = var.event_bus != "" ? [1] : []
    content {
      sid       = "ReportWhatItDoes"
      actions   = ["events:PutEvents"]
      resources = ["arn:${data.aws_partition.current.partition}:events:*:${data.aws_caller_identity.current.account_id}:event-bus/${var.event_bus}"]
    }
  }
}

resource "aws_iam_role_policy" "fn" {
  name   = "${var.name}-access"
  role   = aws_iam_role.fn.id
  policy = data.aws_iam_policy_document.fn.json
}

resource "aws_lambda_function" "fn" {
  function_name                  = var.name
  role                           = aws_iam_role.fn.arn
  filename                       = "${path.module}/build/function.zip"
  source_code_hash               = filebase64sha256("${path.module}/build/function.zip")
  handler                        = "waf_blocker.handler"
  runtime                        = "python3.12"
  architectures                  = ["arm64"]
  memory_size                    = 512
  timeout                        = 55
  reserved_concurrent_executions = 1

  environment {
    variables = {
      LOG_BUCKET             = var.log_bucket
      LOG_PREFIX             = var.log_prefix
      DELIVERY_DELAY_SECONDS = tostring(var.delivery_delay_seconds)
      MIN_FLAGGED_WINDOWS    = tostring(var.min_flagged_windows)
      BLOCK_MINUTES          = tostring(var.block_minutes)
      MAX_BLOCKED            = tostring(var.max_blocked)
      MAX_NEW_BLOCKS_PER_RUN = tostring(var.max_new_blocks_per_run)
      ALLOWLIST              = var.allowlist
      MODE                   = var.mode
      CHALLENGE              = tostring(var.challenge)
      SWARM                  = var.swarm
      AUTOMATON_NAME         = local.automaton
      EVENT_BUS              = var.event_bus
      DRY_RUN                = tostring(var.dry_run)
      STATE_TABLE            = aws_dynamodb_table.state.name
      WAF_SCOPE              = var.waf_scope
      IP_SETS = jsonencode({
        for level in local.levels : level => {
          for family in keys(local.families) : family => [
            aws_wafv2_ip_set.level["${level}-${family}"].name,
            aws_wafv2_ip_set.level["${level}-${family}"].id,
          ]
        }
      })
    }
  }
}

resource "aws_cloudwatch_event_rule" "every_minute" {
  name                = "${var.name}-every-minute"
  schedule_expression = "rate(1 minute)"
}

resource "aws_cloudwatch_event_target" "every_minute" {
  rule = aws_cloudwatch_event_rule.every_minute.name
  arn  = aws_lambda_function.fn.arn
}

resource "aws_lambda_permission" "every_minute" {
  statement_id  = "AllowSchedule"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.fn.function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.every_minute.arn
}

output "rule_group_arn" {
  description = "Add this rule group to your web ACL."
  value       = aws_wafv2_rule_group.this.arn
}

output "state_table" {
  description = "Who is acted on, at which level and until when."
  value       = aws_dynamodb_table.state.name
}

output "own_mode_parameter" {
  description = "In a swarm: the Parameter Store entry that caps this automaton."
  value       = one(aws_ssm_parameter.own_mode[*].name)
}
'''

_SAM_SET = '''  __LOGICAL__:
    Type: AWS::WAFv2::IPSet
    Properties:
      Name: !Sub "${AWS::StackName}-__LEVEL__-__FAMILY__"
      Description: Clients at level __LEVEL__. Managed by the automaton; manual edits are overwritten.
      Scope: !Ref WafScope
      IPAddressVersion: __VERSION__
      Addresses: []

'''

_SAM_RULE = '''        - Name: __LEVEL__
          Priority: __PRIORITY__
          Statement:
            OrStatement:
              Statements:
                - IPSetReferenceStatement:
                    Arn: !GetAtt __CAP__V4.Arn
                - IPSetReferenceStatement:
                    Arn: !GetAtt __CAP__V6.Arn
          Action: __ACTION__
          VisibilityConfig:
            SampledRequestsEnabled: true
            CloudWatchMetricsEnabled: true
            MetricName: !Sub "${AWS::StackName}-__LEVEL__"
'''

SAM = '''AWSTemplateFormatVersion: "2010-09-09"
Transform: AWS::Serverless-2016-10-31
Description: __DESCRIPTION__

Parameters:
  LogBucket:
    Type: String
    Description: Bucket that receives the request logs (for AWS WAF its name starts with aws-waf-logs-). It may be in another account.
  LogPrefix:
    Type: String
    Default: ""
    Description: Key prefix that ends just before the year/month/day/hour folders, with a trailing slash. See README.md.
  LogKmsKeyArn:
    Type: String
    Default: ""
    Description: ARN of the customer-managed KMS key that encrypts the log bucket, if any.
  WafScope:
    Type: String
    Default: REGIONAL
    AllowedValues: [REGIONAL, CLOUDFRONT]
    Description: CLOUDFRONT only works when this stack is deployed in us-east-1.
  Mode:
    Type: String
    Default: count
    AllowedValues: [paused, count, challenge, block]
    Description: The most the automaton may do when it is not in a swarm. In a swarm, Parameter Store decides.
  Challenge:
    Type: String
    Default: "__CHALLENGE__"
    AllowedValues: ["true", "false"]
    Description: Let the automaton challenge clients it flags but is not sure about. Only for web ACLs that serve browsers.
  ChallengeAction:
    Type: String
    Default: Captcha
    AllowedValues: [Captcha, Challenge]
  Swarm:
    Type: String
    Default: "__SWARM__"
    Description: Name of the swarm to join, usually one per web ACL. Empty means the automaton works alone.
  AutomatonName:
    Type: String
    Default: "__FUNCTION_NAME__"
    Description: Name of this automaton inside the swarm.
  EventBus:
    Type: String
    Default: default
    Description: EventBridge bus for the heartbeat and decision events. Empty sends none.
  DeliveryDelaySeconds:
    Type: Number
    Default: __DELAY__
    Description: How far behind real time logs reach the bucket. 420 for AWS WAF writing to S3, about 120 through Firehose with 60 s buffering.
  MinFlaggedWindows:
    Type: Number
    Default: __MIN_WINDOWS__
  BlockMinutes:
    Type: Number
    Default: __BLOCK_MINUTES__
  MaxBlocked:
    Type: Number
    Default: 1000
  MaxNewBlocksPerRun:
    Type: Number
    Default: 50
  Allowlist:
    Type: String
    Default: ""
    Description: Comma-separated addresses or CIDR ranges that are never acted on (offices, monitoring, partners).
  DryRun:
    Type: String
    Default: "false"
    AllowedValues: ["true", "false"]
    Description: "true makes the function decide and log without changing the IP sets."

Conditions:
  UseCaptcha: !Equals [!Ref ChallengeAction, Captcha]
  InSwarm: !Not [!Equals [!Ref Swarm, ""]]
  HasKey: !Not [!Equals [!Ref LogKmsKeyArn, ""]]
  HasBus: !Not [!Equals [!Ref EventBus, ""]]

Resources:
__SETS__  RuleGroup:
    Type: AWS::WAFv2::RuleGroup
    Properties:
      Name: !Ref AWS::StackName
      Scope: !Ref WafScope
      Capacity: 20
      VisibilityConfig:
        SampledRequestsEnabled: true
        CloudWatchMetricsEnabled: true
        MetricName: !Sub "${AWS::StackName}-group"
      Rules:
__RULES__
  State:
    Type: AWS::DynamoDB::Table
    Properties:
      BillingMode: PAY_PER_REQUEST
      AttributeDefinitions:
        - AttributeName: ip
          AttributeType: S
      KeySchema:
        - AttributeName: ip
          KeyType: HASH
      TimeToLiveSpecification:
        AttributeName: expires_at
        Enabled: true

  OwnMode:
    Type: AWS::SSM::Parameter
    Condition: InSwarm
    Properties:
      Name: !Sub "/automaton/${Swarm}/${AutomatonName}/mode"
      Description: "The most this automaton may do: paused, count, challenge or block. Changed by operators."
      Type: String
      Value: count

  Blocker:
    Type: AWS::Serverless::Function
    Properties:
      FunctionName: __FUNCTION_NAME__
      CodeUri: src/
      Handler: waf_blocker.handler
      Runtime: python3.12
      Architectures: [arm64]
      MemorySize: 512
      Timeout: 55
      ReservedConcurrentExecutions: 1
      Environment:
        Variables:
          LOG_BUCKET: !Ref LogBucket
          LOG_PREFIX: !Ref LogPrefix
          DELIVERY_DELAY_SECONDS: !Ref DeliveryDelaySeconds
          MIN_FLAGGED_WINDOWS: !Ref MinFlaggedWindows
          BLOCK_MINUTES: !Ref BlockMinutes
          MAX_BLOCKED: !Ref MaxBlocked
          MAX_NEW_BLOCKS_PER_RUN: !Ref MaxNewBlocksPerRun
          ALLOWLIST: !Ref Allowlist
          MODE: !Ref Mode
          CHALLENGE: !Ref Challenge
          SWARM: !Ref Swarm
          AUTOMATON_NAME: !Ref AutomatonName
          EVENT_BUS: !Ref EventBus
          DRY_RUN: !Ref DryRun
          STATE_TABLE: !Ref State
          WAF_SCOPE: !Ref WafScope
          IP_SETS: !Sub
            - '{"count":{"v4":["${AWS::StackName}-count-v4","${C4}"],"v6":["${AWS::StackName}-count-v6","${C6}"]},"challenge":{"v4":["${AWS::StackName}-challenge-v4","${H4}"],"v6":["${AWS::StackName}-challenge-v6","${H6}"]},"block":{"v4":["${AWS::StackName}-block-v4","${B4}"],"v6":["${AWS::StackName}-block-v6","${B6}"]}}'
            - C4: !GetAtt CountV4.Id
              C6: !GetAtt CountV6.Id
              H4: !GetAtt ChallengeV4.Id
              H6: !GetAtt ChallengeV6.Id
              B4: !GetAtt BlockV4.Id
              B6: !GetAtt BlockV6.Id
      Policies:
        - Statement:
            - Effect: Allow
              Action: s3:GetObject
              Resource: !Sub "arn:${AWS::Partition}:s3:::${LogBucket}/${LogPrefix}*"
            - Effect: Allow
              Action: s3:ListBucket
              Resource: !Sub "arn:${AWS::Partition}:s3:::${LogBucket}"
            - Effect: Allow
              Action: [dynamodb:Scan, dynamodb:PutItem, dynamodb:DeleteItem]
              Resource: !GetAtt State.Arn
            - Effect: Allow
              Action: [wafv2:GetIPSet, wafv2:UpdateIPSet]
              Resource:
                - !GetAtt CountV4.Arn
                - !GetAtt CountV6.Arn
                - !GetAtt ChallengeV4.Arn
                - !GetAtt ChallengeV6.Arn
                - !GetAtt BlockV4.Arn
                - !GetAtt BlockV6.Arn
            - !If
              - HasKey
              - Effect: Allow
                Action: kms:Decrypt
                Resource: !Ref LogKmsKeyArn
              - !Ref AWS::NoValue
            - !If
              - InSwarm
              - Effect: Allow
                Action: ssm:GetParameters
                Resource: !Sub "arn:${AWS::Partition}:ssm:${AWS::Region}:${AWS::AccountId}:parameter/automaton/${Swarm}/*"
              - !Ref AWS::NoValue
            - !If
              - HasBus
              - Effect: Allow
                Action: events:PutEvents
                Resource: !Sub "arn:${AWS::Partition}:events:${AWS::Region}:${AWS::AccountId}:event-bus/${EventBus}"
              - !Ref AWS::NoValue
      Events:
        EveryMinute:
          Type: Schedule
          Properties:
            Schedule: rate(1 minute)

Outputs:
  RuleGroupArn:
    Description: Add this rule group to your web ACL.
    Value: !GetAtt RuleGroup.Arn
  StateTable:
    Description: Who is acted on, at which level and until when.
    Value: !Ref State
'''

README = '''# __TITLE__

Generated by Automatoner from job `__JOB_ID__` (__MODEL_NAME__ on __DATASET_NAME__).

__METRICS__

Every minute the function reads the newest __SOURCE_NAME__ logs from S3, builds one row per client IP and
__WINDOW__-second window, scores the rows with the model, and keeps six AWS WAF IP sets equal to the clients it is
acting on. A rule group over those sets is created for you to add to your web ACL.

## Three levels, and a ceiling

| Level | What AWS WAF does | Who gets it |
|---|---|---|
| `count` | Counts the client's requests | Everyone the model flags, while the ceiling is `count` |
| `challenge` | CAPTCHA or a silent browser check | Clients the model flags but is not sure about, when challenge is on |
| `block` | Blocks | Clients the model is sure about__SURE__ |

The **ceiling** is the most the automaton may do: `paused`, `count`, `challenge` or `block`. It starts at `count`.
Raising or lowering it moves clients between the IP sets at the next run, within a minute; no WAF rule is edited.
`paused` empties every set: that is the off switch.

- **Alone**, the ceiling is the `mode` variable (`Mode` in SAM).
- **In a swarm**, it is the lowest of three Parameter Store entries: `/automaton/SWARM/mode` for the whole swarm,
  `/automaton/SWARM/NAME/mode` for this automaton, and `/automaton/SWARM/max-mode`, which says what the swarm is
  permitted at most. Change them in the console or with
  `aws ssm put-parameter --overwrite --type String --name /automaton/SWARM/mode --value challenge`.
- **Blocking has to be permitted.** Until `/automaton/SWARM/max-mode` is set to `block`, a swarm gets as far as
  `challenge` whatever its mode says. Give write access to that one parameter to fewer people than the others.

Challenge is __CHALLENGE_STATE__ in this package (`challenge` variable). Turn it on only for web ACLs that serve
browsers: an API or app client cannot pass a challenge and would simply stop working.

## What keeps it safe

- **It starts at `count`.** Watch the `__NAME__-count` metric and the function's log before raising the ceiling.
- **A client must be flagged in __MIN_WINDOWS__ windows** of the last five before it is acted on.
- **Actions expire** after __BLOCK_MINUTES__ minutes. A client that keeps misbehaving is acted on again.
- **Allowlist.** Addresses and CIDR ranges in `allowlist` are never acted on. Private addresses never are.
- **Limits.** At most 1000 clients at once and 50 added per run, strongest first.
- **Every decision is logged** with the client, the level, the score and the reason, as one JSON line per run.
- **If its orders cannot be read** (in a swarm), it uses the last ones for ten minutes, then drops to `count`.
- `dry_run = true` makes the function decide and log without touching the IP sets.

## Try it here first

```
pip install -r src/requirements.txt
python test_local.py                 # the bundled sample logs: simulated shoppers and bots
python test_local.py your-logs.gz    # or a real log file
```

Nothing is sent to AWS. Replay a full day through the model with `automatoner predict --job __JOB_ID__ --logs FILE`.

## Deploy

Logs must reach an S3 bucket first. For AWS WAF, turn on logging for the web ACL with an S3 bucket as the destination
(the bucket name must start with `aws-waf-logs-`). The bucket may be in another account, such as a central logging
account; then its bucket policy must let this account read its own prefix, and if it is encrypted with a
customer-managed KMS key, that key's policy must let this account decrypt.

`log_prefix` is the part of the object key before the `year/month/day/hour/` folders, with a trailing slash:

| Logs written by | log_prefix | delivery_delay_seconds |
|---|---|---|
| AWS WAF straight to S3 | `AWSLogs/ACCOUNT-ID/WAFLogs/REGION/WEB-ACL-NAME/` | 420 (files arrive every 5 minutes) |
| Firehose, default layout | the stream's prefix, often empty | about 120 with 60 s buffering |

With Terraform:

```
sh build.sh                # makes build/function.zip (needs pip and zip)
terraform init
terraform apply \\
  -var log_bucket=aws-waf-logs-example \\
  -var log_prefix=AWSLogs/111122223333/WAFLogs/eu-west-1/shop/ \\
  -var log_kms_key_arn=arn:aws:kms:eu-west-1:999999999999:key/...   # only for an encrypted bucket
```

Add `-var swarm=prod-alb-shop` to join a swarm. For a CloudFront web ACL, apply in `us-east-1` with
`-var waf_scope=CLOUDFRONT`.

With AWS SAM:

```
sam build --use-container
sam deploy --guided
```

Then add the rule group to your web ACL (its ARN is in the outputs). Put it before rules that allow traffic.

## In a swarm

A swarm is the set of automatons acting on one web ACL. Joining one changes three things:

- The ceiling, the allowlist and manual overrides come from Parameter Store under `/automaton/SWARM/`, so one edit
  pauses or caps every automaton of the swarm.
- Terraform creates this automaton's own entry, `/automaton/SWARM/NAME/mode`, with the value `count`, and never
  changes it again. Raise it when you trust the automaton.
- If `/automaton/SWARM/mode` does not exist yet, the automaton only counts. If `/automaton/SWARM/max-mode` does not
  exist, it may challenge but not block. Each run's log line and heartbeat say which parameter is holding the
  ceiling down (`limited_by`).

Alone or in a swarm, the automaton sends a `Heartbeat` event every run and an event for every client it starts,
raises or stops acting on, to the EventBridge bus in `event_bus` (source `automaton.swarm`). Each carries the model's
fingerprint from `src/identity.json`. The parameter and event formats are in Automatoner's `docs/swarm-protocol.md`.

## Running it

- **Who is acted on:** the DynamoDB table in the outputs, one item per client with the level, expiry, score and reason.
- **Release someone now:** add them to the allowlist (or, in a swarm, an `allow` override). The automaton removes them
  at its next run and does not act on them again.
- **Stop everything:** set the ceiling to `paused`.
- The function owns the six IP sets. Addresses added by hand are removed on the next run.
- For CloudFront web ACLs deploy in us-east-1 with the scope set to `CLOUDFRONT`.
- Each automaton uses six of the IP sets AWS allows per account and region (about a hundred by default).

## How fast it reacts

A client is acted on about `delivery_delay_seconds` plus __MIN_WINDOWS__ windows after it starts: roughly __REACT_S3__ minutes
with AWS WAF writing straight to S3, about __REACT_FIREHOSE__ through Firehose with 60 s buffering. It is a second line behind
rate-based rules, which act within seconds, and it catches patterns those rules cannot describe.

## Files

- `src/waf_blocker.py` the function. `src/featurizer.py` turns log lines into rows, `src/scoring.py` runs the model.
  These are the same files Automatoner used to build the training data and to score it.
- `src/model.onnx`, `features.json`, `inference.json`, `featurizer.json` the model and how to feed and read it.
  `src/identity.json` says which training job and model file this is.
- `main.tf` and `build.sh` for Terraform. `template.yaml` the same stack in AWS SAM.
- `test_local.py` and `__SAMPLE__` for trying it without AWS.

Model input columns: __COLUMNS__
'''

SOURCE_NAMES = {"waf": "AWS WAF", "alb": "Application Load Balancer", "requests": "request"}


def _fill(text: str, values: dict[str, Any]) -> str:
    for k, v in values.items():
        text = text.replace(f"__{k}__", str(v))
    return text


def _sam() -> str:
    sets, rules = "", ""
    actions = {"block": "{Block: {}}", "challenge": "!If [UseCaptcha, {Captcha: {}}, {Challenge: {}}]", "count": "{Count: {}}"}
    for priority, level in enumerate(("block", "challenge", "count")):
        for family, version in (("v4", "IPV4"), ("v6", "IPV6")):
            sets += _fill(_SAM_SET, {"LOGICAL": f"{level.title()}{family.upper()}", "LEVEL": level, "FAMILY": family, "VERSION": version})
        rules += _fill(_SAM_RULE, {"LEVEL": level, "PRIORITY": priority, "CAP": level.title(), "ACTION": actions[level]})
    return SAM.replace("__SETS__", sets).replace("__RULES__", rules)


class WafBlocker(Exporter):
    id = "waf_blocker"
    name = "AWS WAF blocker (Lambda)"
    blurb = ("An automaton: a scheduled Lambda that scores clients from the request logs and counts, challenges or blocks them in AWS WAF. "
             "Terraform and SAM included; starts in count mode; can join a swarm.")
    needs_artifacts = ("onnx", "features", "inference", "featurizer")
    categories = ("tabular_classification", "tabular_anomaly")
    options = (
        {"key": "function_name", "label": "Function and stack name", "type": "text", "default": ""},
        {"key": "swarm", "label": "Swarm to join (blank: works alone)", "type": "text", "default": "",
         "help": "Usually one swarm per web ACL, for example prod-alb-shop. It can also be set when deploying."},
        {"key": "challenge", "label": "May challenge (browser-facing web ACLs only)", "type": "bool", "default": False,
         "help": "Clients the model flags but is not sure about get a CAPTCHA. API and app clients cannot pass one."},
        {"key": "block_minutes", "label": "How long an action lasts (minutes)", "type": "int", "default": 60},
        {"key": "min_flagged_windows", "label": "Flagged windows before acting", "type": "int", "default": 2},
        {"key": "delivery_delay_seconds", "label": "Log delivery delay (seconds)", "type": "int", "default": 420},
    )

    def export(self, ctx: ExportContext) -> dict[str, Any]:
        from ...datasets.synth import traffic
        fz = ctx.manifest.get("featurizer") or json.loads(ctx.artifact_path("featurizer").read_text(encoding="utf-8"))
        infer = ctx.manifest.get("inference") or {}
        if infer.get("mode") == "classification" and not infer.get("positive_class"):
            raise ExportError("this classifier has no class to flag; train it again with positive_class set to the class that should be blocked")
        name = slug(ctx.options.get("function_name") or f"waf-blocker-{ctx.job['dataset_name']}")[:48].strip("-") or "waf-blocker"
        swarm = slug(str(ctx.options.get("swarm") or ""))[:48].strip("-")
        challenge = str(ctx.options.get("challenge", False)).lower() in ("1", "true", "yes")
        minutes = max(1, int(ctx.options.get("block_minutes") or 60))
        min_windows = max(1, int(ctx.options.get("min_flagged_windows") or 2))
        delay = max(0, int(ctx.options.get("delivery_delay_seconds") or 420))
        pkg = ctx.out_dir / "package"
        src = pkg / "src"
        for module in ("waf_blocker", "featurizer", "scoring"):
            write(src / f"{module}.py", runtime.source(module))
        copy(ctx.artifact_path("onnx"), src / "model.onnx")
        copy(ctx.artifact_path("features"), src / "features.json")
        copy(ctx.artifact_path("inference"), src / "inference.json")
        write(src / "featurizer.json", json.dumps(fz, indent=2))
        write(src / "requirements.txt", REQUIREMENTS)
        # which model this is, so every event and every block can be traced back to one training job and one file
        write(src / "identity.json", json.dumps({
            "protocol": 1, "job_id": ctx.job["id"], "model_id": ctx.job["model_id"], "model_name": ctx.job["model_name"],
            "dataset": ctx.job["dataset_name"], "sha256": sha256(src / "model.onnx"), "threshold": infer.get("threshold"),
            "block_threshold": infer.get("block_threshold"), "positive_class": infer.get("positive_class"),
            "exported_at": now_iso(), "automatoner": __version__}, indent=2))

        sample = "sample_logs.jsonl.gz" if fz["source"] != "alb" else "sample_logs.log.gz"
        ctx.log("writing sample logs")
        with gzip.open(pkg / sample, "wt", encoding="utf-8") as f:
            for line in traffic.sample_lines(fz["source"]):
                f.write(line + "\n")

        features = json.loads(ctx.artifact_path("features").read_text(encoding="utf-8"))
        test = (ctx.manifest.get("metrics") or {}).get("test") or {}
        shown = {"flag_precision": "precision", "flag_recall": "recall", "false_positive_rate": "false-positive rate",
                 "threshold_precision": "precision", "threshold_recall": "recall"}
        metrics = ", ".join(f"{label} {test[k]:.4f}" for k, label in shown.items() if isinstance(test.get(k), (int, float)))
        two_bars = infer.get("block_threshold") is not None
        values = {"TITLE": f"{name}: AWS WAF automaton", "NAME": name, "FUNCTION_NAME": name, "JOB_ID": ctx.job["id"], "MODEL_NAME": ctx.job["model_name"],
                  "DATASET_NAME": ctx.job["dataset_name"], "DESCRIPTION": f"Counts, challenges or blocks clients in AWS WAF that a {ctx.job['model_name']} model flags from the request logs",
                  "METRICS": f"On the test split, per client window: {metrics}." if metrics else "", "SOURCE_NAME": SOURCE_NAMES[fz["source"]],
                  "WINDOW": fz["window_seconds"], "MIN_WINDOWS": min_windows, "BLOCK_MINUTES": minutes, "DELAY": delay, "SAMPLE": sample,
                  "SWARM": swarm, "CHALLENGE": "true" if challenge else "false", "CHALLENGE_STATE": "on" if challenge else "off",
                  "SURE": " (the stricter threshold set at training)" if two_bars else ". This model has one threshold, so every flagged client counts as sure",
                  "COLUMNS": ", ".join(features["numeric"] + list(features["categorical"])),
                  "REACT_S3": round((420 + min_windows * fz["window_seconds"]) / 60), "REACT_FIREHOSE": round((120 + min_windows * fz["window_seconds"]) / 60)}
        write(pkg / "main.tf", _fill(TERRAFORM, values))
        write(pkg / "template.yaml", _fill(_sam(), values))
        write(pkg / "build.sh", BUILD_SH)
        (pkg / "build.sh").chmod(0o755)
        write(pkg / "test_local.py", _fill(TEST_LOCAL, values))
        write(pkg / "README.md", _fill(README, values))
        zip_dir(pkg, ctx.out_dir.parent / f"{ctx.out_dir.name}.zip")
        notes = "Starts at the count level: AWS WAF only counts what the automaton would act on. Read README.md before raising its ceiling."
        if not two_bars:
            notes += " This model has a single threshold; train with 'Max false-positive rate for blocking' to make it challenge first and block only when sure."
        return {"kind": "folder+zip", "root": "package", "download": f"{ctx.out_dir.name}.zip", "files": describe_files(pkg),
                "smoke_test": "cd package && pip install -r src/requirements.txt && python test_local.py", "notes": notes}


EXPORTERS = [WafBlocker()]
