"""WAF blocker: a scheduled Lambda that reads request logs from S3, scores each client with the model and keeps an
AWS WAF IP set equal to the clients it flags. Needs a model trained on a dataset built from request logs."""
from __future__ import annotations

import gzip
import json
from typing import Any

from ... import runtime
from ...util import slug
from ..base import ExportContext, Exporter, ExportError, copy, describe_files, write, zip_dir

REQUIREMENTS = "onnxruntime>=1.18\nnumpy>=1.26\n"

TEST_LOCAL = '''"""Run the blocker on the sample logs without touching AWS: it decides and prints, nothing else."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import featurizer  # noqa: E402
import waf_blocker  # noqa: E402

path = sys.argv[1] if len(sys.argv) > 1 else "__SAMPLE__"
with open(path, "rb") as f:
    lines = list(featurizer.iter_lines(f.read()))
summary = waf_blocker.run({"lines": lines}, env={"DRY_RUN": "true", "MIN_FLAGGED_WINDOWS": os.environ.get("MIN_FLAGGED_WINDOWS", "__MIN_WINDOWS__")})
print(f"{summary['requests']} requests, {summary['windows']} client windows, {summary['flagged_windows']} flagged, "
      f"{summary['candidates']} clients would be blocked", file=sys.stderr)
'''

BUILD_SH = '''#!/bin/sh
# Builds build/function.zip for main.tf: the code, the model and the Python packages for Lambda on arm64.
set -e
cd "$(dirname "$0")"
rm -rf build && mkdir -p build/pkg
python3 -m pip install --quiet --platform manylinux2014_aarch64 --implementation cp --python-version 3.12 --only-binary=:all: \\
  --target build/pkg -r src/requirements.txt
cp src/*.py src/*.json src/model.onnx build/pkg/
(cd build/pkg && zip -qr ../function.zip .)
echo "build/function.zip ready"
'''

SAM = '''AWSTemplateFormatVersion: "2010-09-09"
Transform: AWS::Serverless-2016-10-31
Description: __DESCRIPTION__

Parameters:
  LogBucket:
    Type: String
    Description: Bucket that receives the request logs (for AWS WAF its name starts with aws-waf-logs-).
  LogPrefix:
    Type: String
    Default: ""
    Description: Key prefix that ends just before the year/month/day/hour folders, with a trailing slash. See README.md.
  WafScope:
    Type: String
    Default: REGIONAL
    AllowedValues: [REGIONAL, CLOUDFRONT]
    Description: CLOUDFRONT only works when this stack is deployed in us-east-1.
  RuleAction:
    Type: String
    Default: Count
    AllowedValues: [Count, Block]
    Description: Count only measures what would be blocked. Switch to Block when the numbers look right.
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
    Description: Comma-separated addresses or CIDR ranges that are never blocked (offices, monitoring, partners).
  DryRun:
    Type: String
    Default: "false"
    AllowedValues: ["true", "false"]
    Description: "true makes the function decide and log without changing the IP sets."

Conditions:
  Blocking: !Equals [!Ref RuleAction, Block]

Resources:
  BlockedV4:
    Type: AWS::WAFv2::IPSet
    Properties:
      Name: !Sub "${AWS::StackName}-v4"
      Description: Clients flagged by the model. Managed by the function; manual edits are overwritten.
      Scope: !Ref WafScope
      IPAddressVersion: IPV4
      Addresses: []

  BlockedV6:
    Type: AWS::WAFv2::IPSet
    Properties:
      Name: !Sub "${AWS::StackName}-v6"
      Description: Clients flagged by the model. Managed by the function; manual edits are overwritten.
      Scope: !Ref WafScope
      IPAddressVersion: IPV6
      Addresses: []

  RuleGroup:
    Type: AWS::WAFv2::RuleGroup
    Properties:
      Name: !Ref AWS::StackName
      Scope: !Ref WafScope
      Capacity: 10
      VisibilityConfig:
        SampledRequestsEnabled: true
        CloudWatchMetricsEnabled: true
        MetricName: !Sub "${AWS::StackName}-group"
      Rules:
        - Name: flagged-by-model
          Priority: 0
          Statement:
            OrStatement:
              Statements:
                - IPSetReferenceStatement:
                    Arn: !GetAtt BlockedV4.Arn
                - IPSetReferenceStatement:
                    Arn: !GetAtt BlockedV6.Arn
          Action: !If [Blocking, {Block: {}}, {Count: {}}]
          VisibilityConfig:
            SampledRequestsEnabled: true
            CloudWatchMetricsEnabled: true
            MetricName: !Sub "${AWS::StackName}-flagged"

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
          DRY_RUN: !Ref DryRun
          STATE_TABLE: !Ref State
          WAF_SCOPE: !Ref WafScope
          IPSET_V4_NAME: !Sub "${AWS::StackName}-v4"
          IPSET_V4_ID: !GetAtt BlockedV4.Id
          IPSET_V6_NAME: !Sub "${AWS::StackName}-v6"
          IPSET_V6_ID: !GetAtt BlockedV6.Id
      Policies:
        - S3ReadPolicy:
            BucketName: !Ref LogBucket
        - DynamoDBCrudPolicy:
            TableName: !Ref State
        - Statement:
            - Effect: Allow
              Action:
                - wafv2:GetIPSet
                - wafv2:UpdateIPSet
              Resource:
                - !GetAtt BlockedV4.Arn
                - !GetAtt BlockedV6.Arn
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
    Description: Who is blocked and until when. Delete an item to unblock that client within a minute.
    Value: !Ref State
'''

TERRAFORM = '''# The same stack as template.yaml, for Terraform. Run `sh build.sh` first: it makes build/function.zip.
terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.0"
    }
  }
}

variable "name" {
  type    = string
  default = "__FUNCTION_NAME__"
}

variable "log_bucket" {
  type        = string
  description = "Bucket that receives the request logs (for AWS WAF its name starts with aws-waf-logs-)."
}

variable "log_prefix" {
  type        = string
  default     = ""
  description = "Key prefix that ends just before the year/month/day/hour folders, with a trailing slash."
}

variable "waf_scope" {
  type        = string
  default     = "REGIONAL"
  description = "REGIONAL or CLOUDFRONT. CLOUDFRONT only works in us-east-1."
}

variable "rule_action" {
  type        = string
  default     = "count"
  description = "count only measures what would be blocked. Switch to block when the numbers look right."
  validation {
    condition     = contains(["count", "block"], var.rule_action)
    error_message = "rule_action must be count or block."
  }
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
  type    = number
  default = __BLOCK_MINUTES__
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
  description = "Comma-separated addresses or CIDR ranges that are never blocked."
}

variable "dry_run" {
  type    = bool
  default = false
}

data "aws_partition" "current" {}

resource "aws_wafv2_ip_set" "v4" {
  name               = "${var.name}-v4"
  description        = "Clients flagged by the model. Managed by the function; manual edits are overwritten."
  scope              = var.waf_scope
  ip_address_version = "IPV4"
  addresses          = []

  lifecycle {
    ignore_changes = [addresses] # the function owns the contents
  }
}

resource "aws_wafv2_ip_set" "v6" {
  name               = "${var.name}-v6"
  description        = "Clients flagged by the model. Managed by the function; manual edits are overwritten."
  scope              = var.waf_scope
  ip_address_version = "IPV6"
  addresses          = []

  lifecycle {
    ignore_changes = [addresses]
  }
}

resource "aws_wafv2_rule_group" "this" {
  name     = var.name
  scope    = var.waf_scope
  capacity = 10

  rule {
    name     = "flagged-by-model"
    priority = 0

    action {
      dynamic "count" {
        for_each = var.rule_action == "count" ? [1] : []
        content {}
      }
      dynamic "block" {
        for_each = var.rule_action == "block" ? [1] : []
        content {}
      }
    }

    statement {
      or_statement {
        statement {
          ip_set_reference_statement {
            arn = aws_wafv2_ip_set.v4.arn
          }
        }
        statement {
          ip_set_reference_statement {
            arn = aws_wafv2_ip_set.v6.arn
          }
        }
      }
    }

    visibility_config {
      cloudwatch_metrics_enabled = true
      metric_name                = "${var.name}-flagged"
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

resource "aws_iam_role_policy" "fn" {
  name = "${var.name}-access"
  role = aws_iam_role.fn.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject"]
        Resource = "arn:${data.aws_partition.current.partition}:s3:::${var.log_bucket}/*"
      },
      {
        Effect   = "Allow"
        Action   = ["s3:ListBucket"]
        Resource = "arn:${data.aws_partition.current.partition}:s3:::${var.log_bucket}"
      },
      {
        Effect   = "Allow"
        Action   = ["dynamodb:Scan", "dynamodb:PutItem", "dynamodb:DeleteItem"]
        Resource = aws_dynamodb_table.state.arn
      },
      {
        Effect   = "Allow"
        Action   = ["wafv2:GetIPSet", "wafv2:UpdateIPSet"]
        Resource = [aws_wafv2_ip_set.v4.arn, aws_wafv2_ip_set.v6.arn]
      },
    ]
  })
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
      DRY_RUN                = tostring(var.dry_run)
      STATE_TABLE            = aws_dynamodb_table.state.name
      WAF_SCOPE              = var.waf_scope
      IPSET_V4_NAME          = aws_wafv2_ip_set.v4.name
      IPSET_V4_ID            = aws_wafv2_ip_set.v4.id
      IPSET_V6_NAME          = aws_wafv2_ip_set.v6.name
      IPSET_V6_ID            = aws_wafv2_ip_set.v6.id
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
  description = "Who is blocked and until when. Delete an item to unblock that client within a minute."
  value       = aws_dynamodb_table.state.name
}
'''

README = '''# __TITLE__

Generated by Automatoner from job `__JOB_ID__` (__MODEL_NAME__ on __DATASET_NAME__).

__METRICS__

Every minute the function reads the newest __SOURCE_NAME__ logs from S3, builds one row per client IP and
__WINDOW__-second window, scores the rows with the model, and keeps two AWS WAF IP sets (IPv4, IPv6) equal to the
clients it currently flags. A rule group that matches those sets is created for you to add to your web ACL.

## What keeps it safe

- **It starts in count mode.** The rule only counts matching requests. Watch the `__NAME__-flagged` metric and the
  function's log, then redeploy with `RuleAction=Block` (Terraform: `rule_action = "block"`).
- **A client must be flagged in __MIN_WINDOWS__ windows** of the last five before it is blocked.
- **Blocks expire** after __BLOCK_MINUTES__ minutes. A client that keeps misbehaving is blocked again.
- **Allowlist.** Addresses and CIDR ranges in `Allowlist` are never blocked. Private addresses never are.
- **Limits.** At most 1000 clients blocked at once and 50 added per run, highest scores first.
- **Every decision is logged** with the client, its score and the reason, as one JSON line per run.
- `DryRun=true` makes the function decide and log without touching the IP sets.

## Try it here first

```
pip install -r src/requirements.txt
python test_local.py                 # the bundled sample logs: simulated shoppers and bots
python test_local.py your-logs.gz    # or a real log file
```

Nothing is sent to AWS. Replay a full day through the model with `automatoner predict --job __JOB_ID__ --logs FILE`.

## Deploy

Logs must reach an S3 bucket first. For AWS WAF, turn on logging for the web ACL with an S3 bucket as the destination
(the bucket name must start with `aws-waf-logs-`), or send them through Firehose to S3 for a shorter delay.

`LogPrefix` is the part of the object key before the `year/month/day/hour/` folders, with a trailing slash:

| Logs written by | LogPrefix | DeliveryDelaySeconds |
|---|---|---|
| AWS WAF straight to S3 | `AWSLogs/ACCOUNT-ID/WAFLogs/REGION/WEB-ACL-NAME/` | 420 (files arrive every 5 minutes) |
| Firehose, default layout | the stream's prefix, often empty | about 120 with 60 s buffering |

With AWS SAM:

```
sam build --use-container
sam deploy --guided        # asks for LogBucket, LogPrefix and the rest
```

With Terraform:

```
sh build.sh                # makes build/function.zip (needs pip and zip)
terraform init
terraform apply -var log_bucket=aws-waf-logs-example -var log_prefix=AWSLogs/111122223333/WAFLogs/eu-west-1/shop/
```

Then add the rule group to your web ACL (console: Add rules, Add my own rules and rule groups, Rule group; its ARN
is in the stack outputs). Put it before rules that allow traffic.

## Running it

- **Who is blocked:** the DynamoDB table in the outputs, one item per client with the expiry, score and reason.
- **Unblock someone now:** delete their item; the IP set follows within a minute. To keep them unblocked, add them
  to the allowlist.
- **Stop everything:** set `DryRun=true`, or remove the rule group from the web ACL.
- The function owns the two IP sets. Addresses added by hand are removed on the next run.
- If the log bucket is encrypted with your own KMS key, give the function's role `kms:Decrypt` on that key.
- For CloudFront web ACLs deploy in us-east-1 with `WafScope=CLOUDFRONT`.

## How fast it reacts

A client is blocked about `DeliveryDelaySeconds` plus __MIN_WINDOWS__ windows after it starts: roughly __REACT_S3__ minutes
with AWS WAF writing straight to S3, about __REACT_FIREHOSE__ through Firehose with 60 s buffering. It is a second line behind
rate-based rules, which act within seconds, and it catches patterns those rules cannot describe.

## Files

- `src/waf_blocker.py` the function. `src/featurizer.py` turns log lines into rows, `src/scoring.py` runs the model.
  These are the same files Automatoner used to build the training data and to score it.
- `src/model.onnx`, `features.json`, `inference.json`, `featurizer.json` the model and how to feed and read it.
- `template.yaml` AWS SAM. `main.tf` and `build.sh` the same stack in Terraform.
- `test_local.py` and `__SAMPLE__` for trying it without AWS.

Model input columns: __COLUMNS__
'''

SOURCE_NAMES = {"waf": "AWS WAF", "alb": "Application Load Balancer", "requests": "request"}


def _fill(text: str, values: dict[str, Any]) -> str:
    for k, v in values.items():
        text = text.replace(f"__{k}__", str(v))
    return text


class WafBlocker(Exporter):
    id = "waf_blocker"
    name = "AWS WAF blocker (Lambda)"
    blurb = "Scheduled Lambda that scores clients from the request logs and keeps a WAF IP set of the ones to block. SAM and Terraform included; starts in count mode."
    needs_artifacts = ("onnx", "features", "inference", "featurizer")
    categories = ("tabular_classification", "tabular_anomaly")
    options = (
        {"key": "function_name", "label": "Function and stack name", "type": "text", "default": ""},
        {"key": "block_minutes", "label": "Block length (minutes)", "type": "int", "default": 60},
        {"key": "min_flagged_windows", "label": "Flagged windows before a block", "type": "int", "default": 2},
        {"key": "delivery_delay_seconds", "label": "Log delivery delay (seconds)", "type": "int", "default": 420},
    )

    def export(self, ctx: ExportContext) -> dict[str, Any]:
        from ...datasets.synth import traffic
        fz = ctx.manifest.get("featurizer") or json.loads(ctx.artifact_path("featurizer").read_text(encoding="utf-8"))
        infer = ctx.manifest.get("inference") or {}
        if infer.get("mode") == "classification" and not infer.get("positive_class"):
            raise ExportError("this classifier has no class to flag; train it again with positive_class set to the class that should be blocked")
        name = slug(ctx.options.get("function_name") or f"waf-blocker-{ctx.job['dataset_name']}")[:48].strip("-") or "waf-blocker"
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
        values = {"TITLE": f"{name}: AWS WAF blocker", "NAME": name, "FUNCTION_NAME": name, "JOB_ID": ctx.job["id"], "MODEL_NAME": ctx.job["model_name"],
                  "DATASET_NAME": ctx.job["dataset_name"], "DESCRIPTION": f"Blocks clients in AWS WAF that a {ctx.job['model_name']} model flags from the request logs",
                  "METRICS": f"On the test split, per client window: {metrics}." if metrics else "", "SOURCE_NAME": SOURCE_NAMES[fz["source"]],
                  "WINDOW": fz["window_seconds"], "MIN_WINDOWS": min_windows, "BLOCK_MINUTES": minutes, "DELAY": delay, "SAMPLE": sample,
                  "COLUMNS": ", ".join(features["numeric"] + list(features["categorical"])),
                  "REACT_S3": round((420 + min_windows * fz["window_seconds"]) / 60), "REACT_FIREHOSE": round((120 + min_windows * fz["window_seconds"]) / 60)}
        write(pkg / "template.yaml", _fill(SAM, values))
        write(pkg / "main.tf", _fill(TERRAFORM, values))
        write(pkg / "build.sh", BUILD_SH)
        (pkg / "build.sh").chmod(0o755)
        write(pkg / "test_local.py", _fill(TEST_LOCAL, values))
        write(pkg / "README.md", _fill(README, values))
        zip_dir(pkg, ctx.out_dir.parent / f"{ctx.out_dir.name}.zip")
        return {"kind": "folder+zip", "root": "package", "download": f"{ctx.out_dir.name}.zip", "files": describe_files(pkg),
                "smoke_test": "cd package && pip install -r src/requirements.txt && python test_local.py",
                "notes": "Starts in count mode: the WAF rule only counts what it would block. Read README.md before switching it to Block."}


EXPORTERS = [WafBlocker()]
