# Recover a report after a lost tool reply

Check the same background report from a new conversation and return the answer under the current Mistral tool call ID.

> This example uses scripted assistant messages and a real SQLite worker. After setup, it runs locally without a model or an API key.

Hamish Gunasekara ([@h-gunasekara](https://github.com/h-gunasekara)), Primitive Systems

A customer paid 125 cents. Which of their 50, 75 and 100 cent invoices could that cover? Your app saves a request to find the smallest matching set. The chat closes before the customer sees the tool's reply.

When the customer asks again, which ID do you reuse?

- Keep the report key, `march`, so the worker and the app can find the same request.
- Copy the current tool call's `id` into the reply's `tool_call_id`. If you're finishing an interrupted turn, that's the original call. A fresh turn gets its own call ID.

## Prerequisites

To complete this cookbook, you will need the following tools.

- Python 3.13 with SQLite and `venv`
- Bash or Zsh on macOS or Linux
- A private folder on a persistent disk, accessible to the app and worker on the same machine

## Environment setup

You'll install Mistral Common and use a fixed snapshot of Primitive's example worker. The worker uses Python's standard library.

### Install

Download [python-agent-replay.zip](https://github.com/primitivesystemsdev/examples/releases/download/python-agent-replay-e6b67061/python-agent-replay.zip) into a new folder. Run these commands there to verify the ZIP, extract it and install the validator. Stop if any command fails.

```sh
python3.13 -IBS -c 'from pathlib import Path; import hashlib, sys; sys.exit(hashlib.sha256(Path("python-agent-replay.zip").read_bytes()).hexdigest() != "3511b0844c930ce16de3e6c8f5aa9fda1b19d4a45829c0584fe85cbd432e84e7")' &&
  mkdir -m 700 lab &&
  python3.13 -IBS -m zipfile -e python-agent-replay.zip lab &&
  cd lab/python-agent-replay/python &&
  python3.13 -m venv .venv &&
  .venv/bin/python -m pip install --only-binary=:all: mistral-common==1.12.0
```

### Required environment variables

None. The app and worker use `march.sqlite` beside the script. The request validator runs in the same Python process as the tool.

## Connect a read-only tool to the worker

Review `first_worker/app_jobs/`, then save this code as `report.py` alongside `first_worker/`. The app chooses the owner and batch. The assistant can only call `check_report`, which takes no arguments.

Each call to `turn` builds a fresh conversation. [Mistral Common's V3 validator](https://github.com/mistralai/mistral-common/blob/f3bb6e8be220e44ea37b82467abfac6ac16925f1/src/mistral_common/protocol/instruct/validator.py#L524-L593) checks the messages and tool call. Only the app can approve work.

```python
import hashlib
import json
import sys
from pathlib import Path

from mistral_common.protocol.instruct.messages import AssistantMessage, ToolMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.protocol.instruct.validator import MistralRequestValidatorV3

from first_worker.app_jobs.jobs import Jobs, encode

jobs = Jobs(Path(__file__).resolve().with_name("march.sqlite"))
owner, key = 7, "march"
batch = {"invoices": [50, 75, 100], "payment": 125}
tool = Tool(function=Function(
    name="check_report",
    description="Check the approved March invoice match.",
    parameters={"type": "object", "properties": {}, "additionalProperties": False},
))


def check(call):
    if call.function.name != tool.function.name or json.loads(call.function.arguments) != {}:
        raise ValueError("Expected check_report with no arguments")
    receipt = jobs.read(owner, key)
    digest = hashlib.sha256(encode(batch).encode()).hexdigest()
    if receipt is None:
        return {"state": "unknown"}
    if receipt["revision"] != jobs.revision or receipt["inputSha256"] != digest:
        return {"state": "conflict"}
    answer = {"state": receipt["state"]}
    if answer["state"] == "succeeded":
        answer["minimumInvoices"] = receipt["result"]["minimumInvoices"]
    return answer


def turn(call_id):
    # Stand in for one assistant response in a fresh chat.
    call = ToolCall(id=call_id, function=FunctionCall(name="check_report", arguments="{}"))
    reply = ToolMessage(tool_call_id=call.id, content=json.dumps(check(call)))
    request = ChatCompletionRequest(tools=[tool], messages=[
        UserMessage(content="Is my March report ready?"),
        AssistantMessage(tool_calls=[call]),
        reply,
    ])
    MistralRequestValidatorV3().validate_request(request)
    return reply


match sys.argv[1:]:
    case ["approve"]:
        jobs.init()  # Refuses to overwrite an existing database.
        jobs.submit(owner, key, batch)
        turn("call00001")  # Drop the first reply.
    case ["check", call_id]:
        reply = turn(call_id)
        print(reply.tool_call_id, reply.content)
    case ["work"]:
        jobs.work_approved(owner, key, jobs.revision, batch)
    case _:
        raise SystemExit("Use approve, check CALL_ID or work")
```

## Discard the first reply

Review the sample amounts and run this once for a new trial. The app saves the request and exits without printing the first reply.

```sh
.venv/bin/python -EsB report.py approve
```

## Recover the report in a new conversation

Close the terminal if you like. Return to the same directory containing `report.py` and check the saved request with a fresh tool call ID.

```sh
.venv/bin/python -EsB report.py check call00002
```

Expect `call00002 {"state": "pending"}`. Only if the report is pending, run the worker in a separate process and ask again.

```sh
.venv/bin/python -EsB report.py work &&
  .venv/bin/python -EsB report.py check call00003
```

Expect `call00003 {"state": "succeeded", "minimumInvoices": 2}`. The 50 and 75 cent invoices cover the payment. Try `.venv/bin/python -EsB report.py check call00004` to read that answer again under another call ID.

## Check the failure cases

Run `.venv/bin/python -EsB report.py check short` to see the validator reject a malformed ID. This V3 example uses nine alphanumeric characters. In a live chat, take the ID directly from the assistant response.

If you see `unknown`, `conflict` or a read error, stop. Check the original directory, owner, calculation and approved input. Keep the database and avoid approving another request to find out what happened.

The example assumes one trusted local user. In a shared app, authorize each read and get the approved owner, batch and calculation revision from server-side state.

## Clean up

When you're finished and no longer need the saved report, close any running processes and remove the trial's `lab` folder. It includes the database and virtual environment.

## Summary

You dropped a tool reply and recovered the result from a fresh conversation. The report kept its original key across three tool calls.

**What you built**

- A worker that processes a saved invoice request
- A read-only tool that checks the original input and calculation before returning the answer

**Mistral features used**

- Mistral Common's tool call and tool message types
- The V3 chat completion request validator

For a live assistant, see [Function calling](https://docs.mistral.ai/studio/agents/agent-tools/function-calling).
