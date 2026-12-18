---
layout: '../../layouts/Post.astro'
title: 'Building a First AI Agent: Plan Loop, Memory, and Failure Checks'
description: 'An agent loop that can be tested without calling a model. Plan updates, three memory layers, and checks that stop repeated calls, unsupported answers, and task sprawl, with code and the output of real runs.'
date: '2025-02-02'
updatedDate: '2026-12-19'
tags: ['agents', 'llm']
---

An LLM agent is a loop in which a model picks the next action and a program executes that action and returns the result. This post covers the loop side, which is everything except the one line that calls the model: action validation, tool execution, records, memory, and stop conditions.

The example does not call a model. Where the model would go there is an ordinary function named `policy`. It receives the same context a model would receive and returns one action as a dictionary. The code therefore runs without an API key and gives the same result for the same input every time. It is also possible to write policies that misbehave on purpose and check that the loop's guards work. The last section lists what changes when a real model is attached.

The full code is [agent.py](/agent-loop/agent.py). It is 286 lines and uses only the standard library. The output quoted below is identical to [output.txt](/agent-loop/output.txt), produced with Python 3.12.3.

## The example task

The task is to compute the total of one order. The policy has four tools.

| Tool | Argument | Returns |
|---|---|---|
| `get_order` | `order_id` | list of item codes and quantities |
| `get_price` | `sku` | unit price |
| `find_replacement` | `sku` | replacement code for a discontinued item |
| `calc` | `expression` | result of integer addition, subtraction, and multiplication |

Order A-17 contains the discontinued SKU-404, so `get_price` fails once. The condition is there to produce two situations: a plan that changes midway, and a fact learned in one task that is reused in the next.

`calc` does not use `eval()`. It parses the expression with `ast` and lets through only integer constants and three operators, so no code path executes a model-produced string as is.

```python
def calc(expression):
    """Evaluate +, -, * on integers. Anything else is rejected."""
    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        raise ToolError(f"unsupported expression: {expression}")
    try:
        return {"value": walk(ast.parse(expression, mode="eval").body)}
    except SyntaxError:
        raise ToolError(f"unsupported expression: {expression}") from None
```

A failing tool raises `ToolError`. The loop does not treat this exception as a program error. It records it as an observation of the form `{"error": ...}`, and the policy can read it on the next step and change its action.

## The loop

An action returned by the policy has the following shape. `plan` is optional.

```text
{"plan": ["get the order", "price each item", "sum", "finish"],
 "tool": "get_order",
 "args": {"order_id": "A-17"}}
```

`run()` builds the context for each step, passes it to the policy, validates the returned action, and executes it.

```python
def run(task, policy, memory, max_steps=12, max_repeats=2, max_rejections=2,
        max_plan=10, log=print):
    scratchpad = []      # every tool call of this task, with its real result
    plan = []
    failures = {}        # (tool, args) -> how many times it has failed
    rejections = 0
    status, answer = "budget_exhausted", None

    for step in range(1, max_steps + 1):
        context = {
            "task": task,
            "plan": plan,
            "scratchpad": scratchpad,
            "facts": memory.recall(task + json.dumps(scratchpad)),
            "episodes": memory.episodes[-3:],
        }
        action = policy(context)

        if "plan" in action and action["plan"][:max_plan] != plan:
            if len(action["plan"]) > max_plan:
                log(f"  plan has {len(action['plan'])} items, kept the first {max_plan}")
            plan = action["plan"][:max_plan]

        tool, args = action.get("tool"), action.get("args", {})
        call = (tool, json.dumps(args, sort_keys=True))
        shown = f"{tool}({', '.join(map(str, args.values()))})"

        # Guard 1: the same call has already failed max_repeats times.
        if failures.get(call, 0) >= max_repeats:
            log(f"  {step:>2} {shown} refused: failed {failures[call]} times already")
            status = "loop_detected"
            break

        # Guard 2: a final answer must cite results that exist in the scratchpad.
        if tool == "finish":
            problem = check_finish(args, scratchpad)
            if problem is None:
                status, answer = "done", args["answer"]
                memory.facts.update(args.get("remember", {}))
                log(f"  {step:>2} finish(answer={answer}, evidence={args['evidence']})")
                break
            rejections += 1
            log(f"  {step:>2} finish rejected: {problem}")
            scratchpad.append({"id": f"r{step}", "tool": "finish", "args": args,
                               "result": {"error": problem}})
            if rejections >= max_rejections:
                status = "finish_rejected"
                break
            continue

        try:
            result = execute(tool, args)
        except ToolError as error:
            result = {"error": str(error)}
            failures[call] = failures.get(call, 0) + 1
        scratchpad.append({"id": f"r{step}", "tool": tool, "args": args, "result": result})
        log(f"  {step:>2} {shown} -> {result}")
    # Guard 3 is the for loop itself: it ends after max_steps whatever the plan says.

    steps = len(scratchpad) + (status == "done")
    memory.episodes.append({"task": task, "status": status, "steps": steps,
                            "tools": sorted({r["tool"] for r in scratchpad})})
    log(f"  => {status}, answer={answer}, steps={steps}")
    return {"status": status, "answer": answer, "steps": steps}
```

The context holds five things: the task string, the current plan, the record of every tool call in this task (`scratchpad`), facts found in long-term memory (`facts`), and the three most recent task summaries (`episodes`). Each tool result gets an ID built from the step number, such as `r1` or `r2`. The IDs are used later to check the evidence for the final answer.

`execute()` checks the form of an action. An unregistered tool name or mismatched argument names also raise `ToolError`, so a malformed action goes back to the policy as an error observation too.

```python
def execute(tool, args):
    """Validate the action against the registry, then call the tool."""
    if tool not in TOOLS:
        raise ToolError(f"unknown tool: {tool}")
    function, required = TOOLS[tool]
    if not isinstance(args, dict) or set(args) != set(required):
        raise ToolError(f"{tool} expects arguments {list(required)}")
    return function(**args)
```

The policy used to check normal behavior is `careful_policy`. It looks up the order, gets the unit price of each item, sums with `calc`, and finishes by citing the ID of that `calc` result.

```python
def careful_policy(context):
    """Looks up the order, prices every item, sums with calc, cites the calc result."""
    order_id = context["task"].split()[1]
    orders = results_of(context, "get_order")
    if not orders:
        return {"plan": ["get the order", "price each item", "sum", "finish"],
                "tool": "get_order", "args": {"order_id": order_id}}

    prices = {r["args"]["sku"]: r["result"] for r in results_of(context, "get_price")}
    replaced = {r["args"]["sku"]: r["result"]["replacement"]
                for r in results_of(context, "find_replacement")}
    learned = {}
    terms = []
    for sku, quantity in orders[0]["result"]["items"]:
        known = context["facts"].get(f"replacement:{sku}") or replaced.get(sku)
        target = known or sku
        if sku in replaced:
            learned[f"replacement:{sku}"] = replaced[sku]
        if target not in prices:
            return {"tool": "get_price", "args": {"sku": target}}
        if "error" in prices[target]:
            # The plan changes here: a step that was not in the first plan.
            return {"plan": ["find a replacement for " + sku, "price each item", "sum", "finish"],
                    "tool": "find_replacement", "args": {"sku": sku}}
        terms.append(f"{quantity}*{prices[target]['price']}")

    sums = results_of(context, "calc")
    if not sums:
        return {"tool": "calc", "args": {"expression": "+".join(terms)}}
    return {"tool": "finish", "args": {"answer": sums[-1]["result"]["value"],
                                       "evidence": [sums[-1]["id"]], "remember": learned}}
```

This is the run on A-17 with empty memory.

```text
[1] careful policy, empty memory
   1 get_order(A-17) -> {'items': [['SKU-101', 2], ['SKU-404', 1], ['SKU-230', 3]]}
   2 get_price(SKU-101) -> {'price': 12000}
   3 get_price(SKU-404) -> {'error': 'unknown sku: SKU-404'}
   4 find_replacement(SKU-404) -> {'replacement': 'SKU-405'}
   5 get_price(SKU-405) -> {'price': 30000}
   6 get_price(SKU-230) -> {'price': 4500}
   7 calc(2*12000+1*30000+3*4500) -> {'value': 67500}
   8 finish(answer=67500, evidence=['r7'])
  => done, answer=67500, steps=8
  facts kept: {'replacement:SKU-404': 'SKU-405'}
```

`get_price(SKU-404)` fails at step 3. At step 4 the policy calls `find_replacement`, which was not in the first plan, and submits a new plan with it. The loop replaces the plan only when the submitted plan differs from the current one. If the plan were made once and followed to the end, a failure like this would end in a stop or in the same call repeated. That is the reason a new plan may be submitted after every observation.

## Three memory layers

Memory is split across three places with different lifetimes.

| Layer | Location | Contents | Lifetime |
|---|---|---|---|
| Scratchpad | local variable in `run()` | every tool call of this task with its real result | dropped when the task ends |
| Episodes | `Memory.episodes` | one summary line per finished task | kept across tasks |
| Facts | `Memory.facts` | keys and values a task chose to keep | kept across tasks |

```python
class Memory:
    """Long-term memory that outlives one task.

    episodes: one short summary per finished task (episodic memory).
    facts:    key -> value pairs a task chose to keep (semantic memory).
    The third layer, the scratchpad, lives inside run() and is dropped
    when the task ends.
    """

    def __init__(self):
        self.episodes = []
        self.facts = {}

    def recall(self, text):
        """Return facts whose subject (the part after ':') occurs in text."""
        return {k: v for k, v in self.facts.items() if k.split(":", 1)[1] in text}
```

Facts arrive through the `remember` field of a `finish` action. They are stored only when `finish` passes the evidence check, so nothing attached to a rejected answer reaches long-term memory. After the A-17 task the only fact kept is `replacement:SKU-404`, shown in the last line of the output above.

`recall()` matches strings and uses no embeddings. If the subject after the colon in a key (`SKU-404`) occurs in the search text, the fact is returned. The search text is `task + scratchpad` and not the task string alone, because the string of the second task, `order B-03 total`, does not contain SKU-404. The related fact can be found only after the order lookup has put its result in the scratchpad, so recall runs on every step and not once at the start.

The same policy was run on B-03 twice. The first run uses the memory left by A-17 and the second uses empty memory.

```text
[2] same policy, second order, memory kept from [1]
   1 get_order(B-03) -> {'items': [['SKU-404', 2], ['SKU-230', 1]]}
   2 get_price(SKU-405) -> {'price': 30000}
   3 get_price(SKU-230) -> {'price': 4500}
   4 calc(2*30000+1*4500) -> {'value': 64500}
   5 finish(answer=64500, evidence=['r4'])
  => done, answer=64500, steps=5
[3] same policy, second order, empty memory
   1 get_order(B-03) -> {'items': [['SKU-404', 2], ['SKU-230', 1]]}
   2 get_price(SKU-404) -> {'error': 'unknown sku: SKU-404'}
   3 find_replacement(SKU-404) -> {'replacement': 'SKU-405'}
   4 get_price(SKU-405) -> {'price': 30000}
   5 get_price(SKU-230) -> {'price': 4500}
   6 calc(2*30000+1*4500) -> {'value': 64500}
   7 finish(answer=64500, evidence=['r6'])
  => done, answer=64500, steps=7
```

With memory, the failing `get_price(SKU-404)` and the `find_replacement` call are skipped and the task ends in 5 steps. Without memory it takes 7. The answer is 64,500 both times.

An episode keeps only the task string, the final status, the step count, and the names of the tools used.

```text
episodes after [1] and [2]:
  {'task': 'order A-17 total', 'status': 'done', 'steps': 8, 'tools': ['calc', 'find_replacement', 'get_order', 'get_price']}
  {'task': 'order B-03 total', 'status': 'done', 'steps': 5, 'tools': ['calc', 'get_order', 'get_price']}
```

The policies in this example do not read episodes. They are only placed in the context. With a real model they can tell the model how earlier tasks ended. Here they serve as a run log.

## Three failures and their checks

Running only the well-behaved policy does not show whether the loop's stop conditions work. For that there are three policies that misbehave. Each is a function of a few lines.

### Repeating the same failed call

`looping_policy` receives an error and asks for the same price again.

```python
def looping_policy(context):
    """Ignores the error it gets and asks for the same price again."""
    if not results_of(context, "get_order"):
        return {"tool": "get_order", "args": {"order_id": "A-17"}}
    return {"tool": "get_price", "args": {"sku": "SKU-404"}}
```

```text
[4] looping policy
   1 get_order(A-17) -> {'items': [['SKU-101', 2], ['SKU-404', 1], ['SKU-230', 3]]}
   2 get_price(SKU-404) -> {'error': 'unknown sku: SKU-404'}
   3 get_price(SKU-404) -> {'error': 'unknown sku: SKU-404'}
   4 get_price(SKU-404) refused: failed 2 times already
  => loop_detected, answer=None, steps=3
```

The loop counts failures per `(tool name, arguments)`. Once the same call has failed `max_repeats` times (default 2), the next request is not executed and the run ends with status `loop_detected`. Only failed calls are counted, and repeating a call that succeeds is not blocked. A call with slightly different arguments counts as a different call. A policy that keeps failing with varying arguments is therefore not caught by this check and stops at the step limit described below.

### Answering with a value no tool returned

`inventing_policy` looks up one price and then reports a total of 66,000 that it never computed. It first cites `r2`, a result that exists. After the rejection it cites `r9`, which does not exist.

```python
def inventing_policy(context):
    """Stops calling tools early and reports a total it never computed."""
    if not results_of(context, "get_order"):
        return {"tool": "get_order", "args": {"order_id": "A-17"}}
    if not results_of(context, "get_price"):
        return {"tool": "get_price", "args": {"sku": "SKU-101"}}
    if not results_of(context, "finish"):
        return {"tool": "finish", "args": {"answer": 66000, "evidence": ["r2"]}}
    return {"tool": "finish", "args": {"answer": 66000, "evidence": ["r9"]}}
```

`finish` is not a tool. The loop handles it directly. Before accepting an answer, `check_finish()` verifies three things: at least one piece of evidence is cited, every cited ID is in the scratchpad, and the answer equals the value of a cited `calc` result.

```python
def check_finish(args, scratchpad):
    """Return None if the final answer is backed by tool results, else a reason."""
    records = {record["id"]: record for record in scratchpad}
    evidence = args.get("evidence") or []
    if not evidence:
        return "no evidence cited"
    unknown = [e for e in evidence if e not in records]
    if unknown:
        return f"unknown evidence id: {unknown[0]}"
    values = [records[e]["result"].get("value") for e in evidence if records[e]["tool"] == "calc"]
    if args.get("answer") not in values:
        return f"answer {args.get('answer')} is not the value of a cited calc result"
    return None
```

```text
[5] inventing policy
   1 get_order(A-17) -> {'items': [['SKU-101', 2], ['SKU-404', 1], ['SKU-230', 3]]}
   2 get_price(SKU-101) -> {'price': 12000}
   3 finish rejected: answer 66000 is not the value of a cited calc result
   4 finish rejected: unknown evidence id: r9
  => finish_rejected, answer=None, steps=4
```

The first `finish` is rejected even though `r2` is a real result. `r2` is a `get_price` result, and no `calc` result has the value 66,000. A check that only confirmed that the ID exists would have accepted this answer. Only values returned by `execute()` enter the scratchpad, so whatever number the policy writes in its answer, the only things it can cite are real tool results.

The check has a limit. It compares the final number with a `calc` result and does not verify that each term of the expression given to `calc` came from a tool result. A policy that calls `calc("66000+0")` and cites that result passes. Closing this gap requires the numbers inside the expression to be references to result IDs as well.

### Letting the task grow

`sprawling_policy` is asked for the total of one order and submits a plan to check the prices of 40 items.

```python
def sprawling_policy(context):
    """Turns one order total into a price check of the whole catalogue."""
    plan = [f"check the price of SKU-{n:03d}" for n in range(1, 41)]
    done = len(context["scratchpad"])
    return {"plan": plan, "tool": "get_price", "args": {"sku": f"SKU-{100 + done}"}}
```

```text
[6] sprawling policy
  plan has 40 items, kept the first 10
   1 get_price(SKU-100) -> {'error': 'unknown sku: SKU-100'}
   2 get_price(SKU-101) -> {'price': 12000}
   3 get_price(SKU-102) -> {'error': 'unknown sku: SKU-102'}
   4 get_price(SKU-103) -> {'error': 'unknown sku: SKU-103'}
   5 get_price(SKU-104) -> {'error': 'unknown sku: SKU-104'}
   6 get_price(SKU-105) -> {'error': 'unknown sku: SKU-105'}
   7 get_price(SKU-106) -> {'error': 'unknown sku: SKU-106'}
   8 get_price(SKU-107) -> {'error': 'unknown sku: SKU-107'}
   9 get_price(SKU-108) -> {'error': 'unknown sku: SKU-108'}
  10 get_price(SKU-109) -> {'error': 'unknown sku: SKU-109'}
  11 get_price(SKU-110) -> {'error': 'unknown sku: SKU-110'}
  12 get_price(SKU-111) -> {'error': 'unknown sku: SKU-111'}
  => budget_exhausted, answer=None, steps=12
```

There are two limits. The loop keeps at most `max_plan` plan items (default 10). The step limit is not a separate check. It is the `for step in range(1, max_steps + 1)` loop itself. Whatever the plan says, the loop ends after 12 steps and the status stays at its initial value, `budget_exhausted`. The caller can read that status and know that the run produced no answer.

## What changes with a real model

The work inside `policy(context)` changes. It has to serialize the context dictionary into a prompt, call the model, and parse the response into an action dictionary. `run()` and the checks stay as they are.

Three things differ.

First, the response may not be JSON, or it may lack required keys. A parse failure should not end in an exception. It should become an error observation passed to the next step, the same way `execute()` handles a malformed action.

Second, the same input does not give the same output. The `assert` statements in this post check a status after one run. With a model, the same task has to be run many times and the statuses counted.

Third, this example puts the whole scratchpad into the context on every step. That works for a 12-step task, but the prompt grows with the number of steps. Summarizing old records or selecting only the results that are needed becomes necessary.

What this post verifies is the status the loop ends in when the policy misbehaves. How often a model behaves like `careful_policy` can only be found by attaching the model and measuring.

## Running it

```bash
python agent.py
```

If the last line is `all checks passed`, the statuses and answers of the six runs match what is written above. Two changes are worth trying.

1. Set `max_repeats` in `run()` to 1. `looping_policy` is then refused at step 3, and the result of `careful_policy` does not change.
2. Delete the three lines in `check_finish()` that build `values` and compare the answer with it. The first `finish` of `inventing_policy` then passes, the wrong answer 66,000 comes out with status `done`, and an `assert` in `main()` fails.

## References

- Yao et al., [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). The paper proposed a loop that interleaves the model's reasoning, actions, and observations.
