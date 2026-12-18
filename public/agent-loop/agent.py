"""A small agent loop: explicit plan, three memory layers, three failure guards.

No model is called. A `policy` is a plain function that receives the same
context a model would receive and returns one action as a dict. Swapping the
policy for a model call does not change the loop, so the loop can be tested
without an API key.

Run:  python agent.py
"""
import ast
import json
import operator

# ---------------------------------------------------------------- the "world"
ORDERS = {
    "A-17": [["SKU-101", 2], ["SKU-404", 1], ["SKU-230", 3]],
    "B-03": [["SKU-404", 2], ["SKU-230", 1]],
}
PRICES = {"SKU-101": 12000, "SKU-230": 4500, "SKU-405": 30000}
REPLACEMENTS = {"SKU-404": "SKU-405"}  # SKU-404 is discontinued


class ToolError(Exception):
    """Raised by a tool. The loop turns it into an observation, not a crash."""


# ---------------------------------------------------------------------- tools
def get_order(order_id):
    if order_id not in ORDERS:
        raise ToolError(f"unknown order: {order_id}")
    return {"items": ORDERS[order_id]}


def get_price(sku):
    if sku not in PRICES:
        raise ToolError(f"unknown sku: {sku}")
    return {"price": PRICES[sku]}


def find_replacement(sku):
    if sku not in REPLACEMENTS:
        raise ToolError(f"no replacement for: {sku}")
    return {"replacement": REPLACEMENTS[sku]}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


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


# name -> (function, required argument names)
TOOLS = {
    "get_order": (get_order, ("order_id",)),
    "get_price": (get_price, ("sku",)),
    "find_replacement": (find_replacement, ("sku",)),
    "calc": (calc, ("expression",)),
}


def execute(tool, args):
    """Validate the action against the registry, then call the tool."""
    if tool not in TOOLS:
        raise ToolError(f"unknown tool: {tool}")
    function, required = TOOLS[tool]
    if not isinstance(args, dict) or set(args) != set(required):
        raise ToolError(f"{tool} expects arguments {list(required)}")
    return function(**args)


# --------------------------------------------------------------------- memory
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


# ----------------------------------------------------------------- the checks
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


# ------------------------------------------------------------------- the loop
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


# ------------------------------------------------- policies (stand-ins for a model)
def results_of(context, tool):
    return [r for r in context["scratchpad"] if r["tool"] == tool]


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


def looping_policy(context):
    """Ignores the error it gets and asks for the same price again."""
    if not results_of(context, "get_order"):
        return {"tool": "get_order", "args": {"order_id": "A-17"}}
    return {"tool": "get_price", "args": {"sku": "SKU-404"}}


def inventing_policy(context):
    """Stops calling tools early and reports a total it never computed."""
    if not results_of(context, "get_order"):
        return {"tool": "get_order", "args": {"order_id": "A-17"}}
    if not results_of(context, "get_price"):
        return {"tool": "get_price", "args": {"sku": "SKU-101"}}
    if not results_of(context, "finish"):
        return {"tool": "finish", "args": {"answer": 66000, "evidence": ["r2"]}}
    return {"tool": "finish", "args": {"answer": 66000, "evidence": ["r9"]}}


def sprawling_policy(context):
    """Turns one order total into a price check of the whole catalogue."""
    plan = [f"check the price of SKU-{n:03d}" for n in range(1, 41)]
    done = len(context["scratchpad"])
    return {"plan": plan, "tool": "get_price", "args": {"sku": f"SKU-{100 + done}"}}


# ----------------------------------------------------------------------- demo
def main():
    task_a = "order A-17 total"
    task_b = "order B-03 total"

    print("[1] careful policy, empty memory")
    memory = Memory()
    first = run(task_a, careful_policy, memory)
    print("  facts kept:", memory.facts)

    print("[2] same policy, second order, memory kept from [1]")
    with_memory = run(task_b, careful_policy, memory)

    print("[3] same policy, second order, empty memory")
    without_memory = run(task_b, careful_policy, Memory())

    print("[4] looping policy")
    looping = run(task_a, looping_policy, Memory())

    print("[5] inventing policy")
    inventing = run(task_a, inventing_policy, Memory())

    print("[6] sprawling policy")
    sprawling = run(task_a, sprawling_policy, Memory())

    print("episodes after [1] and [2]:")
    for episode in memory.episodes:
        print(" ", episode)

    assert (first["status"], first["answer"]) == ("done", 67500)
    assert (with_memory["answer"], without_memory["answer"]) == (64500, 64500)
    assert with_memory["steps"] < without_memory["steps"]
    assert looping["status"] == "loop_detected"
    assert inventing["status"] == "finish_rejected"
    assert sprawling["status"] == "budget_exhausted"
    print("all checks passed")


if __name__ == "__main__":
    main()
