---
layout: '../../layouts/Post.astro'
title: '첫 AI 에이전트 만들기: 계획 루프, 메모리, 실패 검사'
description: '모델을 호출하지 않고도 테스트할 수 있는 에이전트 루프를 만듭니다. 계획 갱신, 세 층의 메모리, 그리고 반복 호출·근거 없는 답·작업 팽창을 막는 검사를 코드와 실행 결과로 확인합니다.'
date: '2025-02-02'
updatedDate: '2026-12-19'
tags: ['agents', 'llm']
---

LLM 에이전트는 모델이 다음 행동을 고르고, 프로그램이 그 행동을 실행해 결과를 돌려주는 반복문입니다. 이 글은 반복문 쪽을 다룹니다. 모델을 부르는 한 줄을 뺀 나머지 코드, 즉 행동 검증, 도구 실행, 기록, 메모리, 중단 조건이 대상입니다.

예제는 모델을 호출하지 않습니다. 모델이 들어갈 자리에 `policy`라는 일반 함수를 넣었습니다. 이 함수는 모델이 받을 것과 같은 문맥을 받아 행동 하나를 딕셔너리로 돌려줍니다. 이렇게 하면 API 키 없이 실행할 수 있고, 같은 입력에 항상 같은 결과가 나옵니다. 잘못 행동하는 정책을 일부러 만들어서 루프의 검사가 동작하는지도 확인할 수 있습니다. 실제 모델을 붙일 때 바뀌는 부분은 글 끝에 정리했습니다.

전체 코드는 [agent.py](/agent-loop/agent.py)입니다. 286줄이고 표준 라이브러리만 씁니다. 아래에 인용한 출력은 Python 3.12.3에서 실행한 [output.txt](/agent-loop/output.txt)와 같습니다.

## 예제 문제

작업은 주문 하나의 총액을 구하는 것입니다. 정책이 쓸 수 있는 도구는 네 개입니다.

| 도구 | 인자 | 돌려주는 값 |
|---|---|---|
| `get_order` | `order_id` | 품목 코드와 수량의 목록 |
| `get_price` | `sku` | 단가 |
| `find_replacement` | `sku` | 단종된 품목의 대체 품목 코드 |
| `calc` | `expression` | 정수의 덧셈, 뺄셈, 곱셈 결과 |

주문 A-17에는 단종된 SKU-404가 들어 있어서 `get_price`가 한 번 실패합니다. 계획이 중간에 바뀌는 상황과, 그때 알게 된 사실을 다음 작업에서 다시 쓰는 상황을 만들려고 넣은 조건입니다.

`calc`는 `eval()`을 쓰지 않습니다. 식을 `ast`로 파싱해서 정수 상수와 세 가지 연산만 통과시킵니다. 모델이 만든 문자열을 그대로 실행하는 코드를 두지 않기 위해서입니다.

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

도구가 실패하면 `ToolError`를 던집니다. 루프는 이 예외를 프로그램 오류로 처리하지 않고 `{"error": ...}` 형태의 관측으로 바꿔 기록합니다. 정책은 다음 단계에서 그 오류를 읽고 행동을 바꿀 수 있습니다.

## 루프

정책이 돌려주는 행동의 형식은 다음과 같습니다. `plan`은 선택 항목입니다.

```text
{"plan": ["get the order", "price each item", "sum", "finish"],
 "tool": "get_order",
 "args": {"order_id": "A-17"}}
```

`run()`은 단계마다 문맥을 만들어 정책에 넘기고, 돌아온 행동을 검사한 뒤 실행합니다.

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

문맥에는 다섯 가지가 들어갑니다. 작업 문장, 현재 계획, 이번 작업의 모든 도구 호출 기록(`scratchpad`), 장기 메모리에서 찾은 사실(`facts`), 최근 작업 요약 세 개(`episodes`)입니다. 도구 결과에는 `r1`, `r2`처럼 단계 번호로 만든 ID가 붙습니다. 이 ID는 뒤에서 최종 답의 근거를 확인할 때 씁니다.

행동의 형식 검사는 `execute()`가 합니다. 등록되지 않은 도구 이름이나 인자 이름이 맞지 않는 호출도 `ToolError`가 되므로, 형식이 틀린 행동 역시 오류 관측으로 정책에 돌아갑니다.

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

정상 동작을 확인할 정책은 `careful_policy`입니다. 주문을 조회하고, 품목마다 단가를 구하고, `calc`로 합산한 뒤 그 `calc` 결과의 ID를 근거로 붙여 끝냅니다.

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

빈 메모리로 A-17을 실행한 결과입니다.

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

3단계에서 `get_price(SKU-404)`가 실패합니다. 정책은 4단계에서 처음 계획에 없던 `find_replacement`를 호출하면서 계획도 새로 제출합니다. 루프는 제출된 계획이 현재 계획과 다를 때만 교체합니다. 계획을 처음에 한 번 세우고 끝까지 따르게 하면 이런 실패에서 멈추거나 같은 호출을 반복하게 됩니다. 관측이 생길 때마다 계획을 다시 낼 수 있게 한 이유입니다.

## 세 층의 메모리

기억은 수명이 다른 세 곳에 나눠 둡니다.

| 층 | 위치 | 내용 | 수명 |
|---|---|---|---|
| 스크래치패드 | `run()`의 지역 변수 | 이번 작업의 도구 호출과 실제 결과 전부 | 작업이 끝나면 버림 |
| 에피소드 | `Memory.episodes` | 끝난 작업마다 요약 한 줄 | 작업 사이에 유지 |
| 사실 | `Memory.facts` | 작업이 남기기로 한 키와 값 | 작업 사이에 유지 |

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

사실은 `finish` 행동의 `remember` 항목으로 들어옵니다. `finish`가 근거 검사를 통과했을 때만 저장하므로, 거절된 답에 딸린 내용은 장기 메모리에 남지 않습니다. A-17 작업이 끝난 뒤 남은 사실은 위 출력의 마지막 줄에 있는 `replacement:SKU-404` 하나입니다.

`recall()`은 임베딩을 쓰지 않고 문자열 일치로 찾습니다. 키에서 콜론 뒤의 대상(`SKU-404`)이 검색 문자열에 들어 있으면 그 사실을 돌려줍니다. 검색 문자열은 작업 문장만이 아니라 `task + scratchpad`입니다. 두 번째 작업의 문장 `order B-03 total`에는 SKU-404가 없기 때문입니다. 주문을 조회한 결과가 스크래치패드에 들어온 다음에야 관련된 사실을 찾을 수 있으므로, 검색을 작업 시작 때 한 번 하지 않고 단계마다 합니다.

같은 정책으로 B-03을 두 번 실행했습니다. 첫 번째는 A-17을 끝낸 메모리를 그대로 쓰고, 두 번째는 빈 메모리를 씁니다.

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

메모리가 있으면 실패할 `get_price(SKU-404)`와 `find_replacement`를 건너뛰어 5단계에 끝나고, 없으면 7단계가 걸립니다. 답은 둘 다 64,500입니다.

에피소드에는 작업 문장, 종료 상태, 단계 수, 사용한 도구 이름만 남깁니다.

```text
episodes after [1] and [2]:
  {'task': 'order A-17 total', 'status': 'done', 'steps': 8, 'tools': ['calc', 'find_replacement', 'get_order', 'get_price']}
  {'task': 'order B-03 total', 'status': 'done', 'steps': 5, 'tools': ['calc', 'get_order', 'get_price']}
```

이 예제의 정책은 에피소드를 읽지 않습니다. 문맥에 넣어 두기만 했습니다. 실제 모델을 붙이면 이전 작업이 어떻게 끝났는지 알려 주는 용도로 쓸 수 있고, 지금은 실행 기록으로만 쓰입니다.

## 실패 세 가지와 검사

정상 정책만 돌려서는 루프의 중단 조건이 동작하는지 알 수 없습니다. 그래서 잘못 행동하는 정책 세 개를 만들었습니다. 셋 다 몇 줄짜리 함수입니다.

### 같은 실패를 반복하는 경우

`looping_policy`는 오류를 받고도 같은 단가를 다시 요청합니다.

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

루프는 `(도구 이름, 인자)`별로 실패 횟수를 셉니다. 같은 호출이 `max_repeats`번(기본값 2) 실패했으면 다음 요청은 실행하지 않고 `loop_detected` 상태로 끝냅니다. 세는 대상은 실패한 호출뿐입니다. 성공하는 호출을 여러 번 하는 것은 막지 않습니다. 인자가 조금이라도 다르면 다른 호출로 세므로, 인자를 바꿔 가며 계속 실패하는 경우는 이 검사에 걸리지 않고 아래의 단계 수 제한에서 멈춥니다.

### 도구가 돌려주지 않은 값으로 답하는 경우

`inventing_policy`는 단가를 하나만 조회한 뒤 계산한 적 없는 총액 66,000을 보고합니다. 처음에는 실제로 있는 결과 `r2`를 근거로 붙이고, 거절당하면 존재하지 않는 `r9`를 붙입니다.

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

`finish`는 도구가 아니라 루프가 직접 처리합니다. 답을 받아들이기 전에 `check_finish()`가 세 가지를 확인합니다. 근거가 하나 이상 있는지, 근거 ID가 모두 스크래치패드에 있는지, 답이 근거로 든 `calc` 결과의 값과 같은지입니다.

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

첫 번째 `finish`는 `r2`가 실제로 있는 결과인데도 거절됩니다. `r2`는 `get_price`의 결과이고 66,000이라는 값을 가진 `calc` 결과가 없기 때문입니다. 근거 ID가 존재하는지만 확인했다면 이 답은 통과했을 것입니다. 스크래치패드에는 `execute()`가 돌려준 값만 들어가므로, 정책이 답변 문장에 어떤 숫자를 쓰든 근거로 쓸 수 있는 것은 실제 도구 결과뿐입니다.

이 검사에는 한계가 있습니다. 최종 숫자가 `calc` 결과와 같은지만 보고, `calc`에 넣은 식의 각 항이 도구 결과에서 왔는지는 보지 않습니다. 정책이 `calc("66000+0")`을 호출한 뒤 그 결과를 근거로 들면 통과합니다. 이것까지 막으려면 식에 들어가는 숫자도 결과 ID로 참조하게 해야 합니다.

### 작업이 커지는 경우

`sprawling_policy`는 주문 하나의 총액을 구하라는 작업을 받고 품목 40개의 단가를 전부 확인하는 계획을 냅니다.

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

제한은 두 가지입니다. 계획은 `max_plan`개(기본값 10)까지만 보관합니다. 단계 수 제한은 별도의 검사 코드가 아니라 `for step in range(1, max_steps + 1)` 자체입니다. 계획에 무엇이 적혀 있든 12단계 뒤에는 반복문이 끝나고, 상태는 초깃값인 `budget_exhausted`로 남습니다. 호출한 쪽은 이 상태를 보고 답이 없는 실행이라는 것을 알 수 있습니다.

## 실제 모델을 붙일 때 바뀌는 것

`policy(context)` 안에서 할 일이 바뀝니다. 문맥 딕셔너리를 프롬프트로 직렬화하고, 모델을 호출하고, 응답을 행동 딕셔너리로 파싱합니다. `run()`과 검사 코드는 그대로 씁니다.

달라지는 점은 세 가지입니다.

첫째, 응답이 JSON이 아니거나 필요한 키가 빠져 있을 수 있습니다. 파싱에 실패한 경우에도 예외로 끝내지 말고, `execute()`가 형식 오류를 처리하는 것과 같은 방식으로 오류 관측을 만들어 다음 단계에 넘겨야 합니다.

둘째, 같은 입력에 같은 출력이 나오지 않습니다. 이 글의 `assert`는 한 번 실행해서 상태를 확인하지만, 모델을 붙인 뒤에는 같은 작업을 여러 번 실행해 상태별 횟수를 세야 합니다.

셋째, 이 예제는 스크래치패드 전체를 매 단계 문맥에 넣습니다. 12단계짜리 작업에서는 문제가 없지만 단계가 늘면 프롬프트 길이도 같이 늘어납니다. 오래된 기록을 요약하거나 필요한 결과만 골라 넣는 처리가 필요해집니다.

이 글에서 확인한 것은 정책이 잘못 행동했을 때 루프가 어떤 상태로 끝나는지입니다. 모델이 `careful_policy`처럼 행동하는 비율이 얼마나 되는지는 모델을 붙여서 측정해야 알 수 있습니다.

## 직접 실행하기

```bash
python agent.py
```

마지막 줄에 `all checks passed`가 나오면 여섯 실행의 상태와 답이 위에 적은 것과 같다는 뜻입니다. 설정을 바꿔서 확인해 볼 만한 것이 두 가지 있습니다.

1. `run()`의 `max_repeats`를 1로 바꿉니다. `looping_policy`가 3단계에서 거절되는지, `careful_policy`의 결과는 그대로인지 확인합니다.
2. `check_finish()`에서 `values`를 만들어 답과 비교하는 세 줄을 지웁니다. `inventing_policy`의 첫 번째 `finish`가 통과해서 틀린 답 66,000이 `done` 상태로 나오고, `main()`의 `assert`가 실패합니다.

## 참고 자료

- Yao et al., [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). 모델의 추론, 행동, 관측을 번갈아 기록하는 루프 구조를 제안한 논문입니다.
