from pathlib import Path

STEPS, BATCH, EVAL_TRIALS, LR = 80, 2, 100, 3e-4
TRAIN_SEED, EVAL_SEED = 114, 914
rng = random.Random(TRAIN_SEED)
eval_rng = random.Random(EVAL_SEED)
output = Path("/kaggle/working")
value_split = list(range(110, 1000))
random.Random(201).shuffle(value_split)
TRAIN_VALUES, EVAL_VALUES = value_split[180:], value_split[:180]


def encode_trial(generator, index, held_out):
    # Each association is drawn afresh. Train and eval use disjoint keys and values.
    domain = "Viren" if held_out else "Maren"
    code = f"{index:04d}"
    numbers = generator.sample(EVAL_VALUES if held_out else TRAIN_VALUES, 4)
    values = [f"{number // 100},{number % 100:02d}" for number in numbers]
    prompt_text = f"Câu hỏi: Hệ số truyền nhiệt của hợp kim {domain} mã {code} bằng bao nhiêu? Trả lời:"
    prompt = encode(prompt_text)
    answers = []
    for value in values:
        ids = encode(prompt_text + " " + value)
        if ids[:len(prompt)] != prompt:
            raise ValueError("Unexpected answer token boundary")
        answers.append(ids[len(prompt):])
    if len({len(ids) for ids in answers}) != 1 or not answers[0]:
        raise ValueError("Expected same nonzero answer length for all candidates")

    def write_fact(value):
        ids = encode(f"Biên bản: Hệ số truyền nhiệt của hợp kim {domain} mã {code} bằng {value} đơn vị.\n")
        if len(ids) > 64:
            raise ValueError("Fact exceeds pilot segment length")
        return [tok.eos_token_id] * (64 - len(ids)) + ids

    return write_fact(values[0]), write_fact(values[1]), prompt, answers


def predict(facts, queries, labels, enabled=True):
    model.reset()
    model.enabled = enabled
    if enabled:
        lm(input_ids=facts, use_cache=False, logits_to_keep=1)
    return lm(input_ids=queries, use_cache=False, logits_to_keep=labels.shape[-1]).logits.float()


@torch.no_grad()
def evaluate(label):
    rows = []
    for index, (clean, counterfactual, prompt, candidates) in enumerate(eval_trials):
        query = torch.tensor([prompt + c[:-1] for c in candidates], device=device)
        labels = torch.tensor(candidates, device=device)
        for condition in ("fact", "swapped_value", "window"):
            fact = counterfactual if condition == "swapped_value" else clean
            fact_ids = torch.tensor([fact] * len(candidates), device=device)
            logits = predict(fact_ids, query, labels, enabled=condition != "window")
            scores = logits.log_softmax(dim=-1).gather(2, labels[:, :, None]).sum(dim=1).flatten().tolist()
            if not np.isfinite(scores).all():
                raise FloatingPointError(f"Non-finite eval scores for {label}/{condition}")
            target = int(condition == "swapped_value")
            rank = 1 + sum(score >= scores[target] for i, score in enumerate(scores) if i != target)
            rows.append(dict(stage=label, trial=index, condition=condition, logps=scores, target=target, rank=rank))
    print(label, {cond: round(np.mean([r["rank"] == 1 for r in rows if r["condition"] == cond]), 3)
                  for cond in ("fact", "swapped_value", "window")}, flush=True)
    return rows


eval_trials = [encode_trial(eval_rng, i, True) for i in range(EVAL_TRIALS)]
rows = evaluate("before")
params = model.trainable_parameters()
opt = torch.optim.AdamW(params, lr=LR)
losses = []
write_grad = None
for step in range(STEPS):
    examples = [encode_trial(rng, step * BATCH + i, False) for i in range(BATCH)]
    # Left pad questions only; mask the padding in Qwen attention.
    targets = torch.tensor([answers[0] for _, _, _, answers in examples], device=device)
    inputs = [prompt + answers[0][:-1] for _, _, prompt, answers in examples]
    pads = [max(map(len, inputs)) - len(ids) for ids in inputs]
    queries = torch.tensor([[tok.eos_token_id] * pad + ids for pad, ids in zip(pads, inputs)], device=device)
    attention = torch.tensor([[0] * pad + [1] * len(ids) for pad, ids in zip(pads, inputs)], device=device)
    facts = torch.tensor([fact for fact, _, _, _ in examples], device=device)
    opt.zero_grad(set_to_none=True)
    model.reset()
    model.enabled = True
    lm(input_ids=facts, use_cache=False, logits_to_keep=1)
    states = model.state.states[0] if KIND == "titans" else model.state
    if step == 0:
        for weight in states.values():
            if weight.requires_grad:
                weight.retain_grad()
    logits = lm(input_ids=queries, attention_mask=attention, use_cache=False,
                logits_to_keep=targets.shape[-1]).logits.float()
    loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite training loss at step {step + 1}")
    loss.backward()
    if step == 0:
        write_grad = sum(weight.grad.norm().item() for weight in states.values() if weight.grad is not None)
        if not math.isfinite(write_grad) or write_grad <= 0:
            raise RuntimeError("Answer loss did not send gradient to the fact state")
        print("Gradient norm through the fact state:", write_grad, flush=True)
    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    opt.step()
    losses.append(loss.item())
    if (step + 1) % 10 == 0:
        print(f"Step {step + 1}/{STEPS}: answer loss {np.mean(losses[-10:]):.4f}", flush=True)

rows.extend(evaluate("after"))
report = dict(kind=KIND, checkpoint_step=blob["step"], pilot_steps=STEPS, batch=BATCH,
              first_fact_grad_norm=write_grad, training_losses=losses, trials=rows)
(output / "clean_qa_pilot.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
torch.save(dict(mem=model.mem.state_dict(), out=model.out.state_dict(), gate=model.gate.detach(),
                cfg=blob["cfg"], step=blob["step"], best=blob["best"], pilot_steps=STEPS),
           output / f"{KIND}_clean_qa_pilot.pt")
