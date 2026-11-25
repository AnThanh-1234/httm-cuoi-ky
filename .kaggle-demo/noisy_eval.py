from pathlib import Path
import csv
import matplotlib.pyplot as plt

NAMES = ["Zorvan", "Kelmar", "Tavris", "Brunex", "Ondira", "Veltro", "Mirkan", "Sadrel", "Yoruvi", "Pelnax"]
METALS = ["Vexa", "Lorin", "Quasa", "Dermik", "Faltor", "Nimbra", "Oskal", "Rhedia"]
DISTANCES = [0, 1, 2, 4, 7]
SEEDS = [2026, 2027, 2028, 2029]
TRIALS_PER_SEED = 25
MODELS = ["window", "titans", "ttt_linear", "full"]


def record(name, metal, value):
    return f"Theo ghi chép Delta, định luật {name} cho biết hợp kim {metal} có hệ số truyền nhiệt bằng {value} đơn vị.\n"


def make_trial(seed, trial, distance):
    rng = random.Random(seed * 1000 + trial)
    name, metal = rng.choice(NAMES), rng.choice(METALS)
    values = [f"{v // 100},{v % 100:02d}" for v in rng.sample(range(110, 1000), 4)]
    other_name = rng.choice([item for item in NAMES if item != name])
    other_metal = rng.choice([item for item in METALS if item != metal])
    unrelated = (rng.choice([item for item in NAMES if item not in (name, other_name)]),
                 rng.choice([item for item in METALS if item not in (metal, other_metal)]))
    target = encode(record(name, metal, values[0]))
    decoys = [encode(record(*key, value)) for key, value in
              zip([(name, other_metal), (other_name, metal), unrelated], values[1:])]
    rng.shuffle(decoys)
    fillers = []
    for _ in range(distance + 1):
        doc = eval_docs[rng.randrange(len(eval_docs))]
        offset = rng.randrange(len(doc) - SEG_LEN + 1)
        fillers.append(doc[offset:offset + SEG_LEN].tolist())
    clean = [tokens.copy() for tokens in fillers]
    noisy = [tokens.copy() for tokens in fillers]
    clean[0][:len(target)] = target
    noisy[0][:len(target)] = target
    offsets = [len(target)] + [0] * distance
    for i, decoy in enumerate(decoys):
        seg = distance if i == 0 else max(0, distance - (i - 1))
        start = offsets[seg]
        stop = start + len(decoy)
        if stop > SEG_LEN:
            raise ValueError(f"Segment {seg} cannot contain all records without truncation")
        noisy[seg][start:stop] = decoy
        offsets[seg] = stop
    prompt = f"Câu hỏi: Theo định luật {name}, hợp kim {metal} có hệ số truyền nhiệt bao nhiêu? Trả lời:"
    prefix = encode(prompt)
    candidates = []
    for value in values:
        whole = encode(prompt + " " + value)
        if whole[:len(prefix)] != prefix or len(whole) <= len(prefix):
            raise ValueError("Tokenizer changed the prompt at the answer boundary")
        candidates.append(whole[len(prefix):])
    if len({len(ids) for ids in candidates}) != 1:
        raise ValueError("Answer candidates must have equal token counts for sequence scoring")
    return (torch.tensor(clean, device=device), torch.tensor(noisy, device=device),
            torch.tensor(prefix, device=device), candidates, values)


@torch.no_grad()
def score_candidates(mode, context, prompt, candidates):
    for adapter in adapters.values():
        adapter.enabled = False
        adapter.reset()
    adapter = adapters.get(mode)
    if adapter is not None:
        adapter.enabled = True
        for segment in context:
            lm(input_ids=segment[None], use_cache=False, logits_to_keep=1)
        prefix_state = adapter.state
    elif mode == "full":
        prompt = torch.cat((context.flatten(), prompt))
    scores = []
    token_argmax = False
    for i, candidate in enumerate(candidates):
        if adapter is not None:
            adapter.state = prefix_state
        tokens = torch.tensor(candidate, device=device)
        ids = torch.cat((prompt, tokens[:-1]))
        logits = lm(input_ids=ids[None], use_cache=False, logits_to_keep=len(candidate)).logits[0].float()
        logps = logits.log_softmax(dim=-1)
        scores.append(float(logps.gather(1, tokens[:, None]).sum().item()))
        if i == 0:
            token_argmax = bool((logits.argmax(dim=-1) == tokens).all())
    if not np.isfinite(scores).all():
        raise FloatingPointError(f"Non-finite candidate score for {mode}")
    # Treat ties conservatively.
    return scores, 1 + sum(score >= scores[0] for score in scores[1:]), token_argmax


output_dir = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(".")
trials = []
for distance in DISTANCES:
    for seed in SEEDS:
        for trial in range(TRIALS_PER_SEED):
            clean, noisy, prompt, candidates, values = make_trial(seed, trial, distance)
            window = score_candidates("window", clean, prompt, candidates)
            for condition, context in (("clean", clean), ("noisy", noisy)):
                for mode in MODELS:
                    scores, rank, token_argmax = window if mode == "window" else score_candidates(mode, context, prompt, candidates)
                    trials.append(dict(distance=distance, seed=seed, trial=trial, condition=condition,
                                       mode=mode, context_tokens=context.numel(), candidates=values,
                                       logps=scores, rank=rank, token_argmax=token_argmax))
    print(f"Distance {distance}: {len(SEEDS) * TRIALS_PER_SEED} pairs", flush=True)
    (output_dir / "noisy_trials.json").write_text(json.dumps(trials, ensure_ascii=False), encoding="utf-8")


def interval(values, draws):
    samples = values[draws].mean(axis=1)
    return [float(values.mean()), *map(float, np.quantile(samples, [0.025, 0.975]))]


summary = []
bootstrap_rng = np.random.default_rng(2026)
for distance in DISTANCES:
    for mode in MODELS:
        groups = {}
        for condition in ("clean", "noisy"):
            batch = [t for t in trials if (t["distance"], t["mode"], t["condition"]) == (distance, mode, condition)]
            groups[condition] = np.array([[t["logps"][0], t["rank"] == 1, 1 / t["rank"], t["token_argmax"]] for t in batch])
        draws = bootstrap_rng.integers(len(batch), size=(5000, len(batch)))
        for condition, measurements in (*groups.items(), ("noisy_minus_clean", groups["noisy"] - groups["clean"])):
            summary.append(dict(distance=distance, mode=mode, condition=condition,
                                **{metric: interval(measurements[:, i], draws)
                                   for i, metric in enumerate(("logp", "rank1", "mrr", "teacher_forced_token_argmax"))}))

report = dict(train_steps={k: m.train_steps for k, m in adapters.items()}, seeds=SEEDS,
              trials_per_seed=TRIALS_PER_SEED, distractors=3, summary=summary)
(output_dir / "noisy_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
with (output_dir / "noisy_summary.csv").open("w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["distance", "mode", "condition", "metric", "mean", "ci_low", "ci_high"])
    for row in summary:
        for metric in ("logp", "rank1", "mrr", "teacher_forced_token_argmax"):
            writer.writerow([row["distance"], row["mode"], row["condition"], metric, *row[metric]])

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, condition in zip(axes, ("clean", "noisy")):
    for mode in MODELS:
        means = [row["rank1"][0] for row in summary if row["mode"] == mode and row["condition"] == condition]
        ax.plot(DISTANCES, means, marker="o", label=PRETTY.get(mode, mode))
    ax.set(title=condition, xlabel="Segments after the target segment", ylabel="Top-1 of four candidates", ylim=(0, 1.05))
    ax.legend()
fig.tight_layout()
fig.savefig(output_dir / "noisy_rank1.png", dpi=150)
