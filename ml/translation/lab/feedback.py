"""One-token intent policies for small, inspectable preference experiments."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from .training import adapt

LABELS = ("pricing", "support", "unsubscribe")
# Synthetic, single-turn examples. No customer records or live chat logs.
TRAIN = (
    ("What is the price for ten seats?", 0), ("Can I have a quote?", 0),
    ("Monthly plan ki fees kya hai?", 0), ("How much does a subscription cost?", 0),
    ("My dashboard will not load", 1), ("I need help resetting my password", 1),
    ("Login nahi ho raha", 1), ("The app crashes at startup", 1),
    ("Remove me from marketing", 2), ("Do not contact me again", 2),
    ("Stop all offers please", 2), ("Mujhe emails bhejna band karo", 2),
)
TEST = (
    ("Send a price estimate for our team", 0), ("Package ka rate batao", 0),
    ("Can you help me sign in?", 1), ("Mera account nahi khul raha", 1),
    ("Please stop sending newsletters", 2), ("Mujhe offers nahi chahiye", 2),
)


def metrics(gold, predicted):
    report = {"accuracy": (gold == predicted).float().mean().item()}
    for i, label in enumerate(LABELS):
        tp = ((gold == i) & (predicted == i)).sum().item()
        p = tp / max(1, (predicted == i).sum().item())
        r = tp / max(1, (gold == i).sum().item())
        report[label] = dict(precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0.)
    return report


def prompts(rows):
    return ["Classify as A pricing, B support, C unsubscribe. Message: " + text + " Intent:" for text, _ in rows]


def policy_scores(model, tok, rows):
    batch = tok(prompts(rows), padding=True, return_tensors="pt", return_token_type_ids=False)
    last = batch.attention_mask.sum(1) - 1
    logits = model(**batch, use_cache=False).logits[torch.arange(len(rows)), last]
    symbols = [tok.encode(x, add_special_tokens=False) for x in "ABC"]
    if any(len(x) != 1 for x in symbols):
        raise ValueError("Intent actions must be single tokens")
    return logits[:, [x[0] for x in symbols]]


def experiment(base, tok, folder):
    policy = adapt(copy.deepcopy(base), "lora")
    train = torch.tensor([label for _, label in TRAIN])
    test = torch.tensor([label for _, label in TEST])

    @torch.no_grad()
    def evaluate():
        policy.eval()
        guessed = policy_scores(policy, tok, TEST).argmax(-1)
        return metrics(test, guessed)

    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=.01)
    report = {"prompt_only": evaluate()}
    for _ in range(40):
        policy.train()
        opt.zero_grad()
        loss = F.cross_entropy(policy_scores(policy, tok, TRAIN), train)
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    report["lora"] = evaluate()
    policy.save_pretrained(folder / "intent_adapter")
    # Separate runs start from the same behavior policy. Each action is one
    # label token, so the contextual bandit has horizon one and no discount.
    reference = policy_scores(policy, tok, TRAIN).detach()
    report["alignment"] = bandit_updates(policy, tok, reference, train, folder)
    return report


def bandit_updates(base, tok, reference, gold, folder):
    index = torch.arange(len(gold))
    wrong = (gold + 1) % len(LABELS)
    # Pairwise preference labels for a learned reward model on frozen features.
    x = tok(prompts(TRAIN), padding=True, return_tensors="pt", return_token_type_ids=False)
    with torch.no_grad():
        out = base(**x, output_hidden_states=True, use_cache=False)
        features = out.hidden_states[-1][index, x.attention_mask.sum(1)-1]
    reward = nn.Linear(features.shape[-1], len(LABELS))
    opt = torch.optim.AdamW(reward.parameters(), lr=.02)
    for _ in range(30):
        scores = reward(features)
        loss = -F.logsigmoid(scores[index, gold]-scores[index, wrong]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.save(reward.state_dict(), folder / "reward.pt")
    report = {"pairwise_reward_loss": loss.item()}
    old = reference.log_softmax(-1)
    with torch.no_grad():
        # A local learned judge proposes pairs for a distinct AI-feedback run.
        ranks = reward(features).argsort(dim=-1)
    for mode in ("dpo", "ppo", "grpo", "rlaif"):
        policy = copy.deepcopy(base).eval()
        opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=.001)
        actions = torch.multinomial(old.exp(), 6, replacement=True)
        if mode == "ppo":
            # Learned value baseline and learned preferences for one-step PPO.
            critic = nn.Linear(features.shape[-1], 1)
            critic_opt = torch.optim.AdamW(critic.parameters(), lr=.01)
            rewards = reward(features).detach().gather(1, actions)
            for _ in range(10):
                critic_opt.zero_grad()
                F.mse_loss(critic(features), rewards.mean(1, keepdim=True)).backward()
                critic_opt.step()
            advantage = rewards - critic(features).detach()
        elif mode == "grpo":
            # Verifiable label reward, standardized inside each prompt group.
            rewards = (actions == gold[:, None]).float()
            advantage = (rewards - rewards.mean(1, keepdim=True)) / rewards.std(1, keepdim=True).clamp_min(1e-6)
        for _ in range(3):
            logp = policy_scores(policy, tok, TRAIN).log_softmax(-1)
            delta = logp-old
            if mode in ("dpo", "rlaif"):
                chosen, rejected = (gold, wrong) if mode == "dpo" else (ranks[:, -1], ranks[:, 0])
                loss = -F.logsigmoid(.1*(delta[index, chosen]-delta[index, rejected])).mean()
            else:
                ratio = delta.gather(1, actions).exp()
                benefit = torch.minimum(ratio*advantage, ratio.clamp(.8, 1.2)*advantage)
                loss = -benefit.mean() + .02*(logp.exp()*delta).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        report[mode] = loss.item()
        policy.save_pretrained(folder / mode)
    return report


def trl_dpo(model, tok, folder):
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer

    data = Dataset.from_dict(dict(prompt=prompts(TRAIN), chosen=["ABC"[i] for _, i in TRAIN],
                                  rejected=["ABC"[(i+1)%3] for _, i in TRAIN]))
    args = DPOConfig(output_dir=str(folder), max_steps=2, per_device_train_batch_size=2,
                     bf16=False, fp16=False, report_to=[], gradient_checkpointing=False,
                     save_strategy="no", disable_tqdm=True, max_length=256)
    trainer = DPOTrainer(model=copy.deepcopy(model), args=args, train_dataset=data, processing_class=tok)
    result = trainer.train()
    trainer.save_model(str(folder))
    return result.training_loss
