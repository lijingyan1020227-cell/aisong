"""Stage 4B GRPO Reinforcement Learning for ComposerGPT musicality, harmony, and phrasing."""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save

from omnisonic.data.symbolic_corpus import (
    BAR_ID,
    BOS_ID,
    CHORD_NAMES,
    CHORD_OFFSET,
    CHORD_TRIADS,
    DUR_OFFSET,
    EOS_ID,
    GENRES,
    NOTE_OFFSET,
    POS_OFFSET,
    SCALES,
    SECTION_OFFSET,
    SECTIONS,
    TRACK_OFFSET,
    TRACKS,
    VEL_OFFSET,
    genre_token,
    root_token,
    scale_token,
    tempo_token,
)
from omnisonic.models.composer_gpt import ComposerGPT


def score_song_tokens(tokens: list[int], root_pc: int, scale: str) -> float:
    """Multi-objective musicality reward in [0.0, 1.0] evaluating consonance, singable contour, lift, and fills."""
    scale_iv = set(SCALES.get(scale, SCALES["minor"]))
    cur_sec = "Verse"
    cur_triad = (0, 3, 7)
    cur_track = "lead1"

    verse_pitches: list[int] = []
    chorus_pitches: list[int] = []
    verse_vels: list[int] = []
    chorus_vels: list[int] = []
    vocal_pitches_all: list[int] = []

    consonant_hits = 0
    consonant_total = 0
    verse_breath_gaps = 0
    verse_bars_seen = 0
    lead1_fills_in_gap = 0
    bars_count = 0

    i = 0
    cur_bar_has_vocal_gap = False
    cur_bar_has_lead_fill = False
    cur_bar_vox_max_pos = -1

    while i < len(tokens):
        t = tokens[i]
        if t == EOS_ID:
            break
        if SECTION_OFFSET <= t < SECTION_OFFSET + len(SECTIONS):
            cur_sec = SECTIONS[t - SECTION_OFFSET]
        elif t == BAR_ID:
            if cur_sec == "Verse" and bars_count > 0:
                if cur_bar_vox_max_pos <= 10:
                    verse_breath_gaps += 1
                    if cur_bar_has_lead_fill:
                        lead1_fills_in_gap += 1
            bars_count += 1
            if cur_sec == "Verse":
                verse_bars_seen += 1
            cur_bar_vox_max_pos = -1
            cur_bar_has_lead_fill = False
        elif CHORD_OFFSET <= t < CHORD_OFFSET + len(CHORD_NAMES):
            cname = CHORD_NAMES[t - CHORD_OFFSET]
            cur_triad = CHORD_TRIADS.get(cname, (0, 3, 7))
        elif TRACK_OFFSET <= t < TRACK_OFFSET + len(TRACKS):
            cur_track = TRACKS[t - TRACK_OFFSET]
        elif POS_OFFSET <= t < POS_OFFSET + 16 and i + 3 < len(tokens):
            pos = t - POS_OFFSET
            n_tok, d_tok, v_tok = tokens[i + 1], tokens[i + 2], tokens[i + 3]
            if (
                NOTE_OFFSET <= n_tok < NOTE_OFFSET + 128
                and DUR_OFFSET <= d_tok < DUR_OFFSET + 16
                and VEL_OFFSET <= v_tok < VEL_OFFSET + 8
            ):
                pitch = n_tok - NOTE_OFFSET
                vel = v_tok - VEL_OFFSET
                pc = (pitch - root_pc) % 12
                if cur_track in ("vocal", "lead1", "chords"):
                    consonant_total += 1
                    is_strong = pos in (0, 4, 8, 12)
                    triad_pcs = {(cur_triad[k] % 12) for k in range(3)}
                    if (is_strong and pc in triad_pcs) or (not is_strong and pc in scale_iv):
                        consonant_hits += 1
                if cur_track == "vocal":
                    vocal_pitches_all.append(pitch)
                    cur_bar_vox_max_pos = max(cur_bar_vox_max_pos, pos)
                    if cur_sec == "Verse":
                        verse_pitches.append(pitch)
                        verse_vels.append(vel)
                    elif cur_sec == "Chorus":
                        chorus_pitches.append(pitch)
                        chorus_vels.append(vel)
                elif cur_track == "lead1" and cur_sec == "Verse" and pos >= 10:
                    cur_bar_has_lead_fill = True
                i += 4
                continue
        i += 1

    if bars_count < 3 or len(vocal_pitches_all) < 6:
        return 0.05

    # 1. Strong-beat chord-tone consonance (weight 0.30)
    r_cons = float(consonant_hits) / float(max(1, consonant_total))

    # 2. Singable hook contour: 70-85% stepwise/3rd motion + 15-30% leaps, penalize monotonous repeats & erratic jumps (0.25)
    diffs = [abs(vocal_pitches_all[k + 1] - vocal_pitches_all[k]) for k in range(len(vocal_pitches_all) - 1)]
    stepwise = sum(1 for d in diffs if 1 <= d <= 4)
    leaps = sum(1 for d in diffs if 5 <= d <= 9)
    bad_jumps = sum(1 for d in diffs if d > 10)
    max_rep = 0
    cur_rep = 1
    for k in range(len(vocal_pitches_all) - 1):
        if vocal_pitches_all[k + 1] == vocal_pitches_all[k]:
            cur_rep += 1
            max_rep = max(max_rep, cur_rep)
        else:
            cur_rep = 1
    step_ratio = stepwise / float(max(1, len(diffs)))
    leap_ratio = leaps / float(max(1, len(diffs)))
    bad_ratio = bad_jumps / float(max(1, len(diffs)))
    r_contour = max(0.0, min(1.0, 0.70 * min(1.0, step_ratio / 0.72) + 0.30 * min(1.0, leap_ratio / 0.18) - 0.5 * bad_ratio - (0.25 if max_rep >= 4 else 0.0)))

    # 3. Chorus pitch & velocity climax lift over Verse (weight 0.25)
    if chorus_pitches and verse_pitches:
        p_lift = (sum(chorus_pitches) / len(chorus_pitches)) - (sum(verse_pitches) / len(verse_pitches))
        v_lift = (sum(chorus_vels) / len(chorus_vels)) - (sum(verse_vels) / len(verse_vels))
        r_lift = 0.65 * max(0.0, min(1.0, p_lift / 3.0)) + 0.35 * max(0.0, min(1.0, v_lift / 1.5))
    elif chorus_pitches:
        r_lift = 0.55
    else:
        r_lift = 0.15

    # 4. Call-and-response Verse breath gaps answered by lead1 fills (weight 0.20)
    if verse_bars_seen > 0:
        r_call = 0.5 * (verse_breath_gaps / float(verse_bars_seen)) + 0.5 * (lead1_fills_in_gap / float(max(1, verse_breath_gaps)))
    else:
        r_call = 0.25

    total = 0.30 * r_cons + 0.25 * r_contour + 0.25 * r_lift + 0.20 * r_call
    return float(max(0.0, min(1.0, total)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Prompt Clipped GRPO Reinforcement Learning for ComposerGPT")
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/production/composer_gpt.safetensors"))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--num-prompts", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=280)
    parser.add_argument("--lr", type=float, default=8e-6)
    parser.add_argument("--kl-coef", type=float, default=0.25)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    policy = ComposerGPT().to(device)
    if args.ckpt.exists():
        policy.load_state_dict(safetensors_load(str(args.ckpt)), strict=False)
    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(42)
    reward_hist: list[float] = []
    total_batch = args.num_prompts * args.group_size
    best_r = -1.0
    best_sd: dict[str, torch.Tensor] | None = None

    print(
        f"[composer_rl] Clipped GRPO {args.steps} steps ({args.num_prompts} prompts x G={args.group_size} = {total_batch} parallel rollouts, len={args.max_new_tokens}, device={device})...",
        flush=True,
    )
    for step in range(1, args.steps + 1):
        prompt_rows: list[list[int]] = []
        prompt_meta: list[tuple[int, str]] = []
        for _ in range(args.num_prompts):
            genre = rng.choice(GENRES)
            scale = "major" if genre in ("pop", "ballad") else ("pentatonic_minor" if genre == "ancient_cn" else "minor")
            root_pc = rng.randint(0, 11)
            bpm = rng.choice([78, 92, 118, 128, 142])
            pr = [BOS_ID, genre_token(genre), scale_token(scale), root_token(root_pc), tempo_token(bpm)]
            for _ in range(args.group_size):
                prompt_rows.append(pr)
                prompt_meta.append((root_pc, scale))

        prompts_t = torch.tensor(prompt_rows, dtype=torch.long, device=device)

        policy.eval()
        with torch.no_grad():
            seq_t = policy.generate_tokens_batch(prompts_t, max_new_tokens=args.max_new_tokens, temperature=0.88)
        seqs_cpu = seq_t.cpu().tolist()
        rewards = torch.tensor(
            [score_song_tokens(s, prompt_meta[idx][0], prompt_meta[idx][1]) for idx, s in enumerate(seqs_cpu)],
            dtype=torch.float32,
            device=device,
        )
        mean_r = float(rewards.mean().item())
        reward_hist.append(mean_r)
        if mean_r >= best_r:
            best_r = mean_r
            best_sd = {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}

        r_grp = rewards.view(args.num_prompts, args.group_size)
        adv = ((r_grp - r_grp.mean(dim=1, keepdim=True)) / (r_grp.std(dim=1, unbiased=False, keepdim=True) + 1e-5)).reshape(-1)

        policy.train()
        inp = seq_t[:, :-1]
        tgt = seq_t[:, 1:]
        p_len = len(prompt_rows[0])
        gen_tgt = tgt[:, p_len - 1 :]

        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                ref_logits = ref_policy(inp)[:, p_len - 1 :, :].float()
            ref_lp = F.log_softmax(ref_logits, dim=-1).gather(2, gen_tgt.unsqueeze(-1)).squeeze(-1)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
                old_logits = policy(inp)[:, p_len - 1 :, :].float()
            old_lp = F.log_softmax(old_logits, dim=-1).gather(2, gen_tgt.unsqueeze(-1)).squeeze(-1)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16):
            pol_logits = policy(inp)[:, p_len - 1 :, :].float()
        pol_lp = F.log_softmax(pol_logits, dim=-1).gather(2, gen_tgt.unsqueeze(-1)).squeeze(-1)

        is_eos = (gen_tgt == EOS_ID).cumsum(dim=1) > 1
        mask = (~is_eos).float()
        tok_count = mask.sum(dim=1).clamp(min=1.0)

        ratio = torch.exp((pol_lp - old_lp).clamp(-2.0, 2.0))
        adv_tok = adv.unsqueeze(1)
        surr1 = ratio * adv_tok
        surr2 = torch.clamp(ratio, 0.85, 1.15) * adv_tok
        pg_loss = -((torch.min(surr1, surr2) * mask).sum(dim=1) / tok_count).mean()
        kl_loss = (((pol_lp - ref_lp).pow(2) * mask).sum(dim=1) / tok_count).mean()
        loss = pg_loss + args.kl_coef * kl_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
        opt.step()

        if step == 1 or step % 5 == 0 or step == args.steps:
            early_r = sum(reward_hist[: min(5, len(reward_hist))]) / min(5, len(reward_hist))
            recent_r = sum(reward_hist[-5:]) / min(5, len(reward_hist))
            print(
                f"[composer_rl][step {step}/{args.steps}] reward={mean_r:.4f} best={best_r:.4f} (init5={early_r:.4f} -> cur5={recent_r:.4f}) kl={kl_loss.item():.4f}",
                flush=True,
            )

    save_sd = best_sd if best_sd is not None else {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}
    args.ckpt.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.ckpt.with_suffix(".tmp")
    safetensors_save(save_sd, str(tmp))
    tmp.replace(args.ckpt)
    print(f"[composer_rl] Saved best GRPO-tuned model (best_reward={best_r:.4f}) -> {args.ckpt}", flush=True)


if __name__ == "__main__":
    main()
