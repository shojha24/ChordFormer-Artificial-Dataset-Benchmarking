import os
import sys
import pickle
import argparse
import numpy as np
import torch

from mir.nn.train import NetworkInterface
from mir.nn.data_storage import FramedH5DataStorage
from mir.nn.data_provider import FramedDataProvider, MixedReplayDataProvider
from mir.nn.data_decorator import CQTPitchShifter
from cqt_specaugment import CQTSpecAugmentPitchShifter
from confor_head16 import (
    ChordNet,
    ComplexChordShifter,
    LSTM_TRAIN_LENGTH,
    SPEC_DIM,
    SHIFT_LOW,
    SHIFT_HIGH,
)
from train_eval_test_split import get_train_set_ids, get_val_set_ids

def finetune_fold(
    slice_id,
    pretrained_path='cache_data/chordformer_head16_synth_pretrain.best.sdict',
    save_prefix='chordformer_head16_synth_ft',
    batch_size=36,
    val_batch_size=1,
    num_workers=8,
    learning_rates_dict=None,
    load_checkpoint=True,
    early_end_epochs=5,
    replay_ratio=0.0,
    replay_floor=0.0,
    anneal_replay=False,
    loss_max_clip=10.0,
    loss_min_clip=None,
    loss_b7_clamp=False,
    loss_triad_clamp=False,
    loss_ninth_clamp=False,
    loss_power=0.5,
    discriminative_lr=False,
    lr_scales=None,
    val_metric='loss',
):
    if learning_rates_dict is None:
        learning_rates_dict = {1e-4: 12, 1e-5: 8, 1e-6: 4}
    if lr_scales is None:
        lr_scales = {
            'bottom_layers': 0.4,
            'top_layers': 0.7,
            'head': 1.0,
        }

    save_name = f"{save_prefix}_s{slice_id}"
    print(f"\n=== Stage 2: Fine-Tuning Real Fold {slice_id} ({save_name}) ===")
    print(f"Pretrained weights: {pretrained_path}")
    print(f"LR schedule: {learning_rates_dict}, Batch size: {batch_size}")
    print(f"Replay ratio: {replay_ratio*100:.1f}% (floor: {replay_floor*100:.1f}%, annealed: {anneal_replay}), Discriminative LR: {discriminative_lr} ({lr_scales})")
    print(
        f"Loss reweighting: power={loss_power}, max_clip={loss_max_clip}, "
        f"clamps=(b7={loss_b7_clamp}, triad={loss_triad_clamp}, ninth={loss_ninth_clamp}), "
        f"Val metric: {val_metric}, early_end_epochs: {early_end_epochs}"
    )

    weight_path = f'data/cross_subpart_weight{slice_id}.pkl'
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"Weight file not found: {weight_path}")

    with open(weight_path, 'rb') as f:
        cross_subpart_counter = pickle.load(f)

    train_indices = get_train_set_ids(slice_id)
    val_indices = get_val_set_ids(slice_id)
    print(f"Fold {slice_id}: {len(train_indices)} train songs, {len(val_indices)} val songs")

    storage_x = FramedH5DataStorage('jams_cqt')
    storage_y = FramedH5DataStorage('jams_xchord')
    storage_x.load_meta()
    storage_y.load_meta()

    real_train_provider = FramedDataProvider(
        train_sample_length=LSTM_TRAIN_LENGTH,
        shift_low=SHIFT_LOW,
        shift_high=SHIFT_HIGH,
        num_workers=num_workers,
        average_samples_per_song=1,
    )
    real_train_provider.link(
        storage_x, CQTPitchShifter(SPEC_DIM, SHIFT_LOW, SHIFT_HIGH), subrange=train_indices
    )
    real_train_provider.link(storage_y, ComplexChordShifter(), subrange=train_indices)

    # Setup Synthetic Replay Buffer if requested
    synth_cqt_path = os.path.join('dataset', 'synth_naturalistic_cqt.h5d')
    if replay_ratio > 0.0 and os.path.exists(synth_cqt_path):
        print(f"Enabling Synthetic Replay Buffer ({replay_ratio*100:.1f}% synthetic / {(1-replay_ratio)*100:.1f}% real)...")
        synth_x = FramedH5DataStorage('synth_naturalistic_cqt')
        synth_y = FramedH5DataStorage('synth_naturalistic_xchord')
        synth_x.load_meta()
        synth_y.load_meta()

        synth_total = synth_x.total_song_count
        # Exclude held-out validation songs from synthetic pretraining if available (min(500, 10%))
        if synth_total >= 1000:
            val_cut = min(500, max(100, int(synth_total * 0.1)))
            synth_indices = np.random.RandomState(42).permutation(synth_total)[:-val_cut]
        else:
            synth_indices = np.arange(synth_total)

        synth_train_provider = FramedDataProvider(
            train_sample_length=LSTM_TRAIN_LENGTH,
            shift_low=SHIFT_LOW,
            shift_high=SHIFT_HIGH,
            num_workers=num_workers,
            average_samples_per_song=1,
        )
        synth_shifter = CQTSpecAugmentPitchShifter(
            SPEC_DIM, SHIFT_LOW, SHIFT_HIGH, enabled=True
        )
        synth_train_provider.link(synth_x, synth_shifter, subrange=synth_indices)
        synth_train_provider.link(synth_y, ComplexChordShifter(), subrange=synth_indices)

        train_provider = MixedReplayDataProvider(
            primary_provider=real_train_provider,
            replay_provider=synth_train_provider,
            replay_ratio=replay_ratio,
            replay_floor=replay_floor,
            anneal_replay=anneal_replay,
        )
    else:
        if replay_ratio > 0.0:
            print(f"Warning: {synth_cqt_path} not found. Running purely on real data.")
        train_provider = real_train_provider

    val_provider = FramedDataProvider(
        train_sample_length=-1,
        shift_low=0,
        shift_high=0,
        num_workers=num_workers,
        average_samples_per_song=1,
        need_shuffle=False,
    )
    val_provider.link(
        storage_x, CQTPitchShifter(SPEC_DIM, SHIFT_LOW, SHIFT_HIGH), subrange=val_indices
    )
    val_provider.link(storage_y, ComplexChordShifter(), subrange=val_indices)

    # 1. Instantiate network with real ReweightedLoss and discriminative LR
    net = ChordNet(
        cross_subpart_counter,
        triad_only=False,
        power=loss_power,
        max_clip=loss_max_clip,
        min_clip=loss_min_clip,
        b7_clamp=loss_b7_clamp,
        triad_clamp=loss_triad_clamp,
        ninth_clamp=loss_ninth_clamp,
        discriminative_lr=discriminative_lr,
        lr_scales=lr_scales,
    )

    # 2. Check if a fine-tuning checkpoint already exists to resume from
    cp_path = f"cache_data/{save_name}.cp.sdict"
    final_path = f"cache_data/{save_name}.best.sdict"
    if load_checkpoint and (os.path.exists(cp_path) or os.path.exists(final_path)):
        print(f"Resuming fine-tuning from existing fold checkpoint for {save_name}")
        trainer = NetworkInterface(net, save_name=save_name, load_checkpoint=True)
    else:
        # 3. Warm-start with Stage 1 synthetic pretrained weights
        if not os.path.exists(pretrained_path):
            raise FileNotFoundError(
                f"Pretrained weights not found at '{pretrained_path}'. "
                f"Refusing to silently train from scratch; pass a valid --pretrained_path."
            )
        print(f"Loading synthetic pretrained weights from {pretrained_path}...")
        device = 'cuda' if net.use_gpu else 'cpu'
        checkpoint = torch.load(pretrained_path, map_location=device)
        state_dict = checkpoint['net'] if 'net' in checkpoint else checkpoint
        net.load_state_dict(state_dict)
        print("Successfully transferred pretrained weights!")

        trainer = NetworkInterface(net, save_name=save_name, load_checkpoint=False)

    print(trainer)

    trainer.train_supervised(
        train_provider,
        val_provider,
        batch_size=batch_size,
        learning_rates_dict=learning_rates_dict,
        round_per_print=10,
        round_per_save=200,
        round_per_val=-1,
        early_end_epochs=early_end_epochs,
        val_batch_size=val_batch_size,
        val_metric=val_metric,
    )
    print(f"Fine-tuning complete for Fold {slice_id}. Checkpoint saved to cache_data/{save_name}.best.sdict")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Stage 2: Real Domain Fine-Tuning for ChordFormer")
    parser.add_argument('fold', type=str, nargs='?', default='0', help="Fold ID (0..4, or -1 for all folds, or list/range like '3,4', '3-4')")
    parser.add_argument('--start_fold', type=int, default=None, help='First fold to run when running multiple folds (e.g. --start_fold 3)')
    parser.add_argument('--skip_folds', type=str, default=None, help="Comma-separated fold indices to skip (e.g. --skip_folds '0,1,2')")
    parser.add_argument('--pretrained_path', type=str, default='cache_data/chordformer_head16_synth_pretrain.best.sdict', help='Pretrained model path')
    parser.add_argument('--save_prefix', type=str, default='chordformer_head16_synth_ft', help='Save name prefix')
    parser.add_argument('--batch_size', type=int, default=36, help='Batch size (default: 36)')
    parser.add_argument('--val_batch_size', type=int, default=1, help='Validation batch size (default: 1)')
    parser.add_argument('--num_workers', type=int, default=8, help='Worker threads (default: 8)')
    parser.add_argument('--replay_ratio', type=float, default=0.0, help='Synthetic replay ratio (default: 0.0 for pure 1-to-1 fine-tuning)')
    parser.add_argument('--replay_floor', type=float, default=0.0, help='Floor synthetic replay ratio under curriculum annealing (default: 0.0)')
    parser.add_argument('--loss_max_clip', type=float, default=10.0, help='Max class weight clip in ReweightedLoss (default: 10.0)')
    parser.add_argument('--loss_min_clip', type=float, default=None, help='Min class weight clip in ReweightedLoss (default: None)')
    parser.add_argument('--b7_clamp', action='store_true', default=False, help='Enable legacy b7 weight clamp (default: OFF)')
    parser.add_argument('--no_b7_clamp', action='store_true', help='Disable b7 weight clamp (already OFF by default)')
    parser.add_argument('--triad_clamp', action='store_true', default=False, help='Enable legacy triad weight clamp (default: OFF)')
    parser.add_argument('--no_triad_clamp', action='store_true', help='Disable triad weight clamp (already OFF by default)')
    parser.add_argument('--ninth_clamp', action='store_true', default=False, help='Enable legacy ninth weight clamp (default: OFF)')
    parser.add_argument('--no_ninth_clamp', action='store_true', help='Disable ninth weight clamp (already OFF by default)')
    parser.add_argument('--loss_power', type=float, default=0.5, help='Power exponent in ReweightedLoss (default: 0.5)')
    parser.add_argument('--discriminative_lr', action='store_true', default=False, help='Enable discriminative learning rates (default: OFF for 1-to-1 control parity)')
    parser.add_argument('--no_discriminative_lr', action='store_true', help='Disable discriminative learning rates (already OFF by default)')
    parser.add_argument('--lr_scale_bottom', type=float, default=0.4, help='Discriminative LR multiplier for bottom Conformer layers 0-1 (default: 0.4)')
    parser.add_argument('--lr_scale_top', type=float, default=0.7, help='Discriminative LR multiplier for upper Conformer layers 2-3 (default: 0.7)')
    parser.add_argument('--lr_scale_head', type=float, default=1.0, help='Discriminative LR multiplier for output heads (default: 1.0)')
    parser.add_argument('--val_metric', type=str, default='loss', choices=['loss', 'macro_f1', 'macro', 'composite'], help='Validation checkpoint selection metric (default: loss)')
    parser.add_argument('--early_end_epochs', type=int, default=5, help='Early stopping patience in epochs (default: 5)')
    parser.add_argument('--no_load_checkpoint', action='store_true', help='Do not resume from existing checkpoint')
    parser.add_argument('--no_anneal_replay', action='store_true', help='Disable replay ratio annealing across LR schedule')
    parser.add_argument('--quick_test', action='store_true', help='Run a quick 1-epoch test per fold')
    args = parser.parse_args()

    use_b7_clamp = args.b7_clamp and not args.no_b7_clamp
    use_triad_clamp = args.triad_clamp and not args.no_triad_clamp
    use_ninth_clamp = args.ninth_clamp and not args.no_ninth_clamp
    use_discriminative_lr = args.discriminative_lr and not args.no_discriminative_lr

    lr_schedule = {1e-4: 1, 1e-5: 1} if args.quick_test else {1e-4: 12, 1e-5: 8, 1e-6: 4}

    # Parse fold string (supports -1, 3, "3,4", "3-4")
    fold_str = str(args.fold).strip()
    if fold_str == '-1':
        folds = list(range(5))
    elif ',' in fold_str:
        folds = [int(f.strip()) for f in fold_str.split(',') if f.strip()]
    elif '-' in fold_str and not fold_str.startswith('-'):
        start, end = fold_str.split('-')
        folds = list(range(int(start), int(end) + 1))
    else:
        folds = [int(fold_str)]

    if args.start_fold is not None:
        folds = [f for f in folds if f >= args.start_fold]
    if args.skip_folds is not None:
        skip_set = {int(x.strip()) for x in args.skip_folds.split(',') if x.strip()}
        folds = [f for f in folds if f not in skip_set]

    print(f"Target folds to execute: {folds}")

    for f in folds:
        finetune_fold(
            slice_id=f,
            pretrained_path=args.pretrained_path,
            save_prefix=args.save_prefix,
            batch_size=args.batch_size,
            val_batch_size=args.val_batch_size,
            num_workers=args.num_workers,
            learning_rates_dict=lr_schedule,
            load_checkpoint=not args.no_load_checkpoint,
            early_end_epochs=args.early_end_epochs,
            replay_ratio=args.replay_ratio,
            replay_floor=args.replay_floor,
            anneal_replay=(args.replay_ratio > 0.0) and (not args.no_anneal_replay),
            loss_max_clip=args.loss_max_clip,
            loss_min_clip=args.loss_min_clip,
            loss_b7_clamp=use_b7_clamp,
            loss_triad_clamp=use_triad_clamp,
            loss_ninth_clamp=use_ninth_clamp,
            loss_power=args.loss_power,
            discriminative_lr=use_discriminative_lr,
            lr_scales={
                'bottom_layers': args.lr_scale_bottom,
                'top_layers': args.lr_scale_top,
                'head': args.lr_scale_head,
            },
            val_metric=args.val_metric,
        )

