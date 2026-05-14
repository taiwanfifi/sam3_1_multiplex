#!/usr/bin/env python3
"""
SAM 3.1 Multiplex Video Benchmark — Independent from main VisionDSL pipeline.

Uses the session-based API: start_session → add_prompt → propagate_in_video.

Usage:
    python3 models/sam3_1_multiplex/benchmark_video.py \
        --video "videos/test.mp4" \
        --prompts person hand \
        --max-frames 100
"""
import argparse
import gc
import sys
import time
import json
import cv2
import numpy as np
from pathlib import Path

REPO_DIR = Path(__file__).parent / 'repo'
sys.path.insert(0, str(REPO_DIR))


def build_predictor_low_memory(checkpoint_path):
    """
    Build SAM 3.1 multiplex predictor with reduced RAM usage.

    The stock builder loads the 3.5GB checkpoint twice (once for tracker,
    once for the assembled demo model). Since the tracker backbone is deleted
    immediately, we skip the first load to halve peak CPU RAM.
    """
    import torch
    import pkg_resources
    from sam3.model_builder import (
        build_sam3_multiplex_video_model,
        _create_multiplex_tri_backbone,
        _create_text_encoder,
        _create_sam3_transformer,
        _create_segmentation_head,
        _create_geometry_encoder,
        _create_dot_product_scoring,
        download_ckpt_from_hf,
    )
    from sam3.model.sam3_multiplex_base import Sam3MultiplexPredictorWrapper
    from sam3.model.sam3_multiplex_detector import Sam3MultiplexDetector
    from sam3.model.sam3_multiplex_tracking import Sam3MultiplexTrackingWithInteractivity
    from sam3.model.sam3_multiplex_video_predictor import Sam3MultiplexVideoPredictor
    from sam3.model.vl_combiner import SAM3VLBackboneTri
    from sam3.model.model_misc import MLP, DotProductScoring

    bpe_path = pkg_resources.resource_filename("sam3", "assets/bpe_simple_vocab_16e6.txt.gz")

    # Build tracker model WITHOUT loading checkpoint (saves 3.5GB RAM)
    tracker_model = build_sam3_multiplex_video_model(
        checkpoint_path=None,       # <-- skip first load
        load_from_HF=False,         # <-- don't download either
        multiplex_count=16,
        use_fa3=False,
        use_rope_real=False,
        compile=False,
        strict_state_dict_loading=False,
    )
    del tracker_model.backbone
    tracker_model.backbone = None
    gc.collect()

    sam2_predictor = Sam3MultiplexPredictorWrapper(
        model=tracker_model,
        per_obj_inference=False,
        fill_hole_area=0,
        is_multiplex=True,
        is_multiplex_dynamic=True,
    )

    # Build detector
    tri_neck = _create_multiplex_tri_backbone(compile_mode=None, use_fa3=False, use_rope_real=False)
    text_encoder = _create_text_encoder(bpe_path)
    backbone = SAM3VLBackboneTri(scalp=0, visual=tri_neck, text=text_encoder)
    transformer = _create_sam3_transformer(use_fa3=False)
    segmentation_head = _create_segmentation_head(use_fa3=False)
    geometry_encoder = _create_geometry_encoder()
    dot_prod_scoring = _create_dot_product_scoring()

    detector = Sam3MultiplexDetector(
        num_feature_levels=1,
        backbone=backbone,
        transformer=transformer,
        segmentation_head=segmentation_head,
        semantic_segmentation_head=None,
        input_geometry_encoder=geometry_encoder,
        use_early_fusion=True,
        use_dot_prod_scoring=True,
        dot_prod_scoring=dot_prod_scoring,
        supervise_joint_box_scores=True,
        is_multiplex=True,
    )

    # Assemble demo model
    demo_model = Sam3MultiplexTrackingWithInteractivity(
        tracker=sam2_predictor,
        detector=detector,
        score_threshold_detection=0.4,
        det_nms_thresh=0.1,
        det_nms_use_iom=True,
        assoc_iou_thresh=0.1,
        new_det_thresh=0.65,
        hotstart_delay=15,
        hotstart_unmatch_thresh=8,
        hotstart_dup_thresh=8,
        suppress_unmatched_only_within_hotstart=False,
        suppress_overlapping_based_on_recent_occlusion_threshold=0.7,
        suppress_det_close_to_boundary=True,
        fill_hole_area=0,
        recondition_every_nth_frame=16,
        use_iom_recondition=True,
        iom_thresh_recondition=0.5,
        masklet_confirmation_enable=True,
        reconstruction_bbox_iou_thresh=-1,
        reconstruction_bbox_det_score=0.8,
        max_num_objects=16,
        postprocess_batch_size=16,
        use_batched_grounding=True,
        batched_grounding_batch_size=16,
        max_num_kboxes=0,
        sprinkle_removal_area=0,
        is_multiplex=True,
        image_size=1008,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
        compile_model=False,
    )

    # Load checkpoint ONCE (mmap from file path)
    if checkpoint_path is None:
        checkpoint_path = download_ckpt_from_hf(version="sam3.1")

    print(f"  Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    if "model" in ckpt and isinstance(ckpt["model"], dict):
        ckpt = ckpt["model"]

    # Remap if needed
    needs_remap = any(k.startswith("sam3_model.") or k.startswith("sam2_predictor.") for k in ckpt)
    if needs_remap:
        remapped = {}
        for k, v in ckpt.items():
            if k.startswith("sam3_model."):
                remapped["detector." + k[len("sam3_model."):]] = v
            elif k.startswith("sam2_predictor."):
                remapped["tracker." + k[len("sam2_predictor."):]] = v
            else:
                remapped[k] = v
        ckpt = remapped

    missing, unexpected = demo_model.load_state_dict(ckpt, strict=False)
    del ckpt
    gc.collect()

    if missing:
        print(f"  Missing keys: {len(missing)} (tracker backbone expected — deleted)")
    if unexpected:
        print(f"  Unexpected keys: {len(unexpected)}")

    demo_model.cuda().eval()

    predictor = Sam3MultiplexVideoPredictor(
        model=demo_model,
        session_expiration_sec=1200,
        default_output_prob_thresh=0.5,
        async_loading_frames=True,
        warm_up=False,
    )
    return predictor


def main():
    parser = argparse.ArgumentParser(description='SAM 3.1 Video Benchmark')
    parser.add_argument('--video', required=True)
    parser.add_argument('--prompts', nargs='+', default=['person', 'hand'])
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--output', default=None)
    parser.add_argument('--max-frames', type=int, default=0)
    parser.add_argument('--conf', type=float, default=0.3)
    args = parser.parse_args()

    output_dir = Path(__file__).parent / 'benchmark_output'
    output_dir.mkdir(exist_ok=True)
    if args.output is None:
        args.output = str(output_dir / 'sam3.1_multiplex.mp4')

    ckpt_dir = Path(__file__).parent / 'checkpoints'
    if args.checkpoint is None:
        args.checkpoint = str(ckpt_dir / 'sam3.1_multiplex.pt')

    print("=" * 60)
    print(f"  SAM 3.1 Multiplex Benchmark")
    print(f"  Prompts: {args.prompts}")
    print(f"  Checkpoint: {args.checkpoint}")
    print("=" * 60)

    # --- Step 1: Build predictor ---
    print("\nLoading model...")
    t0 = time.time()

    import torch
    predictor = build_predictor_low_memory(args.checkpoint)

    gc.collect()
    torch.cuda.empty_cache()

    load_time = time.time() - t0
    gpu_mem = torch.cuda.memory_allocated() / 1024**3
    print(f"  Model loaded in {load_time:.1f}s, GPU: {gpu_mem:.1f} GB")

    # --- Step 2: Extract frames and start session ---
    video_path = str(Path(args.video).resolve())
    print(f"\nExtracting frames from: {video_path}")

    from PIL import Image as PILImage

    cap = cv2.VideoCapture(video_path)
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Video: {width}x{height}, {total_frames} frames, {fps_video:.0f} fps")

    n_frames = min(total_frames, args.max_frames) if args.max_frames > 0 else total_frames
    print(f"  Extracting {n_frames} frames as PIL images...")

    pil_frames = []
    for i in range(n_frames):
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_frames.append(PILImage.fromarray(rgb))
    cap.release()
    total_frames = len(pil_frames)
    print(f"  Extracted {total_frames} frames")

    resp = predictor.handle_request({
        "type": "start_session",
        "resource_path": pil_frames,
    })
    session_id = resp["session_id"]
    print(f"  Session: {session_id}")

    # Free original PIL list (already copied into tensor by init_state)
    del pil_frames
    gc.collect()

    # --- Step 3: Add text prompts on frame 0 ---
    for prompt_text in args.prompts:
        print(f"  Adding prompt: '{prompt_text}'")
        predictor.handle_request({
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": 0,
            "text": prompt_text,
        })

    # --- Step 4: Propagate and measure ---
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = cv2.VideoWriter(args.output, fourcc, fps_video, (width, height))

    COLORS = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 128, 0)]
    frame_times = []
    frame_count = 0

    # Re-open video for reading raw frames (for annotation)
    cap = cv2.VideoCapture(video_path)
    # Pre-read frames for annotation to avoid random seek
    raw_frames = []
    for _ in range(total_frames):
        ret, f = cap.read()
        if not ret:
            break
        raw_frames.append(f)
    cap.release()

    print(f"\nPropagating...")
    print("-" * 60)

    propagate_req = {
        "type": "propagate_in_video",
        "session_id": session_id,
        "propagation_direction": "forward",
        "max_frame_num_to_track": args.max_frames if args.max_frames > 0 else None,
        "output_prob_thresh": args.conf,
    }

    try:
        t_start_total = time.time()

        for result in predictor.handle_stream_request(propagate_req):
            t_frame_start = time.time()

            frame_idx = result["frame_index"]
            outputs = result["outputs"]

            if frame_idx >= len(raw_frames):
                break
            frame = raw_frames[frame_idx].copy()

            obj_ids = outputs.get("out_obj_ids", np.array([]))
            masks = outputs.get("out_binary_masks", None)
            boxes = outputs.get("out_boxes_xywh", None)

            if hasattr(obj_ids, 'cpu'):
                obj_ids = obj_ids.cpu().numpy()
            if boxes is not None and hasattr(boxes, 'cpu'):
                boxes = boxes.cpu().numpy()
            if masks is not None and hasattr(masks, 'cpu'):
                masks = masks.cpu().numpy()

            for j, obj_id in enumerate(obj_ids):
                color = COLORS[int(obj_id) % len(COLORS)]
                if boxes is not None and j < len(boxes):
                    x, y, w_box, h_box = boxes[j][:4]
                    x1, y1 = int(x), int(y)
                    x2, y2 = int(x + w_box), int(y + h_box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f'obj_{int(obj_id)}',
                                (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                if masks is not None and j < len(masks):
                    mask = masks[j]
                    if mask.any():
                        overlay = frame.copy()
                        overlay[mask] = color
                        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

            out_writer.write(frame)

            dt = time.time() - t_frame_start
            frame_times.append(dt)
            frame_count += 1

            if frame_count % 50 == 0:
                avg_ms = np.mean(frame_times[-50:]) * 1000
                fps = 1000 / avg_ms if avg_ms > 0 else 0
                n_objs = len(obj_ids)
                print(f"  {frame_count} frames | {avg_ms:.0f}ms/frame | {fps:.1f} FPS | {n_objs} objects")

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break

        total_propagate_time = time.time() - t_start_total

    except KeyboardInterrupt:
        print("\nStopped")
        total_propagate_time = time.time() - t_start_total
    finally:
        del raw_frames
        out_writer.release()
        predictor.handle_request({"type": "close_session", "session_id": session_id})

    # --- Step 5: Report ---
    if frame_times:
        propagate_fps = frame_count / total_propagate_time if total_propagate_time > 0 else 0
        avg_ms = np.mean(frame_times) * 1000
        p95_ms = np.percentile(frame_times, 95) * 1000

        print(f"\n{'='*60}")
        print(f"  Results: SAM 3.1 Multiplex")
        print(f"{'='*60}")
        print(f"  Frames processed:    {frame_count}")
        print(f"  Total time:          {total_propagate_time:.1f}s")
        print(f"  Throughput FPS:      {propagate_fps:.1f}")
        print(f"  Avg frame time:      {avg_ms:.1f} ms")
        print(f"  P95 frame time:      {p95_ms:.1f} ms")
        print(f"  Model load time:     {load_time:.1f}s")
        print(f"  Output:              {args.output}")

        result = {
            'name': 'SAM 3.1 Multiplex',
            'avg_ms': round(avg_ms, 1),
            'p95_ms': round(p95_ms, 1),
            'fps': round(propagate_fps, 1),
            'frames': frame_count,
            'load_time_s': round(load_time, 1),
            'total_time_s': round(total_propagate_time, 1),
            'prompts': args.prompts,
            'output': args.output,
        }
        result_path = output_dir / 'result_sam31.json'
        with open(result_path, 'w') as f:
            json.dump(result, f, indent=2)
        print(f"  Results saved:       {result_path}")


if __name__ == '__main__':
    main()
