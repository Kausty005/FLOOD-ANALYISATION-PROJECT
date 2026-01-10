import os
import uuid
import json
import traceback
import mimetypes
import shutil
import subprocess
import tempfile  # not strictly needed, but useful if you want temp files later
from flask import Flask, request, render_template, jsonify, send_file
from werkzeug.utils import secure_filename
import cv2
import numpy as np

from processing.depth_model import MiDaSWrapper
from processing.detector import YOLODetector
from processing.water_segmenter import water_mask_by_color_and_motion
# updated estimator signature: returns (scale, top_pt, bottom_pt, reliability, debug)
from processing.estimator import estimate_scale_from_person, compute_water_depths

# --------- configuration ----------

UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)



DEFAULT_PERSON_HEIGHT_FEET = 5.5
MIN_SCALE_RELIABILITY = 0.2  # ignore scale estimates with reliability lower than this
# ---------------------------------

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 1024 * 1024 * 1024  # 1GB

print("Loading depth & detector models (may take a while)...")
depth_model = MiDaSWrapper(model_type="MiDaS_small")
detector = YOLODetector(model_path='yolov8n.pt')

# ---------- annotate_frame ----------
def _make_colorbar(width, height, cmap=cv2.COLORMAP_JET):
    bar = np.linspace(1.0, 0.0, height).reshape(height, 1).astype('float32')
    bar = np.repeat(bar, width, axis=1)
    bar8 = (bar * 255).astype('uint8')
    colorbar = cv2.applyColorMap(bar8, cmap)
    return colorbar


def annotate_frame(frame, depth_rel, water_mask, person_bbox=None,
                   scale=None, max_depth=None, mean_depth=None,
                   frame_idx=None, fps=None, scale_reliable=True):
    """Draws heatmap overlay, stats panel and person bbox (if any)."""
    h, w = frame.shape[:2]
    depth_vis = (np.clip(depth_rel, 0.0, 1.0) * 255).astype('uint8')
    depth_color = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)

    if water_mask is None:
        water_mask_uint8 = np.zeros((h, w), dtype=np.uint8)
    else:
        water_mask_uint8 = (water_mask.astype(np.uint8) * 255).astype('uint8')
    inv_mask = cv2.bitwise_not(water_mask_uint8)

    bg = cv2.bitwise_and(frame, frame, mask=inv_mask)
    fg = cv2.bitwise_and(depth_color, depth_color, mask=water_mask_uint8)
    alpha = 0.55
    fg_blend = cv2.addWeighted(
        cv2.bitwise_and(frame, frame, mask=water_mask_uint8),
        1 - alpha,
        fg,
        alpha,
        0,
    )
    blended = cv2.bitwise_or(bg, fg_blend)
    out = blended.copy()

    if person_bbox is not None:
        try:
            x1, y1, x2, y2 = [int(v) for v in person_bbox]
            cv2.rectangle(out, (x1, y1), (x2, y2), (30, 220, 30), 2)
            cv2.putText(
                out,
                'Person (ref)',
                (x1, max(12, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (30, 220, 30),
                2,
                cv2.LINE_AA,
            )
        except Exception:
            pass

    panel_h, panel_w = 70, 420
    panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    panel[:] = (12, 24, 32)
    px, py = 10, h - panel_h - 10
    if py >= 0 and px + panel_w <= w:
        roi = out[py:py + panel_h, px:px + panel_w]
        blended_panel = cv2.addWeighted(roi, 0.25, panel, 0.75, 0)
        out[py:py + panel_h, px:px + panel_w] = blended_panel

    txt_x = px + 12
    txt_y = py + 20
    max_depth = max_depth or 0.0
    mean_depth = mean_depth or 0.0
    scale = scale or 0.0
    cv2.putText(
        out,
        f"Max: {max_depth:.2f} ft",
        (txt_x, txt_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (230, 230, 230),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"Mean: {mean_depth:.2f} ft",
        (txt_x, txt_y + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (200, 200, 200),
        2,
        cv2.LINE_AA,
    )

    # mark scale reliability
    rel_text = "Scale: unreliable" if not scale_reliable else f"Scale: {scale:.2f} ft/unit"
    cv2.putText(
        out,
        rel_text,
        (txt_x, txt_y + 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (170, 170, 170),
        1,
        cv2.LINE_AA,
    )

    clock_x = w - 340
    clock_y = 22
    cv2.rectangle(out, (clock_x - 6, clock_y - 16),
                  (clock_x + 260, clock_y + 14), (10, 10, 10), -1)
    if frame_idx is not None and fps:
        secs = frame_idx / float(fps)
        tstr = f"Frame:{frame_idx}  Time:{secs:.2f}s"
    elif frame_idx is not None:
        tstr = f"Frame:{frame_idx}"
    else:
        tstr = ""
    cv2.putText(
        out,
        tstr,
        (clock_x, clock_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )

    cb_w, cb_h = 24, panel_h - 8
    colorbar = _make_colorbar(cb_w, cb_h)
    cb_x = px + panel_w + 8
    cb_y = py + 4
    if cb_y + cb_h < h and cb_x + cb_w < w:
        out[cb_y:cb_y + cb_h, cb_x:cb_x + cb_w] = colorbar
        top_val = scale * 1.0
        bot_val = scale * 0.0
        cv2.putText(
            out,
            f"{top_val:.1f}ft",
            (cb_x + cb_w + 6, cb_y + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            f"{bot_val:.1f}ft",
            (cb_x + cb_w + 6, cb_y + cb_h - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

    return out
# ---------- end annotate_frame ----------


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_video():
    try:
        if 'video' not in request.files:
            return jsonify({'status': 'error', 'message': 'no video part in request'}), 400
        file = request.files['video']
        if file.filename == '':
            return jsonify({'status': 'error', 'message': 'no selected file'}), 400

        filename = secure_filename(file.filename)
        uid = uuid.uuid4().hex
        in_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{uid}_{filename}")
        file.save(in_path)
        print(f"[upload] saved -> {in_path}")

        # Open capture and read first frame to get real frame size
        cap = cv2.VideoCapture(in_path)
        if not cap.isOpened():
            return jsonify({'status': 'error', 'message': 'failed to open video file'}), 500

        ret, first_frame = cap.read()
        if not ret or first_frame is None:
            cap.release()
            return jsonify({'status': 'error', 'message': 'could not read first frame'}), 500

        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        height, width = first_frame.shape[:2]
        print(f"[upload] fps={fps}, frame_shape={first_frame.shape}")

        out_path = os.path.join(app.config['OUTPUT_FOLDER'], f"annotated_{uid}.mp4")
        # mp4v (MPEG-4) – intermediate; we will re-encode with ffmpeg to H.264
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        if not writer.isOpened():
            # fallback
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            return jsonify({'status': 'error', 'message': f'VideoWriter failed to open for {out_path}'}), 500

        # helper to produce depth, water_mask, person, scale estimate (returns scale & reliability tuple)
        def process_frame(frame, prev_frame):
            max_dim = 960
            scale_resize = 1.0
            if max(frame.shape[:2]) > max_dim:
                scale_resize = max_dim / max(frame.shape[:2])
                frame_small = cv2.resize(
                    frame,
                    (int(frame.shape[1] * scale_resize), int(frame.shape[0] * scale_resize)),
                )
            else:
                frame_small = frame

            depth_rel_small = depth_model.predict(frame_small)
            depth_rel = cv2.resize(
                depth_rel_small,
                (frame.shape[1], frame.shape[0]),
                interpolation=cv2.INTER_CUBIC,
            )

            dets = detector.detect(frame_small)
            person = None
            for d in dets:
                if d['class'] == 0 and d['score'] > 0.35:
                    x1, y1, x2, y2 = d['bbox']
                    if scale_resize != 1.0:
                        x1, y1, x2, y2 = [v / scale_resize for v in (x1, y1, x2, y2)]
                    person = {'bbox': [x1, y1, x2, y2], 'score': d['score']}
                    break

            water_mask_small = water_mask_by_color_and_motion(
                frame_small,
                None if prev_frame is None else cv2.resize(
                    prev_frame, (frame_small.shape[1], frame_small.shape[0])
                ),
            )
            if scale_resize != 1.0:
                water_mask = cv2.resize(
                    water_mask_small.astype('uint8') * 255,
                    (frame.shape[1], frame.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                ) > 0
            else:
                water_mask = water_mask_small

            # estimate scale using estimator (now returns debug dict too)
            scale_val = None
            reliability = 0.0
            debug_est = None
            if person is not None:
                try:
                    scale_result = estimate_scale_from_person(
                        depth_rel,
                        person['bbox'],
                        water_mask=water_mask,
                        person_real_height_feet=DEFAULT_PERSON_HEIGHT_FEET,
                    )
                    # estimator returns (scale, top_pt, bottom_pt, reliability, debug)
                    if scale_result is not None:
                        scale_val, top_pt, bottom_pt, reliability, debug_est = scale_result
                except Exception as e:
                    print("[estimate_scale_from_person] exception:", e)
                    scale_val, reliability, debug_est = (None, 0.0, None)

            return depth_rel, water_mask, person, (scale_val, float(reliability), debug_est)

        prev_frame = None
        scales = []  # list of (scale, reliability)
        frame_results = []
        frame_idx = 0

        # process first frame
        depth_rel, water_mask, person, (scale_val, reliability, debug_est) = process_frame(first_frame, prev_frame)
        if scale_val is not None and reliability >= MIN_SCALE_RELIABILITY:
            scales.append((scale_val, reliability))

        # compute weighted-average scale if we have reliable scales
        scale_reliable = False
        if len(scales) > 0:
            weights = np.array([r for _, r in scales], dtype=float)
            scales_arr = np.array([s for s, _ in scales], dtype=float)
            scale_med = float((scales_arr * weights).sum() / (weights.sum() + 1e-9))
            scale_reliable = True
        else:
            scale_med = 1.0
            scale_reliable = False

        water_depths = compute_water_depths(depth_rel, water_mask, scale_med)
        if water_depths is not None:
            max_depth = float(np.nanmax(water_depths))
            mean_depth = float(
                np.nanmean(water_depths[water_depths > 0])
            ) if np.any(water_depths > 0) else 0.0
        else:
            max_depth = 0.0
            mean_depth = 0.0

        annotated = annotate_frame(
            first_frame,
            depth_rel,
            water_mask,
            person_bbox=person['bbox'] if person else None,
            scale=scale_med,
            max_depth=max_depth,
            mean_depth=mean_depth,
            frame_idx=frame_idx,
            fps=fps,
            scale_reliable=scale_reliable,
        )

        annotated = np.nan_to_num(annotated)
        if annotated.ndim == 2:
            annotated = cv2.cvtColor(annotated.astype('uint8'), cv2.COLOR_GRAY2BGR)
        else:
            annotated = annotated.astype('uint8')

        if (annotated.shape[1], annotated.shape[0]) != (width, height):
            annotated = cv2.resize(annotated, (width, height), interpolation=cv2.INTER_LINEAR)

        # save debug annotated frame (optional)
        debug_png = os.path.join(app.config['OUTPUT_FOLDER'], f"debug_annotated_frame0_{uid}.png")
        cv2.imwrite(debug_png, annotated)

        frame_results.append({
            'frame': frame_idx,
            'time_s': float(frame_idx) / float(fps),
            'max_depth_ft': max_depth,
            'mean_depth_ft': mean_depth,
            'estimator_debug': debug_est,
        })
        writer.write(annotated)
        frame_idx += 1
        prev_frame = first_frame.copy()

        # process remaining frames
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            depth_rel, water_mask, person, (scale_val, reliability, debug_est) = process_frame(frame, prev_frame)
            if scale_val is not None and reliability >= MIN_SCALE_RELIABILITY:
                scales.append((scale_val, reliability))

            # recompute weighted-average scale
            if len(scales) > 0:
                weights = np.array([r for _, r in scales], dtype=float)
                scales_arr = np.array([s for s, _ in scales], dtype=float)
                scale_med = float((scales_arr * weights).sum() / (weights.sum() + 1e-9))
                scale_reliable = True
            else:
                scale_med = 1.0
                scale_reliable = False

            water_depths = compute_water_depths(depth_rel, water_mask, scale_med)
            if water_depths is not None:
                max_depth = float(np.nanmax(water_depths))
                mean_depth = float(
                    np.nanmean(water_depths[water_depths > 0])
                ) if np.any(water_depths > 0) else 0.0
            else:
                max_depth = 0.0
                mean_depth = 0.0

            annotated = annotate_frame(
                frame,
                depth_rel,
                water_mask,
                person_bbox=person['bbox'] if person else None,
                scale=scale_med,
                max_depth=max_depth,
                mean_depth=mean_depth,
                frame_idx=frame_idx,
                fps=fps,
                scale_reliable=scale_reliable,
            )

            annotated = np.nan_to_num(annotated)
            if annotated.ndim == 2:
                annotated = cv2.cvtColor(annotated.astype('uint8'), cv2.COLOR_GRAY2BGR)
            else:
                annotated = annotated.astype('uint8')

            if (annotated.shape[1], annotated.shape[0]) != (width, height):
                annotated = cv2.resize(annotated, (width, height), interpolation=cv2.INTER_LINEAR)

            writer.write(annotated)
            frame_results.append({
                'frame': frame_idx,
                'time_s': float(frame_idx) / float(fps),
                'max_depth_ft': max_depth,
                'mean_depth_ft': mean_depth,
                'estimator_debug': debug_est,
            })
            frame_idx += 1
            prev_frame = frame.copy()

        # release capture and writer
        cap.release()
        writer.release()

        print(f"[upload] OpenCV finished writing -> {out_path}")

        # ----------------- RE-ENCODE WITH FFMPEG TO H.264 (if available) -----------------
        ffmpeg_path = shutil.which('ffmpeg')
        if ffmpeg_path:
            try:
                h264_path = os.path.join(app.config['OUTPUT_FOLDER'], f"annotated_h264_{uid}.mp4")
                cmd = [
                    ffmpeg_path, '-y', '-i', out_path,
                    '-c:v', 'libx264', '-preset', 'fast', '-crf', '23',
                    '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart',
                    '-c:a', 'aac', '-b:a', '128k',
                    h264_path
                ]
                print(f"[upload] re-encoding mp4 to H.264 for browser: {' '.join(cmd)}")
                rc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=1200)
                if rc.returncode == 0 and os.path.exists(h264_path):
                    out_path = h264_path
                    print(f"[upload] re-encoded mp4 -> {out_path}")
                else:
                    print("[upload] ffmpeg re-encode failed. stdout/stderr:", rc.stdout, rc.stderr)
            except Exception as e:
                print("[upload] ffmpeg re-encode exception:", str(e))
        else:
            print("[upload] ffmpeg not found; skipping mp4 re-encode. Install FFmpeg and ensure it is on PATH.")
        # -------------------------------------------------------------------------------

        results_json = {
            'input': filename,
            'frames': frame_results,
            'annotated_video': os.path.basename(out_path),
            'debug_png': os.path.basename(debug_png),
            'scale_used_ft_per_unit': scale_med,
            'scale_reliable': bool(scale_reliable),
            'fps': float(fps),
        }
        results_path = os.path.join(app.config['OUTPUT_FOLDER'], f"results_{uid}.json")
        with open(results_path, 'w') as f:
            json.dump(results_json, f)

        return jsonify({
            'status': 'done',
            'results_url': f'/outputs/{os.path.basename(results_path)}',
            'annotated_video_url': f'/outputs/{os.path.basename(out_path)}',
            'debug_png_url': f'/outputs/{os.path.basename(debug_png)}',
            'frames': frame_results,
            'scale_used_ft_per_unit': scale_med,
            'scale_reliable': bool(scale_reliable),
            'fps': float(fps),
        }), 200

    except Exception as e:
        tb = traceback.format_exc()
        print("Error in /upload:\n", tb)
        return jsonify({'status': 'error', 'message': str(e), 'traceback': tb}), 500


@app.route('/outputs/<path:filename>')
def serve_outputs(filename):
    """
    Serve files using Flask's send_file with conditional=True so that
    HTTP Range requests are handled correctly by Werkzeug.
    """
    file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    if not os.path.exists(file_path):
        return "Not found", 404

    content_type, _ = mimetypes.guess_type(file_path)
    if file_path.lower().endswith('.mp4'):
        content_type = 'video/mp4'
    if content_type is None:
        content_type = 'application/octet-stream'

    # conditional=True lets Werkzeug handle Range/206 for us
    return send_file(file_path, mimetype=content_type, conditional=True)


if __name__ == '__main__':
    # choose a safe alternate port if 5000 is busy
    app.run(host='0.0.0.0', port=5001, debug=True)
