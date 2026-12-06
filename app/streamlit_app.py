"""ForensiFace workstation (docs/DESIGN.md). Local only: no network calls, no telemetry, no uploads.

    C:/forensiface/venv/Scripts/python -m streamlit run app/streamlit_app.py   (or run_dashboard.bat)

The logic is in src/forensiface/app/; this file is the page. The frozen pipeline (selector-v1,
fusion-v1, confidence-v0) is called, never changed. Links: ?case=<ID>&screen=workstation&step=fuse.
"""

import csv
import html as escape
import json
import runpy
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from forensiface.app import analysis, enhance, evidence, report, ui
from forensiface.app.custody import CaseLog
from forensiface.app.version import software_version
from forensiface.app.watermark import AI_GENERATED, ENHANCED, export_image, stamp
from forensiface.confidence.maps import overlay
from forensiface.detect.detector import PROJECT_ROOT
from forensiface.recover import recover

DEMO_CLIP = PROJECT_ROOT / "data" / "raw" / "me_walk_half.mp4"
SCREENS = {"workstation": "Workstation", "custody": "Custody", "case": "Case", "demo": "Demo"}
DEMO_STEPS = [("1. damage", "simulator preset and seed on a copy; the clean video is not changed"),
              ("2. select", "selector-v1, best 16 frames, or abstain (then nothing more runs)"),
              ("3. baselines", "fusion-v0 and the restorers (bicubic, GFPGAN, CodeFormer) on the anchor"),
              ("4. fuse", "fusion-v1 (frozen)"),
              ("5. confidence", "confidence-v0 maps, scored against the clean frames"),
              ("output", "one comparison grid, stamped AI-GENERATED (it holds generative output), "
                         "logged in outputs/demo/custody_log.jsonl")]
GENERATIVE_HELP = ("GFPGAN and CodeFormer invent plausible facial detail. Their output can look "
                   "convincing and belong to another person. Off by default; when on, every output is "
                   "stamped: " + AI_GENERATED)

st.set_page_config(page_title="ForensiFace", layout="wide", initial_sidebar_state="collapsed")
st.markdown(ui.CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- plumbing
@st.cache_resource(show_spinner="Loading the recognition model (once per session)")
def get_embedder():
    return enhance.embedder()


@st.cache_resource(show_spinner=False)
def gpu_name() -> str:
    try:
        import torch
    except ImportError:
        return "unknown"
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"


@st.cache_data(max_entries=48, show_spinner=False)
def video_frame(path: str, source_index: int):
    capture = cv2.VideoCapture(path)
    capture.set(cv2.CAP_PROP_POS_FRAMES, source_index)
    ok, frame = capture.read()
    capture.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


@st.cache_data(show_spinner=False)
def video_info(path: str) -> tuple[int, float]:
    capture = cv2.VideoCapture(path)
    info = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), float(capture.get(cv2.CAP_PROP_FPS) or 0)
    capture.release()
    return info


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


def html(text: str, where=st) -> None:
    where.markdown(text, unsafe_allow_html=True)


def show(status: tuple[str, str, str], where=st) -> None:
    html(ui.banner(*status), where)


def section(text: str, where=st) -> None:
    html(f'<div class="ff-section">{escape.escape(text)}</div>', where)


def case() -> dict | None:
    return st.session_state.get("case")


def need_case() -> dict | None:
    if not case():
        st.info("Open a case in the Case tab first: enter a case ID and your name and add the evidence "
                "file, or reopen an existing case. Every action is then logged.")
    return case()


def log_of(c: dict) -> CaseLog:
    return CaseLog(c["log"])


def read_png(path: Path):
    from forensiface.select.pipeline import read_png as read
    return read(Path(path))


def verify(c: dict) -> None:
    """Re-hash every logged file; the check itself is logged too."""
    log = log_of(c)
    result = log.verify()
    c["integrity"], c["integrity_time"] = result, datetime.now(timezone.utc).strftime("%H:%M UTC")
    log.record("verify_integrity", parameters={"ok": result["ok"], "problems": len(result["problems"]),
                                               "files_checked": result["files_checked"]})


def start_case(c: dict) -> None:
    st.session_state.case = c
    st.query_params["case"] = c["case_id"]
    verify(c)


def open_from_url() -> None:
    wanted = st.query_params.get("case")
    if wanted and not case():
        try:
            start_case(ui.reopen(wanted))
        except (ValueError, OSError) as error:
            st.error(f"Could not reopen case {wanted!r}: {error}")


def load(c: dict) -> tuple[dict | None, dict | None, list, dict | None]:
    """(analysis summary, selection.json, frame rows, recovery report) of the case, from disk."""
    run_dir = c["work"] / "analysis"
    found = selection = recovery = None
    rows = []
    if run_dir.exists() and (run_dir / "selection.json").is_file():
        found = analysis.load_analysis(run_dir)
        selection = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
        with open(run_dir / "frame_scores.csv", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        c["analysis"], c["run_dir"] = found, run_dir
    report_file = c["work"] / "recovery" / "recovery_report.json"
    if report_file.is_file():
        recovery = json.loads(report_file.read_text(encoding="utf-8"))
    return found, selection, rows, recovery


def original_crop(c: dict):
    if "original_crop" not in c:
        c["original_crop"] = enhance.selected_crops(c["run_dir"])[0][0]
    return c["original_crop"]


# ---------------------------------------------------------------- header strip
def header(c: dict) -> None:
    kind, word = ui.integrity_word(c.get("integrity"))
    with st.container(key="header"):
        cols = st.columns([1.2, 1.9, 2.4, 0.8, 2.2, 0.9], vertical_alignment="center")
        html(f'<p class="ff-hdr">Case <b class="ff-mono">{escape.escape(c["case_id"])}</b></p>', cols[0])
        html(f'<p class="ff-hdr">Examiner <b>{escape.escape(c["examiner"])}</b></p>', cols[1])
        html(f'<p class="ff-hdr">SHA-256 <span class="ff-mono">{ui.short_hash(c["sha256"])}</span></p>',
             cols[2])
        with cols[3].popover("Copy", help="Full SHA-256 of the read-only evidence copy"):
            st.code(c["sha256"], language=None, wrap_lines=True)
        checked = f' <span class="ff-mono">{c["integrity_time"]}</span>' if c.get("integrity_time") else ""
        html(f'<p class="ff-hdr">Integrity <span class="ff-word {ui.WORD_CLASS[kind]}">{word}</span>'
             f'{checked}</p>', cols[4])
        if cols[5].button("Verify", key="verify_header",
                          help="Re-hash every logged file and check the log's hash chain."):
            verify(c)
            st.rerun()


# ---------------------------------------------------------------- workstation
def workstation() -> None:
    c = need_case()
    if not c:
        return
    found, selection, rows, recovery = load(c)
    best = ui.best_frame((selection or {}).get("selected", [])) if found and not found["abstained"] else None
    html(ui.verdict_html(found, best))
    states = ui.chain_states(c, found)
    params = ui.chain_params(c, selection, recovery)
    keys = [k for k, _ in ui.CHAIN]
    wanted = st.query_params.get("step")
    if wanted in keys and "chain_step" not in st.session_state:
        st.session_state.chain_step = wanted
    total = len(rows) or video_info(str(c["video"]))[0]
    st.session_state.setdefault("frame", best["index"] if best else 0)
    st.session_state.frame = min(st.session_state.frame, max(total - 1, 0))
    rail, centre, side = st.columns([2.2, 6.3, 3.0], gap="medium")
    with rail:
        step = chain_rail(c, states, params)
    with centre:
        viewer(step, c, found, selection, rows, recovery)
    with side:
        inspector(step, c, found, selection, rows, params)
    timeline(c, found, selection, rows)


def chain_rail(c: dict, states: dict, params: dict) -> str:
    names = dict(ui.CHAIN)
    with st.container(key="rail"):
        section("Processing chain")
        keys = [k for k, _ in ui.CHAIN]
        html(ui.rail_state_css(states))  # state word styled apart from the step name (round 3)
        step = st.radio("Processing chain", keys, key="chain_step", label_visibility="collapsed",
                        format_func=lambda k: f"{keys.index(k) + 1}. {names[k]}",
                        captions=[states[k] for k in keys])
        section(f"Parameters: {names[step]}")
        html(ui.kv_table(list(params[step].items()), ui.PARAM_HELP))
        with st.expander("Parameters of every step"):
            for key, name in ui.CHAIN:
                html(f'<div class="ff-hdr"><b>{escape.escape(name)}</b></div>'
                     + ui.kv_table(list(params[key].items()), ui.PARAM_HELP))
        if st.button("Snapshot", key="snapshot", width="stretch",
                     help="Save the chain's parameters and states as JSON in the case folder and log it."):
            path = ui.snapshot(c, params, states, log_of(c), now())
            st.success(f"Saved {path.name}")
    return step


def viewer(step: str, c: dict, found, selection, rows, recovery) -> None:
    {"ingest": view_ingest, "recover": view_recover, "detect": view_detect, "select": view_select,
     "fuse": view_fuse, "confidence": view_confidence, "report": view_report}[step](
        c, found, selection, rows, recovery)


def frame_caption(index: int, rows: list, fps: float) -> str:
    source = int(rows[index]["source_index"]) if rows else index
    return f"Frame #{index} (source {source})" + (f", t = {source / fps:.2f} s" if fps else "")


def view_ingest(c, found, selection, rows, recovery) -> None:
    section("Viewer: evidence frame (original)")
    index = st.session_state.frame
    source = int(rows[index]["source_index"]) if rows else index
    frame = video_frame(str(c.get("analysis_source", c["video"])), source)
    html(ui.tag("ORIGINAL - evidence frame, not processed", original=True))
    if frame is None:
        st.warning(f"Frame {source} cannot be read from the evidence copy.")
        return
    st.image(frame, caption=frame_caption(index, rows, video_info(str(c["video"]))[1]), width="stretch",
             alt=f"Original evidence frame {source}")


def view_recover(c, found, selection, rows, recovery) -> None:
    section("Viewer: recovery report")
    if recovery is None:
        if found:
            st.write("Skipped: the evidence decoded normally, so it was analysed directly.")
        else:
            st.write("Run this only if the video does not play, stops early, or is a raw .h264 dump. "
                     "Otherwise go to Detect/Track.")
        if st.button("Run recovery", key="run_recovery",
                     help="Works on a copy; writes recovered.h264 and a report; logs both hashes."):
            with st.spinner("Scanning for H.264 units, splitting into GOPs, decoding each GOP"):
                try:
                    recover.recover(c["video"], c["work"] / "recovery", log_of(c))
                except OSError as error:
                    st.error(f"Recovery could not run: {error}")
                    return
            st.rerun()
        return
    kind = "ok" if recovery["frames_recovered"] and not recovery["gops_undecodable"] else \
        ("warn" if recovery["frames_recovered"] else "stop")
    show((kind, f"{recovery['frames_recovered']} OF {recovery['frames_expected']} PICTURES RECOVERED",
          f"{recovery['gops_ok']} GOPs intact, {recovery['gops_partial']} partial, "
          f"{recovery['gops_undecodable']} undecodable. " + " ".join(recovery["notes"][:1])))
    if recovery.get("recovered_stream"):
        c["analysis_source"] = Path(recovery["recovered_stream"])
    st.dataframe(pd.DataFrame(recovery["gops"]), width="stretch", hide_index=True)


def view_detect(c, found, selection, rows, recovery) -> None:
    section("Viewer: original frame with the detection (annotation)")
    if not found:
        st.write("Not run. Detect/Track finds the face in every frame, tracks one identity and then "
                 "selects the best 16 frames (selector-v1). About 2 minutes for this clip length.")
        if st.button("Run detection and selection", key="run_analysis"):
            bar = st.progress(0.1, "Detecting, tracking and scoring faces in every frame")
            try:
                analysis.run_selection(c.get("analysis_source", c["video"]), c["work"] / "analysis", log_of(c))
            except analysis.AnalysisError as error:
                st.error(f"Stopped: {error}. The evidence was not changed. If the file does not play, run "
                         "Recover first.")
                return
            bar.progress(1.0, "Done")
            st.rerun()
        return
    index = st.session_state.frame
    row = rows[index]
    frame = video_frame(str(c.get("analysis_source", c["video"])), int(row["source_index"]))
    if frame is None:
        st.warning("This frame cannot be read from the evidence copy.")
        return
    box = [float(row[k]) for k in ("x1", "y1", "x2", "y2")] if row.get("x1") else None
    label = found["labels"][index]
    html(ui.tag(f"ORIGINAL FRAME + DETECTION BOX (annotation, not evidence) - {label}"))
    picture = cv2.cvtColor(ui.annotate(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), box, label), cv2.COLOR_BGR2RGB)
    st.image(picture, caption=frame_caption(index, rows, video_info(str(c["video"]))[1]), width="stretch",
             alt=f"Frame {index} with the detection box labelled {label}")


def view_select(c, found, selection, rows, recovery) -> None:
    section("Viewer: selected frame (detection on the left, selected crop on the right)")
    if not found:
        st.write("Locked: run Detect/Track first.")
        return
    if found["abstained"]:
        show(ui.verdict(found))
        return
    chosen = st.selectbox("Selected frame", ui.ranked_selection(selection["selected"]), key="selected_frame",
                          format_func=lambda s: f"rank {s['rank']}: #{s['index']}  score {s['score']:.3f}",
                          help="The kept frames sorted by score, best first. Rank 1 is the anchor for fusion.")
    left, right = st.columns(2)
    row = rows[chosen["index"]]
    frame = video_frame(str(c.get("analysis_source", c["video"])), int(row["source_index"]))
    if frame is not None:
        with left:
            html(ui.tag("ORIGINAL FRAME + DETECTION BOX (annotation)"))
            box = [float(row[k]) for k in ("x1", "y1", "x2", "y2")] if row.get("x1") else None
            st.image(cv2.cvtColor(ui.annotate(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), box, "face"),
                                  cv2.COLOR_BGR2RGB), width="stretch", alt=f"Frame {chosen['index']} with box")
    crop = c["run_dir"] / "crops" / f"frame_{chosen['index']:06d}_512.png"
    if crop.is_file():
        with right:
            html(ui.tag(ui.ORIGINAL, original=True))
            st.image(read_png(crop)[..., ::-1], width="stretch",
                     alt=f"Aligned crop of selected frame {chosen['index']}, not enhanced")
    if c.get("contact_sheet") is None and found.get("contact_sheet"):
        c["contact_sheet"] = export_image(c["work"] / "exports" / f"contact_sheet_{now()}.png",
                                          read_png(found["contact_sheet"]), log_of(c), "export_contact_sheet")
        c["exports"].append(("Selected frames", c["contact_sheet"]))
    with st.expander("All 16 selected frames (stamped contact sheet)"):
        html(ui.tag(ENHANCED))
        st.image(str(c["contact_sheet"]), width="stretch", alt="Contact sheet of the selected frames, stamped")


def view_fuse(c, found, selection, rows, recovery) -> None:
    section("Viewer: original anchor (A) against the output (B)")
    if not found or found["abstained"]:
        st.write("Locked: needs a selection with a reliable face.")
        return
    if not c.get("outputs"):
        st.write("Builds the bicubic anchor, the denoised anchor and the fusion-v1 result from the 16 "
                 "selected frames. Every image is stamped and logged.")
        generative = st.toggle("Also run generative restorers (GFPGAN, CodeFormer)", value=False,
                               help=GENERATIVE_HELP, key="generative")
        if generative:
            show(("ai", AI_GENERATED, "Generative restorers are on. Their outputs are invented detail "
                  "and are stamped as such in the images and the report."))
        if st.button("Build output", key="build_output"):
            build_output(c, generative)
            st.rerun()
        return
    if c.get("fallback") is None:
        show(("info", "FALLBACK STATUS NOT RECORDED", "These outputs were exported before the fallback "
              "status was logged. Rebuild to record it; the old files stay in the case folder."))
        if st.button("Rebuild output", key="rebuild_output"):
            build_output(c, False)
            st.rerun()
    else:
        show(ui.fallback(c["fallback"], c.get("frames_used"), (c.get("enhanced") or {}).get("frames_available")))
    a, b, z = st.columns([2.2, 2.4, 1.6])
    mode = a.segmented_control("Compare", ["A", "B", "A | B"], default="A | B", key="compare_mode",
                               help="A = damaged anchor frame (original crop); B = the chosen output.")
    titles = list(c["outputs"])
    chosen = b.selectbox("Output B", titles, index=titles.index("fusion-v1 result") if "fusion-v1 result"
                         in titles else 0, key="output_b")
    factor = z.slider("Zoom", 1.0, 4.0, 1.0, 0.5, key="zoom",
                      help="Nearest-neighbour enlargement of the centre; pixels are not smoothed.")
    ai = "(generative)" in chosen
    picture_b = stamp(ui.zoom(ui.unstamp(read_png(c["outputs"][chosen]), ai), factor, 0.5, 0.45), ai)
    picture_a = ui.zoom(original_crop(c), factor, 0.5, 0.45)
    panes = st.columns(2) if mode in (None, "A | B") else [st.container()]
    if mode in (None, "A | B", "A"):
        with panes[0]:
            html(ui.tag(ui.ORIGINAL, original=True))
            anchor = ui.best_frame(selection["selected"])
            st.image(picture_a[..., ::-1], caption=f"A: damaged anchor, frame #{anchor['index']} (rank 1), "
                     f"zoom {factor:.1f}x", width="stretch",
                     alt="The damaged anchor crop, not enhanced")
    if mode in (None, "A | B", "B"):
        with panes[-1]:
            for label in ui.image_labels(ai):
                html(label)
            st.image(picture_b[..., ::-1], caption=f"B: {chosen}, zoom {factor:.1f}x", width="stretch",
                     alt=f"{chosen}, stamped {ENHANCED}")


def build_output(c: dict, generative: bool) -> None:
    log, bar = log_of(c), st.progress(0.05, "Reading the 16 selected frames")
    crops, quality, front = enhance.selected_crops(c["run_dir"])
    bar.progress(0.25, "Aligning and fusing (fusion-v1), then checking for fallback")
    result = enhance.enhance_crops(crops, quality, front, get_embedder())
    c.update(enhanced=result, generative=generative, original_crop=crops[0], fallback=result["fallback"],
             frames_used=result["frames_used"])
    tag, params = now(), {"fallback": result["fallback"], "frames_used": result["frames_used"]}
    outputs = {"Anchor frame (bicubic)": ("anchor_bicubic", result["anchor_bicubic"], False),
               "Denoised anchor": ("denoised_anchor", result["denoised_anchor"], False),
               "fusion-v1 result": ("fusion_v1", result["fused_v1"], False)}
    if generative:
        bar.progress(0.5, "Running GFPGAN and CodeFormer")
        try:
            for name, image in enhance.restorer_outputs(crops[0]).items():
                outputs[f"{name} (generative)"] = (name, image, True)
        except (OSError, FileNotFoundError) as error:
            st.error(f"Generative restorers unavailable: {error}")
    bar.progress(0.85, "Stamping, exporting and logging every image")
    for title, (name, image, ai) in outputs.items():
        path = export_image(c["work"] / "exports" / f"{name}_{tag}.png", image, log, f"export_{name}",
                            ai=ai, parameters=params)
        c["outputs"][title] = path
        c["exports"].append((title, path))
    bar.progress(1.0, "Done")


def maps_of(c: dict) -> dict | None:
    if "maps" not in c and c.get("maps_file"):
        data = np.load(c["maps_file"])
        c["maps"] = {k: data[k] for k in data.files}
    return c.get("maps")


def view_confidence(c, found, selection, rows, recovery) -> None:
    section("Viewer: confidence (least trusted pixels)")
    if not c.get("outputs"):
        st.write("Locked: build the output (Fuse) first.")
        return
    maps = maps_of(c)
    if maps is None:
        st.write("Computes the confidence-v0 map for the fusion-v1 result. It runs the restorers on the "
                 "anchor only to measure their disagreement; their images are not shown.")
        if st.button("Compute confidence map (about 10 s)", key="compute_maps"):
            compute_maps(c)
            st.rerun()
        return
    a, b = st.columns([2, 3])
    mode = a.segmented_control("Display", ["Viridis map", "Hatched overlay"], default="Viridis map",
                               key="confidence_mode",
                               help="Viridis: value per pixel. Hatched: confidence-v0's own overlay.")
    fraction = b.slider("Share of face pixels marked inferred", 0.05, 0.50, 0.25, 0.05, key="fraction",
                        help="The least trusted share of the face. 0.25 is the confidence-v0 default.")
    c["confidence_fraction"] = fraction
    fused, inside = maps["fused"], maps["inside"].astype(bool)
    mask = enhance.inferred_at(maps["combined"], maps["support"], inside, fraction)
    left, right = st.columns(2)
    with left:
        for label in ui.image_labels(False):
            html(label)
        st.image(stamp(fused)[..., ::-1], caption="fusion-v1 result", width="stretch",
                 alt="The fusion-v1 result, stamped")
    with right:
        if mode == "Hatched overlay":
            html(ui.tag(f"{ENHANCED} - least trusted {fraction:.0%} hatched"))
            st.image(stamp(overlay(fused, mask, f"least trusted {fraction:.0%} marked inferred"))[..., ::-1],
                     width="stretch", alt=f"Overlay with the least trusted {fraction:.0%} of pixels hatched")
        else:
            html(ui.tag("MAP - not an image of the face"))
            st.image(ui.viridis_map(maps["combined"], inside), width="stretch",
                     alt="Viridis map of distrust: dark = observed, yellow = inferred")
            st.image(ui.scale_bar(), alt="Scale: dark purple observed, yellow inferred")
    if st.button("Export the hatched overlay", key="export_overlay"):
        path = export_image(c["work"] / "exports" / f"confidence_{now()}.png",
                            overlay(fused, mask, f"least trusted {fraction:.0%} marked inferred"), log_of(c),
                            "export_confidence", parameters={"inferred_fraction": fraction})
        c["exports"].append((f"Confidence overlay ({fraction:.0%} inferred)", path))
        c["confidence_exported"] = True
        st.success(f"Exported and logged {path.name}")


def compute_maps(c: dict) -> None:
    with st.spinner("Fusing again in memory and running the restorers for their disagreement"):
        crops, quality, front = enhance.selected_crops(c["run_dir"])
        enhanced = c.get("enhanced") or enhance.enhance_crops(crops, quality, front, get_embedder())
        maps = enhance.confidence_maps(enhanced, enhance.restorer_outputs(crops[0]))
    path = c["work"] / "confidence" / f"maps_{now()}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, combined=maps["combined"], support=enhanced["support"],
                        inside=enhanced["inside"], fused=enhanced["fused_v1"])
    log_of(c).record("confidence_maps", path, role="output", parameters={"map": "confidence-v0"})
    c["maps_file"] = path
    c.pop("maps", None)


def view_report(c, found, selection, rows, recovery) -> None:
    section("Report")
    st.write("Writes an HTML report with the case details, every hash, methods and versions, parameters, "
             "results, statements and known limitations, then logs it. " + report.SENTENCE)
    enhanced = c.get("enhanced")
    results = {"abstained": (found or {}).get("abstained", False),
               "verdict": (found or {}).get("verdict", "not run"), "stats": (found or {}).get("stats", {}),
               "best_frame": (ui.best_text(ui.best_frame(selection["selected"]))
                              if found and not found["abstained"] and selection.get("selected") else None),
               "generative": c.get("generative", False),
               "fallback": enhanced["fallback"] if enhanced else c.get("fallback"),
               "confidence_fraction": c.get("confidence_fraction") if maps_of(c) is not None else None}
    if st.button("Write HTML report", key="export_report"):
        with st.spinner("Writing and logging the report"):
            c["report"] = report.build_report(c, log_of(c), results, c["exports"], c["work"] / "reports")
    if c.get("report") and Path(c["report"]).is_file():
        html(f'<p class="ff-hdr">Last report <span class="ff-mono">{escape.escape(Path(c["report"]).name)}'
             f'</span></p>')
        st.download_button("Download the report", Path(c["report"]).read_bytes(), Path(c["report"]).name,
                           "text/html", key="download_report")
    st.caption("No PDF library is installed: open the HTML report and print it to PDF.")


# ---------------------------------------------------------------- inspector and timeline
QUALITY = ("score", "sharpness", "det_score", "frontalness", "corruption")


def step_metrics(step: str, c: dict, found, rows) -> list[tuple[str, object]]:
    """Measured values for the inspector (the parameters are in the rail)."""
    frames, fps = video_info(str(c["video"]))
    if step == "ingest":
        size = Path(c["video"]).stat().st_size / 2**20 if Path(c["video"]).is_file() else 0
        return [("size", f"{size:.1f} MB"), ("frames", frames), ("fps", f"{fps:.2f}"),
                ("duration", f"{frames / fps:.1f} s" if fps else "-")]
    if step == "recover":
        report_file = c["work"] / "recovery" / "recovery_report.json"
        if not report_file.is_file():
            return [("status", "not run")]
        r = json.loads(report_file.read_text(encoding="utf-8"))
        return [("pictures", f"{r['frames_recovered']} of {r['frames_expected']}"), ("gops_ok", r["gops_ok"]),
                ("gops_partial", r["gops_partial"]), ("gops_undecodable", r["gops_undecodable"])]
    if step == "fuse":
        reasons = c.get("fallback")
        return [("outputs", len(c.get("outputs", {}))), ("frames_used", c.get("frames_used", "-")),
                ("fell back", "-" if reasons is None else ("yes" if reasons else "no"))]
    if step == "confidence" and maps_of(c) is not None:
        maps = maps_of(c)
        inside = maps["inside"].astype(bool)
        high = float((maps["combined"][inside] >= 0.5).mean()) if inside.any() else 0
        return [("face pixels", int(inside.sum())), ("map >= 0.5", f"{high:.0%}"),
                ("map file", Path(c["maps_file"]).name if c.get("maps_file") else "in memory")]
    if step == "report":
        return [("exports", len(c.get("exports", []))), ("log entries", len(log_of(c).entries())),
                ("last report", Path(c["report"]).name if c.get("report") else "none")]
    return []


def inspector(step: str, c: dict, found, selection, rows, params: dict) -> None:
    section(f"Inspector: {dict(ui.CHAIN)[step]}")
    metrics = step_metrics(step, c, found, rows)
    if metrics:
        html(ui.kv_table(metrics))
    if step == "detect" and rows:
        row = rows[st.session_state.frame]
        html(ui.kv_table([("frame", st.session_state.frame), ("label", found["labels"][st.session_state.frame]),
                          ("det_score", f"{float(row['det_score'] or 0):.3f}" if row.get("det_score") else "-"),
                          ("sharpness", f"{float(row['sharpness']):.3f}" if row.get("sharpness") else "-"),
                          ("rejected", row.get("rejected_reason") or "-")]))
    if step == "select" and found and not found["abstained"]:
        table = [{"rank": s["rank"], "frame": i, "score": round(float(s["score"]), 3),
                  **{q: round(float(rows[i][q]), 3) for q in QUALITY if rows[i].get(q)}}
                 for s in ui.ranked_selection(selection["selected"]) for i in [s["index"]]]
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch", height=280)
        st.caption("Kept frames by rank (score high to low). Per-frame quality (0 to 1, higher is better; corruption lower is better).")
    if step == "detect" and found:
        html(ui.kv_table(list(found["counts"].items())))
    with st.expander("Assistant note"):
        st.write(ui.ASSISTANT[step])
        st.caption("The assistant explains; it never decides or identifies.")
    section("Examiner notes and tags")
    notes = ui.notes_for(log_of(c).entries(), step)
    for note in notes[-5:]:
        html(f'<div class="ff-hdr"><span class="ff-mono">{escape.escape(note["time"])}</span> '
             f'<b>{escape.escape(note.get("tag", ""))}</b> {escape.escape(note.get("note", ""))}</div>')
    with st.form(f"note_{step}", clear_on_submit=True, border=False):
        label = st.selectbox("Tag", ["of interest", "needs review", "do not rely on", "other"], key=f"tag_{step}")
        text = st.text_input("Note", key=f"note_text_{step}",
                             help="Stored in the custody log with this step and the current frame.")
        if st.form_submit_button("Add note") and text.strip():
            log_of(c).record("examiner_note", parameters={"step": step, "frame": st.session_state.frame,
                                                          "tag": label, "note": text.strip()})
            st.rerun()


def jump() -> None:
    choice = st.session_state.get("jump_to")
    if choice is not None:
        st.session_state.frame = choice


def timeline(c: dict, found, selection, rows) -> None:
    section("Face presence timeline")
    if not found:
        st.caption("Appears after Detect/Track has run.")
        return
    labels = found["labels"]
    selected = [s["index"] for s in (selection or {}).get("selected", [])]
    fps = video_info(str(c["video"]))[1]
    st.image(ui.timeline_image(labels, selected, fps, 1400, st.session_state.frame), width="stretch",
             alt="Face presence per frame; " + ", ".join(f"{k}: {v}" for k, v in found["counts"].items()))
    st.caption(ui.TIMELINE_LEGEND + " Axis: frame / seconds.")
    a, b = st.columns([5, 2])
    a.slider("Frame", 0, max(len(labels) - 1, 0), key="frame",
             help="Moves the viewer (Ingest and Detect/Track) and the white line on the timeline.")
    if selected:
        b.selectbox("Jump to a selected frame", selected, index=None, key="jump_to", on_change=jump,
                    placeholder="frame #", format_func=lambda i: f"#{i}")


# ---------------------------------------------------------------- other screens
def custody_screen() -> None:
    c = need_case()
    if not c:
        return
    a, b = st.columns([1, 3], vertical_alignment="center")
    if a.button("Verify integrity", key="verify_main", width="stretch",
                help="Re-hash every file in the log and check the log's hash chain."):
        verify(c)
    with b:
        show(ui.integrity(c.get("integrity")))
    result = c.get("integrity")
    if result and result["problems"]:
        section("Mismatches")
        html(ui.ledger_html([{"problem": p} for p in result["problems"]], ("problem",)))
    if result:
        st.caption(f"Checked {c.get('integrity_time', '')}. Log head hash (keep it elsewhere: it shows "
                   f"lines cut from the end): {result['head']}")
    rows = ui.custody_rows(log_of(c).entries())
    section(f"Custody ledger: {len(rows)} entries, append-only")
    f1, f2, f3, f4, f5 = st.columns([2, 2, 3, 1.6, 1])
    steps = f1.multiselect("Step", sorted({r["step"] for r in rows}), key="f_steps")
    roles = f2.multiselect("Role", sorted({r["role"] for r in rows}), key="f_roles")
    text = f3.text_input("Search", key="f_text", help="Matches any column: part of a file name, hash or step.")
    column = f4.selectbox("Sort by", ["seq", "time (UTC)", "step", "role", "file"], key="f_sort")
    descending = f5.toggle("Desc", key="f_desc")
    shown = ui.sort_rows(ui.filter_rows(rows, steps, roles, text), column, descending)
    with st.container(key="ledger"):
        html(ui.ledger_html(shown, ("seq", "time (UTC)", "step", "role", "file", "sha256", "parameters")))
    st.caption(f"{len(shown)} of {len(rows)} entries shown.")


def case_screen() -> None:
    c = case()
    if c:
        left, right = st.columns([3, 2], gap="large")
        with left:
            section("Open case")
            html(ui.kv_table([("case", c["case_id"]), ("examiner", c["examiner"]),
                              ("notes", c.get("notes") or "-"), ("evidence copy", c["video"]),
                              ("sha256", c["sha256"])]))
            st.caption("To open or reopen another case, close this one first. Work on this case is in the "
                       "Workstation tab.")
            if st.button("Close case (all files are kept)", key="close_case"):
                st.session_state.clear()
                st.query_params.clear()
                st.rerun()
        with right:  # round 3: the screen was one short table above a large empty area
            section("Processing chain")
            states = ui.chain_states(c, load(c)[0])
            html(ui.kv_table([(f"{n}. {name}", states[key]) for n, (key, name) in enumerate(ui.CHAIN, 1)]))
            section(f"Exports: {len(c['exports'])}")
            html(ui.ledger_html([{"output": t, "file": Path(p).name} for t, p in c["exports"][-6:]],
                                ("output", "file")) if c["exports"] else "<p>None yet.</p>")
        section("Latest custody entries (all of them are in the Custody tab)")
        html(ui.ledger_html(ui.custody_rows(log_of(c).entries())[-6:],
                            ("seq", "time (UTC)", "step", "role", "file")))
        return
    section("New case")
    left, right = st.columns(2)
    case_id = left.text_input("Case ID", help="Letters, digits, '_', '-' and '.', up to 64 characters. "
                                              "Used as the folder name.")
    examiner = right.text_input("Examiner name", help="Recorded in the custody log and the report.")
    if case_id and not evidence.CASE_ID.match(case_id):
        left.error("Use letters, digits, '_', '-' or '.', starting with a letter or digit.")
    notes = st.text_area("Notes", help="Source, request and context, for the report.", height=80)
    upload = st.file_uploader("Evidence video", type=["mp4", "avi", "mov", "mkv", "m4v", "h264", "264"],
                              help="Copied into evidence/<case>/ as a read-only file and hashed. Nothing "
                                   "leaves this computer.")
    ready = bool(case_id and evidence.CASE_ID.match(case_id) and examiner and upload)
    if st.button("Open case and store evidence", disabled=not ready, key="open_case"):
        with st.spinner("Copying and hashing the evidence"):
            try:
                made = evidence.ingest_bytes(upload.getvalue(), upload.name, case_id, examiner, notes)
            except FileExistsError:
                st.error(f"Case {case_id} already holds {upload.name}. Evidence is never overwritten: "
                         "reopen the case below or use a new case ID.")
                return
            except (ValueError, OSError) as error:
                st.error(f"Could not open the case: {error}")
                return
        _, work = evidence.case_dirs(case_id)
        start_case({"case_id": case_id, "examiner": examiner, "notes": notes, "video": made["path"],
                    "sha256": made["sha256"], "work": work, "log": made["log"], "exports": [], "outputs": {}})
        st.rerun()
    if not ready:
        st.caption("Enter the case ID and your name and add the evidence file to continue.")
    cases = ui.list_cases()
    if cases:
        section("Reopen a case")
        a, b = st.columns([3, 1], vertical_alignment="bottom")
        chosen = a.selectbox("Existing cases", cases, index=None, placeholder="case ID", key="reopen_choice")
        if b.button("Reopen", key="reopen", disabled=chosen is None):
            try:
                start_case(ui.reopen(chosen))
                st.rerun()
            except (ValueError, OSError) as error:
                st.error(f"Could not reopen {chosen}: {error}")


def demo_screen() -> None:
    section("Demo (training only, not casework)")
    st.write("Damages a CLEAN video with the simulator, runs the whole chain and shows the clean face for "
             "comparison. Results go to outputs/demo/ with their own custody log.")
    upload = st.file_uploader("Clean video (empty: the development clip me_walk_half.mp4)",
                              type=["mp4", "avi", "mov"], key="demo_upload")
    left, right = st.columns(2)
    preset = left.selectbox("Damage preset", ["medium", "severe"], help="Noise, blur, blocks, cracks and "
                            "dropped frames at two strengths.")
    seed = right.number_input("Seed", 0, 10**6, 42, help="Same seed, same damage.")
    run_clicked = False
    if not upload and not DEMO_CLIP.is_file():
        st.info("Add a clean video to start.")
    else:
        run_clicked = st.button("Run demo (a few minutes)", key="run_demo")
    left, right = st.columns([3, 2], gap="large")  # round 3: say what runs instead of empty space
    with left:
        section("What the demo runs")
        html(ui.kv_table(DEMO_STEPS))
    with right:
        demo_root = PROJECT_ROOT / "outputs" / "demo"
        runs = sorted((p.name for p in demo_root.glob("*") if p.is_dir()), reverse=True) \
            if demo_root.is_dir() else []
        section(f"Earlier demo runs: {len(runs)}")
        html(ui.ledger_html([{"folder (outputs/demo/)": r} for r in runs[:8]], ("folder (outputs/demo/)",))
             if runs else "<p>None yet.</p>")
    if run_clicked:
        demo = PROJECT_ROOT / "outputs" / "demo"
        demo.mkdir(parents=True, exist_ok=True)
        video = DEMO_CLIP
        if upload:
            video = demo / f"upload_{now()}_{Path(upload.name).name}"
            video.write_bytes(upload.getvalue())
        out = demo / f"{video.stem}_{preset}_{seed}"
        bar = st.progress(0.05, "Damaging, selecting, restoring, fusing and scoring, one step at a time")
        try:
            excluded = runpy.run_path(str(PROJECT_ROOT / "scripts" / "final_test.py"))["final_test"](
                [video], ["demo"], out, presets=[preset], seeds=[int(seed)])
        except Exception as error:  # a failed step names itself in the message
            st.error(f"The demo stopped: {error}")
            return
        bar.progress(1.0, "Done")
        if excluded:
            show(("stop", "INSUFFICIENT EVIDENCE", "The selector abstained on this damaged clip."))
            return
        grid = out / "v1" / f"demo_{preset}_seed{int(seed)}" / "comparison_grid.png"
        shown = export_image(demo / f"grid_{now()}.png", read_png(grid), CaseLog(demo / "custody_log.jsonl"),
                             "export_demo_grid", ai=True)
        for label in ui.image_labels(True):
            html(label)
        st.image(str(shown), caption="Damaged anchor, restorers and fusion, then the clean reference",
                 width="stretch", alt="Comparison grid of the demo run with the clean reference")


def sidebar() -> None:
    side = st.sidebar
    side.markdown("**Local only.** Offline, no telemetry, nothing uploaded.")
    version = software_version()
    side.text(f"Commit {version['commit'][:10]}\nTags {', '.join(version['tags']) or '-'}\n"
              f"Frozen {', '.join(version['frozen'])}\nGPU {gpu_name()}")
    side.caption(report.SENTENCE)


# ---------------------------------------------------------------- page
open_from_url()
if case():
    header(case())
requested = SCREENS.get(st.query_params.get("screen", ""), "Workstation")
for tab, page in zip(st.tabs(list(SCREENS.values()), default=requested),
                     (workstation, custody_screen, case_screen, demo_screen)):
    with tab:
        page()
sidebar()
