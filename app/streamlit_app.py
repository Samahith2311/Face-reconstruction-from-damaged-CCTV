"""Forensic face-enhancement dashboard. Local only: no network calls, no telemetry, no uploads.

    C:/forensiface/venv/Scripts/python -m streamlit run app/streamlit_app.py   (or run_dashboard.bat)

The logic is in src/forensiface/app/; this file is the page. The frozen pipeline (selector-v1,
fusion-v1, confidence-v0) is called, never changed. Deep links: ?case=<ID>&step=<analysis|...>.
"""

import json
import runpy
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from forensiface.app import analysis, enhance, evidence, report, ui
from forensiface.app.custody import CaseLog
from forensiface.app.version import software_version
from forensiface.app.watermark import AI_GENERATED, ENHANCED, export_image, stamp
from forensiface.detect.detector import PROJECT_ROOT
from forensiface.recover import recover

DEMO_CLIP = PROJECT_ROOT / "data" / "raw" / "me_walk_half.mp4"
GENERATIVE_HELP = ("GFPGAN and CodeFormer invent plausible facial detail. Their output can look "
                   "convincing and belong to another person. Off by default; when on, every output "
                   "is stamped: " + AI_GENERATED)

st.set_page_config(page_title="ForensiFace", layout="wide", initial_sidebar_state="expanded")
st.markdown(ui.CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the recognition model (once per session)...")
def get_embedder():
    return enhance.embedder()


@st.cache_resource(show_spinner=False)
def gpu_name() -> str:
    try:
        import torch
    except ImportError:
        return "unknown"
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


def html(text: str, where=st) -> None:
    where.markdown(text, unsafe_allow_html=True)


def show(status: tuple[str, str, str], where=st) -> None:
    html(ui.banner(*status), where)


def case() -> dict | None:
    return st.session_state.get("case")


def need_case() -> dict | None:
    if not case():
        st.info("Open a case in the Case tab first. Nothing here runs without a case, so every "
                "action lands in a custody log.")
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
    c["integrity"], c["integrity_time"] = result, datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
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


def reopen_selected() -> None:
    chosen = st.session_state.get("reopen_choice")
    if chosen:
        try:
            start_case(ui.reopen(chosen))
        except (ValueError, OSError) as error:
            st.session_state.reopen_error = str(error)


# ---------------------------------------------------------------- sidebar
def sidebar(current: str | None) -> None:
    side = st.sidebar
    side.markdown("### ForensiFace")
    side.markdown("**Local only.** Offline, no telemetry, nothing uploaded.")
    c = case()
    if c:
        side.caption("Case")
        side.text(f"{c['case_id']}  (examiner: {c['examiner']})")
        side.caption(f"Evidence SHA-256 {ui.short_hash(c['sha256'])} (full value, copyable):")
        side.code(c["sha256"], language=None, wrap_lines=True)
        show(ui.integrity(c.get("integrity")), side)
        if c.get("integrity_time"):
            side.caption(f"Last checked {c['integrity_time']}")
        if side.button("Verify integrity now", key="verify_side", width="stretch",
                       help="Re-hash every file in the custody log and check the log's hash chain."):
            verify(c)
            st.rerun()
    else:
        side.caption("No case open.")
        cases = ui.list_cases()
        if cases:
            side.selectbox("Reopen an existing case", cases, index=None, key="reopen_choice",
                           placeholder="Choose a case", on_change=reopen_selected,
                           help="Reads the case's custody log; nothing is changed except that the "
                                "integrity check is logged.")
        if st.session_state.get("reopen_error"):
            side.error(st.session_state.pop("reopen_error"))
    side.caption("Workflow")
    html(ui.stepper_html(ui.step_states(c), current), side)
    with side.expander("System"):
        version = software_version()
        st.text(f"Commit {version['commit'][:10]}\nTags {', '.join(version['tags']) or '-'}")
        st.text("Frozen: " + ", ".join(version["frozen"]))
        st.text(f"GPU: {gpu_name()}")
    side.caption(report.SENTENCE)


def first_run_help() -> None:
    with st.expander("How this works (first run)", expanded=not case()):
        st.markdown(
            "1. **Case**: enter a case ID and your name, upload the evidence. It is copied read-only "
            "into `evidence/<case>/` and hashed; the original is only read.\n"
            "2. **Recover** (only for damaged files): rebuilds what can be decoded.\n"
            "3. **Analysis**: finds and scores faces; says RELIABLE FACE FOUND or INSUFFICIENT "
            "EVIDENCE.\n"
            "4. **Evidence output**: bicubic anchor, denoised anchor and multi-frame fusion. "
            "Generative restorers stay off unless you turn them on.\n"
            "5. **Confidence**: marks the pixels the system trusts least.\n"
            "6. **Custody**: every action is logged; *Verify integrity* re-hashes every file.\n"
            "7. **Report**: an HTML report with hashes, methods, limitations.\n\n"
            f"Every image marked **{ENHANCED}** is processed output, not evidence. "
            f"**{report.SENTENCE}**")


# ---------------------------------------------------------------- tabs
def tab_case() -> None:
    c = case()
    if c:
        show(("ok", f"CASE {c['case_id']} OPEN", "The evidence copy is read-only; the original was "
              "only read. Its hash is in the sidebar and in the custody log."))
        st.text(f"Examiner: {c['examiner']}\nNotes: {c.get('notes') or '-'}\nEvidence copy: {c['video']}")
        st.caption("SHA-256 of the evidence copy")
        st.code(c["sha256"], language=None, wrap_lines=True)
        if st.button("Close case (all files are kept)", key="close_case"):
            del st.session_state["case"]
            st.query_params.clear()
            st.rerun()
        return
    st.subheader("Open a case")
    left, right = st.columns(2)
    case_id = left.text_input("Case ID", help="Letters, digits, '_', '-' and '.', up to 64 characters. "
                                              "Used as the folder name.")
    examiner = right.text_input("Examiner name", help="Recorded in the custody log and the report.")
    if case_id and not evidence.CASE_ID.match(case_id):
        left.error("Use letters, digits, '_', '-' or '.', starting with a letter or digit.")
    notes = st.text_area("Notes", help="Free text for the report (source, request, context).")
    upload = st.file_uploader("Evidence video", type=["mp4", "avi", "mov", "mkv", "m4v", "h264", "264"],
                              help="Copied into evidence/<case>/ as a read-only file and hashed. "
                                   "Nothing leaves this computer.")
    ready = bool(case_id and evidence.CASE_ID.match(case_id) and examiner and upload)
    if st.button("Open case and store evidence", disabled=not ready, type="primary"):
        with st.spinner("Copying the evidence and hashing it..."):
            try:
                made = evidence.ingest_bytes(upload.getvalue(), upload.name, case_id, examiner, notes)
            except FileExistsError:
                st.error(f"Case {case_id} already holds a file called {upload.name}. Evidence is never "
                         "overwritten: reopen the case from the sidebar or pick a new case ID.")
                return
            except (ValueError, OSError) as error:
                st.error(f"Could not open the case: {error}")
                return
        _, work = evidence.case_dirs(case_id)
        start_case({"case_id": case_id, "examiner": examiner, "notes": notes, "video": made["path"],
                    "sha256": made["sha256"], "work": work, "log": made["log"], "exports": [],
                    "outputs": {}})
        st.rerun()
    if not ready:
        st.caption("Fill in the case ID, your name and the evidence file to continue.")


def tab_recover() -> None:
    c = need_case()
    if not c:
        return
    st.write("Only for damaged recordings (lost tail, destroyed header or index, flipped or missing "
             "bytes). Finds the H.264 data, cuts it into GOPs, decodes each on its own and skips the "
             "ones that cannot be decoded. Works on a copy; the evidence file is only read.")
    out = c["work"] / "recovery"
    if not out.exists():
        st.caption("No recovery run yet. Skip this step if the video plays normally.")
        if st.button("Run recovery", key="run_recovery", help="Writes recovered.h264 and a report; both "
                     "hashes go to the custody log."):
            bar = st.progress(0.1, "Copying the file and scanning for H.264 units...")
            try:
                recover.recover(c["video"], out, log_of(c))
            except OSError as error:
                st.error(f"Recovery could not run: {error}")
                return
            bar.progress(1.0, "Recovery finished")
            st.rerun()
        return
    found = json.loads((out / "recovery_report.json").read_text(encoding="utf-8"))
    if not found["frames_recovered"]:
        show(("stop", "NOTHING RECOVERED", " ".join(found["notes"][:1])))
    else:
        kind = "ok" if found["gops_partial"] == found["gops_undecodable"] == 0 else "warn"
        show((kind, f"RECOVERED {found['frames_recovered']} OF {found['frames_expected']} PICTURES",
              f"{found['gops_ok']} intact, {found['gops_partial']} partial and "
              f"{found['gops_undecodable']} undecodable GOPs. The Analysis tab uses the recovered stream."))
        c["analysis_source"] = Path(found["recovered_stream"])
    cols = st.columns(4)
    cols[0].metric("Format", found["format"])
    cols[1].metric("SPS / PPS found", f"{'yes' if found['sps_found'] else 'no'} / "
                                      f"{'yes' if found['pps_found'] else 'no'}")
    cols[2].metric("GOPs", len(found["gops"]))
    cols[3].metric("Bytes outside GOPs", f"{found['bytes_outside_gops']:,}")
    for note in found["notes"]:
        st.caption(note)
    st.dataframe(pd.DataFrame(found["gops"]), width="stretch", hide_index=True)


def tab_analysis() -> None:
    c = need_case()
    if not c:
        return
    run_dir = c["work"] / "analysis"
    if not run_dir.exists():
        st.write("Runs the frozen selector (selector-v1, default settings, K = 16): finds the face in "
                 "every frame, rejects false faces, scores quality and keeps the best 16 frames.")
        if c.get("analysis_source"):
            st.caption("Input: the recovered stream from the Recover tab.")
        st.caption("Not run yet. A 720p clip takes a few minutes.")
        if st.button("Run analysis", key="run_analysis", type="primary"):
            bar = st.progress(0.1, "Stage 1 of 2: detecting, tracking and scoring faces in every frame...")
            try:
                analysis.run_selection(c.get("analysis_source", c["video"]), run_dir, log_of(c))
            except analysis.AnalysisError as error:
                st.error(f"The analysis stopped: {error}. The evidence was not changed; check that the "
                         "file is a video (or run Recover first).")
                return
            bar.progress(1.0, "Stage 2 of 2: done")
            st.rerun()
        return
    found = analysis.load_analysis(run_dir)
    c["analysis"], c["run_dir"] = found, run_dir
    show(ui.verdict(found))
    stats, counts = found["stats"], found["counts"]
    cols = st.columns(4)
    cols[0].metric("Frames", stats["frames_total"])
    cols[1].metric("With a face", counts["face"])
    cols[2].metric("Rejected false faces", counts["rejected false face"],
                   help="Detections that did not match the tracked person (identity, landmarks, motion).")
    cols[3].metric("Selected", stats["selected"])
    st.markdown("**Face timeline** (left = start of the video)")
    st.image(analysis.timeline_image(found["labels"]), width="stretch",
             alt="Timeline of the video, one colour per frame: " +
                 ", ".join(f"{k}: {v} frames" for k, v in counts.items()))
    st.caption("Legend: green = face, grey = no face, orange = rejected false face, red = abstained. "
               "Counts: " + ", ".join(f"{k} {v}" for k, v in counts.items()) + ".")
    with st.expander("Detection details"):
        st.json(stats)
    if found["abstained"]:
        return
    if found["contact_sheet"] and not c.get("contact_sheet"):
        c["contact_sheet"] = export_image(
            c["work"] / "exports" / f"contact_sheet_{now()}.png", read_png(found["contact_sheet"]),
            log_of(c), "export_contact_sheet")
        c["exports"].append(("Selected frames", c["contact_sheet"]))
    if c.get("contact_sheet"):
        st.markdown("**Selected frames**")
        html(ui.tag(ENHANCED))
        st.image(str(c["contact_sheet"]), width="stretch",
                 alt="Contact sheet of the 16 selected frames, cropped from the evidence and stamped")


def original_crop(c: dict):
    if "original_crop" not in c:
        c["original_crop"] = enhance.selected_crops(c["run_dir"])[0][0]
    return c["original_crop"]


def enhanced_view(title: str, path: Path, column) -> None:
    with column:
        for label in ui.image_labels("(generative)" in title):
            html(label)
        st.image(str(path), caption=title, width="stretch",
                 alt=f"{title}, stamped {ENHANCED}")


def tab_output() -> None:
    c = need_case()
    if not c:
        return
    if not c.get("analysis"):
        st.info("Run the analysis first: the evidence output is built from its selected frames.")
        return
    if c["analysis"]["abstained"]:
        show(ui.verdict(c["analysis"]))
        return
    generative = st.toggle("Generative restorers (GFPGAN, CodeFormer)", value=False, help=GENERATIVE_HELP)
    if generative:
        show(("ai", AI_GENERATED, "You turned on generative restorers. Their outputs are invented "
              "detail, stamped as such in the images and in the report."))
    if st.button("Build evidence output", key="build_output", type="primary",
                 help="Bicubic anchor, denoised anchor and fusion-v1 from the selected frames."):
        log, bar = log_of(c), st.progress(0.05, "Stage 1 of 4: reading the selected frames...")
        crops, quality, front = enhance.selected_crops(c["run_dir"])
        bar.progress(0.25, "Stage 2 of 4: fusing frames (fusion-v1) and checking for fallback...")
        result = enhance.enhance_crops(crops, quality, front, get_embedder())
        c["enhanced"], c["generative"], c["original_crop"] = result, generative, crops[0]
        c["fallback"] = result["fallback"]
        tag, params = now(), {"fallback": result["fallback"], "frames_used": result["frames_used"]}
        outputs = {"Anchor frame (bicubic)": ("anchor_bicubic", result["anchor_bicubic"], False),
                   "Denoised anchor": ("denoised_anchor", result["denoised_anchor"], False),
                   "fusion-v1 result": ("fusion_v1", result["fused_v1"], False)}
        if generative:
            bar.progress(0.5, "Stage 3 of 4: running the generative restorers...")
            try:
                for name, image in enhance.restorer_outputs(crops[0]).items():
                    outputs[f"{name} (generative)"] = (name, image, True)
            except (OSError, FileNotFoundError) as error:
                st.error(f"Generative restorers unavailable: {error}")
        bar.progress(0.8, "Stage 4 of 4: stamping and exporting every image...")
        c["outputs"] = {}
        for title, (name, image, ai) in outputs.items():
            path = export_image(c["work"] / "exports" / f"{name}_{tag}.png", image, log,
                                f"export_{name}", ai=ai, parameters=params)
            c["outputs"][title] = path
            c["exports"].append((title, path))
        bar.progress(1.0, "Done")
    if not c.get("outputs"):
        st.caption("Nothing built yet.")
        return
    e = c.get("enhanced")
    show(ui.fallback(c.get("fallback"), e and e["frames_used"], e and e["frames_available"]))
    view = st.segmented_control("View", ["Side by side", "Original only", "Enhanced only"],
                                default="Side by side", key="view",
                                help="Compare the damaged anchor frame with one enhanced output.")
    chosen = st.selectbox("Enhanced output to compare", list(c["outputs"]), key="compare_with",
                          index=min(2, len(c["outputs"]) - 1))
    left, right = st.columns(2) if view == "Side by side" else (st.container(), st.container())
    if view in ("Side by side", "Original only", None):
        with left:
            html(ui.tag(ui.ORIGINAL, original=True))
            st.image(original_crop(c)[..., ::-1], caption="Damaged anchor frame (selected frame 1)",
                     width="stretch", alt="The damaged anchor frame as cropped from the evidence")
    if view in ("Side by side", "Enhanced only", None):
        enhanced_view(chosen, c["outputs"][chosen], right)
    with st.expander("All outputs"):
        for column, (title, path) in zip(st.columns(len(c["outputs"])), c["outputs"].items()):
            enhanced_view(title, path, column)


def tab_confidence() -> None:
    c = need_case()
    if not c:
        return
    if not c.get("enhanced"):
        st.info("Build the evidence output in this session first: the map is computed from it.")
        return
    st.write("Marks the pixels the system trusts least, from frame support, fusion spread and restorer "
             "disagreement (confidence-v0). The restorers run only to measure disagreement; their "
             "images are not shown unless you enable them. A weak hint, not a certificate.")
    if "maps" not in c:
        try:
            with st.spinner("Running the restorers to measure disagreement..."):
                restored = enhance.restorer_outputs(original_crop(c))
                c["maps"] = enhance.confidence_maps(c["enhanced"], restored)
        except (OSError, FileNotFoundError, ValueError) as error:
            st.error(f"The confidence map is unavailable: {error}")
            return
    fraction = st.slider("Share of face pixels marked inferred", 0.05, 0.50, 0.25, 0.05,
                         help="The least trusted share of the face is marked. 25% is the "
                              "confidence-v0 default.")
    image = enhance.confidence_overlay(c["enhanced"]["fused_v1"], c["enhanced"], c["maps"], fraction)
    c["confidence_fraction"] = fraction
    left, right = st.columns([3, 2])
    with left:
        html(ui.tag(ENHANCED))
        st.image(stamp(image)[..., ::-1], width="stretch",
                 alt=f"fusion-v1 output with the least trusted {fraction:.0%} of face pixels greyed and hatched")
    with right:
        st.markdown("**Legend**\n\n- **Observed**: original colour, no hatching.\n"
                    "- **Inferred**: grey with white diagonal hatching (least trusted pixels).\n\n"
                    "The legend is also printed inside the image.")
        if st.button("Export this overlay", key="export_overlay"):
            path = export_image(c["work"] / "exports" / f"confidence_{now()}.png", image, log_of(c),
                                "export_confidence", parameters={"inferred_fraction": fraction})
            c["exports"].append((f"Confidence overlay ({fraction:.0%} inferred)", path))
            c["confidence_exported"] = True
            st.success(f"Exported and logged: {path.name}")


def tab_demo() -> None:
    st.write("Training and demonstration only, not casework: damage a CLEAN video with the simulator, "
             "run the whole pipeline and compare with the clean face.")
    upload = st.file_uploader("Clean video (or leave empty to use the development clip)",
                              type=["mp4", "avi", "mov"], key="demo_upload")
    left, right = st.columns(2)
    preset = left.selectbox("Damage preset", ["medium", "severe"],
                            help="How strongly the simulator damages the video (noise, blur, blocks, "
                                 "cracks, dropped frames).")
    seed = right.number_input("Seed", 0, 10**6, 42, help="Same seed, same damage.")
    if not upload and not DEMO_CLIP.is_file():
        st.info("Upload a clean video to start.")
        return
    if st.button("Run demo (a few minutes)", key="run_demo"):
        demo = PROJECT_ROOT / "outputs" / "demo"
        demo.mkdir(parents=True, exist_ok=True)
        video = DEMO_CLIP
        if upload:
            video = demo / f"upload_{now()}_{Path(upload.name).name}"
            video.write_bytes(upload.getvalue())
        out = demo / f"{video.stem}_{preset}_{seed}"
        bar = st.progress(0.05, "Damaging, selecting, restoring, fusing and scoring (one step at a time)...")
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


def tab_custody() -> None:
    c = need_case()
    if not c:
        return
    if st.button("Verify integrity", key="verify_main", type="primary", width="stretch",
                 help="Re-hash every file in the log and check the log's hash chain."):
        verify(c)
    show(ui.integrity(c.get("integrity")))
    result = c.get("integrity")
    if result and result["problems"]:
        st.markdown("**Mismatches**")
        st.dataframe(pd.DataFrame({"problem": result["problems"]}), width="stretch",
                     hide_index=True)
    if result:
        st.caption(f"Last checked {c.get('integrity_time', '')}. Log head hash (keep it elsewhere to "
                   f"detect lines cut from the end): {result['head']}")
    rows = ui.custody_rows(log_of(c).entries())
    st.markdown(f"**Custody log** ({len(rows)} entries, append-only)")
    a, b, t = st.columns([2, 2, 3])
    steps = a.multiselect("Step", sorted({r["step"] for r in rows}), help="Show only these steps.")
    roles = b.multiselect("Role", sorted({r["role"] for r in rows}), help="input, output, export, ...")
    text = t.text_input("Search", help="Matches any column, e.g. part of a file name or hash.")
    shown = ui.filter_rows(rows, steps, roles, text)
    st.dataframe(pd.DataFrame(shown), width="stretch", hide_index=True,
                 column_config={"sha256": st.column_config.TextColumn("sha256", width="large"),
                                "path": st.column_config.TextColumn("path", width="large")})
    st.caption(f"{len(shown)} of {len(rows)} entries shown.")


def tab_report() -> None:
    c = need_case()
    if not c:
        return
    show(("info", "REPORT", f"Includes case details, every hash, methods and versions, parameters, "
          f"results, statements and known limitations. {report.SENTENCE}"))
    found, enhanced = c.get("analysis") or {}, c.get("enhanced")
    results = {"abstained": found.get("abstained", False), "verdict": found.get("verdict", "not run"),
               "stats": found.get("stats", {}), "generative": c.get("generative", False),
               "fallback": enhanced["fallback"] if enhanced else c.get("fallback"),
               "confidence_fraction": c.get("confidence_fraction") if c.get("maps") else None}
    if st.button("Export HTML report", key="export_report", type="primary"):
        with st.spinner("Writing the report and logging it..."):
            c["report"] = report.build_report(c, log_of(c), results, c["exports"], c["work"] / "reports")
        st.success(f"Written and logged: {c['report']}")
    if c.get("report") and Path(c["report"]).is_file():
        st.download_button("Download the report", Path(c["report"]).read_bytes(),
                           Path(c["report"]).name, "text/html")
    st.caption("PDF: not available (no PDF library is installed). Open the HTML report and print it to "
               "PDF from the browser.")


# ---------------------------------------------------------------- page
open_from_url()
requested = st.query_params.get("step")
st.title("ForensiFace")
st.caption("Evidence enhancement with chain of custody. " + report.SENTENCE)
first_run_help()
labels = [name for _, name in ui.STEPS]
pages = (tab_case, tab_recover, tab_analysis, tab_output, tab_confidence, tab_demo, tab_custody,
         tab_report)
for tab, page in zip(st.tabs(labels, default=dict(ui.STEPS).get(requested)), pages):
    with tab:
        page()
sidebar(requested)  # last, so the main page shows first; its status reflects this run's actions
