"""Forensic face-enhancement dashboard. Local only: no network calls, no telemetry, no uploads.

    streamlit run app/streamlit_app.py

The logic is in src/forensiface/app/; this file is the page. The frozen pipeline (selector-v1,
fusion-v1, confidence-v0) is called, never changed.
"""

import json
import runpy
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from forensiface.app import analysis, enhance, evidence, report
from forensiface.app.custody import CaseLog
from forensiface.app.version import software_version
from forensiface.app.watermark import AI_GENERATED, export_image, stamp
from forensiface.detect.detector import PROJECT_ROOT
from forensiface.recover import recover

DEMO_CLIP = PROJECT_ROOT / "data" / "raw" / "me_walk_half.mp4"
GENERATIVE_WARNING = ("Generative restorers invent plausible detail. The result can look convincing "
                      "and belong to another person. Every output is stamped: " + AI_GENERATED)

st.set_page_config(page_title="ForensiFace", layout="wide")


@st.cache_resource(show_spinner="Loading the recognition model (once)...")
def get_embedder():
    return enhance.embedder()


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")


def case() -> dict | None:
    return st.session_state.get("case")


def need_case() -> dict | None:
    if not case():
        st.info("Open a case in the Case tab first.")
    return case()


def log_of(c: dict) -> CaseLog:
    return CaseLog(c["log"])


def read_png(path: Path):
    from forensiface.select.pipeline import read_png as read
    return read(Path(path))


def tab_case() -> None:
    st.subheader("Case")
    c = case()
    if c:
        st.success(f"Case {c['case_id']} is open. Evidence: {c['video']} (SHA-256 {c['sha256']}). "
                   "The copy is read-only; the original was only read.")
        return
    case_id = st.text_input("Case ID", help="letters, digits, '_', '-', '.'")
    examiner = st.text_input("Examiner name")
    notes = st.text_area("Notes")
    upload = st.file_uploader("Evidence video", type=["mp4", "avi", "mov", "mkv", "m4v", "h264", "264"])
    st.caption("The video is copied into evidence/<case>/ as a read-only file and hashed. Nothing "
               "leaves this computer.")
    if st.button("Open case and store evidence", disabled=not (case_id and examiner and upload)):
        try:
            made = evidence.ingest_bytes(upload.getvalue(), upload.name, case_id, examiner, notes)
        except (ValueError, OSError) as error:
            st.error(f"Could not open the case: {error}")
            return
        _, work = evidence.case_dirs(case_id)
        st.session_state.case = {
            "case_id": case_id, "examiner": examiner, "notes": notes, "video": made["path"],
            "sha256": made["sha256"], "work": work, "log": made["log"], "exports": []}
        st.rerun()


def tab_recover() -> None:
    c = need_case()
    if not c:
        return
    st.write("For a damaged recording (lost tail, destroyed header or index, flipped or missing "
             "bytes): find the H.264 data, cut it into GOPs, decode each on its own and skip the "
             "ones that cannot be decoded. Works on a copy; the evidence file is only read. Upload "
             "the damaged file as the evidence in the Case tab (.h264 or .mp4).")
    out = c["work"] / "recovery"
    if not out.exists():
        if st.button("Run recovery"):
            with st.spinner("Scanning, splitting into GOPs and decoding each one..."):
                try:
                    recovered = recover.recover(c["video"], out, log_of(c))
                except OSError as error:
                    st.error(f"Recovery failed: {error}")
                    return
            st.rerun()
        return
    found = json.loads((out / "recovery_report.json").read_text(encoding="utf-8"))
    if not found["frames_recovered"]:
        st.error("NOTHING RECOVERED. " + " ".join(found["notes"][:1]))
    else:
        st.success(f"Recovered {found['frames_recovered']} of {found['frames_expected']} pictures in "
                   f"{found['gops_ok']} intact and {found['gops_partial']} partial GOPs "
                   f"({found['gops_undecodable']} undecodable).")
        c["analysis_source"] = Path(found["recovered_stream"])
    st.write(f"Format: {found['format']}. SPS found: {found['sps_found']}, PPS found: "
             f"{found['pps_found']}. Bytes outside any GOP: {found['bytes_outside_gops']}.")
    for note in found["notes"]:
        st.caption(note)
    st.dataframe(pd.DataFrame(found["gops"]))
    st.caption("The recovered stream is used by the Analysis tab.")


def tab_analysis() -> None:
    c = need_case()
    if not c:
        return
    run_dir = c["work"] / "analysis"
    if not run_dir.exists():
        st.write("Runs the frozen selector (selector-v1, default settings, K=16). A 720p clip takes "
                 "a few minutes." + (" Input: the recovered stream." if c.get("analysis_source")
                                     else ""))
        if st.button("Run analysis"):
            bar = st.progress(0.05, "Finding faces, scoring frames, selecting the best 16...")
            try:
                analysis.run_selection(c.get("analysis_source", c["video"]), run_dir, log_of(c))
            except analysis.AnalysisError as error:
                st.error(str(error))
                return
            bar.progress(1.0, "Done")
            st.rerun()
        return
    found = analysis.load_analysis(run_dir)
    c["analysis"], c["run_dir"] = found, run_dir
    if found["abstained"]:
        st.error(f"## {analysis.INSUFFICIENT}")
        st.write("The system abstained. No face image is shown or produced for this case.")
    else:
        st.success(found["verdict"])
    st.image(analysis.timeline_image(found["labels"]), use_container_width=True)
    st.caption("green: face | gray: no face | orange: rejected false face | red: abstained. "
               f"Counts: {found['counts']}")
    st.json(found["stats"])
    if found["contact_sheet"] and not c.get("contact_sheet"):
        c["contact_sheet"] = export_image(
            c["work"] / "exports" / f"contact_sheet_{now()}.png", read_png(found["contact_sheet"]),
            log_of(c), "export_contact_sheet")
        c["exports"].append(("Selected frames", c["contact_sheet"]))
    if c.get("contact_sheet"):
        st.image(str(c["contact_sheet"]), caption="Selected frames (damaged originals, stamped)")


def tab_output() -> None:
    c = need_case()
    if not c:
        return
    if not c.get("analysis"):
        st.info("Run the analysis first.")
        return
    if c["analysis"]["abstained"]:
        st.error(analysis.INSUFFICIENT)
        return
    generative = st.checkbox("Enable generative restorers (GFPGAN, CodeFormer)", value=False)
    if generative:
        st.warning(GENERATIVE_WARNING)
    if st.button("Build evidence output"):
        log, bar = log_of(c), st.progress(0.0, "Reading the selected frames...")
        crops, quality, front = enhance.selected_crops(c["run_dir"])
        bar.progress(0.2, "Fusing frames (fusion-v1)...")
        result = enhance.enhance_crops(crops, quality, front, get_embedder())
        c["enhanced"], c["generative"] = result, generative
        tag, params = now(), {"fallback": result["fallback"], "frames_used": result["frames_used"]}
        outputs = {"Anchor frame (bicubic)": ("anchor_bicubic", result["anchor_bicubic"], False),
                   "Denoised anchor": ("denoised_anchor", result["denoised_anchor"], False),
                   "fusion-v1 result": ("fusion_v1", result["fused_v1"], False)}
        if generative:
            bar.progress(0.5, "Running the generative restorers...")
            try:
                for name, image in enhance.restorer_outputs(crops[0]).items():
                    outputs[f"{name} (generative)"] = (name, image, True)
            except (OSError, FileNotFoundError) as error:
                st.error(f"Generative restorers unavailable: {error}")
        c["outputs"] = {}
        for title, (name, image, ai) in outputs.items():
            path = export_image(c["work"] / "exports" / f"{name}_{tag}.png", image, log,
                                f"export_{name}", ai=ai, parameters=params)
            c["outputs"][title] = path
            c["exports"].append((title, path))
        bar.progress(1.0, "Done")
    if c.get("outputs"):
        e = c["enhanced"]
        if e["fallback"]:
            st.warning("fusion-v1 FELL BACK to the single anchor frame ("
                       + ", ".join(e["fallback"]) + "). The result is a bicubic enlargement of one "
                       "damaged frame.")
        else:
            st.success(f"fusion-v1 combined {e['frames_used']} of {e['frames_available']} frames.")
        for column, (title, path) in zip(st.columns(len(c["outputs"])), c["outputs"].items()):
            with column:
                st.image(str(path), caption=title)


def tab_confidence() -> None:
    c = need_case()
    if not c:
        return
    if not c.get("enhanced"):
        st.info("Build the evidence output first.")
        return
    st.write("Low-confidence pixels are desaturated and hatched. The map combines frame support, "
             "fusion spread and restorer disagreement (confidence-v0). The restorers run only to "
             "measure disagreement; their images are not shown unless you enable them.")
    if "maps" not in c:
        try:
            with st.spinner("Running the restorers for the disagreement map..."):
                restored = enhance.restorer_outputs(enhance.selected_crops(c["run_dir"])[0][0])
                c["maps"] = enhance.confidence_maps(c["enhanced"], restored)
        except (OSError, FileNotFoundError, ValueError) as error:
            st.error(f"Confidence map unavailable: {error}")
            return
    fraction = st.slider("Share of face pixels marked inferred", 0.05, 0.50, 0.25, 0.05)
    image = enhance.confidence_overlay(c["enhanced"]["fused_v1"], c["enhanced"], c["maps"], fraction)
    c["confidence_fraction"] = fraction
    st.image(stamp(image)[..., ::-1], caption="observed / inferred")
    if st.button("Export this overlay"):
        path = export_image(c["work"] / "exports" / f"confidence_{now()}.png", image, log_of(c),
                            "export_confidence", parameters={"inferred_fraction": fraction})
        c["exports"].append((f"Confidence overlay ({fraction:.0%} inferred)", path))
        st.success(f"Exported {path.name}")


def tab_demo() -> None:
    st.write("Take a CLEAN video, damage it with the simulator, and run the whole pipeline. The clean "
             "face is shown for comparison. This is a research demo, not casework.")
    upload = st.file_uploader("Clean video (or use the development clip)", type=["mp4", "avi", "mov"])
    preset = st.selectbox("Damage preset", ["medium", "severe"])
    seed = st.number_input("Seed", 0, 10**6, 42)
    if not upload and not DEMO_CLIP.is_file():
        st.info("Upload a clean video.")
        return
    if st.button("Run demo (a few minutes)"):
        demo = PROJECT_ROOT / "outputs" / "demo"
        demo.mkdir(parents=True, exist_ok=True)
        video = DEMO_CLIP
        if upload:
            video = demo / f"upload_{now()}_{Path(upload.name).name}"
            video.write_bytes(upload.getvalue())
        out = demo / f"{video.stem}_{preset}_{seed}"
        bar = st.progress(0.05, "Damaging the video, selecting, fusing, scoring (one step at a time)...")
        try:
            excluded = runpy.run_path(str(PROJECT_ROOT / "scripts" / "final_test.py"))["final_test"](
                [video], ["demo"], out, presets=[preset], seeds=[int(seed)])
        except Exception as error:  # a failed step names itself in the message
            st.error(f"The demo failed: {error}")
            return
        bar.progress(1.0, "Done")
        if excluded:
            st.error(analysis.INSUFFICIENT + " (the selector abstained on this damaged clip)")
            return
        grid = out / "v1" / f"demo_{preset}_seed{int(seed)}" / "comparison_grid.png"
        log = CaseLog(demo / "custody_log.jsonl")
        shown = export_image(demo / f"grid_{now()}.png", read_png(grid), log, "export_demo_grid",
                             ai=True)
        st.image(str(shown), caption="Left to right: damaged anchor, restorers and fusion, then the "
                                     "clean reference")
        st.warning(GENERATIVE_WARNING)


def tab_custody() -> None:
    c = need_case()
    if not c:
        return
    log = log_of(c)
    st.dataframe(pd.DataFrame([{"seq": e["seq"], "time (UTC)": e["timestamp"], "step": e["step"],
                                "file": e["file"], "sha256": e["sha256"],
                                "commit": e["software"]["commit"][:10],
                                "parameters": str(e["parameters"])} for e in log.entries()]))
    if st.button("Verify integrity"):
        result = log.verify()
        if result["ok"]:
            st.success(f"OK: {result['entries']} entries, {result['files_checked']} files re-hashed, "
                       f"all match. Log head hash {result['head']}")
        else:
            st.error("INTEGRITY CHECK FAILED")
            for problem in result["problems"]:
                st.write(problem)


def tab_report() -> None:
    c = need_case()
    if not c:
        return
    found, enhanced = c.get("analysis") or {}, c.get("enhanced")
    results = {"abstained": found.get("abstained", False), "verdict": found.get("verdict", "not run"),
               "stats": found.get("stats", {}), "generative": c.get("generative", False),
               "fallback": enhanced["fallback"] if enhanced else None,
               "confidence_fraction": c.get("confidence_fraction") if c.get("maps") else None}
    if st.button("Export HTML report"):
        c["report"] = report.build_report(c, log_of(c), results, c["exports"], c["work"] / "reports")
        st.success(f"Written {c['report']}")
    if c.get("report"):
        st.download_button("Download the report", Path(c["report"]).read_bytes(),
                           Path(c["report"]).name, "text/html")
    st.caption("PDF: not available (no PDF library is installed). Print the HTML report to PDF "
               "from the browser. " + report.SENTENCE)


def sidebar() -> None:
    version = software_version()
    st.sidebar.markdown("**Local only.** No network, no telemetry, nothing uploaded.")
    st.sidebar.write(f"Commit `{version['commit'][:10]}` tags {version['tags'] or '-'}")
    st.sidebar.write("Frozen: " + ", ".join(version["frozen"]))
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"
    except ImportError:
        gpu = "unknown"
    st.sidebar.write(f"GPU: {gpu}")
    st.sidebar.caption(report.SENTENCE)


sidebar()
st.title("ForensiFace: evidence enhancement with chain of custody")
for tab, page in zip(st.tabs(["Case", "Recover", "Analysis", "Evidence output", "Confidence", "Demo",
                              "Custody", "Report"]),
                     (tab_case, tab_recover, tab_analysis, tab_output, tab_confidence, tab_demo,
                      tab_custody, tab_report)):
    with tab:
        page()
