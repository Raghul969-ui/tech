from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path

import httpx
import numpy as np
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
API_URL = os.getenv("PULMOSCOPE_API_URL", "http://127.0.0.1:8000")
audio_seek = components.declare_component("pulmoscope_audio_seek", path=str(ROOT / "pulmoscope" / "components" / "audio_seek"))

st.set_page_config(page_title="PulmoScope | ICBHI Research", page_icon="🫁", layout="wide")
st.markdown("""
<style>
:root{--navy:#073a66;--cyan:#00a7c8;--ink:#172b45;--muted:#63758a;--line:#dce7f2}
.stApp{background:#f6f9fc;color:var(--ink)} [data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line)}
[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);padding:14px;border-radius:12px}
.block-container{padding-top:1.6rem;max-width:1450px}
.pulmo-kicker{font-size:12px;letter-spacing:.1em;color:var(--cyan);font-weight:700;text-transform:uppercase}
h1,h2,h3{color:var(--navy)}
</style>
""", unsafe_allow_html=True)

PAGES = ["Analyzer", "ICBHI Dataset", "Data Preprocessing", "Feature Engineering", "ML Pipeline",
         "Respiratory Classification", "Audio Fault Classification", "Model Comparison",
         "Asthma-related Respiratory Analysis", "Reports"]


def api_get(path: str, **kwargs):
    try:
        response = httpx.get(API_URL + path, timeout=120, **kwargs)
        response.raise_for_status()
        return response.json(), None
    except Exception as exc:
        return None, str(exc)


def api_post(path: str, **kwargs):
    try:
        response = httpx.post(API_URL + path, timeout=180, **kwargs)
        response.raise_for_status()
        return response.json(), None
    except Exception as exc:
        return None, str(exc)


def section_title(kicker: str, title: str, description: str):
    st.markdown(f'<div class="pulmo-kicker">{kicker}</div><h1>{title}</h1><p>{description}</p>', unsafe_allow_html=True)


def dataset_state():
    return api_get("/api/dataset")


def load_recordings(annotated_only: bool = False) -> tuple[list[dict], str | None]:
    records, error = api_get("/api/dataset/recordings", params={"annotated_only": str(annotated_only).lower()})
    return records or [], error


def recording_picker(records: list[dict], key: str, annotated_only: bool = False) -> dict | None:
    if not records:
        return None
    labels = [f"Patient {item['patient_id']} · {Path(item['path']).name} · "
              f"{item['cycle_count']} annotated cycles" for item in records]
    index = st.selectbox("Select an actual ICBHI recording", range(len(records)),
                         format_func=lambda i: labels[i], key=key)
    selected = records[index]
    if annotated_only and selected.get("cycle_count", 0) == 0:
        st.warning("This recording has no validated respiratory-cycle annotation.")
    return selected


def cycle_picker(recording: dict, key: str) -> tuple[int | None, dict | None]:
    full, error = api_get(f"/api/dataset/recordings/{recording['recording_id']}")
    if error or not full:
        if error: st.error(error)
        return None, None
    cycles = full.get("cycles", [])
    if not cycles:
        st.info("No validated TXT respiratory cycle labels are available for this recording.")
        return None, None
    options = list(range(len(cycles)))
    index = st.selectbox("Annotated respiratory cycle", options,
        format_func=lambda i: f"Cycle {i + 1}: {cycles[i]['start_s']:.2f}–{cycles[i]['end_s']:.2f} s · {cycles[i]['label']}",
        key=key)
    return index, cycles[index]


def audio_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, np.asarray(samples, dtype=np.float32), sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def audio_uri(samples: np.ndarray, sample_rate: int) -> str:
    encoded = base64.b64encode(audio_wav_bytes(samples, sample_rate)).decode("ascii")
    return f"data:audio/wav;base64,{encoded}"


def render_analyzer():
    section_title("ICBHI AUDIO ANALYZER", "Respiratory Sound Analyzer", "Select recordings only from the imported ICBHI WAV/TXT ZIP. Every waveform, spectrum, and spectrogram is calculated from those samples.")
    records, error = load_recordings()
    if error: st.error(f"Dataset API unavailable: {error}"); return
    if not records: st.info("Import the ICBHI 2017 dataset ZIP on the Dataset page to enable analysis."); return
    recording = recording_picker(records, "analyzer_recording")
    if not recording: return
    low, high = st.slider("Offline zero-phase Butterworth band-pass (Hz)", 100, 2000, (100, 2000), 25)
    with st.spinner("Calculating FFT, STFT, Mel, MFCC, waveform, and signal-quality measurements from the selected WAV…"):
        analysis, error = api_post("/api/audio/analysis", json={"recording_id": recording["recording_id"],
                                                                  "low_hz": low, "high_hz": high})
    if error: st.error(error); return
    c1,c2,c3,c4,c5=st.columns(5)
    c1.metric("Patient",recording["patient_id"]); c2.metric("Source rate",f"{analysis['source_sample_rate']:,} Hz")
    c3.metric("Duration",f"{analysis['duration_s']:.2f} s"); c4.metric("Peak",f"{analysis['peak_amplitude']:.4f}")
    c5.metric("Signal quality","PASS" if analysis["quality"]["ok"] else "REVIEW")
    if analysis["quality"]["reasons"]: st.warning("Quality flags: "+", ".join(analysis["quality"]["reasons"]))
    cycles=analysis["cycles"]
    audio_response=httpx.get(f"{API_URL}/api/dataset/recordings/{recording['recording_id']}/audio",timeout=120)
    if audio_response.is_success:
        original,sr=sf.read(io.BytesIO(audio_response.content),dtype="float32",always_2d=True)
        mono=original.mean(axis=1).astype(np.float32)
        st.markdown("#### Original waveform · click waveform to seek")
        audio_seek(audio_url=audio_uri(mono,sr),waveform=analysis["waveform"],duration=analysis["duration_s"],
                   cycles=[{"start":c["start_s"],"end":c["end_s"],"label":c["label"]} for c in cycles],
                   title=Path(recording["path"]).name,sync_channel=f"icbhi-{recording['recording_id']}",
                   key=f"original-{recording['recording_id']}",default={"position":0,"playing":False})
        filtered_wav=base64.b64decode(analysis["filtered_audio_wav_base64"])
        filtered,filtered_sr=sf.read(io.BytesIO(filtered_wav),dtype="float32")
        st.markdown(f"#### Filtered {low}–{high} Hz waveform · offline zero-phase")
        audio_seek(audio_url=audio_uri(filtered,filtered_sr),waveform=analysis["filtered_waveform"],
                   duration=analysis["duration_s"],cycles=[{"start":c["start_s"],"end":c["end_s"],"label":c["label"]} for c in cycles],
                   title=f"Filtered {low}–{high} Hz",sync_channel=f"icbhi-{recording['recording_id']}",
                   key=f"filtered-{recording['recording_id']}",default={"position":0,"playing":False})
    tabs=st.tabs(["Original waveform","Filtered waveform","FFT","STFT 0–2.5 kHz","Mel spectrogram","MFCC heatmap","Annotations"])
    with tabs[0]:
        fig=go.Figure(go.Scattergl(x=analysis["waveform_time_s"],y=analysis["waveform"],mode="lines",line={"color":"#00a7c8","width":1}))
        for cycle in cycles: fig.add_vrect(x0=cycle["start_s"],x1=cycle["end_s"],fillcolor="rgba(0,167,200,.12)",line_width=0)
        fig.update_layout(height=300,xaxis_title="Time (s)",yaxis_title="Amplitude",template="plotly_white")
        st.plotly_chart(fig,width="stretch")
    with tabs[1]:
        fig=go.Figure(go.Scattergl(y=analysis["filtered_waveform"],mode="lines",line={"color":"#073a66","width":1}))
        fig.update_layout(height=300,xaxis_title="Sample bin",yaxis_title="Filtered amplitude",template="plotly_white")
        st.plotly_chart(fig,width="stretch")
    with tabs[2]:
        fig=go.Figure(go.Scattergl(x=analysis["fft_frequencies"],y=analysis["fft_amplitude"],mode="lines",line={"color":"#073a66"}))
        fig.update_layout(height=350,xaxis_title="Frequency (Hz)",yaxis_title="FFT magnitude",template="plotly_white")
        st.plotly_chart(fig,width="stretch")
    with tabs[3]:
        fig=go.Figure(go.Heatmap(x=analysis["spectrogram_times"],y=analysis["spectrogram_frequencies"],z=analysis["spectrogram_db"],colorscale="Viridis",colorbar={"title":"dB"}))
        fig.update_layout(height=420,xaxis_title="Time (s)",yaxis_title="Frequency (Hz)",template="plotly_white")
        st.plotly_chart(fig,width="stretch")
    with tabs[4]:
        fig=go.Figure(go.Heatmap(z=analysis["mel_db"],y=analysis["mel_frequencies"],colorscale="Viridis"))
        fig.update_layout(height=400,xaxis_title="Frame",yaxis_title="Mel frequency (Hz)",template="plotly_white")
        st.plotly_chart(fig,width="stretch")
    with tabs[5]:
        fig=go.Figure(go.Heatmap(z=analysis["mfcc"],colorscale="RdBu_r"))
        fig.update_layout(height=400,xaxis_title="Frame",yaxis_title="MFCC coefficient",template="plotly_white")
        st.plotly_chart(fig,width="stretch")
    with tabs[6]:
        if cycles: st.dataframe(cycles,width="stretch")
        else: st.info("This WAV has no matching valid annotation TXT file.")


def render_dataset():
    section_title("LOCAL DATASET", "ICBHI 2017 Dataset", "Local ZIP import is the only dataset acquisition method. No remote audio is downloaded.")
    archives,error=api_get("/api/dataset/archives")
    if error: st.error(error); archives=[]
    if archives:
        labels=[f"{item['name']} · {item['size_bytes']/1024**2:.1f} MiB · {item['relative_path']}" for item in archives]
        choice=st.selectbox("ZIP already present under the project data/datasets directory",range(len(archives)),format_func=lambda i:labels[i])
        if st.button("Import selected local ZIP",type="primary"):
            with st.spinner("Safely staging, validating and importing local ZIP…"):
                result,error=api_post("/api/dataset/import-local",json={"archive_id":archives[choice]["archive_id"]})
            if error: st.error(error)
            else: st.success("Dataset ZIP imported and validated."); st.json(result)
    else:
        st.info("No dataset ZIP was found under project data/, datasets/, or dataset/. Upload the authorized ICBHI archive.")
    uploaded=st.file_uploader("Import ICBHI 2017 ZIP",type=["zip"],key="icbhi_zip")
    if uploaded and st.button("Upload, validate and import ZIP",type="primary",key="upload_dataset_zip"):
        uploaded.seek(0)
        with st.spinner("Streaming ZIP to disk, checking archive limits and validating WAV/TXT pairs…"):
            result,error=api_post("/api/dataset/import",files={"file":(uploaded.name,uploaded,"application/zip")})
        if error: st.error(error)
        else: st.success("Dataset ZIP imported."); st.json(result)
    report,error=dataset_state()
    if error: st.error(error); return
    if report.get("available") and st.button("Force revalidate local WAV/TXT files"):
        report,error=api_post("/api/dataset/validate",json={})
        if error: st.error(error); return
        st.success("Full file decode, pair, duplicate, annotation and fingerprint checks completed.")
    if not report.get("available"): st.warning(report.get("message")); return
    a,b,c,d=st.columns(4); a.metric("WAV recordings",report["recordings"]); b.metric("Patients",report["patients"])
    c.metric("Annotated cycles",report["cycles"]); d.metric("Dataset hours",f"{report['total_duration_hours']:.2f}")
    st.caption(f"Dataset SHA-256 fingerprint: {report['dataset_fingerprint']}")
    st.write(f"Annotation TXT files: {report['annotation_files']} · Missing annotations: {len(report['missing_annotations'])} · unmatched TXT: {len(report['unmatched_annotations'])} · duplicate WAV stems: {len(report['duplicate_wav_stems'])} · duplicate audio content groups: {len(report['duplicate_audio_content'])}")
    if report.get("official_split_counts"):
        splits = report["official_split_counts"]
        st.caption(f"Published recording split · {splits.get('train', 0)} train · {splits.get('test', 0)} test")
        if report.get("official_patient_overlap"):
            st.caption("Patients present on both lists are held out in full for respiratory evaluation.")
    counts=report["class_counts"]
    fig=go.Figure(go.Bar(x=list(counts),y=list(counts.values()),marker_color="#00A7C8"))
    fig.update_layout(height=300,xaxis_title="Actual annotation class",yaxis_title="Cycle count",template="plotly_white")
    st.plotly_chart(fig,width="stretch")
    if report["errors"]: st.error("Invalid recordings"); st.dataframe(report["errors"])
    if report["missing_annotations"]: st.warning("Some WAV files have no same-basename TXT annotation."); st.dataframe(report["missing_annotations"])
    if report["unmatched_annotations"]: st.caption("TXT files without same-basename WAV (dataset metadata may also be present):"); st.dataframe(report["unmatched_annotations"])
    if st.button("Generate dataset manifest JSON"):
        manifest,error=api_post("/api/dataset/manifest")
        if error: st.error(error)
        else: st.download_button("Download manifest",json.dumps(manifest,indent=2),"icbhi-manifest.json","application/json")
    st.dataframe([{k:r[k] for k in ("patient_id","diagnosis","official_split","recording_location","acquisition_mode","equipment_type","sample_rate","duration_s","recording_id")} for r in report["recording_manifest"]],width="stretch")


def render_preprocessing():
    section_title("SIGNAL PREPROCESSING", "Data Preprocessing", "Run configurable resampling and offline zero-phase band-pass filtering on actual imported WAV samples.")
    records,error=load_recordings()
    if error: st.error(error); return
    recording=recording_picker(records,"preprocessing_recording")
    if not recording:return
    cycle_index=None
    if recording["cycle_count"]:
        full,error=api_get(f"/api/dataset/recordings/{recording['recording_id']}")
        if full:
            opts=[None]+list(range(len(full["cycles"]))); cycle_index=st.selectbox("Segment",opts,
                format_func=lambda i:"Full recording" if i is None else f"Cycle {i+1} · {full['cycles'][i]['label']}",key="preprocess_cycle")
    target=st.selectbox("Analysis sample rate",[8000,16000,22050,32000],index=1)
    low,high=st.slider("Butterworth passband (Hz)",100,2000,(100,2000),25)
    if st.button("Preprocess selected WAV"):
        result,error=api_post("/api/preprocessing/run",json={"recording_id":recording["recording_id"],"cycle_index":cycle_index,
            "target_sample_rate":target,"low_hz":low,"high_hz":high})
        if error: st.error(error)
        else:
            st.json({k:v for k,v in result.items() if "base64" not in k and k not in {"waveform","filtered_waveform"}})
            st.audio(base64.b64decode(result["original_audio_wav_base64"]))
            st.audio(base64.b64decode(result["filtered_audio_wav_base64"]))
            f=go.Figure(); f.add_trace(go.Scatter(y=result["waveform"],name="actual input")); f.add_trace(go.Scatter(y=result["filtered_waveform"],name="filtered"))
            f.update_layout(height=300,template="plotly_white",xaxis_title="Sample bin",yaxis_title="Amplitude")
            st.plotly_chart(f,width="stretch")


def render_features():
    section_title("REPRODUCIBLE FEATURES", "Feature Engineering", "Respiratory descriptors are extracted after the documented lung-sound filter. Acquisition-fault descriptors are extracted independently from raw, unfiltered samples.")
    records,error=load_recordings(annotated_only=True)
    if error: st.error(error); return
    recording=recording_picker(records,"feature_recording",True)
    if not recording:return
    cycle_index,cycle=cycle_picker(recording,"feature_cycle")
    if cycle_index is not None and st.button("Extract/cache features for this actual annotated cycle"):
        result,error=api_post("/api/features/extract",json={"recording_id":recording["recording_id"],"cycle_index":cycle_index})
        if error: st.error(error)
        else:
            st.success(f"Respiratory target: {result['respiratory_label']} · patient {result['patient_id']}")
            st.caption(result["fault_features_source"])
            left,right=st.columns(2)
            with left: st.markdown("**Respiratory feature summaries**"); st.dataframe([{"feature": k, "value": v} for k,v in result["respiratory_features"].items()],width="stretch")
            with right: st.markdown("**Independent raw audio-fault features**"); st.dataframe([{"feature": k, "value": v} for k,v in result["fault_features"].items()],width="stretch")


def render_pipeline():
    section_title("TRAINING WORKBENCH", "ML Pipeline", "Train on annotated cycles grouped by patient. The worker saves progress, errors, outputs and metrics.")
    dataset,error=dataset_state()
    if error: st.error(error); return
    if not dataset.get("available") or not dataset.get("cycles"):
        st.warning("Import an ICBHI WAV/TXT ZIP with respiratory-cycle annotations before training."); return
    st.caption(f"{dataset['recordings']} WAVs · {dataset['patients']} patients · {dataset['cycles']} annotated cycles · fingerprint {dataset['dataset_fingerprint'][:16]}…")
    pipeline=st.radio("Pipeline",["Respiratory classification","Controlled audio-fault classification"],horizontal=True)
    with st.form("train_pipeline"):
        models=[]; selected_groups=[]; val_fraction=.2; cv=3; logistic=1.0; svm=2.0; depth=12
        if pipeline=="Respiratory classification":
            st.caption("Models that Windows cannot load are listed in the run results. The test patients stay separate during model selection.")
            models=st.multiselect("Models",["DummyClassifier","LogisticRegression","SVM_RBF","RandomForest","XGBoost"],
                                  default=["DummyClassifier","LogisticRegression","SVM_RBF","RandomForest","XGBoost"])
            selected_groups=st.multiselect("Feature groups",["MFCC","Delta MFCC","Acoustic summaries","Frequency-band energy","Mel summary","Duration"],
                default=["MFCC","Delta MFCC","Acoustic summaries","Frequency-band energy","Mel summary","Duration"])
            logistic=st.number_input("Logistic C",.01,100.0,1.0,.1)
            svm=st.number_input("RBF SVM C",.01,100.0,2.0,.1)
            depth=st.selectbox("Random Forest depth candidate",[8,12,20,32],index=1)
            val_fraction=st.slider("Validation patient fraction",.1,.35,.2,.05)
        cv=st.slider("Grouped CV folds",2,5,3)
        start=st.form_submit_button("Start real training job",type="primary")
    if start:
        payload={"pipeline":"respiratory" if pipeline=="Respiratory classification" else "audio_fault","cv_folds":cv}
        if payload["pipeline"]=="respiratory":
            payload.update({"models":models,"selected_groups":selected_groups,"validation_fraction":val_fraction,
                            "hyperparameters":{"logistic_c":logistic,"svm_c":svm,"rf_max_depth":depth}})
        result,error=api_post("/api/training/jobs",json=payload)
        if error: st.error(error)
        else: st.session_state["active_ml_job"]=result["job_id"]; st.success(f"Persisted worker job {result['job_id']}")
    job_id=st.session_state.get("active_ml_job")
    if job_id:
        job,error=api_get(f"/api/training/jobs/{job_id}")
        if error: st.error(error)
        elif job:
            st.markdown(f"**{job['status'].upper()}** · {job.get('message')}")
            if job["status"] in {"running","queued"}: st.progress(float(job["progress"]),text="Worker-reported progress")
            if job.get("logs"): st.code(job["logs"],language="json")
            if job["status"]=="failed": st.error(job.get("error"))
            if job.get("result"):
                st.success("Training and independent test evaluation completed.")
                st.json(job["result"])
                artifact=job["result"].get("artifact")
                if artifact:
                    response=httpx.get(f"{API_URL}/api/models/{job['result']['run_id']}/download",timeout=120)
                    if response.is_success: st.download_button("Download trained pipeline artifact",response.content,
                        file_name=Path(artifact).name,mime="application/octet-stream")
    jobs,error=api_get("/api/training/jobs")
    if jobs: st.dataframe([{k:j.get(k) for k in ("id","status","progress","message","created")} for j in jobs],width="stretch")


def render_respiratory():
    section_title("RESPIRATORY INFERENCE", "Respiratory Classification", "Select a real annotated cycle and run the registered patient-wise model. No manual audio uploads or fallback labels.")
    records,error=load_recordings(annotated_only=True)
    if error: st.error(error); return
    recording=recording_picker(records,"classification_recording",True)
    if not recording:return
    cycle_index,cycle=cycle_picker(recording,"classification_cycle")
    if cycle_index is not None:
        st.info(f"Ground truth annotation: {cycle['label']} (crackles={cycle['crackles']}, wheezes={cycle['wheezes']})")
        if st.button("Run registered respiratory model",type="primary"):
            result,error=api_post("/api/respiratory/predict",json={"recording_id":recording["recording_id"],"cycle_index":cycle_index})
            if error: st.error(error)
            elif result["respiratory_prediction"] is None: st.warning(result.get("message",result["status"])); st.json(result)
            else: st.success(f"Model output: {result['respiratory_prediction']}"); st.json(result)


def render_faults():
    section_title("CONTROLLED AUDIO FAULTS", "Audio Fault Classification", "Fault examples are generated only from imported annotated ICBHI cycles. Labels describe simulated audio corruption, not physical machine faults.")
    dataset,error=dataset_state()
    if error: st.error(error); return
    if not dataset.get("available") or not dataset.get("cycles"):
        st.warning("Import annotated ICBHI WAV/TXT data to generate audio fault samples."); return
    st.markdown("The fault dataset preserves patient ID, recording ID, original respiratory label, fault label, severity, transformation parameters, and separate original/transformed paths. Raw features are calculated before any preprocessing.")
    models,error=api_get("/api/models",params={"pipeline":"audio_fault"})
    if models:
        st.write("Registered fault models")
        st.dataframe([{"Run": m["run_id"], "Model": m["model"], "Test F1 (macro)": m["test_metrics"]["macro_f1"]}
                      for m in models], width="stretch")
    if st.button("Generate fault dataset only (save labelled FLACs + CSV)",type="secondary"):
        result,error=api_post("/api/training/jobs",json={"pipeline":"fault_generation"})
        if error: st.error(error)
        else: st.session_state["active_ml_job"]=result["job_id"]; st.success(f"Fault-data generation job {result['job_id']} queued. Follow progress on ML Pipeline.")
    if st.button("Train fault pipeline (generate separate transformed FLACs + train/evaluate)",type="primary"):
        result,error=api_post("/api/training/jobs",json={"pipeline":"audio_fault","cv_folds":3})
        if error: st.error(error)
        else: st.session_state["active_ml_job"]=result["job_id"]; st.success(f"Fault job {result['job_id']} queued. Open ML Pipeline to follow progress.")
    records,error=load_recordings(annotated_only=True)
    recording=recording_picker(records,"fault_recording",True) if records else None
    if recording:
        index,cycle=cycle_picker(recording,"fault_cycle")
        if index is not None and st.button("Classify selected original audio cycle"):
            result,error=api_post("/api/audio-fault/predict",json={"recording_id":recording["recording_id"],"cycle_index":index})
            if error: st.error(error)
            else: st.json(result)
    st.caption("Anomaly detection is available only for runs with a fitted Isolation Forest. Controlled audio labels cannot establish a physical fault.")


def render_comparison():
    section_title("MEASURED EVALUATION", "Model Comparison", "Only persisted validation and independent held-out test metrics are displayed.")
    pipeline=st.radio("Compare",["respiratory","audio_fault"],horizontal=True)
    records,error=api_get("/api/models/metrics",params={"pipeline":pipeline})
    if error: st.error(error); return
    if not records: st.info("No models trained from this imported dataset yet."); return
    fields = {"accuracy": "Accuracy", "macro_precision": "Precision (macro)", "macro_recall": "Recall (macro)",
              "macro_f1": "F1-score (macro)", "balanced_accuracy": "Balanced accuracy"}
    if pipeline == "respiratory":
        fields["icbhi_score"] = "ICBHI score"
    rows = [{"Run": r["run_id"], "Model": r["model"],
             **{label: r["test_metrics"].get(key) for key, label in fields.items()}} for r in records]
    st.dataframe(rows,width="stretch")
    chosen=st.selectbox("Select registered model for inference",records,format_func=lambda item:f"{item['model']} · {item['run_id']}")
    metrics = chosen["test_metrics"]
    names = metrics["classes"]
    matrix = metrics["confusion_matrix"]
    fig = go.Figure(go.Heatmap(z=matrix, x=names, y=names, colorscale="Blues",
                    texttemplate="%{z}", hovertemplate="True %{y}<br>Predicted %{x}<br>Count %{z}<extra></extra>"))
    fig.update_layout(title="Held-out confusion matrix", xaxis_title="Predicted", yaxis_title="Actual",
                      yaxis_autorange="reversed", height=520, template="plotly_white")
    st.plotly_chart(fig, width="stretch")
    if pipeline == "respiratory":
        st.caption(f"Abnormal sensitivity {metrics['icbhi_sensitivity']:.2%} · Normal specificity {metrics['icbhi_specificity']:.2%} · ICBHI score {metrics['icbhi_score']:.2%}")
    if st.button("Use selected model"):
        result,error=api_post("/api/models/select",json={"pipeline":pipeline,"run_id":chosen["run_id"]})
        if error: st.error(error)
        else: st.success(f"Selected {result['selected']['model']} for {pipeline} inference.")
    for item in records:
        with st.expander(f"{item['model']} · {item['run_id']}"):
            st.markdown("Validation candidates and grouped-CV evidence")
            st.dataframe([{"Model": v["model"], "CV F1": v.get("cv_macro_f1", v.get("grouped_cv_macro_f1")),
                           **{label: v["validation"].get(key) for key, label in fields.items()}}
                          for v in item.get("validation_results", [])], width="stretch")
            if item.get("unavailable_models"):
                st.caption("Unavailable for this run · " + ", ".join(item["unavailable_models"]))
            st.markdown("Independent test metrics")
            st.json(item.get("test_metrics",{}))


def render_asthma_analysis():
    section_title("RESPIRATORY SOUND OBSERVATIONS", "Asthma-related Respiratory Analysis", "Explore wheeze-labelled cycles and sound patterns. ICBHI acoustic labels alone do not diagnose asthma or clinical severity.")
    report,error=dataset_state()
    if error: st.error(error); return
    if not report.get("available"): st.info("Import the ICBHI ZIP to inspect annotated respiratory patterns."); return
    labels=report["class_counts"]
    wheeze_count=labels.get("WHEEZE",0)+labels.get("BOTH",0)
    a,b,c=st.columns(3); a.metric("Annotated cycles",report["cycles"]); b.metric("Wheeze-labelled cycles",wheeze_count); c.metric("Patients",report["patients"])
    fig=go.Figure(go.Bar(x=list(labels),y=list(labels.values()),marker_color="#00A7C8"))
    fig.update_layout(height=320,title="Respiratory cycle labels from TXT annotation flags",template="plotly_white")
    st.plotly_chart(fig,width="stretch")
    records,error=load_recordings(annotated_only=True)
    recording=recording_picker(records,"asthma_analysis_recording",True) if records else None
    if recording:
        details,error=api_get(f"/api/dataset/recordings/{recording['recording_id']}")
        if details:
            st.dataframe(details["cycles"],width="stretch")
            index,cycle=cycle_picker(recording,"asthma_analysis_cycle")
            if index is not None and st.button("Show actual cycle frequency features"):
                features,error=api_post("/api/features/extract",json={"recording_id":recording["recording_id"],"cycle_index":index})
                if error: st.error(error)
                else: st.json({k:v for k,v in features["respiratory_features"].items()
                               if k.startswith(("spectral_centroid","spectral_bandwidth","spectral_rolloff","spectral_entropy","zcr","rms"))})
    sessions,error=api_get("/api/sessions")
    if sessions:
        st.markdown("#### Respiratory model recording history")
        st.dataframe([{"Recording": r["payload"].get("recording_id"),
                       "Patient": r["payload"].get("patient_id"),
                       "Model": r["payload"].get("model_run_id"),
                       "Prediction": r["payload"].get("respiratory_prediction")} for r in sessions],
                     width="stretch")
    st.warning("No SpO₂, heart-rate, environmental, asthma diagnosis, or clinical-severity values are derived from this dataset.")


def render_reports():
    section_title("REPRODUCIBILITY", "Reports", "Generate a snapshot from imported dataset manifests, trained models and actual inference history.")
    if st.button("Generate report",type="primary"):
        result,error=api_post("/api/reports",json={})
        if error: st.error(error)
        else:
            st.download_button("Download report JSON",json.dumps(result["report"],indent=2),
                               file_name=Path(result["path"]).name,mime="application/json")
            st.json(result["report"])
    for name in ["IMPLEMENTATION_STATUS.md","DATASET_VALIDATION_REPORT.md","ML_EVALUATION_REPORT.md","FAULT_DETECTION_REPORT.md"]:
        path=ROOT/name
        if path.is_file():
            with st.expander(name): st.markdown(path.read_text(encoding="utf-8"))


def main():
    with st.sidebar:
        st.markdown("# 🫁 PulmoScope")
        st.caption("ICBHI respiratory research")
        page=st.radio("Workspace",PAGES,label_visibility="collapsed")
        st.divider()
        health,error=api_get("/health")
        st.caption("API online · dataset loaded" if health and health.get("dataset_available") else
                   "API online · import ICBHI ZIP" if health else "API offline")
        st.caption("Research use only · ICBHI ZIP data only")
    pages={"Analyzer":render_analyzer,"ICBHI Dataset":render_dataset,"Data Preprocessing":render_preprocessing,
           "Feature Engineering":render_features,"ML Pipeline":render_pipeline,
           "Respiratory Classification":render_respiratory,"Audio Fault Classification":render_faults,
           "Model Comparison":render_comparison,"Asthma-related Respiratory Analysis":render_asthma_analysis,
           "Reports":render_reports}
    pages[page]()


if __name__ == "__main__":
    main()
