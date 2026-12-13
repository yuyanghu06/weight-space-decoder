//! A local desktop window for this checkout's two independent Python environments.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::ipc::{InvokeBody, Request};
use tauri::Manager;
use tempfile::NamedTempFile;

fn project() -> &'static Path {
    // Finder may launch the app from any working directory.
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
}

fn run_directory(id: &str) -> Result<PathBuf, String> {
    if id.is_empty() || !id.bytes().all(|b| b.is_ascii_digit()) {
        return Err("Invalid model ID.".into());
    }
    Ok(project().join(".runs/desktop").join(id))
}

fn python_command(directory: &Path, job: &str, python: &str) -> Command {
    let mut command = Command::new(project().join(python));
    command
        .current_dir(project())
        .env("HF_HUB_OFFLINE", "1")
        .env("PYTHONPATH", ".:.runs/policy-eval-mujoco")
        .args(["-m", "weight_space_decoder.desktop", job])
        .arg(directory);
    if job == "generate" {
        command.env("WSD_GENERATOR", "beta");
    }
    command
}

fn run_python(directory: &Path, job: &str, python: &str) -> Result<Value, String> {
    let log_path = directory.join(format!("{job}.log"));
    let log = File::create(&log_path).map_err(|e| e.to_string())?;
    let status = python_command(directory, job, python)
        .stderr(log.try_clone().map_err(|e| e.to_string())?)
        .stdout(log)
        .status()
        .map_err(|e| format!("Could not start {python}. {e}"))?;
    if !status.success() {
        let text = fs::read_to_string(&log_path).unwrap_or_default();
        let error = text.lines().last().unwrap_or("The local process stopped.");
        return Err(format!("{error} See {}", log_path.display()));
    }
    let result = fs::read(directory.join(format!("{job}.json"))).map_err(|e| e.to_string())?;
    serde_json::from_slice(&result).map_err(|e| e.to_string())
}

// Commands run off the window thread. The prompt is data, never a shell command.
#[tauri::command(async)]
fn generate(prompt: String) -> Result<Value, String> {
    if prompt.trim().is_empty() {
        return Err("Describe what the arm should do.".into());
    }
    let id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos()
        .to_string();
    let directory = run_directory(&id)?;
    fs::create_dir_all(directory.parent().unwrap()).map_err(|e| e.to_string())?;
    fs::create_dir(&directory).map_err(|e| e.to_string())?;
    fs::write(directory.join("prompt.txt"), prompt).map_err(|e| e.to_string())?;
    run_python(&directory, "generate", ".venv/bin/python")
}

#[tauri::command(async)]
fn simulate(id: String) -> Result<Value, String> {
    run_python(
        &run_directory(&id)?,
        "simulate",
        ".runs/policy-env/bin/python",
    )
}

// Development saves must not change the last download shown by the installed app.
const LAST_DOWNLOAD: &str = if cfg!(debug_assertions) {
    "last-download-dev.json"
} else {
    "last-download.json"
};

#[derive(Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
struct Download {
    path: PathBuf,
    project: PathBuf,
    id: String,
    scene_id: String,
    // Original LoRA downloads predate modelKind. Only movement-v1 stored
    // direction and late. New policies include their own camera correction.
    #[serde(skip_serializing_if = "Option::is_none")]
    model_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    direction: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    late: Option<bool>,
}

fn read_download(data: &Path) -> Option<Download> {
    let bytes = fs::read(data.join(LAST_DOWNLOAD)).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn previous_directory(data: &Path) -> Option<PathBuf> {
    let previous = read_download(data)?;
    let directory = previous.path.parent()?;
    directory.is_dir().then(|| directory.to_owned())
}

fn save_weights(
    run: &Path,
    id: &str,
    data: &Path,
    selected: Option<PathBuf>,
) -> io::Result<Option<Download>> {
    let Some(path) = selected else {
        return Ok(None);
    };
    if !path.is_absolute() || path.extension().and_then(|s| s.to_str()) != Some("safetensors") {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Choose a .safetensors file.",
        ));
    }
    let model: Value = serde_json::from_slice(&fs::read(run.join("generate.json"))?)?;
    let scene = model["scene_id"].as_str().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "The model has no saved scene.")
    })?;
    let saved = Download {
        path,
        project: project().to_owned(),
        id: id.to_owned(),
        scene_id: scene.to_owned(),
        model_kind: model["model_kind"].as_str().map(str::to_owned),
        direction: model["direction"].as_i64(),
        late: model["late"].as_bool(),
    };

    // Stage the complete copy and both records before publishing anything.
    let mut source = File::open(run.join("adapter.safetensors"))?;
    let mut output = NamedTempFile::new_in(saved.path.parent().unwrap())?;
    io::copy(&mut source, &mut output)?;
    fs::create_dir_all(data)?;
    let bytes = serde_json::to_vec(&saved)?;
    let mut local_record = NamedTempFile::new_in(data)?;
    local_record.write_all(&bytes)?;
    let mut run_record = NamedTempFile::new_in(run)?;
    run_record.write_all(&bytes)?;

    // Even confirming "Replace" in the native panel cannot overwrite a user file.
    output.persist_noclobber(&saved.path)?;
    local_record.persist(data.join(LAST_DOWNLOAD))?;
    run_record.persist(run.join("download.json"))?;
    Ok(Some(saved))
}

#[tauri::command(async)]
fn last_download(app: tauri::AppHandle) -> Result<Option<Download>, String> {
    let data = app.path().app_local_data_dir().map_err(|e| e.to_string())?;
    Ok(read_download(&data))
}

#[tauri::command]
async fn download(window: tauri::WebviewWindow, id: String) -> Result<Option<Download>, String> {
    let run = run_directory(&id)?;
    let data = window
        .path()
        .app_local_data_dir()
        .map_err(|e| e.to_string())?;
    let directory = previous_directory(&data).or_else(|| window.path().download_dir().ok());
    let mut dialog = rfd::AsyncFileDialog::new()
        .set_parent(&window)
        .add_filter("Safetensors", &["safetensors"])
        .set_file_name(format!("so101-movement-{id}.safetensors"))
        .set_can_create_directories(true);
    if let Some(directory) = directory {
        dialog = dialog.set_directory(directory);
    }
    let selected = dialog.save_file().await.map(|file| file.path().to_owned());
    save_weights(&run, &id, &data, selected).map_err(|error| {
        if error.kind() == io::ErrorKind::AlreadyExists {
            "That file already exists. Choose a different name.".into()
        } else {
            error.to_string()
        }
    })
}

// The viewer sends the encoder's MP4 buffer directly, without a JSON conversion.
fn video_bytes(body: &InvokeBody) -> Result<&[u8], String> {
    match body {
        InvokeBody::Raw(bytes) if bytes.len() >= 16 && &bytes[4..8] == b"ftyp" => Ok(bytes),
        _ => Err("The recording did not produce an MP4 video.".into()),
    }
}

fn save_video(bytes: &[u8], selected: Option<PathBuf>) -> io::Result<Option<String>> {
    let Some(path) = selected else {
        return Ok(None);
    };
    if !path.is_absolute()
        || !path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Choose an .mp4 file.",
        ));
    }
    let mut output = NamedTempFile::new_in(path.parent().unwrap())?;
    output.write_all(bytes)?;
    output.persist_noclobber(&path)?;
    Ok(Some(path.display().to_string()))
}

#[tauri::command]
async fn download_video(
    window: tauri::WebviewWindow,
    request: Request<'_>,
) -> Result<Option<String>, String> {
    let bytes = video_bytes(request.body())?;
    let mut dialog = rfd::AsyncFileDialog::new()
        .set_parent(&window)
        .add_filter("MP4 video", &["mp4"])
        .set_file_name("so101-simulation.mp4")
        .set_can_create_directories(true);
    if let Ok(directory) = window.path().download_dir() {
        dialog = dialog.set_directory(directory);
    }
    let selected = dialog.save_file().await.map(|file| file.path().to_owned());
    save_video(bytes, selected).map_err(|error| {
        if error.kind() == io::ErrorKind::AlreadyExists {
            "That file already exists. Choose a different name.".into()
        } else {
            error.to_string()
        }
    })
}

fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            generate,
            simulate,
            download,
            download_video,
            last_download
        ])
        .run(tauri::generate_context!())
        .expect("Could not launch Weight Space Decoder");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beta_selects_shared_writer_for_generation_and_replays_the_saved_format() {
        let selection = |job| {
            python_command(project(), job, ".venv/bin/python")
                .get_envs()
                .find(|(key, _)| *key == "WSD_GENERATOR")
                .map(|(_, value)| value.map(|v| v.to_owned()))
        };
        assert_eq!(selection("generate"), Some(Some("beta".into())));
        assert_eq!(selection("simulate"), None);
    }

    #[test]
    fn model_ids_stay_inside_desktop_runs() {
        assert!(run_directory("../hackathon").is_err());
        assert!(run_directory("").is_err());
        assert!(run_directory("123").unwrap().ends_with(".runs/desktop/123"));
        assert!(generate("   ".into()).is_err());
    }

    #[test]
    fn video_command_accepts_raw_mp4_bytes_only() {
        let mp4 = b"\0\0\0\x14ftypisom\0\0\0\0mp42\0\0\0\x0amdat\0\xff";
        let body = InvokeBody::Raw(mp4.to_vec());
        assert_eq!(video_bytes(&body).unwrap(), mp4);
        assert!(video_bytes(&InvokeBody::Raw(Vec::new())).is_err());
        assert!(video_bytes(&InvokeBody::Raw(b"\x1a\x45\xdf\xa3WebM".to_vec())).is_err());
        assert!(video_bytes(&InvokeBody::Json(serde_json::json!([0, 1]))).is_err());
    }

    #[test]
    fn video_save_preserves_files_and_the_last_weight_download() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("Ball push.mp4");
        let record = root.path().join(LAST_DOWNLOAD);
        fs::write(&record, b"previous weight download").unwrap();
        let bytes = b"\0\0\0\x14ftypisom\0\0\0\0mp42\0\0\0\x0amdat\0\xff";
        assert_eq!(save_video(bytes, None).unwrap(), None);
        assert!(save_video(bytes, Some(path.with_extension("safetensors"))).is_err());
        assert!(save_video(bytes, Some("relative.mp4".into())).is_err());
        assert_eq!(
            save_video(bytes, Some(path.clone())).unwrap(),
            Some(path.display().to_string())
        );
        let conflict = save_video(b"another recording", Some(path.clone())).unwrap_err();
        assert_eq!(conflict.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(path).unwrap(), bytes);
        assert_eq!(fs::read(record).unwrap(), b"previous weight download");
        assert_eq!(fs::read_dir(root.path()).unwrap().count(), 2);
    }

    #[test]
    fn download_copies_bytes_and_remembers_the_newest_path_and_scene() {
        let root = tempfile::tempdir().unwrap();
        let run = root.path().join("123");
        let data = root.path().join("application data");
        let folder = root.path().join("My models");
        fs::create_dir(&run).unwrap();
        fs::create_dir(&folder).unwrap();
        fs::write(run.join("adapter.safetensors"), [0, 255, 128, 17]).unwrap();
        fs::write(run.join("generate.json"), r#"{"scene_id":"sim-place"}"#).unwrap();
        assert!(read_download(&data).is_none());
        assert!(previous_directory(&data).is_none());

        for directory in [root.path(), folder.as_path()] {
            let path = directory.join("red cube.safetensors");
            let saved = save_weights(&run, "123", &data, Some(path.clone()))
                .unwrap()
                .unwrap();
            assert_eq!(fs::read(&path).unwrap(), [0, 255, 128, 17]);
            assert_eq!(
                serde_json::to_value(&saved).unwrap(),
                serde_json::json!({
                    "path": path, "project": project(), "id": "123", "sceneId": "sim-place"
                })
            );
            assert!(saved.project.is_absolute() && saved.path.is_absolute());
            assert_eq!(read_download(&data), Some(saved));
            assert_eq!(previous_directory(&data).as_deref(), Some(directory));
            assert_eq!(
                fs::read(run.join("download.json")).unwrap(),
                fs::read(data.join(LAST_DOWNLOAD)).unwrap()
            );
        }
    }

    #[test]
    fn legacy_movement_guide_preserves_direction_and_camera_mode() {
        let root = tempfile::tempdir().unwrap();
        let run = root.path();
        let data = run.join("data");
        fs::write(run.join("adapter.safetensors"), b"movement").unwrap();
        fs::write(
            run.join("generate.json"),
            r#"{"scene_id":"sim-place","model_kind":"movement-v1","direction":1,"late":true}"#,
        )
        .unwrap();
        let path = run.join("so101-movement-42.safetensors");
        let saved = save_weights(run, "42", &data, Some(path.clone()))
            .unwrap()
            .unwrap();
        assert_eq!(read_download(&data), Some(saved));
        assert_eq!(
            serde_json::to_value(read_download(&data).unwrap()).unwrap(),
            serde_json::json!({
                "path": path, "project": project(), "id": "42", "sceneId": "sim-place",
                "modelKind": "movement-v1", "direction": 1, "late": true
            })
        );
    }

    #[test]
    fn generated_policy_download_keeps_format_without_legacy_choices() {
        let root = tempfile::tempdir().unwrap();
        let run = root.path();
        let data = run.join("data");
        fs::write(run.join("adapter.safetensors"), b"complete policy").unwrap();
        if cfg!(debug_assertions) {
            fs::create_dir(&data).unwrap();
            fs::write(data.join("last-download.json"), b"release record").unwrap();
        }
        for kind in [
            "generated-movement-v2",
            "generated-movement-103m",
            "generated-color-sort-v1",
            "generated-general-v1",
        ] {
            let path = run.join(format!("{kind}.safetensors"));
            let model = serde_json::json!({
                "scene_id": "sim-hold", "model_kind": kind, "skill": "direct"
            });
            fs::write(run.join("generate.json"), model.to_string()).unwrap();
            let saved = save_weights(run, "43", &data, Some(path.clone()))
                .unwrap()
                .unwrap();
            assert_eq!(fs::read(&path).unwrap(), b"complete policy");
            assert_eq!(read_download(&data), Some(saved));
            if cfg!(debug_assertions) {
                assert_eq!(
                    fs::read(data.join("last-download.json")).unwrap(),
                    b"release record"
                );
            }
            assert_eq!(
                serde_json::from_slice::<Value>(&fs::read(run.join("download.json")).unwrap())
                    .unwrap(),
                serde_json::json!({
                    "path": path, "project": project(), "id": "43", "sceneId": "sim-hold",
                    "modelKind": kind
                })
            );
        }
    }

    #[test]
    fn cancel_and_failed_saves_leave_prior_download_untouched() {
        let root = tempfile::tempdir().unwrap();
        let run = root.path();
        let data = run.join("data");
        assert_eq!(save_weights(run, "42", &data, None).unwrap(), None);
        assert!(!data.exists() && !run.join("download.json").exists());

        fs::write(run.join("adapter.safetensors"), b"original").unwrap();
        fs::write(run.join("generate.json"), r#"{"scene_id":"sim-hold"}"#).unwrap();
        let first = run.join("first.safetensors");
        let latest = save_weights(run, "42", &data, Some(first.clone())).unwrap();
        fs::write(run.join("adapter.safetensors"), b"new").unwrap();
        assert_eq!(save_weights(run, "42", &data, None).unwrap(), None);
        let conflict = save_weights(run, "42", &data, Some(first.clone())).unwrap_err();
        assert_eq!(conflict.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&first).unwrap(), b"original");

        let missing = run.join("missing.safetensors");
        fs::remove_file(run.join("adapter.safetensors")).unwrap();
        assert!(save_weights(run, "42", &data, Some(missing.clone())).is_err());
        assert!(!missing.exists());
        assert_eq!(read_download(&data), latest);
        assert_eq!(
            fs::read(run.join("download.json")).unwrap(),
            serde_json::to_vec(&latest).unwrap()
        );
    }

    // Compare actual float32 weights, independent of metadata and tensor order.
    fn policy_samples(file: &[u8], planned_steps: usize) -> Vec<Vec<u8>> {
        let header_len = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let (header, values) = file[8..].split_at(header_len);
        let tensors: Value = serde_json::from_slice(header).unwrap();
        assert_eq!(values.len(), planned_steps / 150 * 25_576 * 4);
        let names: &[&str] = if planned_steps == 300 {
            assert_eq!(
                tensors["movements"]["shape"],
                serde_json::json!([2, 25_576])
            );
            &["movements"]
        } else {
            &[
                "pickup.linear.weight",
                "transfer.coefficients",
                "feedback.weight",
            ]
        };
        names
            .iter()
            .map(|&name| {
                let tensor = &tensors[name];
                assert_eq!(tensor["dtype"], "F32");
                let offsets = &tensor["data_offsets"];
                let start = offsets[0].as_u64().unwrap() as usize;
                let end = offsets[1].as_u64().unwrap() as usize;
                values[start..end].to_vec()
            })
            .collect()
    }

    fn roundtrip(
        prompt: &str,
        expect_score: bool,
        wrist_steps: usize,
    ) -> (String, Option<Vec<Vec<u8>>>) {
        let model = generate(prompt.into()).unwrap();
        let id = model["id"].as_str().unwrap();
        let dir = run_directory(id).unwrap();
        let scene = model["scene_id"].as_str().unwrap();
        let similarity = model["similarity"].as_f64().unwrap();
        assert_eq!(model["description"], prompt);
        let kind = model["model_kind"].as_str().unwrap();
        let fixed_steps = match kind {
            "generated-movement-103m" => {
                assert_eq!(model["checkpoint"], ".runs/retry592/camera/after.pt");
                assert_eq!(model["language_checkpoint"], ".runs/language263/words.pt");
                assert_eq!(model["planned_steps"], wrist_steps);
                Some(wrist_steps)
            }
            "generated-general-v1" => {
                assert_eq!(model["writer_checkpoint"], ".runs/general/climb/best.pt");
                assert!(model["planned_steps"].is_null());
                None
            }
            other => panic!("Unexpected beta model format: {other}"),
        };
        assert_eq!(model["skill"], "direct");
        assert!(model.get("direction").is_none());
        assert!(model.get("late").is_none());
        assert_eq!(model["simulation_steps"], 450);
        assert_eq!(model["scored"], expect_score);
        assert!(model["scene_description"].is_string());
        assert!(model["matched_description"].is_string());
        let saved = save_weights(
            &dir,
            id,
            &dir,
            Some(dir.join(format!("so101-movement-{id}.safetensors"))),
        )
        .unwrap()
        .unwrap();
        assert_eq!(saved.scene_id, scene);
        assert_eq!(saved.model_kind.as_deref(), Some(kind));
        assert_eq!((saved.direction, saved.late), (None, None));
        let file = fs::read(saved.path).unwrap();
        assert!(!file.is_empty());
        assert_eq!(file, fs::read(dir.join("adapter.safetensors")).unwrap());

        let trace = simulate(id.into()).unwrap();
        let record: Value =
            serde_json::from_slice(&fs::read(dir.join("targets.json")).unwrap()).unwrap();
        let planned_steps = record["planned_steps"].as_u64().unwrap() as usize;
        assert!(matches!(planned_steps, 150 | 300 | 450));
        if let Some(steps) = fixed_steps {
            assert_eq!(planned_steps, steps);
            let wrist_frames = if steps == 300 {
                serde_json::json!([0, 88, 150, 238])
            } else {
                serde_json::json!([0, 88])
            };
            assert_eq!(record["wrist_frames"], wrist_frames);
        } else {
            let observations: Vec<_> = (0..planned_steps).step_by(150).collect();
            assert_eq!(record["camera_frames"], serde_json::json!(observations));
        }
        let targets = record["targets_rad"].as_array().unwrap();
        assert_eq!(targets.len(), 450);
        for movement in targets[..planned_steps].chunks_exact(150) {
            assert!(movement.iter().any(|target| target != &movement[0]));
        }
        assert!(targets[planned_steps..]
            .iter()
            .all(|step| step == &targets[planned_steps - 1]));
        assert_eq!(trace["frames"].as_array().unwrap().len(), 451);
        assert_eq!(trace["fps"], 30);
        assert_eq!(trace["success"].is_boolean(), expect_score);
        if expect_score {
            assert_eq!(trace["success"], record["metrics"]["success"]);
        }
        for field in ["object", "destination"] {
            if let Some(expected) = model["task"].get(field) {
                assert_eq!(&trace["scene"][field], expected);
            }
        }
        eprintln!(
            "{} {scene} similarity {similarity}, lifted {} cm, clipped {}",
            dir.display(),
            trace["liftCm"],
            trace["clipped"]
        );
        (
            scene.to_owned(),
            fixed_steps.map(|steps| policy_samples(&file, steps)),
        )
    }

    #[test]
    #[ignore = "requires local 103M and language checkpoints, both Python environments and scene index"]
    fn offline_model_roundtrip() {
        // Exact original and sorting descriptions from .runs/probe150/pairs/seen.json.
        let (scene, _) = roundtrip(
            "A model that can pick up green cubes on a checkered table and put them in a gray box on the left.",
            true,
            150,
        );
        assert_eq!(scene, "synth-green-cube-gray-box-left-checker");
        let (scene, _) = roundtrip(
            "A model that can sort green and pink cubes onto matching pads, starting with the green cube on the right. \
             The cubes are spaced apart on the far arc. The pads sit wide apart on the far arc, with green on the left and pink on the right.",
            true,
            300,
        );
        assert_eq!(scene, "sort-green-pink-right-left-far-far");
    }

    #[test]
    #[ignore = "requires local beta checkpoints, both Python environments and scene index"]
    fn offline_model_roundtrip_short_prompts() {
        // The wrist generator writes distinct movement weights for these two
        // prompts. The general controller can reuse the same motor weights.
        let (scene, first) = roundtrip("hold the red cube", true, 150);
        let (other_scene, second) = roundtrip("pick up the red cube and hold it", true, 150);
        assert_eq!(scene, other_scene);
        if let (Some(first), Some(second)) = (first, second) {
            for (a, b) in first.iter().zip(second.iter()) {
                assert!(a != b, "Two prompts produced identical weights in {scene}");
            }
        }

        for (prompt, expect_score) in [
            ("Put the red cube in the right tray", false),
            ("sort fruits", false),
            ("Write a letter.", false),
            ("Hold the green toy.", true),
            ("hold", false),
        ] {
            roundtrip(prompt, expect_score, 150);
        }
    }
}
