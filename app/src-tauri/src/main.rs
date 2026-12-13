//! A local desktop window for this checkout's two independent Python environments.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};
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

fn run_python(directory: &Path, job: &str, python: &str) -> Result<Value, String> {
    let log_path = directory.join(format!("{job}.log"));
    let log = File::create(&log_path).map_err(|e| e.to_string())?;
    let status = Command::new(project().join(python))
        .current_dir(project())
        .env("HF_HUB_OFFLINE", "1")
        .env("PYTHONPATH", ".:.runs/policy-eval-mujoco")
        .args(["-m", "weight_space_decoder.desktop", job])
        .arg(directory)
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

const LAST_DOWNLOAD: &str = "last-download.json";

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

fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            generate,
            simulate,
            download,
            last_download
        ])
        .run(tauri::generate_context!())
        .expect("Could not launch Weight Space Decoder");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_ids_stay_inside_desktop_runs() {
        assert!(run_directory("../hackathon").is_err());
        assert!(run_directory("").is_err());
        assert!(run_directory("123").unwrap().ends_with(".runs/desktop/123"));
        assert!(generate("   ".into()).is_err());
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
        let path = run.join("so101-movement-43.safetensors");
        fs::write(run.join("adapter.safetensors"), b"complete policy").unwrap();
        fs::write(
            run.join("generate.json"),
            r#"{"scene_id":"sim-hold","model_kind":"generated-movement-v2","skill":"direct"}"#,
        )
        .unwrap();
        let saved = save_weights(run, "43", &data, Some(path.clone()))
            .unwrap()
            .unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"complete policy");
        assert_eq!(read_download(&data), Some(saved));
        assert_eq!(
            serde_json::from_slice::<Value>(&fs::read(run.join("download.json")).unwrap()).unwrap(),
            serde_json::json!({
                "path": path, "project": project(), "id": "43", "sceneId": "sim-hold",
                "modelKind": "generated-movement-v2"
            })
        );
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
    fn policy_samples(file: &[u8]) -> [Vec<u8>; 3] {
        let header_len = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let (header, values) = file[8..].split_at(header_len);
        let tensors: Value = serde_json::from_slice(header).unwrap();
        assert_eq!(values.len(), 25_576 * 4);
        [
            "pickup.linear.weight",
            "transfer.coefficients",
            "feedback.weight",
        ]
        .map(|name| {
            let tensor = &tensors[name];
            assert_eq!(tensor["dtype"], "F32");
            let offsets = &tensor["data_offsets"];
            let start = offsets[0].as_u64().unwrap() as usize;
            let end = offsets[1].as_u64().unwrap() as usize;
            values[start..end].to_vec()
        })
    }

    fn roundtrip(prompt: &str, expect_score: bool) -> (String, [Vec<u8>; 3]) {
        let model = generate(prompt.into()).unwrap();
        let id = model["id"].as_str().unwrap();
        let dir = run_directory(id).unwrap();
        let scene = model["scene_id"].as_str().unwrap();
        let similarity = model["similarity"].as_f64().unwrap();
        assert_eq!(model["description"], prompt);
        assert_eq!(model["model_kind"], "generated-movement-v2");
        assert_eq!(model["skill"], "direct");
        assert_eq!(model["checkpoint"], ".runs/weightgen/generator.pt");
        assert!(model.get("direction").is_none());
        assert!(model.get("late").is_none());
        assert_eq!(model["planned_steps"], 150);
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
        assert_eq!(saved.model_kind.as_deref(), Some("generated-movement-v2"));
        assert_eq!((saved.direction, saved.late), (None, None));
        let file = fs::read(saved.path).unwrap();
        assert_eq!(file, fs::read(dir.join("adapter.safetensors")).unwrap());

        let trace = simulate(id.into()).unwrap();
        let record: Value =
            serde_json::from_slice(&fs::read(dir.join("targets.json")).unwrap()).unwrap();
        assert_eq!(record["wrist_frames"], serde_json::json!([0, 88]));
        let targets = record["targets_rad"].as_array().unwrap();
        assert_eq!(targets.len(), 450);
        assert!(targets[150..].iter().all(|step| step == &targets[149]));
        assert_eq!(trace["frames"].as_array().unwrap().len(), 451);
        assert_eq!(trace["fps"], 30);
        assert_eq!(trace["success"].is_boolean(), expect_score);
        if expect_score {
            assert_eq!(trace["success"], record["metrics"]["success"]);
        }
        assert_eq!(trace["scene"]["object"], model["task"]["object"]);
        assert_eq!(trace["scene"]["destination"], model["task"]["destination"]);
        eprintln!(
            "{} {scene} similarity {similarity}, lifted {} cm, clipped {}",
            dir.display(),
            trace["liftCm"],
            trace["clipped"]
        );
        (scene.to_owned(), policy_samples(&file))
    }

    #[test]
    #[ignore = "requires the installed generator, both Python environments and scene index"]
    fn offline_model_roundtrip() {
        // Sharing a simulation layout should never force two prompts to share a policy.
        let (scene, first) = roundtrip("hold the red cube", true);
        let (other_scene, second) = roundtrip("lift the red cube", true);
        assert_eq!(scene, other_scene);
        for (a, b) in first.iter().zip(second.iter()) {
            assert!(a != b, "Two prompts produced identical weights in {scene}");
        }

        for (prompt, expect_score) in [
            ("Put the red cube in the right tray", true),
            ("sort fruits", false),
            ("Write a letter.", false),
            ("Hold the green toy.", true),
            ("hold", false),
        ] {
            roundtrip(prompt, expect_score);
        }
    }
}
