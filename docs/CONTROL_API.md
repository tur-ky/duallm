# Control API

A small HTTP API on the loopback interface lets another program read the portal's state and load or unload
models without driving the setup page. It works both with the portal's window open and with a headless
instance (`DualLlmPortal.exe --headless`, no window and no WebView2).

- Address: `http://127.0.0.1:<port>/control/...`, port from `controlApi.port` (default `8091`).
- Disable with `"controlApi": { "enabled": false }`.
- Bound to loopback only, with no authentication: any local program can call it.
- Bodies and replies are JSON. Every reply carries `apiVersion` (currently `1`) or is an `{ "ok": false, "error": "..." }` object.
- If the port cannot be bound, the portal still runs; the reason is written to `portal-control-api.log` in the home folder.

Device ids and expert layers are keyed by the ids in your `duallm.config.json`, so nothing here is specific to one setup.

## Endpoints

### `GET /control/health`

`200 {"ok": true, "apiVersion": 1}`. Use it to wait for a freshly started portal.

### `GET /control/state`

```jsonc
{
  "ok": true, "apiVersion": 1,
  "phase": "idle",                // idle | loading | ready | error
  "message": "Ready to launch.",  // human-readable status
  "error": null,                  // set when phase is "error"
  "headless": true,
  "models": [ { "path": "...", "name": "...", "family": "...", "params": "8B", "quant": "Q4_K_M", "sizeGB": 4.3 } ],
  "selectedPath": "S:\\models\\a.gguf",
  "deviceCatalog": [ { "id": "local-gpu", "type": "gpu", "label": "Local GPU", "host": null } ],
  "devices": { "local-gpu": true, "worker-ram": false },    // ticked state per device id
  "expertLayers": { "worker-ram": 0 },                      // MoE expert layers per RAM device id
  "running": { "modelPath": "...", "modelName": "...", "contextSize": 8192, "mmprojPath": null, "draftPath": null, "devices": { }, "expertLayers": { } },  // null unless loaded
  "serverReady": false            // true only while llama-server answers its own /health
}
```

### `POST /control/devices`

`{ "devices": { "<device id>": true|false, ... } }` ticks and unticks devices. Devices you leave out keep
their state. Replies with the new state. `400` for an unknown id or a value that is not a boolean.
`409` while a launch is in progress.

### `POST /control/select`

`{ "path": "<absolute path of a scanned .gguf>" }` selects the model. `400` if the path is not one of `models`.

### `POST /control/fit`

Sizes a model on an explicit device set with the same estimator the setup page uses for its context
list, so a client can launch at what actually fits instead of pinning one context size for every
arrangement of GPUs.

```json
{ "path": "S:\\models\\a.gguf", "devices": { "local-gpu": true, "worker-gpu0": false } }
```

`devices` is optional and defaults to the ticked set. The call does not change the page's selected
model or context size; it measures free memory and runs `llama-fit-params`, and the remote workers it
has to start are the ones the launch that follows reuses.

```json
{
  "ok": true, "apiVersion": 1,
  "modelPath": "S:\\models\\a.gguf",
  "trainingContext": 262144,   // the model's own limit, 0 when its metadata does not state one
  "fitContext": 292940,        // what fits in VRAM on these devices, before the cap
  "ceiling": 292940,           // fitContext, or trainingContext when this PC's RAM is ticked
  "maxContext": 262144,        // largest value the page would offer; 0 when nothing fits
  "options": [2048, 4096, 8192, "…", 262144],
  "limitingDevice": "RTX 5070",
  "kibPerToken": 8.9,
  "useLocalRam": false,
  "deviceIds": ["local-gpu"]
}
```

`maxContext` is 0 with an empty `options` list when the model fits no usable context on that set.
Errors: `400` (bad path or device id), `409` (a launch is already in progress), `503` (a remote worker
could not be started, or the estimator failed).

### `POST /control/launch`

Starts loading and returns immediately with `202 {"ok": true, "accepted": true}`; poll `/control/state`
until `phase` is `ready` (and `serverReady` is true) or `error`. Every field is optional; an empty body
launches the current selection.

```json
{
  "path": "S:\\models\\a.gguf",
  "devices": { "local-gpu": true, "worker-gpu0": true, "worker-ram": false },
  "contextSize": 32768,
  "mmproj": "\\models\\mmproj-model-bf16.gguf",
  "draft": "\\models\\mtp-ggml-model-bf16.gguf",
  "expertLayers": { "worker-ram": 12 }
}
```

`devices` sets the listed devices and leaves the others as they are. `contextSize` defaults to the setup
page's current choice, and becomes it. `expertLayers` sets how many MoE expert layers go to each RAM device.
`mmproj` (optional) is a vision projector loaded with `--mmproj` so the model accepts image input; a
relative path resolves against `modelsDir`, the file must exist and its name must contain `mmproj`
(files are hidden from `models` for that reason). `draft` (optional) is a speculative-decoding
draft/assistant GGUF loaded with `--model-draft` and `--spec-type draft-mtp`; relative paths resolve
against `modelsDir` and the file's architecture must be a draft one (for example `gemma4-assistant`).
`running.mmprojPath` and `running.draftPath` report what the loaded model actually uses; draft models
are hidden from `models` too.
Launches from the API always enable `--jinja` (tool calling) and do not start the optional `integrations`. Errors: `400` (no model, unknown path or device, context size
too small, a selection that cannot be launched, a bad `mmproj`), `409` (a launch is already in progress).

### `POST /control/stop`

Stops llama-server and every remote worker the portal started, frees the VRAM, and returns the idle state.
Also cancels a launch that is still loading.

### `POST /control/shutdown`

Same as stop, then closes the portal. Replies `{"ok": true, "shuttingDown": true}` before exiting. Use it for
a headless instance you started.

## Example

```powershell
$api = 'http://127.0.0.1:8091/control'
Invoke-RestMethod "$api/select" -Method Post -ContentType application/json `
  -Body (@{ path = 'S:\models\a.gguf' } | ConvertTo-Json)
Invoke-RestMethod "$api/launch" -Method Post -ContentType application/json `
  -Body (@{ devices = @{ 'local-gpu' = $true; 'worker-gpu0' = $true }; contextSize = 8192 } | ConvertTo-Json)
do { Start-Sleep 3; $s = Invoke-RestMethod "$api/state" } while ($s.phase -eq 'loading')
$s.phase, $s.message
# chat at http://127.0.0.1:8080/v1/chat/completions (OpenAI-compatible)
Invoke-RestMethod "$api/stop" -Method Post | Out-Null
```

## Running headless

```powershell
$env:DUALLM_HOME = 'D:\duallm'                 # optional: home folder (config, models, logs)
Start-Process .\DualLlmPortal.exe -ArgumentList '--headless' -WindowStyle Hidden
```

A headless portal logs to the same files in the home folder and exits on `POST /control/shutdown`.
