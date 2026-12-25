# Browser demo

`index.html` runs the DTLN streaming loop (512-sample frames, 128-sample hop) in the
browser with ONNX Runtime Web 1.31.1 (WebAssembly). It is a line-by-line port of
`DTLNStreamer.process_block`; on example 1 its output matches the Python streamer
to within 1e-6. The models are loaded from `model/model_{1,2}.js` (base64-wrapped ONNX) so the page works on any static host.

Run locally:

    mkdir -p demo/browser/ort demo/browser/model
    cp node_modules/onnxruntime-web/dist/{ort.wasm.min.js,ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm} demo/browser/ort/
    python - <<'PY'
    import base64
    for k in (1, 2):
        b = base64.b64encode(open(f"models/S5cap/model_{k}.onnx", "rb").read()).decode()
        open(f"demo/browser/model/model_{k}.js", "w").write(f"globalThis.__dtlnModel{k}=\"{b}\";\n")
    PY
    python -m http.server -d demo/browser 8000

(`npm pack onnxruntime-web@1.31.1` gives the dist folder.) The ort and model files
are not committed. Measured in headless Chrome: about 1 ms per 8 ms frame (8x real time).
