# Browser demo

`index.html` runs the DTLN streaming loop (512-sample frames, 128-sample hop) in the
browser with ONNX Runtime Web 1.31.1 (WebAssembly). It is a line-by-line port of
`DTLNStreamer.process_block`; on example 1 its output matches the Python streamer
to within 1e-6.

Run locally:

    mkdir -p demo/browser/ort demo/browser/model
    cp node_modules/onnxruntime-web/dist/{ort.wasm.min.js,ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm} demo/browser/ort/
    cp models/S5cap/model_{1,2}.onnx demo/browser/model/
    python -m http.server -d demo/browser 8000

(`npm pack onnxruntime-web@1.31.1` gives the dist folder.) The ort and model files
are not committed. Measured in headless Chrome: about 1 ms per 8 ms frame (8x real time).
