---
title: FaciesLab
emoji: 🪨
colorFrom: gray
colorTo: gray
sdk: static
app_file: index.html
fullWidth: true
license: mit
---
# FaciesLab v0.4
An interactive browser-based categorical facies simulation and geometric-connectivity workbench. A single self-contained index.html file runs without an external asset CDN, server, or API key.

## Use
The default interpretation view selects a well pair and displays shared six-neighbor sandstone components only, or well-associated bodies in separate colors when no shared component exists. This is a visibility filter over the original simulated grid; exports and all statistics always use the unfiltered model. Select All sandstone to display the entire sand volume. Model results show connection state and ensemble frequency. Data & settings and Advanced tools expose the full modelling controls.
Open index.html in a modern browser or upload it to a Hugging Face Static Space. The app generates three seeded realizations of four synthetic vertical well-cell constraints. Choose a 3D synthetic training pattern, or import a grayscale image and manually select a threshold and polarity. The image is resampled to a 76 × 60 binary planar template; the 2D training mode does not model vertical patterns. Import a CSV with exact Well,I,J,K,Facies columns, using zero-based grid cell indices and 0=shale, 1=sand. Unlisted cells are unknown. Each well must use one I,J coordinate. Choose regular horizontal and vertical cell dimensions, top depth, and pattern search controls. Run again to apply modified settings.

Use dockable training, grid/well and matching panels and switch results between section, connectivity and audit. The ribbon offers volume, section and synchronized pairwise 3D comparison with a reference realization. Plan, crossline and inline sections are sampled at actual cell centres; the section scan animates their index. Use 3D orbit, smooth depth sweep, sweep + orbit, orbit tour or section scan. Comparison uses common camera and full volumes; select Orbit tour for simultaneous rotation. Switch between isometric, plan, front and side camera presets; change playback speed, scrub depth, pause or resume. Use connected-body colouring, largest-body isolation, shale shell, wells, vertical exaggeration and fullscreen. The continuous clipping animation renders the original discrete cells; it does not interpolate facies or change the simulation. Review planar/crossline slices and sample frequency, compare realizations, export model cells and audit JSON (including actual training volume and hard data), PNG and recorded reveal (MP4/WebM as supported). The reveal is visual playback, not depositional simulation. For Hugging Face, upload all release files in the existing static Space, overwriting matching names without deleting .gitattributes. The WebGL viewer requires compatible graphics support; 2D sections remain available without it.

## Method and assumptions
The engine is a **simplified finite-candidate direct-sampling-inspired implementation**, not a production MPS library. Conditioned facies are held fixed. A shuffled simulation path is visited sequentially; a weighted stencil of nearby informed cells is compared with candidate patterns at random training locations. The best mismatch for each sampled facies enters a stochastic categorical selection with a soft training-proportion regularizer and fixed mismatch temperature (0.045). The regularizer counters minority-facies depletion; it is not a prescribed net-to-gross target. No training-volume wrapping, extrapolation or machine-learning training is performed. Relative weighting applies to offsets with a vertical component; the 2D image never uses vertical offsets. Three fixed distinct seeds generate an illustrative ensemble. The audit records the average weighted mismatch, not a calibrated confidence score.

Components use shared cell faces (6-neighbor adjacency); a well pair has geometric connection only if observed sandstone cells share a labelled body. Three-sample frequencies are illustrative and not calibrated probabilities. Hydraulic connectivity requires further rock/fluid, property and pressure data. No field validation, seismic/fault constraints, stratigraphic grid transforms, directional-well intersection support or quantitative reservoir forecasts. Input suitability, scale and conditioning must be geologically reviewed.

## Rebuild
Node.js 20+: npm install; node build.mjs; node engine.test.mjs. Source: main.mjs, engine.mjs, template.html, build.mjs. The bundled Three.js code is MIT-licensed; see THREE-LICENSE.txt. The app runs on the client; never put credentials in the code.

Reference for the general methodology: Mariethoz, Renard & Straubhaar (2010), The Direct Sampling method to perform multiple-point geostatistical simulations, Water Resources Research, DOI: 10.1029/2008WR007621. This implementation is inspired by the concept and does not reproduce all algorithms or guarantees in that paper.
